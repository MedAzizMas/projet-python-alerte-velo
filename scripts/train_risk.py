"""Modèle de risque : probabilité qu'une station ait <= 2 vélos dans 30 minutes (classification).

Données : archive tibzsecondaire/velib-data (data/historique, ODbL 1.0), relevés de l'API officielle.
Seules les stations encore au-dessus du seuil sont concernées (les autres sont déjà en alerte).

  1. Évaluation : entraînement 06-19/10 (validation 17-19/10), test sur la semaine dense 20-26/10,
     comparé à la règle simple « les stations avec le moins de vélos sont les plus à risque ».
  2. Modèle final : réentraîné sur toute la période (06/10 -> 03/11) avec le même nombre d'arbres.

Usage : uv run python scripts/train_risk.py
Sorties : models/risk_model.json, models/risk_profile.parquet, models/risk_metrics.json
"""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from velib_alert.ml.features import (
    FEATURES_FULL, add_calendar, add_lags, add_target, build_profile, load_archive, to_grid,
)

HISTORY_DIR = Path("data/historique")
MODELS_DIR = Path("models")
THRESHOLD = 2  # même seuil que l'alerte « presque vide » (config.yaml)
VALID_START, TEST_START, TEST_END = datetime(2026, 10, 17), datetime(2026, 10, 20), datetime(2026, 10, 27)
TOP_K = 50
RISK_LEVELS = [0.2, 0.3, 0.5, 0.7]

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 7,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
}


def pick_device() -> str:
    try:
        xgb.train({**PARAMS, "device": "cuda"}, xgb.DMatrix(np.zeros((2, 1)), np.array([0, 1])), 1)
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def with_profile(df: pl.DataFrame, profile: pl.DataFrame) -> pl.DataFrame:
    return df.join(profile, on=["station_id", "is_weekend", "hour"], how="left").with_columns(
        (pl.col("bikes") - pl.col("profile_bikes")).alias("profile_now_gap")
    )


def dmatrix(df: pl.DataFrame) -> xgb.DMatrix:
    return xgb.DMatrix(df.select(FEATURES_FULL).to_numpy().astype(np.float32),
                       df["label"].to_numpy(), feature_names=FEATURES_FULL)


def fit(train_df: pl.DataFrame, device: str, rounds: int, valid_df: pl.DataFrame | None = None) -> xgb.Booster:
    # Pas de surpondération des « oui » : elle aide peu le classement mais fausse les probabilités
    # (un risque annoncé à 75 % ne se réalisait que 12 % du temps). Ici, 30 % annoncé ≈ 30 % réel.
    params = {**PARAMS, "device": device}
    evals = [(dmatrix(valid_df), "validation")] if valid_df is not None else []
    return xgb.train(params, dmatrix(train_df), num_boost_round=rounds, evals=evals,
                     early_stopping_rounds=30 if evals else None, verbose_eval=False)


def precision_at_k(df: pl.DataFrame, score: str, descending: bool) -> float:
    """À chaque relevé, part des K stations jugées les plus à risque qui basculent vraiment."""
    top = df.sort(score, descending=descending).group_by("slot", maintain_order=True).head(TOP_K)
    return float(top.group_by("slot").agg(pl.col("label").mean())["label"].mean())  # type: ignore[arg-type]


def recall_precision(alert: np.ndarray, label: np.ndarray) -> tuple[float, float, int]:
    tp = int((alert & label).sum())
    return tp / max(int(label.sum()), 1), tp / max(int(alert.sum()), 1), int(alert.sum())


def main() -> int:
    t0 = time.time()
    print("1/4 Préparation...")
    grid = (
        add_target(add_calendar(add_lags(to_grid(load_archive(HISTORY_DIR)))))
        .filter(pl.col("target").is_not_null() & (pl.col("bikes") > THRESHOLD))
        .with_columns((pl.col("target") <= THRESHOLD).cast(pl.Int8).alias("label"))
    )
    device = pick_device()

    print(f"2/4 Évaluation : entraînement 06-19/10, test 20-26/10 ({'GPU' if device == 'cuda' else 'CPU'})...")
    before = grid.filter(pl.col("slot") < TEST_START)
    profile = build_profile(before.select("station_id", "slot", "bikes", "docks", "capacity"))
    tr = with_profile(before.filter(pl.col("slot") < VALID_START), profile)
    va = with_profile(before.filter(pl.col("slot") >= VALID_START), profile)
    te = with_profile(grid.filter((pl.col("slot") >= TEST_START) & (pl.col("slot") < TEST_END)), profile)
    model = fit(tr, device, 2000, va)
    rounds = model.best_iteration + 1
    model.set_param({"device": "cpu"})
    te = te.with_columns(pl.Series("risk", model.predict(
        xgb.DMatrix(te.select(FEATURES_FULL).to_numpy().astype(np.float32), feature_names=FEATURES_FULL),
        iteration_range=(0, rounds))))
    label = te["label"].to_numpy().astype(bool)
    print(f"  {rounds} arbres · test : {te.height:,} cas, {label.sum():,} basculent ({label.mean():.1%})"
          .replace(",", " "))

    print(f"3/4 Résultats sur le test (jamais vu) :")
    p_model = precision_at_k(te, "risk", descending=True)
    p_rule = precision_at_k(te.with_columns((pl.col("bikes") + pl.col("fill_ratio")).alias("few")), "few",
                            descending=False)
    print(f"  Top {TOP_K} des stations les plus à risque, part qui bascule vraiment :")
    print(f"    modèle IA      {p_model:.0%}")
    print(f"    règle simple   {p_rule:.0%}   (les {TOP_K} stations avec le moins de vélos)")

    risk = te["risk"].to_numpy()
    bikes = te["bikes"].to_numpy()
    order = np.argsort(-risk)
    print("  À nombre d'alertes ÉGAL (le modèle alerte sur ses N stations les plus à risque) :")
    equal_volume = {}
    for k in range(THRESHOLD + 1, 7):
        rule = bikes <= k
        n = int(rule.sum())
        model_alert = np.zeros_like(rule)
        model_alert[order[:n]] = True
        rr, rp, _ = recall_precision(rule, label)
        mr, mp, _ = recall_precision(model_alert, label)
        equal_volume[f"regle_<=_{k}_velos"] = {"alertes": n, "regle": {"rappel": round(rr, 3), "precision": round(rp, 3)},
                                              "modele": {"rappel": round(mr, 3), "precision": round(mp, 3)}}
        print(f"    {n:>7,} alertes   règle <= {k} vélos : {rr:4.0%} des ruptures trouvées   |   "
              f"modèle IA : {mr:4.0%}   (précision {rp:.0%} -> {mp:.0%})".replace(",", " "))
    print("  Alerte selon le seuil de risque du modèle :")
    by_level = {}
    for level in RISK_LEVELS:
        r, p, n = recall_precision(risk >= level, label)
        by_level[str(level)] = {"rappel": round(r, 3), "precision": round(p, 3), "alertes": n}
        print(f"    risque >= {level:.0%} : rappel {r:4.0%}, précision {p:4.0%} ({n:,} alertes)".replace(",", " "))

    calib = (
        te.with_columns((pl.col("risk") * 10).floor().clip(0, 9).alias("bin"))
        .group_by("bin").agg(pl.col("risk").mean().alias("annonce"), pl.col("label").mean().alias("reel"), pl.len())
        .sort("bin")
    )
    print("  Calibration (risque annoncé -> fréquence réelle) : " + ", ".join(
        f"{a:.0%}->{r:.0%}" for a, r in calib.select("annonce", "reel").iter_rows()))

    print("4/4 Modèle final sur toute la période, enregistrement...")
    final_profile = build_profile(grid.select("station_id", "slot", "bikes", "docks", "capacity"))
    final = fit(with_profile(grid, final_profile), device, rounds)
    final.set_param({"device": "cpu"})
    MODELS_DIR.mkdir(exist_ok=True)
    final.save_model(MODELS_DIR / "risk_model.json")
    final_profile.write_parquet(MODELS_DIR / "risk_profile.parquet")
    (MODELS_DIR / "risk_metrics.json").write_text(json.dumps({
        "entraine_le": datetime.now().isoformat(timespec="seconds"),
        "question": f"la station aura-t-elle <= {THRESHOLD} vélos dans 30 min ? (stations > {THRESHOLD} vélos)",
        "source": "https://github.com/tibzsecondaire/velib-data (ODbL 1.0)",
        "modele": f"XGBoost {xgb.__version__} binary:logistic, {rounds} arbres, entraîné sur {device}",
        "evaluation": {"entrainement": "06-19/10/2026", "test": "20-26/10/2026", "cas_test": te.height,
                       "taux_bascule": round(float(label.mean()), 4)},
        f"precision_top_{TOP_K}": {"modele": round(p_model, 3), "regle_simple": round(p_rule, 3)},
        "a_nombre_d_alertes_egal": equal_volume,
        "par_seuil_de_risque": by_level,
        "calibration": calib.select("annonce", "reel", "len").to_dicts(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Terminé en {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
