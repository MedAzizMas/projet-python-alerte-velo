"""Entraîne et évalue la prévision des vélos à 30 minutes (bonus ML).

Données : archive tibzsecondaire/velib-data (data/historique, ODbL 1.0), relevés de l'API officielle.
  - entraînement : jusqu'au 26/10/2026 (dont validation pour l'arrêt anticipé : 24-26/10)
  - test         : 27/10 -> 03/11/2026, jours jamais vus par le modèle
Deux modèles XGBoost, entraînés sur GPU (CUDA) si disponible : « complet » (avec l'historique récent
de la station) et « démarrage ».
Comparés à deux références simples : « comme maintenant » et « vélos habituels à cette heure ».

Usage : uv run python scripts/train_model.py
Sorties : models/model_complet.json, models/model_demarrage.json, models/profile.parquet, models/metrics.json
"""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import xgboost as xgb
import polars as pl

from velib_alert.ml.features import (
    FEATURES_FULL, FEATURES_START, HORIZON_MIN, add_calendar, add_lags, add_target,
    build_profile, load_archive, to_grid,
)

HISTORY_DIR = Path("data/historique")
MODELS_DIR = Path("models")
VALID_START = datetime(2026, 10, 24)
TEST_START = datetime(2026, 10, 27)
ALMOST_EMPTY = 2  # même seuil que l'alerte « presque vide » (config.yaml)

PARAMS = {
    "objective": "reg:absoluteerror",  # on optimise directement l'erreur moyenne en vélos (MAE)
    "eval_metric": "mae",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
}


def pick_device() -> str:
    """CUDA si une carte NVIDIA est utilisable, sinon processeur (ex. dans Docker)."""
    try:
        xgb.train({**PARAMS, "device": "cuda"}, xgb.DMatrix(np.zeros((2, 1)), np.zeros(2)), 1)
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def mae(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - truth)))


def alert_scores(pred: np.ndarray, truth: np.ndarray, now: np.ndarray) -> dict[str, float]:
    """Alerte préventive : stations au-dessus du seuil maintenant, prévues à <= seuil dans 30 min."""
    eligible = now > ALMOST_EMPTY
    actual = (truth <= ALMOST_EMPTY) & eligible
    predicted = (np.round(pred) <= ALMOST_EMPTY) & eligible
    tp = int((actual & predicted).sum())
    return {
        "rappel": round(tp / max(int(actual.sum()), 1), 3),      # part des vraies alertes détectées
        "precision": round(tp / max(int(predicted.sum()), 1), 3),  # part des alertes justes
        "alertes_reelles": int(actual.sum()),
    }


def matrix(df: pl.DataFrame, features: list[str], ref: xgb.QuantileDMatrix | None = None) -> xgb.QuantileDMatrix:
    return xgb.QuantileDMatrix(
        df.select(features).to_numpy().astype(np.float32), df["target"].to_numpy().astype(np.float32),
        feature_names=features, ref=ref,
    )


def train(name: str, features: list[str], train_df: pl.DataFrame, valid_df: pl.DataFrame,
          device: str) -> xgb.Booster:
    t0 = time.time()
    dtrain = matrix(train_df, features)
    model = xgb.train(
        {**PARAMS, "device": device}, dtrain, num_boost_round=1000,
        evals=[(matrix(valid_df, features, ref=dtrain), "validation")],
        early_stopping_rounds=30, verbose_eval=False,
    )
    print(f"  modèle {name:<10} : {model.best_iteration + 1} arbres, {time.time() - t0:.0f} s ({device})")
    return model


def predict(model: xgb.Booster, df: pl.DataFrame, features: list[str]) -> np.ndarray:
    data = xgb.DMatrix(df.select(features).to_numpy().astype(np.float32), feature_names=features)
    return np.asarray(model.predict(data, iteration_range=(0, model.best_iteration + 1)))


def main() -> int:
    t0 = time.time()
    print("1/4 Chargement de l'archive et préparation...")
    long = load_archive(HISTORY_DIR)
    grid = add_target(add_calendar(add_lags(to_grid(long)))).filter(pl.col("target").is_not_null())
    print(f"  {long.height:,} relevés -> {grid.height:,} exemples (station x tranche de 5 min)".replace(",", " "))

    fit = grid.filter(pl.col("slot") < TEST_START)
    # Le profil « vélos habituels » est calculé sur l'entraînement seulement (pas de fuite vers le test)
    profile = build_profile(fit.select("station_id", "slot", "bikes", "docks", "capacity"))

    def with_profile(df: pl.DataFrame) -> pl.DataFrame:
        return df.join(profile, on=["station_id", "is_weekend", "hour"], how="left").with_columns(
            (pl.col("bikes") - pl.col("profile_bikes")).alias("profile_now_gap")
        )

    train_df = with_profile(fit.filter(pl.col("slot") < VALID_START))
    valid_df = with_profile(fit.filter(pl.col("slot") >= VALID_START))
    test_df = with_profile(grid.filter(pl.col("slot") >= TEST_START))
    print(f"  entraînement {train_df.height:,} · validation {valid_df.height:,} · test {test_df.height:,}"
          .replace(",", " "))

    device = pick_device()
    print(f"2/4 Entraînement sur {'GPU (CUDA)' if device == 'cuda' else 'processeur'}...")
    full = train("complet", FEATURES_FULL, train_df, valid_df, device)
    start = train("démarrage", FEATURES_START, train_df, valid_df, device)
    for model in (full, start):
        model.set_param({"device": "cpu"})  # prédiction sur processeur : aucune carte requise ensuite

    print(f"3/4 Évaluation sur le test (27/10 -> 03/11), horizon {HORIZON_MIN} min :")
    truth = test_df["target"].to_numpy().astype(float)
    now = test_df["bikes"].to_numpy().astype(float)
    cap = test_df["capacity"].to_numpy().astype(float)
    candidates = {
        "Référence : comme maintenant": now,
        "Référence : vélos habituels": test_df["profile_bikes"].fill_null(test_df["bikes"]).to_numpy(),
        "XGBoost démarrage": np.clip(predict(start, test_df, FEATURES_START), 0, cap),
        "XGBoost complet": np.clip(predict(full, test_df, FEATURES_FULL), 0, cap),
    }
    results = {}
    for name, pred in candidates.items():
        results[name] = {"mae_velos": round(mae(pred, truth), 3), **alert_scores(pred, truth, now)}
        r = results[name]
        print(f"  {name:<30} erreur moyenne {r['mae_velos']:.2f} vélo · alerte « presque vide » : "
              f"rappel {r['rappel']:.0%}, précision {r['precision']:.0%}")

    gain = full.get_score(importance_type="total_gain")
    importance = dict(sorted(((k, int(float(gain.get(k, 0)))) for k in FEATURES_FULL), key=lambda kv: -kv[1]))  # type: ignore[arg-type]
    total = sum(importance.values())
    print("  Variables les plus utiles (modèle complet) : " + ", ".join(
        f"{k} {100 * v / total:.0f} %" for k, v in list(importance.items())[:5]))

    print("4/4 Enregistrement dans models/ ...")
    MODELS_DIR.mkdir(exist_ok=True)
    for model, name in ((full, "complet"), (start, "demarrage")):
        model[: model.best_iteration + 1].save_model(MODELS_DIR / f"model_{name}.json")
    for old in MODELS_DIR.glob("model_*.txt"):
        old.unlink()  # anciens modèles LightGBM
    profile.write_parquet(MODELS_DIR / "profile.parquet")
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "entraine_le": datetime.now().isoformat(timespec="seconds"),
        "source": "https://github.com/tibzsecondaire/velib-data (ODbL 1.0)",
        "periode_entrainement": f"06/10/2026 -> {(TEST_START.date()).strftime('%d/%m/%Y')} (exclu)",
        "periode_test": "27/10/2026 -> 03/11/2026",
        "horizon_min": HORIZON_MIN,
        "modele": f"XGBoost {xgb.__version__}, entraîné sur {device}",
        "exemples": {"entrainement": train_df.height, "validation": valid_df.height, "test": test_df.height},
        "resultats_test": results,
        "importance_gain_complet": importance,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Terminé en {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
