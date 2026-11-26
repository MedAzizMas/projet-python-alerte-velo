"""Prédiction en direct sur nos propres relevés, avec les modèles entraînés par scripts/train_model.py."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from velib_alert.ml.features import FEATURES_FULL, FEATURES_START, build_features, load_snapshots

MODELS_DIR = Path("models")
RECENT_SNAPSHOTS = 15  # ~75 min de relevés à 5 min : de quoi calculer l'historique récent (1 h)


@dataclass
class RiskModel:
    """Probabilité qu'une station ait <= seuil vélos dans 30 min (entraîné par scripts/train_risk.py)."""

    model: xgb.Booster
    profile: pl.DataFrame
    threshold: int

    @classmethod
    def load(cls, threshold: int, models_dir: Path = MODELS_DIR) -> "RiskModel":
        model = xgb.Booster(model_file=str(models_dir / "risk_model.json"))
        model.set_param({"device": "cpu"})
        return cls(model=model, profile=pl.read_parquet(models_dir / "risk_profile.parquet"), threshold=threshold)

    def predict(self, snapshots: list[Path]) -> pl.DataFrame:
        """Risque (0-1) pour chaque station du dernier relevé encore au-dessus du seuil.

        `historique_1h` indique si la station a au moins 1 h de relevés récents : sans, le modèle
        fonctionne mais avec moins d'informations (sa précision est alors plus faible).
        """
        feats = build_features(load_snapshots(snapshots[-RECENT_SNAPSHOTS:]), self.profile, with_target=False)
        if feats.is_empty():
            return pl.DataFrame(schema={"station_id": pl.Int64, "bikes": pl.Int32, "capacity": pl.Int32,
                                        "risk": pl.Float64, "historique_1h": pl.Boolean})
        latest = feats.filter((pl.col("slot") == pl.col("slot").max()) & (pl.col("bikes") > self.threshold))
        data = xgb.DMatrix(latest.select(FEATURES_FULL).to_numpy().astype(np.float32), feature_names=FEATURES_FULL)
        return latest.with_columns(
            pl.Series("risk", np.asarray(self.model.predict(data), dtype=np.float64)),
            pl.col("lag_60").is_not_null().alias("historique_1h"),
        ).select("station_id", "bikes", "capacity", "risk", "historique_1h").sort("risk", descending=True)


@dataclass
class Forecaster:
    full: xgb.Booster
    start: xgb.Booster
    profile: pl.DataFrame

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "Forecaster":
        def booster(name: str) -> xgb.Booster:
            model = xgb.Booster(model_file=str(models_dir / f"model_{name}.json"))
            model.set_param({"device": "cpu"})
            return model

        return cls(
            full=booster("complet"),
            start=booster("demarrage"),
            profile=pl.read_parquet(models_dir / "profile.parquet"),
        )

    def predict(self, snapshots: list[Path]) -> pl.DataFrame:
        """Vélos prévus dans 30 min pour chaque station du dernier relevé.

        Modèle complet si la station a au moins ~1 h d'historique récent, sinon modèle de démarrage.
        """
        feats = build_features(load_snapshots(snapshots), self.profile, with_target=False)
        if feats.is_empty():
            return feats
        latest = feats.filter(pl.col("slot") == pl.col("slot").max())
        def run(model: xgb.Booster, features: list[str]) -> np.ndarray:
            data = xgb.DMatrix(latest.select(features).to_numpy().astype(np.float32), feature_names=features)
            return np.asarray(model.predict(data))

        pred_start = run(self.start, FEATURES_START)
        pred_full = run(self.full, FEATURES_FULL)
        has_history = latest["lag_60"].is_not_null().to_numpy()
        return latest.with_columns(
            pl.Series("pred_30", [f if h else s for f, s, h in zip(pred_full, pred_start, has_history)])
            .clip(0, None),
            pl.Series("modele", ["complet" if h else "démarrage" for h in has_history]),
        ).with_columns(
            pl.min_horizontal(pl.col("pred_30"), pl.col("capacity").cast(pl.Float64)).round(1).alias("pred_30")
        ).select("station_id", "slot", "bikes", "capacity", "pred_30", "modele")
