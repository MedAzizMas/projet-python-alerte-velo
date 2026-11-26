"""Préparation des données, partagée par l'entraînement ET la prédiction en direct.

Le modèle est entraîné sur l'archive GitHub et utilisé sur nos propres relevés : les deux
sources sont d'abord ramenées au même format « long » (une ligne par station et par instant,
heure de Paris), puis passent par exactement les mêmes fonctions ci-dessous.
"""

from datetime import date
from pathlib import Path

import polars as pl

GRID = "5m"           # même pas de temps que la collecte (config.yaml : 300 s)
HORIZON_MIN = 30      # on prédit les vélos dans 30 minutes
LAGS_MIN = {"lag_15": 15, "lag_30": 30, "lag_60": 60}
LAG_TOLERANCE = "10m"  # l'archive a parfois 10-12 min entre deux relevés
TARGET_TOLERANCE = "5m"

# Vacances scolaires de la Toussaint 2026 (toutes zones), à vérifier sur le calendrier officiel
VACANCES = [(date(2026, 10, 17), date(2026, 11, 2))]

# Modèle « de démarrage » : prédit dès le premier relevé (pas besoin d'historique récent)
FEATURES_START = [
    "bikes", "docks", "capacity", "fill_ratio",
    "minute_of_day", "weekday", "is_weekend", "vacances",
    "profile_bikes", "profile_now_gap",
]
# Modèle « complet » : ajoute l'historique récent de la station (disponible après ~1 h de relevés)
FEATURES_FULL = FEATURES_START + ["lag_15", "lag_30", "lag_60", "trend_15", "trend_60"]

LONG_SCHEMA: dict[str, pl.DataType] = {"station_id": pl.Int64(), "time": pl.Datetime("us"), "bikes": pl.Int32(),
                                       "docks": pl.Int32(), "capacity": pl.Int32()}


# --- Chargement des deux sources au format long ------------------------------------------

def load_archive(history_dir: Path) -> pl.DataFrame:
    """Archive tibzsecondaire/velib-data : heures UTC converties en heure de Paris."""
    capacity = pl.read_csv(history_dir / "station_information.csv").select("station_id", "capacity")
    return (
        pl.scan_parquet(history_dir / "daily" / "*.parquet")
        .filter(pl.col("is_installed") & (pl.col("is_renting") | pl.col("is_returning")))
        .select(
            "station_id",
            pl.col("fetched_at").dt.convert_time_zone("Europe/Paris").dt.replace_time_zone(None).alias("time"),
            (pl.col("mechanical") + pl.col("ebike")).alias("bikes"),
            pl.col("docks"),
        )
        .join(capacity.lazy(), on="station_id", how="inner")
        .select([pl.col(c).cast(t) for c, t in LONG_SCHEMA.items()])
        .collect()
    )


def load_snapshots(paths: list[Path]) -> pl.DataFrame:
    """Nos relevés (data/snapshots) : déjà en heure de Paris."""
    if not paths:
        return pl.DataFrame(schema=LONG_SCHEMA)
    return pl.concat([
        pl.read_parquet(p).select(
            "station_id",
            pl.col("snapshot_at").alias("time"),
            pl.col("num_bikes_available").alias("bikes"),
            pl.col("num_docks_available").alias("docks"),
            "capacity",
        ).select([pl.col(c).cast(t) for c, t in LONG_SCHEMA.items()])
        for p in paths
    ])


# --- Transformations communes -------------------------------------------------------------

def to_grid(long: pl.DataFrame) -> pl.DataFrame:
    """Une ligne par station et par tranche de 5 min (dernier relevé de la tranche)."""
    return (
        long.with_columns(pl.col("time").dt.truncate(GRID).alias("slot"))
        .sort("time")
        .group_by("station_id", "slot")
        .agg(pl.col("bikes").last(), pl.col("docks").last(), pl.col("capacity").last())
        .sort("station_id", "slot")
    )


def _value_at(grid: pl.DataFrame, offset_min: int, name: str, strategy: str, tolerance: str) -> pl.DataFrame:
    """Vélos de la même station `offset_min` minutes plus tôt (<0) ou plus tard (>0)."""
    right = grid.select(
        "station_id",
        (pl.col("slot") - pl.duration(minutes=offset_min)).alias("slot"),
        pl.col("bikes").alias(name),
    ).sort("station_id", "slot")
    return grid.sort("station_id", "slot").join_asof(
        right, on="slot", by="station_id", strategy=strategy, tolerance=tolerance,  # type: ignore[arg-type]
        check_sortedness=False,  # les deux côtés viennent d'être triés par station puis tranche
    )


def add_lags(grid: pl.DataFrame) -> pl.DataFrame:
    for name, minutes in LAGS_MIN.items():
        grid = _value_at(grid, -minutes, name, "backward", LAG_TOLERANCE)
    return grid.with_columns(
        (pl.col("bikes") - pl.col("lag_15")).alias("trend_15"),
        (pl.col("bikes") - pl.col("lag_60")).alias("trend_60"),
    )


def add_target(grid: pl.DataFrame) -> pl.DataFrame:
    """Colonne à prédire : vélos dans HORIZON_MIN minutes (entraînement seulement)."""
    return _value_at(grid, HORIZON_MIN, "target", "nearest", TARGET_TOLERANCE)


def add_calendar(grid: pl.DataFrame) -> pl.DataFrame:
    day = pl.col("slot").dt.date()
    vacances = pl.lit(False)
    for start, end in VACANCES:
        vacances = vacances | day.is_between(start, end)
    return grid.with_columns(
        (pl.col("slot").dt.hour().cast(pl.Int32) * 60 + pl.col("slot").dt.minute()).alias("minute_of_day"),
        pl.col("slot").dt.weekday().alias("weekday"),
        (pl.col("slot").dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        vacances.cast(pl.Int8).alias("vacances"),
        pl.when(pl.col("capacity") > 0).then(pl.col("bikes") / pl.col("capacity")).alias("fill_ratio"),
        pl.col("slot").dt.hour().alias("hour"),
    )


def build_profile(grid: pl.DataFrame) -> pl.DataFrame:
    """Vélos habituels d'une station selon semaine/week-end et l'heure (calculé sur l'entraînement)."""
    return (
        add_calendar(grid)
        .group_by("station_id", "is_weekend", "hour")
        .agg(pl.col("bikes").mean().cast(pl.Float32).alias("profile_bikes"))
    )


def build_features(long: pl.DataFrame, profile: pl.DataFrame, with_target: bool) -> pl.DataFrame:
    """Format long -> tableau d'entrées du modèle (+ cible pour l'entraînement)."""
    grid = add_calendar(add_lags(to_grid(long)))
    if with_target:
        grid = add_target(grid)
    return grid.join(profile, on=["station_id", "is_weekend", "hour"], how="left").with_columns(
        (pl.col("bikes") - pl.col("profile_bikes")).alias("profile_now_gap")
    )
