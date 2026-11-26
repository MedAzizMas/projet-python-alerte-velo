"""Comparaison de deux snapshots : jointure temporelle + comparaison de colonnes."""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

KEY = "station_id"
NEW = "_apres"

REPORT_COLUMNS = [
    KEY, f"name{NEW}",
    "num_bikes_available", f"num_bikes_available{NEW}",
    "num_docks_available", f"num_docks_available{NEW}",
    "snapshot_at", f"snapshot_at{NEW}",
]


@dataclass(frozen=True)
class Changes:
    emptied: pl.DataFrame       # stations passées à 0 vélo
    filled: pl.DataFrame        # stations devenues pleines (bonus)
    almost_empty: pl.DataFrame  # stations passées sous le seuil « presque vide » (bonus)
    compared: int               # stations présentes dans les deux relevés


def join_snapshots(old: pl.LazyFrame, new: pl.LazyFrame) -> pl.LazyFrame:
    """Une ligne par station : colonnes « avant » (sans suffixe) et « après » (suffixe _apres)."""
    return old.join(new, on=KEY, how="inner", suffix=NEW)


def detect_changes(old: pl.LazyFrame, new: pl.LazyFrame, almost_empty_bikes: int = 2) -> Changes:
    joined = join_snapshots(old, new)
    bikes, bikes_new = pl.col("num_bikes_available"), pl.col(f"num_bikes_available{NEW}")

    emptied = joined.filter((bikes > 0) & (bikes_new == 0))
    filled = joined.filter(
        (pl.col("num_docks_available") > 0) & (pl.col(f"num_docks_available{NEW}") == 0)
    )
    # 0 vélo relève déjà de l'alerte « vide » : « presque vide » couvre 1..seuil
    almost_empty = joined.filter((bikes > almost_empty_bikes) & bikes_new.is_between(1, almost_empty_bikes))

    def report(lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.select(REPORT_COLUMNS).sort(f"name{NEW}")

    emptied_df, filled_df, almost_df, count = pl.collect_all(
        [report(emptied), report(filled), report(almost_empty), joined.select(pl.len())]
    )
    return Changes(emptied=emptied_df, filled=filled_df, almost_empty=almost_df, compared=int(count.item()))


def compare_files(old_path: Path, new_path: Path, almost_empty_bikes: int = 2) -> Changes:
    return detect_changes(pl.scan_parquet(old_path), pl.scan_parquet(new_path), almost_empty_bikes)
