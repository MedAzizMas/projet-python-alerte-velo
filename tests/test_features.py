from datetime import datetime, timedelta

import polars as pl

from velib_alert.ml.features import add_lags, add_target, build_features, build_profile, to_grid

T0 = datetime(2026, 10, 20, 8, 0)  # un mardi


def long(bikes: list[int], step_min: int = 5) -> pl.DataFrame:
    return pl.DataFrame({
        "station_id": [1] * len(bikes),
        "time": [T0 + timedelta(minutes=step_min * i, seconds=20) for i in range(len(bikes))],
        "bikes": bikes, "docks": [20 - b for b in bikes], "capacity": [20] * len(bikes),
    })


def test_grille_de_5_minutes_garde_le_dernier_releve() -> None:
    df = pl.concat([long([5]), long([7]).with_columns(pl.col("time") + timedelta(minutes=2))])
    assert to_grid(df)["bikes"].to_list() == [7]


def test_historique_recent_et_cible() -> None:
    g = add_target(add_lags(to_grid(long(list(range(20, 0, -1))))))  # perd 1 vélo toutes les 5 min
    row = g.filter(pl.col("slot") == T0 + timedelta(minutes=60)).row(0, named=True)
    assert row["bikes"] == 8
    assert (row["lag_15"], row["lag_30"], row["lag_60"]) == (11, 14, 20)
    assert row["trend_15"] == -3
    assert row["target"] == 2  # 30 min plus tard


def test_historique_absent_au_premier_releve() -> None:
    g = add_lags(to_grid(long([5, 5])))
    assert g["lag_60"].null_count() == 2


def test_memes_entrees_pour_archive_et_releves_reels() -> None:
    df = long([5, 6, 7])
    profile = build_profile(to_grid(df))
    a = build_features(df, profile, with_target=False)
    b = build_features(df.sample(fraction=1, shuffle=True, seed=1), profile, with_target=False)
    assert a.equals(b)  # l'ordre des lignes en entrée ne change rien
    assert a["profile_bikes"].null_count() == 0
