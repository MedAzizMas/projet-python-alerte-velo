import logging
from datetime import datetime

import polars as pl
import pytest

from velib_alert.alerts import report
from velib_alert.compare import detect_changes

T0 = datetime(2026, 10, 23, 8, 0)
T1 = datetime(2026, 10, 23, 8, 10)


def snap(rows: list[tuple[int, int, int]], at: datetime) -> pl.LazyFrame:
    """rows = (station_id, vélos, places)"""
    return pl.LazyFrame(
        {
            "station_id": [r[0] for r in rows],
            "name": [f"Station {r[0]}" for r in rows],
            "num_bikes_available": [r[1] for r in rows],
            "num_docks_available": [r[2] for r in rows],
            "snapshot_at": [at] * len(rows),
        }
    )


# Exemple utilisé dans le README
OLD = snap([(101, 5, 10), (102, 2, 0), (103, 0, 15), (104, 7, 3), (105, 4, 4)], T0)
NEW = snap([(104, 10, 0), (101, 0, 15), (102, 2, 0), (103, 4, 11)], T1)  # ordre différent, 105 absente


def test_stations_passees_a_zero_velo() -> None:
    changes = detect_changes(OLD, NEW)
    assert changes.emptied["station_id"].to_list() == [101]


def test_station_deja_vide_ignoree() -> None:
    assert 103 not in detect_changes(OLD, NEW).emptied["station_id"].to_list()


def test_bonus_stations_devenues_pleines() -> None:
    # 104 devient pleine ; 102 l'était déjà donc pas d'alerte
    assert detect_changes(OLD, NEW).filled["station_id"].to_list() == [104]


def test_jointure_interne_ignore_station_absente() -> None:
    assert detect_changes(OLD, NEW).compared == 4


def test_bonus_presque_vide() -> None:
    old = snap([(201, 8, 2), (202, 5, 5), (203, 2, 8), (204, 6, 4)], T0)
    new = snap([(201, 1, 9), (202, 2, 8), (203, 1, 9), (204, 0, 10)], T1)
    changes = detect_changes(old, new, almost_empty_bikes=2)
    # 203 était déjà sous le seuil ; 204 tombe à 0 -> alerte « vide », pas « presque vide »
    assert changes.almost_empty["station_id"].to_list() == [201, 202]
    assert changes.emptied["station_id"].to_list() == [204]


def test_alertes_ecrites_en_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="velib_alert.alerte"):
        total = report(detect_changes(OLD, NEW))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert total == 2 and len(warnings) == 2
    assert "STATION VIDE" in warnings[0].getMessage() and "Station 101" in warnings[0].getMessage()
    assert "STATION PLEINE" in warnings[1].getMessage()
