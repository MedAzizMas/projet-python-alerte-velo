from datetime import datetime

import polars as pl

from velib_alert.compare import detect_changes
from velib_alert.notify import notification_text

T0, T1 = datetime(2026, 10, 23, 8, 0), datetime(2026, 10, 23, 8, 5)


def snap(rows: list[tuple[int, int, int]], at: datetime) -> pl.LazyFrame:
    return pl.LazyFrame({
        "station_id": [r[0] for r in rows], "name": [f"Station {r[0]}" for r in rows],
        "num_bikes_available": [r[1] for r in rows], "num_docks_available": [r[2] for r in rows],
        "snapshot_at": [at] * len(rows),
    })


def test_texte_resume_par_type_d_alerte() -> None:
    old = snap([(1, 3, 5), (2, 4, 1), (3, 5, 5), (4, 2, 2), (5, 2, 2), (6, 2, 2)], T0)
    new = snap([(1, 0, 8), (2, 5, 0), (3, 1, 9), (4, 0, 4), (5, 0, 4), (6, 0, 4)], T1)
    text = notification_text(detect_changes(old, new))
    assert text is not None
    lines = text.splitlines()
    assert lines[0] == "🔴 4 vides : Station 1, Station 4, Station 5 (+1)"
    assert lines[1] == "🟠 1 pleine : Station 2"
    assert lines[2] == "🟡 1 presque vide : Station 3"


def test_aucune_notification_sans_alerte() -> None:
    same = snap([(1, 3, 5)], T0)
    assert notification_text(detect_changes(same, same)) is None
