"""Affichage coloré des alertes et écriture dans les logs (niveau WARNING)."""

import logging
from typing import Any

from velib_alert.compare import NEW, Changes

log = logging.getLogger("velib_alert.alerte")

RED = "\033[91m"
ORANGE = "\033[38;5;208m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
RESET = "\033[0m"


def _period(row: dict[str, Any]) -> str:
    return f"entre {row['snapshot_at']:%H:%M:%S} et {row[f'snapshot_at{NEW}']:%H:%M:%S}"


def _station(row: dict[str, Any]) -> str:
    return f"{row[f'name{NEW}']} ({row['station_id']})"


def messages(changes: Changes) -> list[tuple[str, str]]:
    """(type, message) de chaque alerte : « vide », « pleine » ou « presque vide »."""
    out: list[tuple[str, str]] = []
    for row in changes.emptied.iter_rows(named=True):
        out.append(("vide", f"STATION VIDE   | {_station(row)} : "
                            f"{row['num_bikes_available']} -> 0 vélo {_period(row)}"))
    for row in changes.filled.iter_rows(named=True):
        out.append(("pleine", f"STATION PLEINE | {_station(row)} : "
                              f"{row['num_docks_available']} -> 0 place libre {_period(row)}"))
    for row in changes.almost_empty.iter_rows(named=True):
        out.append(("presque vide", f"PRESQUE VIDE   | {_station(row)} : "
                                    f"{row['num_bikes_available']} -> {row[f'num_bikes_available{NEW}']} "
                                    f"vélo(s) {_period(row)}"))
    return out


def summary(changes: Changes) -> str:
    return (
        f"{changes.compared} stations comparées : "
        f"{changes.emptied.height} vidée(s), {changes.filled.height} devenue(s) pleine(s), "
        f"{changes.almost_empty.height} presque vide(s)"
    )


def log_alerts(changes: Changes) -> list[tuple[str, str]]:
    """Écrit chaque alerte dans les logs au niveau WARNING, et le résumé au niveau INFO."""
    alerts = messages(changes)
    for _, msg in alerts:
        log.warning(msg)
    log.info(summary(changes))
    return alerts


def report(changes: Changes) -> int:
    """Affiche (en couleur) et journalise chaque alerte ; renvoie le nombre total d'alertes."""
    colors = {"vide": RED, "pleine": ORANGE, "presque vide": YELLOW}
    alerts = log_alerts(changes)
    for kind, msg in alerts:
        print(f"{colors[kind]}{msg}{RESET}")
    print(f"{GREEN}{summary(changes)}{RESET}")
    return len(alerts)
