"""Notifications du bureau (Windows, macOS, Linux) pour les nouvelles alertes."""

import logging

from velib_alert.compare import NEW, Changes

log = logging.getLogger(__name__)

TITLE = "Vélib' Alerte"
MAX_NAMES = 3


def _names(names: list[str]) -> str:
    shown = ", ".join(names[:MAX_NAMES])
    return shown + (f" (+{len(names) - MAX_NAMES})" if len(names) > MAX_NAMES else "")


def notification_text(changes: Changes) -> str | None:
    """Texte court résumant les alertes, ou None s'il n'y en a aucune."""
    parts = []
    for emoji, label, df in (
        ("🔴", "vide", changes.emptied),
        ("🟠", "pleine", changes.filled),
        ("🟡", "presque vide", changes.almost_empty),
    ):
        if df.height:
            parts.append(f"{emoji} {df.height} {label}{'s' if df.height > 1 else ''} : "
                         f"{_names(df[f'name{NEW}'].to_list())}")
    return "\n".join(parts) or None


def desktop_notify(changes: Changes) -> bool:
    """Envoie une notification système des alertes ; ne fait jamais échouer la surveillance."""
    text = notification_text(changes)
    return desktop_message(text) if text else False


def risk_notification_text(stations: list[tuple[str, float]]) -> str | None:
    """Stations nouvellement à risque (nom, probabilité), la plus risquée en premier."""
    if not stations:
        return None
    names = [f"{name} ({risk:.0%})" for name, risk in stations]
    return f"🤖 {len(stations)} station(s) à risque d'être presque vide dans 30 min : {_names(names)}"


def desktop_message(text: str) -> bool:
    try:
        from plyer import notification  # type: ignore[import-untyped]

        # Windows limite le corps d'une notification à 256 caractères
        notification.notify(title=TITLE, message=text[:250], app_name=TITLE, timeout=10)
        return True
    except Exception:
        log.exception("Notification système impossible")
        return False
