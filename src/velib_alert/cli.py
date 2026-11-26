"""Interface en ligne de commande : snapshot, alert, watch, predict."""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import polars as pl

from velib_alert.alerts import RESET, report
from velib_alert.compare import compare_files
from velib_alert.config import Settings, load_settings
from velib_alert.ingest import list_snapshots, take_snapshot
from velib_alert.logger import setup_logging
from velib_alert.notify import desktop_notify

log = logging.getLogger(__name__)

MAGENTA = "\033[95m"


def cmd_snapshot(settings: Settings, args: argparse.Namespace) -> int:
    path = take_snapshot(settings)
    print(f"Snapshot enregistré : {path}")
    return 0


def cmd_alert(settings: Settings, args: argparse.Namespace) -> int:
    if args.old and args.new:
        old, new = Path(args.old), Path(args.new)
    else:
        snapshots = list_snapshots(settings.paths.snapshots_dir)
        if len(snapshots) < 2:
            print("Il faut au moins deux snapshots (lancez d'abord : velib-alert snapshot).", file=sys.stderr)
            return 1
        old, new = snapshots[-2], snapshots[-1]
    print(f"Comparaison : {old.name}  ->  {new.name}")
    log.info("Comparaison %s -> %s", old, new)
    report(compare_files(old, new, settings.alerts.almost_empty_bikes))
    return 0


def cmd_watch(settings: Settings, args: argparse.Namespace) -> int:
    interval = args.interval or settings.watch.interval_s
    previous = take_snapshot(settings)
    print(f"Surveillance démarrée (un relevé toutes les {interval} s, Ctrl+C pour arrêter)")
    try:
        while True:
            time.sleep(interval)
            try:
                current = take_snapshot(settings)
            except Exception:
                log.exception("Relevé impossible, nouvelle tentative au prochain cycle")
                continue
            print(f"\n--- {current.name} ---")
            changes = compare_files(previous, current, settings.alerts.almost_empty_bikes)
            report(changes)
            if not args.no_notify:
                desktop_notify(changes)
            previous = current
    except KeyboardInterrupt:
        print("\nSurveillance arrêtée.")
    return 0


def risk_message(row: dict[str, object], threshold: int) -> str:
    return (f"RISQUE IA      | {row['name']} ({row['station_id']}) : {row['bikes']} vélos, "
            f"{float(row['risk']):.0%} de risque d'en avoir <= {threshold} dans 30 min")  # type: ignore[arg-type]


def cmd_predict(settings: Settings, args: argparse.Namespace) -> int:
    """Alerte IA préventive : stations à risque d'être presque vides dans 30 min, sur nos relevés réels."""
    from velib_alert.ml.predict import RiskModel  # import local : XGBoost n'est chargé qu'ici

    snapshots = list_snapshots(settings.paths.snapshots_dir)
    if not snapshots:
        print("Aucun relevé : lancez d'abord `velib-alert snapshot`.", file=sys.stderr)
        return 1
    threshold = settings.alerts.almost_empty_bikes
    try:
        model = RiskModel.load(threshold)
    except Exception:
        print("Modèle absent : lancez d'abord `uv run python scripts/train_risk.py`.", file=sys.stderr)
        return 1
    names = pl.read_parquet(snapshots[-1]).select("station_id", "name")
    risk = model.predict(snapshots).join(names, on="station_id", how="left")
    at_risk = risk.filter(pl.col("risk") >= settings.alerts.risk_threshold)
    with_history = int(risk["historique_1h"].sum())
    print(f"Risque à 30 min, relevé de {snapshots[-1].stem[-6:-4]}:{snapshots[-1].stem[-4:-2]} · "
          f"{risk.height} stations évaluées, {with_history} avec 1 h d'historique récent")
    for row in at_risk.iter_rows(named=True):
        msg = risk_message(row, threshold)
        print(f"{MAGENTA}{msg}{RESET}")
        log.warning(msg)
    print(f"{at_risk.height} station(s) à {settings.alerts.risk_threshold:.0%} de risque ou plus")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="velib-alert", description=__doc__)
    parser.add_argument(
        "--config", default=os.environ.get("VELIB_CONFIG", "configs/config.yaml"),
        help="chemin du fichier YAML de configuration",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("snapshot", help="prendre un relevé et l'enregistrer en Parquet").set_defaults(func=cmd_snapshot)

    alert = sub.add_parser("alert", help="comparer deux relevés (par défaut : les deux derniers)")
    alert.add_argument("old", nargs="?", help="snapshot le plus ancien")
    alert.add_argument("new", nargs="?", help="snapshot le plus récent")
    alert.set_defaults(func=cmd_alert)

    watch = sub.add_parser("watch", help="relevés périodiques et alertes en continu")
    watch.add_argument("--interval", type=int, help="secondes entre deux relevés (sinon : config)")
    watch.add_argument("--no-notify", action="store_true", help="sans notification du bureau")

    sub.add_parser("predict", help="stations à risque d'être presque vides dans 30 min (modèle IA)").set_defaults(
        func=cmd_predict)
    watch.set_defaults(func=cmd_watch)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(Path(args.config))
    setup_logging(settings.paths.log_file)
    if os.name == "nt":
        os.system("")  # active les couleurs ANSI dans la console Windows
    code: int = args.func(settings, args)
    return code


if __name__ == "__main__":
    sys.exit(main())
