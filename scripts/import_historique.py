"""Télécharge l'historique Vélib' de tibzsecondaire/velib-data (ODbL 1.0).

Source : https://github.com/tibzsecondaire/velib-data
Un fichier Parquet par jour (relevés toutes les ~5 min, heures en UTC)
et la fiche des stations (station_id interne, station_code, nom, GPS, capacité).

Usage : uv run python scripts/import_historique.py [DEBUT] [FIN]
        (par défaut : 2026-10-06 2026-10-25, la période la plus complète)
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import httpx

BASE = "https://raw.githubusercontent.com/tibzsecondaire/velib-data/main"
OUT = Path("data/historique")


def download(client: httpx.Client, url: str, dest: Path) -> int:
    if dest.exists():
        return dest.stat().st_size
    response = client.get(url)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return len(response.content)


def main() -> int:
    start = date.fromisoformat(sys.argv[1] if len(sys.argv) > 1 else "2026-10-06")
    end = date.fromisoformat(sys.argv[2] if len(sys.argv) > 2 else "2026-10-25")
    (OUT / "daily").mkdir(parents=True, exist_ok=True)

    failures = 0
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for name in ("stations/station_information.csv", "daily/index.csv"):
            size = download(client, f"{BASE}/{name}", OUT / Path(name).name)
            print(f"{name:<36} {size / 1024:>7.0f} Ko")

        day = start
        while day <= end:
            name = f"daily/{day.isoformat()}.parquet"
            try:
                size = download(client, f"{BASE}/{name}", OUT / name)
                print(f"{name:<36} {size / 1024:>7.0f} Ko")
            except httpx.HTTPError as exc:
                failures += 1
                print(f"{name:<36} ÉCHEC : {exc}", file=sys.stderr)
            day += timedelta(days=1)

    print(f"Terminé : fichiers dans {OUT}/ ({failures} échec(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
