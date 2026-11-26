"""Mesure à quelle fréquence l'API Vélib' publie de nouvelles données."""

import sys
import time
from datetime import datetime

import httpx

URL = "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole/station_status.json"
DUREE_S = int(sys.argv[1]) if len(sys.argv) > 1 else 240
PAS_S = 15

prev_stations: dict[int, tuple[int, int]] = {}
prev_pub = None
start = time.time()
with httpx.Client(timeout=10) as client:
    while time.time() - start < DUREE_S:
        r = client.get(URL)
        js = r.json()
        stations = js["data"]["stations"]
        pub = js.get("lastUpdatedOther")
        etat = {s["station_id"]: (s["num_bikes_available"], s["num_docks_available"]) for s in stations}
        changees = sum(1 for k, v in etat.items() if prev_stations.get(k) not in (None, v))
        max_rep = max(s["last_reported"] for s in stations)
        print(
            f"{datetime.now():%H:%M:%S} | ttl={js.get('ttl')} | publication={datetime.fromtimestamp(pub):%H:%M:%S}"
            f"{' (NOUVELLE)' if prev_pub is not None and pub != prev_pub else ''}"
            f" | stations modifiées={changees} | last_reported max={datetime.fromtimestamp(max_rep):%H:%M:%S}"
            f" | Cache-Control={r.headers.get('cache-control')}",
            flush=True,
        )
        prev_stations, prev_pub = etat, pub
        time.sleep(PAS_S)
