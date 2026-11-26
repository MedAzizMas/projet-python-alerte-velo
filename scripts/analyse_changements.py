"""Observe quand chaque station change, pour choisir l'intervalle de collecte optimal.

Interroge l'API toutes les 10 s pendant DUREE secondes, ne garde que les nouvelles
publications (lastUpdatedOther), journalise chaque changement de chaque station, puis
simule une collecte toutes les 1 à 15 minutes.

Usage : uv run python scripts/analyse_changements.py [DUREE_S]          (défaut : 600)
        uv run python scripts/analyse_changements.py releves_X.parquet  (ré-analyse sans collecter)
Sorties : data/analyse/releves_<horodatage>.parquet    (un état par station et par publication)
          data/analyse/changements_<horodatage>.csv    (un changement par ligne)
          data/analyse/simulation_<horodatage>.csv     (une ligne par intervalle testé)
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import polars as pl

BASE = "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole"
OUT = Path("data/analyse")
POLL_S = 10
# Deux copies du flux coexistent, publiées à ~1 s d'écart : une publication n'est
# considérée comme nouvelle que si elle a au moins 30 s de plus que la précédente.
MIN_GAP_S = 30
INTERVALS_MIN = list(range(1, 16))


def collect(duration_s: int) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    last_pub: int | None = None
    start = time.time()
    with httpx.Client(timeout=10) as client:
        while time.time() - start < duration_s:
            try:
                js = client.get(f"{BASE}/station_status.json").raise_for_status().json()
            except httpx.HTTPError as exc:
                print(f"erreur réseau : {exc}", file=sys.stderr)
                time.sleep(POLL_S)
                continue
            pub = int(js["lastUpdatedOther"])
            if last_pub is None or pub - last_pub >= MIN_GAP_S:
                last_pub = pub
                for s in js["data"]["stations"]:
                    if s["is_installed"] and (s["is_renting"] or s["is_returning"]):
                        rows.append({
                            "publication": pub,
                            "station_id": s["station_id"],
                            "bikes": s["num_bikes_available"],
                            "docks": s["num_docks_available"],
                        })
                print(f"{datetime.now():%H:%M:%S}  nouvelle publication {datetime.fromtimestamp(pub):%H:%M:%S}",
                      flush=True)
            time.sleep(POLL_S)
    return pl.DataFrame(rows).with_columns(pl.from_epoch("publication", time_unit="s"))


def station_names() -> pl.DataFrame:
    js = httpx.get(f"{BASE}/station_information.json", timeout=10).raise_for_status().json()
    return pl.DataFrame(js["data"]["stations"]).select("station_id", "name")


def changes(df: pl.DataFrame) -> pl.DataFrame:
    """Une ligne par changement : état précédent -> nouvel état, pour chaque station."""
    return (
        df.sort("station_id", "publication")
        .with_columns(
            pl.col("bikes").shift(1).over("station_id").alias("bikes_avant"),
            pl.col("docks").shift(1).over("station_id").alias("docks_avant"),
        )
        .filter(pl.col("bikes_avant").is_not_null()
                & ((pl.col("bikes") != pl.col("bikes_avant")) | (pl.col("docks") != pl.col("docks_avant"))))
    )


def zero_episodes(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Épisodes où `col` passe à 0 (depuis une valeur > 0) : station, index de début et de fin."""
    d = df.sort("station_id", "idx").with_columns(
        (pl.col(col) == 0).alias("zero"),
        ((pl.col(col) == 0) & (pl.col(col).shift(1).over("station_id") > 0)).alias("start"),
    ).with_columns(
        pl.col("start").cast(pl.Int32).cum_sum().over("station_id").alias("episode")
    )
    return (
        d.filter(pl.col("zero") & (pl.col("episode") > 0))
        .group_by("station_id", "episode")
        .agg(pl.col("idx").min().alias("debut"), pl.col("idx").max().alias("fin"))
    )


def detection(episodes: pl.DataFrame, kept: list[int]) -> tuple[int, int, list[int]]:
    """Épisodes (débutés dans la fenêtre couverte) vus par au moins un relevé, et délai de détection."""
    hit, total, delays = 0, 0, []
    for debut, fin in episodes.filter(
        (pl.col("debut") >= kept[0]) & (pl.col("debut") <= kept[-1])
    ).select("debut", "fin").iter_rows():
        total += 1
        first = next((i for i in kept if i >= debut), None)
        if first is not None and first <= fin:
            hit += 1
            delays.append(first - debut)
    return hit, total, delays


def simulate(df: pl.DataFrame) -> pl.DataFrame:
    """Pour chaque intervalle k, moyenne sur tous les décalages de départ possibles (0..k-1)."""
    pubs = df.select("publication").unique().sort("publication").with_row_index("idx")
    d = df.join(pubs, on="publication")
    n = pubs.height
    n_st = df["station_id"].n_unique()
    empties = zero_episodes(d, "bikes")
    fulls = zero_episodes(d, "docks")
    out = []
    for k in INTERVALS_MIN:
        if 2 * k > n:  # il faut au moins 3 relevés simulés pour que la mesure ait un sens
            continue
        seen = total = rows = repeats = 0
        e_hit = e_tot = f_hit = f_tot = 0
        e_delays: list[int] = []
        for offset in range(k):
            kept = list(range(offset, n, k))
            if len(kept) < 2:
                continue
            s = d.filter(pl.col("idx").is_in(kept))
            span = d.filter((pl.col("idx") >= kept[0]) & (pl.col("idx") <= kept[-1]))
            c = changes(s).height
            seen += c
            total += changes(span).height
            pairs = s.height - s["station_id"].n_unique()
            rows += pairs
            repeats += pairs - c
            h, t, dl = detection(empties, kept)
            e_hit, e_tot = e_hit + h, e_tot + t
            e_delays += dl
            h, t, _ = detection(fulls, kept)
            f_hit, f_tot = f_hit + h, f_tot + t
        out.append({
            "intervalle_min": k,
            "lignes_par_jour": round(24 * 60 / k) * n_st,
            "doublons_pct": round(100 * repeats / max(rows, 1), 1),
            "changements_vus_pct": round(100 * seen / max(total, 1), 1),
            "passages_0_velo_vus_pct": round(100 * e_hit / max(e_tot, 1), 1),
            "passages_plein_vus_pct": round(100 * f_hit / max(f_tot, 1), 1),
            "delai_detection_0_min": round(sum(e_delays) / max(len(e_delays), 1), 1),
        })
    return pl.DataFrame(out)


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else "600"
    OUT.mkdir(parents=True, exist_ok=True)
    if arg.endswith(".parquet"):
        df = pl.read_parquet(arg)
        stamp = Path(arg).stem.removeprefix("releves_")
    else:
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        print(f"Collecte pendant {arg} s (une requête toutes les {POLL_S} s)...")
        df = collect(int(arg))
        df.write_parquet(OUT / f"releves_{stamp}.parquet")

    names = station_names()
    ch = changes(df).join(names, on="station_id", how="left").select(
        "publication", "station_id", "name", "bikes_avant", "bikes", "docks_avant", "docks")
    ch.write_csv(OUT / f"changements_{stamp}.csv")

    n_pub = df["publication"].n_unique()
    n_st = df["station_id"].n_unique()
    per_station = ch.group_by("station_id", "name").agg(
        pl.len().alias("nb_changements"),
        pl.col("publication").sort().diff().dt.total_seconds().mean().alias("ecart_moyen_s"),
    )
    gaps = ch.sort("station_id", "publication").select(
        pl.col("publication").diff().over("station_id").dt.total_seconds().alias("ecart_s")
    ).drop_nulls()

    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_width_chars(140)
    print(f"\n=== {n_pub} publications distinctes, {n_st} stations en service ===")
    print(f"Stations qui ont changé au moins une fois : {per_station.height} "
          f"({100 * per_station.height / n_st:.0f} %)")
    print(f"Changements au total : {ch.height}")
    if gaps.height:
        q = gaps["ecart_s"]
        print(f"Temps entre deux changements d'une même station : médiane {q.median() / 60:.1f} min, "
              f"25 % sous {q.quantile(0.25) / 60:.1f} min, 75 % sous {q.quantile(0.75) / 60:.1f} min")
    print("\nStations les plus actives :")
    print(per_station.sort("nb_changements", descending=True).head(10))
    print("\nSimulation par intervalle de collecte (moyenne sur tous les décalages de départ) :")
    sim = simulate(df)
    sim.write_csv(OUT / f"simulation_{stamp}.csv")
    print(sim)
    print(f"\nFichiers : {OUT}/releves_{stamp}.parquet, changements_{stamp}.csv, simulation_{stamp}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
