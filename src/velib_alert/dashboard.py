"""Tableau de bord Streamlit de velib-alert.

Lancement : uv run python -m streamlit run src/velib_alert/dashboard.py
"""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import altair as alt
import polars as pl
import pydeck as pdk  # type: ignore[import-untyped]
import streamlit as st

from velib_alert.alerts import log_alerts, messages, summary
from velib_alert.compare import NEW, Changes, compare_files
from velib_alert.config import Settings, load_settings
from velib_alert.ingest import list_snapshots, take_snapshot
from velib_alert.logger import setup_logging
from velib_alert.ml.predict import MODELS_DIR, RiskModel
from velib_alert.notify import desktop_message, desktop_notify, notification_text, risk_notification_text

CONFIG = Path("configs/config.yaml")
HISTORY_DIR = Path("data/historique")
FEED_SIZE = 50
# Écart minimal entre les deux relevés comparés par défaut : à quelques secondes d'écart,
# rien n'a bougé et tout afficherait 0
MIN_GAP_S = 4 * 60

# Couleurs des alertes, identiques à la console (rouge / orange / jaune)
STATUS_COLORS = {
    "vide": [214, 40, 57],
    "pleine": [232, 135, 30],
    "presque vide": [230, 190, 20],
    "normale": [120, 140, 150],
}
ICONS = {"vide": "🔴", "pleine": "🟠", "presque vide": "🟡", "risque": "🤖"}


@st.cache_resource
def risk_model(threshold: int) -> RiskModel | None:
    try:
        return RiskModel.load(threshold)
    except Exception:
        return None


@st.cache_data(show_spinner="Calcul du risque par le modèle IA…")
def compute_risk(snapshots: tuple[Path, ...], threshold: int) -> pl.DataFrame | None:
    """Risque à 30 min pour chaque station du dernier relevé, avec nom et position."""
    model = risk_model(threshold)
    if model is None or not snapshots:
        return None
    info = pl.read_parquet(snapshots[-1]).select("station_id", "name", "lat", "lon")
    return model.predict(list(snapshots)).join(info, on="station_id", how="left")


def newly_at_risk(risk: pl.DataFrame | None, risk_threshold: float) -> list[tuple[str, float]]:
    """Stations qui dépassent le seuil de risque et n'ont pas encore été signalées dans cette session."""
    if risk is None:
        return []
    notified: set[int] = st.session_state.setdefault("risk_notified", set())
    hot = risk.filter(pl.col("risk") >= risk_threshold)
    fresh = hot.filter(~pl.col("station_id").is_in(list(notified)))
    # une station qui repasse sous le seuil pourra être signalée de nouveau plus tard
    notified.intersection_update(hot["station_id"].to_list())
    notified.update(fresh["station_id"].to_list())
    return [(r["name"], r["risk"]) for r in fresh.iter_rows(named=True)]


@st.cache_resource
def settings() -> Settings:
    s = load_settings(CONFIG)
    setup_logging(s.paths.log_file)
    return s


def taken_at(path: Path) -> datetime:
    return datetime.strptime(path.stem.removeprefix("snapshot_"), "%Y%m%d_%H%M%S")


def label(path: Path) -> str:
    return f"{taken_at(path):%d/%m/%Y %H:%M:%S}"


def default_previous(new: Path, older: list[Path]) -> Path:
    """Le plus récent des relevés pris au moins MIN_GAP_S avant `new` (sinon le plus ancien)."""
    far = [p for p in older if (taken_at(new) - taken_at(p)).total_seconds() >= MIN_GAP_S]
    return far[0] if far else older[-1]


@st.cache_data(show_spinner=False)
def compare_and_log(old: str, new: str, threshold: int) -> Changes:
    """Mis en cache : chaque comparaison n'est journalisée qu'une fois, pas à chaque clic."""
    changes = compare_files(Path(old), Path(new), threshold)
    log_alerts(changes)
    return changes


def station_status(new_path: Path, changes: Changes) -> pl.DataFrame:
    """Toutes les stations du relevé récent, avec leur type d'alerte (ou « normale »)."""
    kinds = pl.concat([
        changes.emptied.select("station_id").with_columns(pl.lit("vide").alias("statut")),
        changes.filled.select("station_id").with_columns(pl.lit("pleine").alias("statut")),
        changes.almost_empty.select("station_id").with_columns(pl.lit("presque vide").alias("statut")),
    ]).unique("station_id", keep="first")
    return (
        pl.read_parquet(new_path)
        .join(kinds, on="station_id", how="left")
        .with_columns(pl.col("statut").fill_null("normale"))
    )


def alert_map(stations: pl.DataFrame, only_alerts: bool) -> None:
    if only_alerts:
        stations = stations.filter(pl.col("statut") != "normale")
    data = stations.with_columns(
        pl.col("statut").replace_strict(STATUS_COLORS, return_dtype=pl.List(pl.Int64)).alias("couleur"),
        pl.when(pl.col("statut") == "normale").then(35).otherwise(90).alias("rayon"),
    ).select("name", "lat", "lon", "statut", "num_bikes_available", "num_docks_available", "couleur", "rayon")
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=48.8566, longitude=2.3522, zoom=11.2),
        layers=[pdk.Layer("ScatterplotLayer", data=data.to_dicts(), get_position=["lon", "lat"],
                          get_fill_color="couleur", get_radius="rayon", pickable=True, opacity=0.85)],
        tooltip={"text": "{name}\n{statut}\n{num_bikes_available} vélo(s), {num_docks_available} place(s)"},
    ))


def alert_table(df: pl.DataFrame, value: str, unit: str) -> None:
    if df.is_empty():
        st.caption("Aucune station.")
        return
    st.dataframe(
        df.select(
            pl.col(f"name{NEW}").alias("Station"),
            pl.col(value).alias(f"{unit} avant"),
            pl.col(f"{value}{NEW}").alias(f"{unit} après"),
        ),
        hide_index=True, width="stretch",
    )


def show_comparison(old: Path, new: Path, threshold: int, only_alerts: bool) -> None:
    changes = compare_and_log(str(old), str(new), threshold)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stations comparées", f"{changes.compared:,}".replace(",", " "))
    c2.metric("🔴 Vidées", changes.emptied.height)
    c3.metric("🟠 Devenues pleines", changes.filled.height)
    c4.metric("🟡 Presque vides", changes.almost_empty.height)
    st.caption(f"{label(old)} → {label(new)} · {summary(changes)} · alertes écrites en WARNING dans les logs")

    alert_map(station_status(new, changes), only_alerts)

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**🔴 Stations passées à 0 vélo**")
        alert_table(changes.emptied, "num_bikes_available", "Vélos")
    with t2:
        st.markdown("**🟠 Stations devenues pleines**")
        alert_table(changes.filled, "num_docks_available", "Places")
    with t3:
        st.markdown(f"**🟡 Presque vides (≤ {threshold} vélos)**")
        alert_table(changes.almost_empty, "num_bikes_available", "Vélos")


def live_monitor(s: Settings, interval_s: int, threshold: int, desktop: bool, risk_threshold: float) -> None:
    """Bandeau de surveillance : relevé toutes les `interval_s`, notifications des nouvelles alertes.

    Le fragment est relancé par son minuteur, mais aussi à chaque clic sur la page :
    un relevé n'est donc pris que si l'intervalle est réellement écoulé.
    """
    @st.fragment(run_every=interval_s)
    def cycle() -> None:
        state = st.session_state
        now = time.time()
        if now - state.get("live_last_t", 0.0) >= interval_s - 5:
            try:
                current = take_snapshot(s)
            except Exception as exc:
                st.error(f"Relevé impossible ({exc}) : nouvel essai au prochain cycle.")
                return
            state["live_last_t"] = now
            previous = state.get("live_last")
            state["live_last"] = current
            if previous is not None:
                changes = compare_and_log(str(previous), str(current), threshold)
                state["live_pair"] = (previous, current)
                at = datetime.now().strftime("%H:%M")
                for kind, msg in messages(changes):
                    state.setdefault("feed", []).insert(0, (at, kind, msg.split("| ", 1)[-1]))
                del state.setdefault("feed", [])[FEED_SIZE:]
                text = notification_text(changes)
                if text and desktop:
                    desktop_notify(changes)
                # Modèle IA : stations qui deviennent à risque d'être presque vides dans 30 min
                risky = newly_at_risk(
                    compute_risk(tuple(list_snapshots(s.paths.snapshots_dir)), threshold), risk_threshold)
                risk_text = risk_notification_text(risky)
                if risk_text:
                    # une seule entrée par relevé : la liste complète est dans l'onglet « Prévisions IA »
                    state["feed"].insert(0, (at, "risque", risk_text.removeprefix("🤖 ")))
                    del state["feed"][FEED_SIZE:]
                if risk_text and desktop:
                    desktop_message(risk_text)
                # Les pop-ups sont affichés après le rafraîchissement de toute la page (voir main)
                toasts = text.splitlines() if text else ["✅ Aucune nouvelle alerte"]
                state["pending_toasts"] = toasts + ([risk_text] if risk_text else [])
                # Toute la page (chiffres, carte, tableaux) doit suivre ce nouveau relevé
                st.rerun(scope="app")

        last = state.get("live_last")
        nxt = datetime.fromtimestamp(state.get("live_last_t", now)) + timedelta(seconds=interval_s)
        if last is None:
            return
        pair = state.get("live_pair")
        if pair is None:
            st.info(f"🟢 Surveillance active · premier relevé à {label(last)[-8:]} · "
                    f"première comparaison vers {nxt:%H:%M:%S}")
            return
        changes = compare_and_log(str(pair[0]), str(pair[1]), threshold)
        st.success(
            f"🟢 Surveillance active · dernier relevé {label(last)[-8:]} · prochain vers {nxt:%H:%M:%S} · "
            f"🔴 {changes.emptied.height} vidée(s) · 🟠 {changes.filled.height} pleine(s) · "
            f"🟡 {changes.almost_empty.height} presque vide(s)"
        )
        feed = state.get("feed", [])
        with st.expander(f"📣 Fil des alertes ({len(feed)})", expanded=bool(feed)):
            if not feed:
                st.caption("Aucune alerte pour l'instant.")
            for at, kind, msg in feed[:15]:
                st.markdown(f"`{at}` {ICONS[kind]} {msg}")

    cycle()


def tab_alerts(s: Settings, threshold: int, only_alerts: bool) -> None:
    left, right = st.columns([3, 1])
    with right:
        if st.button("📸 Prendre un relevé maintenant", width="stretch"):
            with st.spinner("Interrogation de l'API Vélib'…"):
                path = take_snapshot(s)
            st.toast(f"Relevé enregistré : {label(path)}")
    snapshots = list_snapshots(s.paths.snapshots_dir)
    if len(snapshots) < 2:
        st.info("Il faut au moins deux relevés : activez la surveillance dans la barre latérale, "
                "ou cliquez deux fois sur « Prendre un relevé » à quelques minutes d'écart.")
        return
    state = st.session_state
    options = list(reversed(snapshots))
    # Pendant la surveillance, l'onglet suit automatiquement la dernière comparaison
    pair = state.get("live_pair")
    if state.get("live_on") and pair is not None and state.get("followed_pair") != pair:
        state["followed_pair"] = pair
        state["sel_new"], state["sel_old"] = pair[1], pair[0]
    if state.get("sel_new") not in options:
        state["sel_new"] = options[0]
    with left:
        a, b = st.columns(2)
        new = a.selectbox("Relevé récent (après)", options, format_func=label, key="sel_new")
        older = [p for p in options if p < new]
        if not older:
            st.warning("Aucun relevé plus ancien que celui-ci.")
            return
        if state.get("sel_old") not in older or state.get("sel_old_for") != new:
            # nouveau relevé « après » choisi : on propose un « avant » assez éloigné dans le temps
            if not (pair is not None and new == pair[1] and pair[0] in older):
                state["sel_old"] = default_previous(new, older)
            state["sel_old_for"] = new
        old = b.selectbox("Relevé ancien (avant)", older, format_func=label, key="sel_old")
    gap = (taken_at(new) - taken_at(old)).total_seconds()
    if gap < 60:
        st.warning(f"Ces deux relevés n'ont que {gap:.0f} s d'écart : l'API publie environ toutes les minutes, "
                   "il est normal de ne voir presque aucune alerte.")
    show_comparison(old, new, threshold, only_alerts)


@st.cache_data(show_spinner=False)
def history_stations() -> pl.DataFrame:
    return pl.read_csv(HISTORY_DIR / "station_information.csv").sort("name")


@st.cache_data(show_spinner="Lecture de l'historique…")
def station_history(station_id: int) -> pl.DataFrame:
    return (
        pl.scan_parquet(HISTORY_DIR / "daily" / "*.parquet")
        .filter(pl.col("station_id") == station_id)
        .select(
            pl.col("fetched_at").dt.convert_time_zone("Europe/Paris").dt.replace_time_zone(None).alias("heure"),
            (pl.col("mechanical") + pl.col("ebike")).cast(pl.Int32).alias("velos"),
            pl.col("docks").cast(pl.Int32).alias("places"),
        )
        .sort("heure")
        .collect()
    )


def tab_history() -> None:
    if not (HISTORY_DIR / "station_information.csv").exists():
        st.info("Historique absent : lancez `uv run python scripts/import_historique.py`.")
        return
    st.caption("Source : archive communautaire de l'API officielle, "
               "[tibzsecondaire/velib-data](https://github.com/tibzsecondaire/velib-data) (ODbL 1.0), "
               "validée contre nos propres relevés (91 % de stations identiques).")
    stations = history_stations()
    names = dict(zip(stations["name"], stations["station_id"]))
    bnf = "BNF - Bibliothèque Nationale de France"
    name = st.selectbox("Station", list(names), index=list(names).index(bnf) if bnf in names else 0)
    df = station_history(names[name])
    if df.is_empty():
        st.warning("Pas de données pour cette station.")
        return

    capacity = int(stations.filter(pl.col("station_id") == names[name])["capacity"].item())
    stats = df.select(
        pl.col("velos").mean().alias("moyenne"),
        ((pl.col("velos") == 0).mean() * 100).alias("vide_pct"),
    ).row(0, named=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Capacité", capacity)
    c2.metric("Vélos en moyenne", f"{float(stats['moyenne']):.1f}")
    c3.metric("Temps passé vide", f"{float(stats['vide_pct']):.0f} %")

    st.altair_chart(
        alt.Chart(df.to_pandas()).mark_line(strokeWidth=1).encode(
            x=alt.X("heure:T", title=None),
            y=alt.Y("velos:Q", title="Vélos disponibles"),
            tooltip=[alt.Tooltip("heure:T", format="%d/%m %H:%M"), "velos", "places"],
        ).properties(height=260),
        width="stretch",
    )

    days = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    heat = (
        df.with_columns(pl.col("heure").dt.weekday().alias("j"), pl.col("heure").dt.hour().alias("h"))
        .group_by("j", "h").agg(pl.col("velos").mean().round(1).alias("moyenne"))
        .with_columns(pl.col("j").map_elements(lambda d: days[d - 1], return_dtype=pl.Utf8).alias("jour"))
    )
    st.markdown("**Vélos en moyenne selon le jour et l'heure** (les cases sombres = la station se vide)")
    st.altair_chart(
        alt.Chart(heat.to_pandas()).mark_rect().encode(
            x=alt.X("h:O", title="Heure"),
            y=alt.Y("jour:N", sort=days, title=None),
            color=alt.Color("moyenne:Q", title="Vélos", scale=alt.Scale(scheme="viridis")),
            tooltip=["jour", "h", "moyenne"],
        ).properties(height=230),
        width="stretch",
    )


def risk_color(risk: float, risk_threshold: float) -> list[int]:
    """Vert (faible) -> violet (au-dessus du seuil d'alerte)."""
    if risk >= risk_threshold:
        return [142, 36, 170]
    t = min(risk / risk_threshold, 1.0)
    return [int(60 + 160 * t), int(170 - 60 * t), int(90 + 40 * t)]


def tab_ai(s: Settings, threshold: int, risk_threshold: float) -> None:
    st.markdown(
        f"**Question posée au modèle :** « cette station aura-t-elle **{threshold} vélos ou moins dans 30 minutes** ? » "
        "Pour chaque station encore au-dessus du seuil, le modèle donne une probabilité. "
        f"Au-dessus de **{risk_threshold:.0%}**, alerte préventive (notification pendant la surveillance)."
    )
    if risk_model(threshold) is None:
        st.info("Modèle absent : lancez `uv run python scripts/train_risk.py` (quelques secondes sur GPU).")
        return
    snapshots = tuple(list_snapshots(s.paths.snapshots_dir))
    risk = compute_risk(snapshots, threshold)
    if risk is None or risk.is_empty():
        st.info("Aucun relevé : prenez un relevé ou activez la surveillance.")
        return

    hot = risk.filter(pl.col("risk") >= risk_threshold)
    history_share = float(risk["historique_1h"].mean())  # type: ignore[arg-type]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevé analysé", label(snapshots[-1])[-8:])
    c2.metric("Stations évaluées", f"{risk.height:,}".replace(",", " "))
    c3.metric(f"🤖 À risque (≥ {risk_threshold:.0%})", hot.height)
    c4.metric("Avec 1 h d'historique", f"{history_share:.0%}")
    if history_share < 0.5:
        st.warning("Moins d'une heure de relevés récents : le modèle n'a pas l'historique des stations et sa "
                   "précision est réduite. Laissez tourner la surveillance ~1 h pour une prévision complète.")

    map_col, list_col = st.columns([3, 2])
    with map_col:
        data = risk.with_columns(
            pl.col("risk").map_elements(lambda r: risk_color(r, risk_threshold),
                                        return_dtype=pl.List(pl.Int64)).alias("couleur"),
            (pl.col("risk") * 100).round().cast(pl.Int32).alias("risque_pct"),
            pl.when(pl.col("risk") >= risk_threshold).then(110).otherwise(45).alias("rayon"),
        ).select("name", "lat", "lon", "bikes", "risque_pct", "couleur", "rayon")
        st.pydeck_chart(pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(latitude=48.8566, longitude=2.3522, zoom=11.2),
            layers=[pdk.Layer("ScatterplotLayer", data=data.to_dicts(), get_position=["lon", "lat"],
                              get_fill_color="couleur", get_radius="rayon", pickable=True, opacity=0.85)],
            tooltip={"text": "{name}\n{bikes} vélo(s) maintenant\nrisque à 30 min : {risque_pct} %"},
        ))
        st.caption("🟢 risque faible → 🟣 au-dessus du seuil d'alerte")
    with list_col:
        st.markdown("**Stations les plus à risque**")
        st.dataframe(
            risk.head(30).select(
                pl.col("name").alias("Station"),
                pl.col("bikes").alias("Vélos"),
                pl.col("capacity").alias("Capacité"),
                (pl.col("risk") * 100).alias("Risque"),
            ),
            column_config={"Risque": st.column_config.ProgressColumn("Risque à 30 min", format="%.0f %%",
                                                                     min_value=0, max_value=100)},
            hide_index=True, width="stretch", height=430,
        )

    metrics_file = MODELS_DIR / "risk_metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        with st.expander("🧪 Fiabilité du modèle (testé sur des jours jamais vus)"):
            st.markdown(
                f"**{m['modele']}**, entraîné sur l'archive de l'API officielle "
                f"([source]({m['source'].split(' ')[0]})), test du {m['evaluation']['test']}."
            )
            rows = [{"Nombre d'alertes": v["alertes"],
                     "Règle simple : ruptures trouvées": f"{v['regle']['rappel']:.0%}",
                     "Modèle IA : ruptures trouvées": f"{v['modele']['rappel']:.0%}"}
                    for v in m["a_nombre_d_alertes_egal"].values()]
            st.markdown("À nombre d'alertes égal, le modèle trouve plus de vraies ruptures que la règle "
                        "« les stations avec le moins de vélos » :")
            st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch")
            calib = " · ".join(f"{c['annonce']:.0%} → {c['reel']:.0%}" for c in m["calibration"][:6])
            st.caption(f"Calibration (risque annoncé → fréquence réelle) : {calib}. "
                       "Limites : le modèle dépasse rarement 50 % ; ni météo ni événements dans les données.")


def main() -> None:
    st.set_page_config(page_title="Vélib' Alerte", page_icon="🚲", layout="wide")
    s = settings()
    with st.sidebar:
        st.title("🚲 Vélib' Alerte")
        st.caption("Stations vidées, devenues pleines ou presque vides entre deux relevés de l'API Vélib'.")
        st.subheader("Surveillance en direct")
        live = st.toggle("▶️ Activer", key="live_on")
        minutes = st.select_slider("Un relevé toutes les", options=[1, 2, 5, 10],
                                   value=max(1, s.watch.interval_s // 60), format_func=lambda m: f"{m} min")
        desktop = st.checkbox("🔔 Notifications Windows", value=True)
        st.divider()
        threshold = st.slider("Seuil « presque vide » (vélos)", 1, 5, s.alerts.almost_empty_bikes)
        risk_threshold = st.slider("🤖 Alerte IA à partir de (risque)", 10, 60,
                                   int(s.alerts.risk_threshold * 100), step=5, format="%d %%") / 100
        only_alerts = st.checkbox("Carte : seulement les stations en alerte", value=True)
        st.markdown("🔴 passée à 0 vélo  \n🟠 devenue pleine  \n🟡 presque vide  \n⚪ normale")
        st.divider()
        st.markdown("**Dernières alertes (logs)**")
        log_file = s.paths.log_file
        if log_file.exists():
            lines = [l for l in log_file.read_text(encoding="utf-8").splitlines() if "[WARNING] velib_alert.alerte" in l]
            st.code("\n".join(l.split(" : ", 1)[-1] for l in lines[-8:]) or "—", language=None)

    for line in st.session_state.pop("pending_toasts", []):
        st.toast(line, icon="🚲")
    if live:
        live_monitor(s, minutes * 60, threshold, desktop, risk_threshold)
    else:
        for key in ("live_last", "live_last_t", "live_pair"):
            st.session_state.pop(key, None)
        st.caption("💡 Activez la **surveillance en direct** dans la barre latérale pour recevoir les alertes "
                   "automatiquement (notifications Windows et dans la page).")

    alerts, ai, history = st.tabs(["🚨 Alertes", "🤖 Prévisions IA", "📈 Historique"])
    with alerts:
        tab_alerts(s, threshold, only_alerts)
    with ai:
        tab_ai(s, threshold, risk_threshold)
    with history:
        tab_history()


main()
