# velib-alert — L'Alerte

Outil en ligne de commande qui interroge l'API temps réel Vélib' Métropole, enregistre des relevés (snapshots)
et **signale en rouge les stations passées à 0 vélo** entre deux relevés. Chaque alerte est aussi écrite dans
`logs/alertes.log` au niveau **WARNING**.
**Bonus :** les stations **devenues pleines** (plus aucune place pour rendre un vélo) sont signalées en orange,
et les stations **presque vides** (passées sous un seuil, 2 vélos par défaut) en jaune.

Source des données : [data.gouv.fr — Vélib' disponibilité temps réel](https://www.data.gouv.fr/datasets/velib-velos-et-bornes-disponibilite-temps-reel/) (flux GBFS, sans clé).

## Installation

```bash
uv sync
```

## Utilisation

```bash
uv run velib-alert snapshot            # prend un relevé -> data/snapshots/snapshot_AAAAMMJJ_HHMMSS.parquet
uv run velib-alert alert               # compare les deux derniers relevés
uv run velib-alert alert A.parquet B.parquet   # compare deux relevés précis
uv run velib-alert watch                      # relevé toutes les 5 min + alertes en continu
```

Astuce démo : lancer `watch` à une heure de pointe (8h–9h ou 18h–19h) pour voir des alertes.

## Tableau de bord interactif

```bash
uv run python -m streamlit run src/velib_alert/dashboard.py
```

Puis ouvrir http://localhost:8501. Dans la barre latérale, **activer la surveillance en direct** : un relevé
toutes les 5 min (réglable), et chaque nouvelle alerte arrive en **notification Windows**, en pop-up dans la page
et dans le fil des alertes. Onglet « Alertes » : comparer deux relevés au choix (carte colorée, chiffres, tableaux) ;
onglet « Historique » : courbe et carte de chaleur d'une station. Les alertes sont écrites dans les mêmes logs (WARNING).

La commande `watch` envoie aussi une notification Windows à chaque alerte (`--no-notify` pour la désactiver).

## Bonus IA : risque de rupture à 30 minutes

Modèle de classification XGBoost (entraîné sur GPU si disponible) : pour chaque station encore au-dessus du seuil,
probabilité d'avoir **2 vélos ou moins dans 30 minutes**. Entraîné sur l'archive communautaire de l'API officielle
([tibzsecondaire/velib-data](https://github.com/tibzsecondaire/velib-data), ODbL 1.0), utilisé sur nos propres relevés
(même préparation : `src/velib_alert/ml/features.py`).

```bash
uv run python scripts/import_historique.py   # télécharge l'archive (06/10 -> 25/10 par défaut)
uv run python scripts/train_risk.py          # entraîne, évalue, enregistre models/risk_model.json
uv run python -m velib_alert.cli predict     # stations à risque sur nos derniers relevés
```

Test sur une semaine jamais vue (20-26/10) : à nombre d'alertes égal, le modèle trouve plus de vraies ruptures que la
règle « les stations avec le moins de vélos » (56 % contre 51 %, 77 % contre 71 %…), et ses probabilités sont
calibrées jusqu'à ~45 %. Limites : gain modeste, le modèle dépasse rarement 50 %, ni météo ni événements.
Dans le tableau de bord : onglet « 🤖 Prévisions IA » (carte du risque, classement) et notification préventive
pendant la surveillance au-delà du seuil réglable (30 % par défaut, `config.yaml`).

## Avec Docker

```bash
docker build -t velib-alert .
docker run --rm -v ./data:/app/data -v ./logs:/app/logs velib-alert watch
```

## Fonctionnement

```
API GBFS ──httpx──> JSON ──Pydantic──> stations valides ──Polars──> nettoyage ──> jointure status+information ──> snapshot .parquet
                                                                                                                       │
                                        snapshot A (avant) ──┐                                                         │
                                                             ├── jointure sur station_id ──> comparaison de colonnes ──> alertes (console rouge/orange + log WARNING)
                                        snapshot B (après) ──┘
```

1. **Ingestion** (`ingest.py`) : `station_status.json` et `station_information.json` sont téléchargés avec httpx (3 tentatives).
2. **Validation** (`schemas.py`) : chaque station passe par un schéma Pydantic ; les données corrompues
   (valeurs négatives, identifiant manquant, mécaniques + électriques ≠ total, coordonnées hors Île-de-France)
   sont rejetées et comptées dans les logs.
3. **Nettoyage** : doublons, stations hors service (ni location ni retour), remontées trop anciennes,
   incohérences vélos + places > capacité (signalées dans les logs mais conservées : ce sont surtout
   des stations en débordement, donc pleines, qu'il ne faut pas exclure de l'alerte « pleine »).
4. **Enrichissement** : jointure *status + information* sur `station_id` pour récupérer le nom, la position et la capacité.
5. **Comparaison** (`compare.py`) : jointure interne *snapshot A + snapshot B* sur `station_id` (Polars lazy), puis :
   - station vidée : `vélos_avant > 0` **et** `vélos_après == 0` ;
   - station remplie : `places_avant > 0` **et** `places_après == 0` ;
   - station presque vide : `vélos_avant > seuil` **et** `1 <= vélos_après <= seuil` (seuil dans `config.yaml`).

   Une station déjà vide (ou déjà pleine) au premier relevé ne déclenche pas d'alerte : elle n'est pas « passée » à 0.
6. **Alertes** (`alerts.py`) : affichage coloré et `logging.warning`.

Exemple (repris dans `tests/test_compare.py`) :

| station | vélos 8h00 | vélos 8h10 | places 8h00 | places 8h10 | alerte |
|---|---|---|---|---|---|
| 101 | 5 | 0 | 10 | 15 | 🔴 vidée |
| 102 | 2 | 2 | 0 | 0 | — (déjà pleine) |
| 103 | 0 | 4 | 15 | 11 | — (déjà vide) |
| 104 | 7 | 10 | 3 | 0 | 🟠 devenue pleine |

## Fréquence de collecte : 5 minutes

L'API publie environ toutes les 60 s (`scripts/mesure_frequence.py`). `scripts/analyse_changements.py`
simule chaque intervalle sur des relevés en direct (1-5 min) et sur 7 jours d'historique (5, 10, 15 min) :

| intervalle | doublons | passages à 0 vélo vus |
|---|---|---|
| 1 min | 88 % | 100 % |
| 5 min | 61-71 % | ~88 % |
| 10 min | ~58 % | ~66 % |
| 15 min | ~50 % | ~55 % |

Au-delà de 5 min, chaque économie de volume coûte beaucoup plus d'alertes ratées : 5 min est le coude de la courbe.

## Arborescence

```
configs/config.yaml   # URLs, délais, seuils, intervalle de surveillance
src/velib_alert/      # cli, config, schemas, ingest, compare, alerts, logger
tests/                # pytest (sans réseau)
data/snapshots/       # relevés Parquet (ignorés par git)
logs/alertes.log      # journal (ignoré par git)
Dockerfile
```

## Qualité

```bash
uv run python -m pytest   # sous Windows avec Smart App Control, passer par python -m
uv run mypy src
```
