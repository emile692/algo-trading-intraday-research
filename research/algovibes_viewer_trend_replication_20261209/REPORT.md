# Réplication : stratégie de tendance intraday « Algovibes viewer » sur MNQ et NQ (9 décembre 2026)

Source : vidéo Algovibes `vP9YNnrftiA`. Spécification figée avant calcul : [FROZEN_SPECIFICATION.json](FROZEN_SPECIFICATION.json).
Notebook client : [notebooks/algovibes_viewer_trend_replication_client.executed.ipynb](../../notebooks/algovibes_viewer_trend_replication_client.executed.ipynb).

## Statut

`REPLICATED`, sans adoption. Le lock `20261121` n'est pas touché ; ce n'est pas une sleeve candidate (gel de recherche du 21/11).

## Résultats (réglage de la vidéo, 1 tick + 1,25 USD par côté, résultats en R)

| | MNQ v.0 | NQ c.0 | Vidéo |
|---|---|---|---|
| 2020 → fin | 1 528 trades, +226 R, PF 1,29 | 1 374 trades, +234 R, PF 1,34 | 1 020 trades, +197 R, PF 1,4 |
| 2026 | +54 R (jusqu'au 19/11) | +13 R (jusqu'au 20/03) | +41 R |
| DD max / pertes d'affilée / jours sans plus haut | 19,8 R / 13 / 295 | 19,5 R / 13 / 222 | 21 R / 12 / 304 |
| Avant 2020 | 2019 seulement : +10 R | **2010-2019 : +158 R, PF 1,14, DD 67 R, 1 439 jours, années 2010/2012/2013 négatives** | non testé |

- **Direction au hasard (200 tirages)** : 0 % des tirages atteignent la stratégie, sur toutes les périodes. Le hasard est déjà positif en 2020+ (médiane MNQ +30 R, NQ +94 R) et négatif avant 2020 (NQ −49 R).
- **Grilles** : la grille de 80 et le voisinage de 729 sont à 100 % positifs en 2020+ et sur NQ 2010-2019. PBO (CSCV) : 0,24 (MNQ 2020+), 0,37 (NQ 2020+), 0,32 (NQ 2010-2026).
- **Coûts** : 1 point par fill en 2020+ donne MNQ +178 R et NQ +185 R. **Avant 2020, NQ tombe à −231 R** : 1 R ≈ 6 points en 2010-2013 contre 66 points en 2025.
- **Sortie sans trailing** : meilleure en 2020+ (MNQ +299 R contre +226 R), moins bonne en 2010-2019 (NQ +109 R contre +158 R).
- **Concentration** : sans les 5 % meilleurs trades, le total est négatif sur toutes les périodes.
- **Écart de nombre de trades** (+50 %) : il vient des réglages que la vidéo ne précise pas (longueur de l'ER, largeur de la bande de bruit). Le R total reste du même ordre.

## Reproduire

```powershell
.venv\Scripts\python.exe research\algovibes_viewer_trend_replication_20261209\run_replication.py   # ~3 min
.venv\Scripts\python.exe research\algovibes_viewer_trend_replication_20261209\build_notebook.py
```

## Positionnement par rapport aux sleeves MNQ (9 décembre 2026)

Script : [book_positioning.py](book_positioning.py). Résultats : `results/book_positioning/`. V est tradée à 1 contrat MNQ, comme les autres sleeves. Le harnais Topstep du lock reproduit d'abord exactement le PASS publié (45,3125 % à 60 jours).

- **V seule, 2019-05 → 2026-03** : +10 792 USD, Sharpe 0,58, DD −3 534 USD, PF 1,13. Pour comparaison : S01 a un Sharpe de 1,21, S02 0,96, S03 0,49, S04 (shadow) 0,31.
- **Corrélation quotidienne** : 0,52 avec S02, 0,43 avec S04, 0,15 avec S01, 0,18 avec S03.
- **Recouvrement des positions** : quand V est en position, S02 l'est aussi dans le même sens 67 % du temps, et en sens opposé 0,7 % du temps. **V est une cousine de S02.**
- **Book sur la fenêtre du lock (2024-01 → 2026-03)** :

| Book | USD | Sharpe | DD intraday | PASS 60 j | MLL 60 j | Jours médians jusqu'au PASS |
|---|---|---|---|---|---|---|
| Lock | 31 639 | 1,78 | −6 089 | 45,3 % | 45,9 % | 28 |
| Lock + V | 38 015 | 1,73 | −7 316 | 43,3 % | 51,6 % | 23 |
| V remplace S02 | 27 741 | 1,76 | −5 984 | 45,4 % | 37,5 % | 32 |
| V remplace S01 | 32 479 | 1,54 | −7 556 | 39,0 % | 52,8 % | 25 |

- **Fenêtre forward 2026-03-20 → 2026-10-02** (S02-S04 déjà lues, simple description) : V +2 993 USD (Sharpe 1,29), contre +170 USD pour S02 et +250 USD pour S03. Corrélation V/S02 : 0,64.

### Correction : V doit être dimensionnée par le risque (9 décembre 2026)

À 1 contrat fixe, V a un Sharpe de 0,58. Mais son stop (1 R) va de 18 points (2019) à 90 points (2026) : à 1 contrat, les trades à gros stop pèsent jusqu'à 5 fois plus. La stratégie est conçue pour risquer une quantité constante par trade. Sharpe 2019-05 → 2026-03 :

| Dimensionnement | Sharpe |
|---|---|
| En R | 1,25 |
| 200 USD de risque, contrats entiers, trade non pris si 0 contrat | 1,43 |
| Même règle mais minimum 1 contrat | 1,08 |
| 1 contrat fixe | 0,58 |

Les trades non pris (stop > 100 points) ont perdu −25 R au total. La règle des 200 USD agit donc aussi comme un filtre de volatilité favorable sur l'historique. Elle écarte de plus en plus de trades à mesure que l'indice monte (39 % des trades de 2026).

Graphiques : `results/book_positioning/mnq_sleeves_side_by_side.png` et `v_sizing.png` ([plot_mnq_sleeves.py](plot_mnq_sleeves.py)).

| Book (fenêtre du lock) | USD | Sharpe | DD intraday | PASS 60 j | MLL 60 j | Jours médians jusqu'au PASS |
|---|---|---|---|---|---|---|
| Lock | 31 639 | 1,78 | −6 089 | 45,3 % | 45,8 % | 28 |
| Lock + V200 | 44 176 | 2,11 | −5 279 | 50,6 % | 45,6 % | 22 |
| V200 remplace S02 | 33 903 | 2,19 | −4 261 | 54,9 % | 31,5 % | 30 |
| V200 remplace S03 | 43 298 | 2,11 | −5 367 | 51,1 % | 45,2 % | 21 |
| Lock + V200 min 1 contrat | 41 960 | 1,85 | −7 316 | 44,9 % | 51,0 % | 22 |
| V200 min 1 contrat remplace S02 | 31 687 | 1,90 | −5 984 | 49,5 % | 37,4 % | 30 |

Sur la fenêtre du lock, V200 a une corrélation quotidienne de 0,33 avec S02 et de 0,26 avec le book, et fait −158 USD sur les 20 pires jours du book. Sur la fenêtre forward (2026-03-20 → 2026-10-02), V200 fait +4 816 USD, contre +170 USD pour S02. Réserve : la fenêtre du lock (2024-2025) fait partie de la période de recherche de l'auteur.

### Règle de dimensionnement retenue : celle de S01, 250 USD (décision du 9 décembre 2026)

Décision de l'utilisateur : V est dimensionnée comme S01. Budget de 250 USD (0,5 % d'un compte 50K), contrats entiers arrondis vers le bas, trade non pris si 0 contrat.

Sur l'historique 2019-05 → 2026-03 : Sharpe 1,35, +43 081 USD, drawdown −3 919 USD, 5,4 % de trades non pris (ces trades écartés font −5 R au total).

| Book (fenêtre du lock) | USD | Sharpe | DD intraday | PASS 60 j | MLL 60 j | PASS 35 j | Jours médians jusqu'au PASS |
|---|---|---|---|---|---|---|---|
| Lock | 31 639 | 1,78 | −6 089 | 45,3 % | 45,8 % | 30,7 % | 28 |
| Lock + V250 | 47 077 | 2,11 | −5 966 | 50,0 % | 47,3 % | 42,2 % | 20 |
| V250 remplace S02 | 36 804 | 2,17 | −4 261 | 56,7 % | 34,0 % | 40,1 % | 27 |
| V250 remplace S03 | 46 199 | 2,10 | −6 060 | 50,1 % | 47,4 % | 42,4 % | 20 |

Forward 2026-03-20 → 2026-10-02 : V250 fait +5 383 USD, contre +170 USD pour S02. Du 03/10 au 19/11 : +2 437 USD.
