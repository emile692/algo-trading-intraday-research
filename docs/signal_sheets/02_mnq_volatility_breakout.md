# Fiche signal 02/10 — N2 · MNQ volatility breakout

*Code de la sleeve : **N2** (ancien code S02 ; renommage du 9 décembre 2026 : N = MNQ, G = MGC, B = MBT).*

## 1. Carte d'identité

| Champ | Valeur gelée |
|---|---|
| Instrument / ID | MNQ / `mnq_volatility_breakout` |
| Idée | suivre une expansion depuis l'open supérieure à une fraction de l'ATR journalier |
| Direction | long et short symétriques |
| Modèle | ensemble de 42 cellules, vote de positions à `0,50` |
| Signal | niveaux connus après l'open RTH, surveillance 1 minute par cellule |
| Taille exécutée | cible agrégée `−1/0/+1`, soit au plus 1 MNQ |
| Sortie | stop à l'open et time stop par cellule ; vote agrégé ; hard flatten 16:08 |

## 2. Intuition économique

Un déplacement important par rapport à la volatilité récente peut signaler un « trend day ». L'**ATR** (*Average True Range*) mesure une amplitude de prix moyenne, gaps compris. Il est exprimé dans la même unité que le cours : sur MNQ, un ATR de `100` signifie environ `100 points d'indice`, soit `200 USD` par contrat puisque le point vaut `2 USD`. Ce n'est pas une volatilité annualisée en pourcentage et il ne prédit pas la direction. Le seuil s'adapte donc au régime : un mouvement de 60 points est exceptionnel si l'ATR récent vaut 80, mais ordinaire s'il vaut 250.

Chaque cellule place deux niveaux symétriques autour de l'ouverture cash : `U` (*upper*, seuil haut) et `L` (*lower*, seuil bas). Le premier franchi fixe son état long ou short. Il n'y a pas de take-profit : chaque cellule reste active jusqu'au retour à l'open, jusqu'à son time stop de `270`, `300` ou `360` minutes, ou jusqu'au hard flatten. La stratégie exécutée n'empile pas 42 contrats : elle moyenne les 42 états virtuels `−1/0/+1` et ne détient qu'une cible agrégée `−1`, `0` ou `+1 MNQ`.

### Lecture visuelle de l'ATR breakout

![Seuils de breakout normalisés par l'ATR sur MNQ](assets/02_indicator_atr_breakout.png)

Les seuils s'écartent symétriquement de l'open selon l'ATR connu à J−1. Le premier seuil touché fixe le sens ; l'open devient le stop d'invalidation. La figure illustre un long, mais le cas short est strictement symétrique.

## 3. Données et horloge

- `O` est le prix d'ouverture de la session régulière (RTH) à 09:30 ET.
- Pour chaque `n∈{10,12,14,16,18,20,22}`, `ATRn_prev` est le Wilder ATR calculé sur **n journées RTH entières**, jusqu'à J−1 ; il ne s'agit pas de bougies minute.
- Pour chaque multiple `k∈{0,50;0,60}`, `U(n,k)=O+k×ATRn_prev` et `L(n,k)=O−k×ATRn_prev` sont connus dès que l'open est observé.
- Les touches sont ensuite surveillées en 1 minute.

## 4. Paramètres et raison du choix

| Paramètre | Valeur |
|---|---:|
| ATR Wilder | `{10,12,14,16,18,20,22}` séances RTH |
| multiple d'entrée | `{0,50;0,60}` |
| horizon signal | 5 min (état), exécution 1 min |
| durée maximale par cellule | `{270;300;360}` min |
| sous-modèles | `7×2×3 = 42` |
| vote | moyenne des états ; seuil `±0,50`, soit 21 votes nets |
| quantité agrégée | `−1/0/+1 MNQ` |

Le lock n'est plus un point isolé. Il s'agit du produit cartésien **ATR 10 à 22 par pas de 2 × multiple 0,50/0,60 × durée 270/300/360**, soit 42 cellules. Chaque cellule calcule sa position indépendamment. Le score est la moyenne des 42 états : cible longue si `score≥0,50`, courte si `score≤−0,50`, sinon flat. Un changement de cible agrégée est exécuté à l'open de la minute suivante.

### Cubes IS / OOS des trois paramètres

Les deux cubes montrent la grille large — **période ATR** `10–30` par pas de `2`, **multiple d'entrée** `0,20–0,80` par pas de `0,10` et **durée maximale** — soit `770` points par cube. Chaque point est un backtest complet, sans interpolation, et sa couleur représente le Sharpe annualisé sur une échelle commune aux deux périodes. Les **42 carrés bleus** sont les sous-modèles retenus : `ATR {10,12,14,16,18,20,22} × multiple {0,50;0,60} × durée {270;300;360}`. La région importe davantage qu'un maximum ponctuel.

![Cubes IS/OOS — période ATR, multiple d'entrée et durée maximale](assets/02_volatility_breakout_is_heatmap.png)

## 5. Chaîne causale illustrée

```mermaid
flowchart LR
  A[O et 7 ATR<br/>de J-1] --> B[42 cellules<br/>7 × 2 × 3]
  B --> C[État de chaque cellule<br/>−1 / 0 / +1]
  C --> D[Score = moyenne<br/>des 42 états]
  D -->|score ≥ +0,50| E[Cible +1 MNQ]
  D -->|score ≤ −0,50| F[Cible −1 MNQ]
  D -->|sinon| G[Cible flat]
  E --> H[Exécution open<br/>minute suivante]
  F --> H
  G --> H
```

## 6. Règles exactes

Dans chaque cellule, le premier seuil touché gagne. En gap au-delà du seuil, le prix brut est le pire entre seuil et open minute, puis slippage adverse. Pour un long virtuel, le stop est `O` ; pour un short, le même `O`. Il n'existe **aucun take-profit**. La cellule redevient flat au stop ou à `entry_time+d`, avec `d∈{270,300,360}`. Les positions virtuelles opposées se compensent dans la moyenne. Le seuil exact est inclus : un score de `+0,50` est long et `−0,50` est short.

**Exemple de vote.** Si 24 cellules sont longues, 3 courtes et 15 flat, le score vaut `(24−3)/42=0,50` : la cible agrégée devient `+1 MNQ` à l'open de la minute suivante. Avec 23 longues et 3 courtes, le score vaut `0,476` : la cible reste flat. Les 42 cellules sont donc des avis, pas 42 contrats.

## 7. Exécution, coûts et ambiguïtés

Tick `0,25` = `0,50 USD`; point `2 USD`; commission `1,25 USD/côté`; slippage `1 tick/côté`. Les cellules sont virtuelles : les coûts ne sont débités que lorsque la **cible agrégée** change. Si U et L d'une cellule sont touchés dans la même minute, cette cellule annule son signal. Si entrée et stop sont possibles dans sa minute de fill, chemin conservateur entrée puis stop. Hard flatten agrégé à 16:08 ET, avec calendrier officiel pour les early closes.

### 7.1 Exécution agrégée par instrument (depuis le 13 novembre 2026)

Cette sleeve n'est plus envoyée seule. Sa position s'additionne à celles des autres sleeves MNQ actives (N1 + N2 + N3) dans **une seule cible nette MNQ**, et seule la différence avec la position du compte est envoyée ([Book, section 7](BOOK.md)). Le signal, la taille, les horaires et le PnL suivi pour la sleeve ne changent pas : la sleeve garde son état virtuel et sa règle d'arrêt.

Exemple réel, 27 juin 2024 : N2 passe long à 09:40 (achat 1 à 20 092,75). N1 entre long à 10:15 : la cible MNQ passe à +2 (achat 1 à 20 110,75, vente stop de 1 posée au stop de N1). Le stop de N1 est touché à 11:28 : la position revient à +1, celle de N2. N2 sort à 14:10 (vente 1 à 20 022,50). Le PnL MNQ du jour (−390,50 USD) est exactement la somme de N1 et N2.

## 8. Pseudocode de réimplémentation

```text
cellules = produit(ATR=[10,12,14,16,18,20,22], multiple=[.5,.6], durée=[270,300,360])
pour chaque cellule:
  calculer U/L avec l'ATR Wilder J-1 de sa période
  état = -1, 0 ou +1 selon première touche, stop O et time stop
à chaque changement observable:
  score = moyenne(états des 42 cellules)
  cible = +1 si score>=.50, -1 si score<=-.50, sinon 0
  exécuter le changement de cible à l'open minute suivante
forcer cible=0 au hard flatten
```

## 9. Validation historique

> **Données MNQ depuis le 21 novembre 2026.** Ces chiffres sont calculés sur MNQ `v.0` (le contrat le plus échangé, celui que trade la production), ajusté en arrière de l'écart de roll. Ils remplacent ceux calculés sur `c.0`, qui posait trois problèmes :
> - il gardait le contrat qui expire pendant la semaine du roll ;
> - il n'avait aucune barre RTH les vendredis d'échéance ;
> - il créait un faux gap dans l'ATR au changement de contrat.
>
> Le manifeste de vote gelé et les cellules sont inchangés. Les cubes et grilles de paramètres plus haut restent ceux calculés sur `c.0` lors de la sélection. Sur l'ancienne série `c.0`, la sleeve faisait : historique total 1 085 trades, `20 259 USD`, Sharpe `0,848` ; IS 726 trades, `10 980 USD` ; validation réutilisée 359 trades, `9 279 USD`. Référence : [lock du 21 novembre](../../research/locked_eight_sleeve_portfolio_20261121/locked_eight_sleeve_config.json).

- **Historique total — 2019-05-06 au 2026-03-19 :** 1 110 trades agrégés, `22 747 USD` nets, Sharpe `0,961`, PF `1,265`, maxDD `−3 897,50 USD`.
- **IS — 2019-05-06 au 2023-12-31 :** 744 trades, `12 473,50 USD` nets, Sharpe `0,961`, PF `1,247`, maxDD `−3 897,50 USD`.
- **OOS / validation réutilisée — 2024-01-01 au 2026-03-19 :** 366 trades, `10 273,50 USD` nets, Sharpe `1,024`, PF `1,291`, maxDD `−3 692 USD`. La région de 42 cellules ayant été choisie après consultation de ce cube, cette fenêtre n'est plus un OOS prospectif vierge.

*Convention de Sharpe (mise à jour le 15 novembre 2026, audit `audit_20261115`, phase 0) : PnL quotidien net en USD, annualisé par √252, jours sans trade inclus, calendrier des séances de semaine de l'instrument. Les valeurs publiées auparavant (0,873 / 0,831 / 0,971) étaient calculées sur les rendements d'un compte de 50 000 USD qui capitalise.*

- Les couleurs des cubes restent des métriques **par cellule** ; les chiffres ci-dessus proviennent, eux, de la réexécution déterministe du vote agrégé avec coûts sur chaque changement de cible.

## 10. Checklist et limites

- ATR exclusivement J−1 pour les sept périodes ; tester les doubles touches et gaps au-delà du stop.
- Reproduire chaque time stop à la première open minute admissible, puis le vote et son décalage d'exécution d'une minute.
- Ne jamais exécuter 42 contrats : seules les transitions de la cible agrégée `−1/0/+1` sont tradées et facturées.
- Edge corrélé à l'ATR trend MNQ ; ne pas l'interpréter comme un pari indépendant.
- Historique déjà vu : toute modification exige une nouvelle version prospective.

Sources : [résultats exécutés du vote sur MNQ v.0](../../research/signal_sheet_02_cluster_v0/summary.json), [trades agrégés v.0](../../research/signal_sheet_02_cluster_v0/trades.csv), [résultats sur l'ancien c.0](../../research/signal_sheet_02_cluster/summary.json), [manifeste gelé des 42 cellules](../../strategy_registry/psf_mnq/frozen_ensembles/volatility_breakout_42.json), [lock MNQ](../../research/locked_four_sleeve_portfolio/locked_four_sleeve_config.json), [spécification gelée](../../strategy_registry/psf_mnq/frozen_baselines/volatility_breakout.json).

## 11. Equity curves FS et OOS/validation

![Equity curve nette du vote agrégé N2](assets/02_equity_curve.png)

Le panneau **FS** couvre tout l'historique et repère le début de la validation réutilisée au 1er janvier 2024. Le panneau de droite redémarre à zéro sur cette seconde fenêtre. La courbe provient des transitions réellement exécutées par la cible agrégée, pas d'une moyenne des PnL des 42 cellules.

