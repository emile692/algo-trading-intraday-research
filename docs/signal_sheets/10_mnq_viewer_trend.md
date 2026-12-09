# Fiche signal 10/10 — N5 · MNQ viewer trend

*Code de la sleeve : **N5** (nouvelle sleeve, entrée dans le book le 10 décembre 2026 ; N = MNQ, G = MGC, B = MBT).*

> **Statut : LOCKED_ACTIVE_REFERENCE depuis la séance du 10 décembre 2026**, par décision explicite du 9 décembre 2026, **sans période de shadow**. Les paramètres viennent d'une vidéo publique (stratégie proposée par un spectateur d'Algovibes), choisis par son auteur sur 2020–2025. La fenêtre du lock (2024-01-02 → 2026-03-19) est donc **dans l'échantillon de l'auteur** : les chiffres du book avec N5 sont optimistes. Le seul historique hors de cette fenêtre de recherche est NQ 2010–2019, où la stratégie est faible (section 9).

## 1. Carte d'identité

| Champ | Valeur gelée |
|---|---|
| Instrument / ID | MNQ / `mnq_viewer_trend` |
| Idée | suivre une cassure intraday quand la tendance de fond, l'efficience du mouvement et la sortie de la bande de bruit sont alignées |
| Direction | long et short symétriques |
| Modèle | une seule règle, pas de vote : 4 conditions sur barres 5 minutes |
| Signal | clôture d'une barre 5 minutes entre 09:40 et 15:00 ET |
| Taille exécutée | `floor(250 / (R × 2))` contrats MNQ, R en points ; 0 contrat = pas d'ordre |
| Sortie | stop initial à 1 R, stop suiveur à 3,5 × range moyen du plus haut (plus bas) atteint, flat à 15:55 |
| Spécification gelée | [`n5_mnq_viewer_trend_250.json`](../../strategy_registry/frozen_strategies/n5_mnq_viewer_trend_250.json) |

## 2. Intuition économique

Sur le Nasdaq, une partie des journées sont des journées de tendance : le prix part d'un côté et y reste. La difficulté est de distinguer une vraie tendance du bruit de la séance. N5 n'entre que si quatre filtres indépendants sont d'accord :

1. **La tendance de fond** : le prix est au-dessus d'une moyenne mobile de 50 barres de 5 minutes (environ 4 heures), et cette moyenne monte.
2. **La cassure** : la clôture dépasse le plus haut des 8 barres précédentes (40 minutes).
3. **L'efficience** : le *Kaufman efficiency ratio* sur 10 barres dépasse 0,4. Il vaut 1 quand le prix va en ligne droite et 0 quand il fait des allers-retours. Au-dessus de 0,4, au moins 40 % du chemin parcouru est un déplacement net.
4. **La sortie de la zone de bruit** : le prix est au-delà de la bande de bruit de Zarattini, Aziz et Barbon (2024). Cette bande mesure, pour chaque heure de la journée, le déplacement moyen depuis l'open des 14 séances précédentes. Un prix à l'intérieur de la bande est un mouvement ordinaire pour cette heure ; au-delà, il est inhabituel.

La sortie laisse courir les gains : pas d'objectif de prix, un stop qui suit le prix à distance fixe en points. Environ 40 % des trades gagnent ; les gagnants sont en moyenne plus grands que les perdants. Le gain vient de quelques journées de forte tendance.

### Lecture visuelle

![Une journée réelle de N5 : SMA 50, bande de bruit, cassure, efficiency ratio et stop suiveur](assets/10_indicator_viewer_trend.png)

Le 13 mai 2025, la première barre éligible (clôture 09:40) remplit les quatre conditions : prix au-dessus de la SMA 50 montante, cassure du plus haut des 8 barres, ER10 au-dessus de 0,4, prix au-delà de la bande de bruit haute. N5 achète 2 contrats à l'open de la barre suivante. Le stop suiveur (rouge) monte avec le prix et n'est jamais abaissé. Il est touché à 14:00 : +3,70 R, +879 USD net. Le cas short est strictement symétrique.

## 3. Données et horloge

- **Barres** : MNQ `v.0` non ajusté (les prix réellement tradés), barres 1 minute agrégées en barres 5 minutes ET, session Globex complète.
- **Changement de contrat** : chaque contrat forme son propre segment. Une barre ne chevauche jamais deux contrats et **tous les indicateurs repartent de zéro au roll** (SMA, ER, plus haut, range moyen). Le jour du roll, la clôture de la veille est remplacée par l'open de la séance.
- **Bande de bruit** : `σ(t)` = moyenne sur les 14 séances précédentes de `|clôture(t) / open 09:30 − 1|`, à la même heure `t`, au moins 10 séances disponibles. Bande haute = `max(open, clôture veille) × (1 + σ)` ; bande basse = `min(open, clôture veille) × (1 − σ)`.
- **Fenêtre de signal** : clôture de la barre de 09:40 à 15:00 inclus. Flat à 15:55.
- **Book** : pour les chemins intraday du book, les prix de N5 sont décalés de l'écart de roll de leur contrat vers le fichier MNQ `v.0` ajusté utilisé par N1–N3. Le PnL ne change pas.

## 4. Paramètres et raison du choix

| Paramètre | Valeur |
|---|---:|
| cassure | plus haut / plus bas des `8` barres précédentes |
| efficiency ratio | `10` barres, seuil `> 0,4` |
| moyenne mobile | SMA `50` barres, pente sur 1 barre |
| bande de bruit | `14` séances, multiple `1` |
| range moyen | moyenne de `high − low` sur `14` barres |
| stop initial | `R = 2 ×` range moyen |
| stop suiveur | `3,5 ×` range moyen du plus haut (long) ou du plus bas (short) |
| fenêtre de signal | clôture `09:40` → `15:00` |
| flat | `15:55` |
| risque par trade | `250 USD` (comme N1 : 0,5 % d'un compte de 50 000 USD) |

Ce sont les paramètres publiés par l'auteur, **sans aucun ajustement de notre part**. Nous n'avons pas cherché de meilleur point : le sizing à 250 USD a été choisi pour s'aligner sur N1, pas sur la performance.

### Grilles de paramètres

![Grilles de profit factor autour des valeurs gelées, MNQ 2020–2026 et NQ 2010–2019](assets/10_viewer_trend_heatmaps.png)

Chaque case est un backtest complet à 1 contrat, coûts inclus. Le carré noir est la valeur gelée. Sur MNQ 2020–2026, toutes les cases sont rentables (profit factor 1,16 à 1,37) : le résultat ne dépend pas d'un point isolé. Sur NQ 2010–2019, avant la fenêtre de l'auteur, toutes les cases restent au-dessus de 1, mais nettement plus bas (1,00 à 1,21). Un ER plus exigeant (0,5–0,6) et un stop suiveur plus large font un peu mieux sur les deux périodes ; nous gardons la règle publiée. PBO (CSCV) : `0,24` sur MNQ 2020+, `0,32` sur NQ 2010–2026.

## 5. Chaîne causale illustrée

```mermaid
flowchart TD
  A[Barre 5 min close<br/>09:40 à 15:00] --> B{Close > SMA50<br/>et SMA50 monte ?}
  B -->|oui| C{Close > plus haut<br/>des 8 barres ?}
  C -->|oui| D{ER10 > 0,4 ?}
  D -->|oui| E{Close > bande<br/>de bruit haute ?}
  E -->|oui| F[Long à l'open<br/>de la barre suivante]
  F --> G[Taille = floor 250 / R×2]
  G --> H[Stop 1 R puis suiveur<br/>3,5 × range moyen]
  H --> I[Sortie : stop touché<br/>ou 15:55]
```

Le short est le miroir exact : clôture sous la SMA 50 descendante, sous le plus bas des 8 barres, ER10 > 0,4, sous la bande de bruit basse.

## 6. Règles exactes

- **Une position à la fois.** Aucun signal n'est pris tant que la position précédente (même virtuelle, voir plus bas) n'est pas sortie.
- **Entrée** : à l'open de la barre 5 minutes qui suit la barre de signal, soit l'open de sa première minute. Fill de recherche = cet open ± 1 tick défavorable.
- **R** = `2 ×` range moyen de la barre de signal, en points.
- **Taille** : `floor(250 / (R × 2 USD))`. Avec R = 59,3 points, 1 R vaut 118,6 USD par contrat : 2 contrats. **Si la taille vaut 0** (R > 125 points), aucun ordre n'est envoyé, mais le trade est suivi virtuellement jusqu'à sa sortie et bloque les signaux pendant ce temps. C'est arrivé 90 fois sur 1 652 trades, surtout en 2026 où le Nasdaq est plus haut et les ranges plus grands.
- **Stop initial** : long `entrée − R`, arrondi au tick inférieur ; short `entrée + R`, arrondi au tick supérieur (toujours à l'écart du prix).
- **Stop suiveur** : à chaque clôture 5 minutes, long : `max(stop, plus haut atteint − 3,5 × range moyen)`, arrondi au tick inférieur. Le stop ne recule jamais.
- **Exécution du stop** : ordre stop posé chez le broker. La recherche le teste sur chaque barre 1 minute : un long sort quand le plus bas touche le stop, au prix `min(open de la minute, stop) − 1 tick`.
- **Flat** : à l'open de la minute 15:55 s'il reste une position.

## 7. Exécution, coûts et ambiguïtés

Tick `0,25` = `0,50 USD` ; point `2 USD` ; commission `1,25 USD/côté/contrat` ; slippage `1 tick/côté`. Avec 250 USD de risque et un R moyen de 30 à 60 points, les coûts font environ 3 % de R.

- **Mise à jour du stop** : l'ordre stop est remplacé après chaque clôture 5 minutes si le niveau monte (long) ou baisse (short). Entre deux clôtures, il reste fixe.
- **Gap à travers le stop** : la sortie se fait à l'open de la minute, pas au stop.
- **Trade virtuel** : quand la taille vaut 0, il faut quand même calculer la sortie virtuelle pour savoir quand le prochain signal redevient possible. [`stop_path.csv`](../../research/signal_sheet_10_n5_viewer_trend/stop_path.csv) donne le niveau du stop après chaque clôture 5 minutes de chaque trade, exécuté ou virtuel : c'est la référence de parité pour l'exécution.
- **Jours de roll** : les indicateurs repartent de zéro avec le nouveau contrat ; la SMA 50 n'est disponible qu'après 50 barres de ce contrat.

### 7.1 Exécution agrégée par instrument

Comme N1–N3, N5 n'est pas envoyée seule. Sa position s'additionne aux autres sleeves MNQ actives : **cible nette MNQ = N1 + N2 + N3 + N5** ([règle r4](../../strategy_registry/execution/netting_rule_20261210_r4.json), [Book, section 9](BOOK.md)). Son stop est un ordre indépendant, comme celui de N1 : sa quantité est l'effet qu'aurait la sortie de N5 sur la position nette. Son prix est remplacé après chaque clôture 5 minutes. Sur la fenêtre du lock, la position nette MNQ maximale est de `8` contrats (0,8 lot Topstep). En 2019–2020, N5 seule a pris jusqu'à 25 contrats : la limite de 5 lots (50 MNQ) du Combine ou de 2 lots (20 MNQ) du premier palier XFA peut alors réduire l'entrée.

## 8. Pseudocode de réimplémentation

```text
pour chaque contrat (segment) : barres 5 min, indicateurs remis à zéro
à chaque clôture de barre b entre 09:40 et 15:00, si aucune position (réelle ou virtuelle) :
  long  si close > SMA50 et SMA50 > SMA50[b-1] et close > max(high[b-8..b-1])
           et ER10 > 0,4 et close > max(open, close veille) × (1 + σ(heure))
  short si miroir
  si signal :
    R = 2 × moyenne(high − low, 14 barres)
    n = floor(250 / (R × 2))          # 0 = trade virtuel, pas d'ordre
    entrer à l'open de la barre suivante ; stop = entrée ∓ R arrondi à l'écart du prix
pendant la position :
  chaque minute : sortie si le stop est touché (fill = min(open, stop) − 1 tick pour un long)
  chaque clôture 5 min : stop = max(stop, plus haut atteint − 3,5 × range moyen)   # long
  15:55 : sortie à l'open
```

L'implémentation de référence est [`n5_core.py`](../../research/signal_sheet_10_n5_viewer_trend/n5_core.py) avec [`build_n5.py`](../../research/signal_sheet_10_n5_viewer_trend/build_n5.py), qui écrit [`trades.csv`](../../research/signal_sheet_10_n5_viewer_trend/trades.csv), `stop_path.csv` et `daily_results.csv`.

## 9. Validation historique

> **Il n'y a pas d'OOS propre.** L'auteur a choisi ses paramètres sur 2020–2025. Nous les avons repris sans les changer, mais 2024–2026 (fenêtre du lock) est dans son échantillon. Les données après le 19 mars 2026 ont aussi été lues avant le gel, lors de la réplication. Le premier vrai test sera le suivi à partir du 10 décembre 2026.

**Sizing 250 USD, contrats entiers, coûts inclus :**

| Période | Trades exécutés | PnL net | Sharpe | Max drawdown | PF |
|---|---:|---:|---:|---:|---:|
| Historique MNQ 2019-05-06 → 2026-11-19 | 1 562 | 50 213,50 USD | 1,44 | −3 944,50 USD | 1,32 |
| 2019 (avant la fenêtre de l'auteur) | 124 | 2 262,50 USD | 0,71 | −3 636,50 USD | 1,15 |
| Fenêtre de l'auteur 2020–2025 | 1 308 | 37 994,50 USD | 1,36 | −3 944,50 USD | 1,28 |
| Fenêtre du lock 2024-01-02 → 2026-03-19 | 428 | 15 313,00 USD | 1,57 | −1 920,50 USD | 1,37 |
| Après la fin des données du lock (déjà lu) | 101 | 7 802,00 USD | 2,63 | −1 343,50 USD | 2,01 |

*Sharpe : PnL quotidien net en USD, √252, jours sans trade inclus. 90 trades virtuels (taille 0) ne sont pas comptés comme exécutés.*

**Contrôles de robustesse (réplication du 9 décembre 2026)** :

- **NQ 2010–2019**, avant toute la fenêtre de l'auteur : +158 R sur 2 081 trades, mais PF `1,14` et drawdown de `67 R`. À 1 point de slippage par fill, ce résultat devient négatif. C'est la seule période vraiment hors échantillon, et elle est faible.
- **Direction aléatoire** : sur 200 tirages avec les mêmes entrées et des directions au hasard, aucun ne fait aussi bien que la règle sur 2020+.
- **Coûts** : sur MNQ 2020+, le total passe de +280 R sans coût à +226 R avec 1 tick par côté, et reste à +117 R avec 2 points par fill.
- **Concentration** : environ 40 % des trades gagnent ; le résultat dépend des journées de tendance.

**Place dans le book (fenêtre du lock)** : corrélation des PnL quotidiens `0,33` avec N2, `0,23` avec N1, `0,04` avec N3, `0,26` avec le book à 8 sleeves. Ajoutée au book, N5 fait passer le Sharpe de `1,78` à `2,10` (Book, section 9).

## 10. Checklist et limites

- Remettre tous les indicateurs à zéro au changement de contrat ; ne jamais calculer une SMA à travers un roll.
- Calculer `σ` à la même heure de la journée sur les 14 séances **précédentes**, jamais avec la séance en cours.
- Arrondir le stop au tick, à l'écart du prix, et ne jamais l'abaisser (long) ni le remonter (short).
- Suivre les trades virtuels à 0 contrat : ils bloquent les signaux suivants.
- Contrôler la parité ordre par ordre avec `stop_path.csv`.
- **Limites** : paramètres choisis par un tiers sur la période que nous mesurons ; historique hors échantillon (NQ 2010–2019) faible et sensible aux coûts ; entrée dans le book sans shadow. La [règle d'arrêt](../../strategy_registry/forward_monitoring/stop_rule_20261210.json) s'applique dès le 10 décembre : alerte R0 si les 126 dernières séances font moins de `−1 949,50 USD`, alerte R3 si les 120 dernières font moins de `−1 361,03 USD`, passage en shadow si le drawdown dépasse la courbe R2 (`−6 220,53 USD` à 250 séances).

Sources : [spécification gelée](../../strategy_registry/frozen_strategies/n5_mnq_viewer_trend_250.json), [résumé des métriques](../../research/signal_sheet_10_n5_viewer_trend/summary.json), [rapport de réplication](../../research/algovibes_viewer_trend_replication_20261209/REPORT.md), [lock du 10 décembre](../../research/locked_nine_sleeve_portfolio_20261210/locked_nine_sleeve_config.json).

## 11. Equity curves FS et après le lock

![Equity curve nette de N5, historique complet et après la fin des données du lock](assets/10_equity_curve.png)

Le panneau **FS** couvre tout l'historique MNQ disponible. La zone grise est la fenêtre où l'auteur a choisi ses paramètres ; la zone bleue est la fenêtre du lock. Le panneau de droite redémarre à zéro après le 19 mars 2026 : ces séances étaient déjà lues lors du gel et ne valent pas validation.
