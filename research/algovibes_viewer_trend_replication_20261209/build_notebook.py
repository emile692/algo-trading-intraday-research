"""Build and execute the client notebook of the replication.

    .venv\\Scripts\\python.exe research\\algovibes_viewer_trend_replication_20261209\\build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = ROOT / "notebooks" / "algovibes_viewer_trend_replication_client.ipynb"
NB_EXEC = ROOT / "notebooks" / "algovibes_viewer_trend_replication_client.executed.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Stratégie de tendance intraday « que je n'ai pas su casser » : réplication sur MNQ et NQ

*Réplication indépendante, 9 décembre 2026. Source : vidéo Algovibes « A Viewer Built a Day Trading Strategy I Couldn't Break » (YouTube `vP9YNnrftiA`).*

## En bref

| Question | Réponse |
|---|---|
| **Retrouve-t-on les résultats de la vidéo ?** | **Oui.** Avec les règles de la vidéo, sur futures CME, de 2020 à fin 2026 : **MNQ +226 R, NQ +234 R** (vidéo : +197 R). Profit factor 1,29 à 1,34 (vidéo 1,4), 40 % de trades gagnants (vidéo 40 %), drawdown max 20 R (vidéo 21 R), 13 pertes d'affilée (vidéo 12). Toutes les années depuis 2020 sont positives. |
| **Le hasard fait-il aussi bien ?** | **Non.** En tirant la direction à pile ou face 200 fois, avec les mêmes signaux et les mêmes sorties, aucun tirage n'atteint la stratégie (meilleur tirage : MNQ +173 R, NQ +202 R). Mais le hasard est déjà positif : médiane +30 R sur MNQ, +94 R sur NQ. Une bonne partie du gain vient des sorties, pas des signaux. |
| **Les paramètres sont-ils sur-optimisés ?** | **Peu probable.** Les 729 combinaisons autour du réglage gagnent toutes de l'argent depuis 2020, sur MNQ comme sur NQ. PBO (probabilité de sur-ajustement, CSCV) entre 0,24 et 0,37 : modéré. |
| **Et avant 2020, période que personne n'a testée ?** | **Positif mais beaucoup plus faible.** NQ 2010-2019 : +158 R, profit factor 1,14. 2010, 2012 et 2013 sont négatives, avec un drawdown de 67 R et près de 4 ans (1 439 jours) sans nouveau plus haut. La stratégie bat toujours le hasard (aucun des 200 tirages n'atteint +158 R). |
| **Les coûts ?** | Le test « 1 point par fill » de la vidéo passe sur 2020+ (+178 à +185 R). **Il échoue avant 2020 (−231 R sur NQ)** : le stop ne faisait alors que 6 à 8 points, et un coût fixe en points y pèse 10 fois plus lourd en R. |
| **La sortie simple est-elle meilleure ?** | Sur 2020+, oui, comme dans la vidéo (+299 R contre +226 R sur MNQ). **Avant 2020, non** (+109 R contre +158 R sur NQ). La conclusion « plus simple, c'est mieux » dépend de la période. |
| **Ce que ça fait vivre** | La médiane des trades est une perte d'environ −0,5 R. Retirer les 5 % meilleurs trades rend le total négatif sur toutes les périodes. |

**Verdict.** La réplication est réussie, et l'effet de tendance intraday sur le Nasdaq est réel depuis 2020. En revanche, l'histoire longue (2010-2019) montre une stratégie nettement plus fragile que ne le laisse croire la période 2020-2026 : plusieurs années perdantes, très sensible aux coûts, et un drawdown trois fois plus profond.

Cette étude ne modifie pas le lock actif du book (`20261121`). C'est une réplication demandée, pas une sleeve candidate.
""")

code("""
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
while ROOT != ROOT.parent and not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "research" / "algovibes_viewer_trend_replication_20261209"))

import pandas as pd
from IPython.display import Markdown, display
from nb_helpers import *

style()
d = load()
print("Résultats calculés par run_replication.py, durée", d["meta"]["runtime_s"], "s")
""")

md("""
## 1. La stratégie

Bougies de 5 minutes sur le Nasdaq. On n'entre **à l'achat** que si les cinq conditions sont vraies en même temps ; la **vente** est le miroir.

| # | Condition (vidéo) | Traduction exacte dans ce notebook |
|---|---|---|
| 1 | Prix au-dessus d'une moyenne mobile qui monte | clôture > SMA **50** barres et SMA en hausse sur une barre *(longueur non donnée dans la vidéo)* |
| 2 | Cassure du plus haut des 8 dernières bougies | clôture > plus haut des 8 barres précédentes |
| 3 | Efficiency ratio > 0,4 | ER de Kaufman sur **10** barres *(longueur non donnée)* : déplacement net / chemin parcouru |
| 4 | Sortie de la bande de bruit sur 14 jours | bande de Zarattini, Aziz et Barbon (2024) : mouvement moyen \\|clôture / ouverture 9:30 − 1\\| à la même heure sur les 14 séances précédentes, autour de max(ouverture, clôture de la veille) |
| 5 | Entre 9:40 et 15:00 (New York) | bougie de signal clôturant entre 9:40 et 15:00 |

**Sortie.**
- Stop initial à 2 × la taille moyenne des bougies (moyenne haut − bas sur **14** barres, longueur non donnée). Cette distance définit **1 R**.
- Trailing stop à 3,5 × cette taille moyenne derrière le plus haut atteint (le plus bas pour un short).
- Sortie forcée à 15:55. Aucune position la nuit.

**Exécution.**
- Entrée à l'ouverture de la bougie suivant le signal, plus 1 tick de glissement.
- Stop exécuté au niveau du stop, ou à l'ouverture si le marché saute par-dessus, moins 1 tick.
- Commission de 1,25 USD par côté et par contrat (convention du repo).
- Une position à la fois.

Les résultats sont exprimés en **R** (gain net divisé par le risque initial du trade), comme dans la vidéo. Les choix faits là où la vidéo ne dit rien sont figés *avant* tout calcul dans `FROZEN_SPECIFICATION.json`. Ils ne sont jamais réajustés sur les résultats ; les heatmaps de la section 5 montrent ce qui se passe quand on les fait varier.
""")

md("""
## 2. Les données

- **MNQ** : Databento `MNQ.v.0` (contrat le plus échangé, non ajusté), en 1 minute, de mai 2019 au 19 novembre 2026. C'est le même type de donnée qu'Algovibes (« real Nasdaq futures from the exchange »).
- **NQ** : Databento `NQ.c.0` (contrat front calendaire), en 1 minute, de **juin 2010** au 20 mars 2026. Cette série permet le test d'avant 2020 que la vidéo réclame en conclusion. Limite : `c.0` ne contient pas les vendredis d'expiration, soit environ 4 jours par an.

Les indicateurs sont calculés sur les bougies de 5 minutes de toute la session Globex (un CFD de courtier est coté presque 24 h) et remis à zéro à chaque changement de contrat. Tous les changements tombent le soir, hors séance de New York, et ne touchent donc jamais un trade.
""")
code("""
d["data_coverage"].set_index("symbol")
""")

md("""
## 3. Réplication : retrouve-t-on la vidéo ?
""")
code("""
video_vs_us(d)
""")
code("""
fig = equity(d, "2020-01-01", None, title="R cumulés, 2020 → fin des données · réglage de la vidéo, net de coûts")
""")
code("""
fig = yearly_bars(d)
""")
md("""
**Lecture.**
- Les deux séries de futures reproduisent la vidéo : même ordre de grandeur de R, même taux de réussite, même drawdown et même série de pertes. Toutes les années 2020-2026 sont positives.
- **2026, période que l'auteur avait gardée hors de sa recherche** : +54 R sur MNQ jusqu'au 19 novembre (vidéo : +41 R). NQ s'arrête au 20 mars 2026 (+13 R sur 37 trades).
- **Écart principal : nous prenons environ 50 % de trades en plus** (1 528 contre 1 020). L'écart vient des réglages que la vidéo ne précise pas : on retombe vers 1 000 à 1 100 trades avec un efficiency ratio sur 20 barres, ou une bande de bruit élargie de 25 à 50 % (voir les heatmaps de la section 5). Le R total, lui, reste du même ordre dans tous ces cas.
""")
code("""
period_table(d)
""")

md("""
## 4. Le test que personne n'a fait : NQ de 2010 à 2019

La vidéo se termine ainsi : *« the years before 2020, that's the real out-of-sample test »*. Les données sont sur disque. Le réglage de la vidéo est appliqué tel quel, sans aucun réajustement.
""")
code("""
fig = equity(d, None, None, symbols=("NQ",), title="NQ · R cumulés, juin 2010 → mars 2026 · réglage de la vidéo", shade=True)
""")
code("""
fig = underwater(d, "NQ")
""")
md("""
**Lecture.**
- **Avant 2020, la stratégie gagne encore (+158 R, profit factor 1,14), mais elle n'a plus rien de la courbe régulière de 2020-2026.**
- 2010, 2012 et 2013 sont négatives (−14, −21 et −26 R).
- Le drawdown atteint 67 R, plus de trois fois le pire de 2020+.
- Il faut près de 4 ans (1 439 jours) pour retrouver un plus haut.
- L'essentiel du gain d'avant 2020 vient de 2014-2019, et surtout de 2018 (+58 R).
- Selon notre règle figée (R > 0 et profit factor > 1,1), le test hors échantillon est **réussi, mais de peu**. Et la section 6 montre que ce résultat ne tient pas à des coûts plus élevés.
""")

md("""
## 5. Attaques de la vidéo

### 5.1 Le hasard : direction tirée à pile ou face

Mêmes instants de signal, mêmes stops, mêmes sorties. Seule la direction (long ou short) est tirée au hasard, 200 fois.
""")
code("""
for sym, per in (("MNQ", "2020_plus"), ("NQ", "2020_plus"), ("NQ", "pre2020")):
    fig, p, med, best = random_hist(d, sym, per)
    display(Markdown(f"**{sym} · {PERIOD_LABELS[per]}** : part des tirages ≥ stratégie = **{p:.1%}**, médiane hasard {med:+.0f} R, meilleur tirage {best:+.0f} R"))
""")
md("""
**Lecture.**
- Comme dans la vidéo, **aucun tirage n'égale la stratégie**, sur aucune période.
- Depuis 2020, le hasard gagne déjà de l'argent (médiane +30 R sur MNQ, +94 R sur NQ) : couper les pertes à un stop fixe et laisser courir jusqu'à la clôture paie, sur un marché qui tend dans la journée.
- Avant 2020, le hasard perd (médiane −49 R sur NQ) et la stratégie gagne +158 R : là, c'est bien la **direction** qui crée le gain.
""")

md("""
### 5.2 Les paramètres : heatmaps

Chaque case est le R total net d'une combinaison ; tous les autres paramètres restent au réglage de la vidéo. Le **cadre noir** marque le réglage de la vidéo. Bleu = gain, rouge = perte, gris = proche de zéro. Chaque ligne de graphiques montre trois périodes : MNQ 2020+, NQ 2020+ et NQ 2010-2019.

#### Cassure (nombre de bougies) × seuil d'efficiency ratio
""")
code("""
fig = heatmap_panel(d, "breakout_x_er", "breakout", "er_min")
""")
md("#### Stop initial × trailing stop (en multiples de la taille moyenne des bougies ; `aucun` = stop initial puis sortie à 15:55)")
code("""
fig = heatmap_panel(d, "stop_x_trail", "stop_mult", "trail_mult")
""")
md("#### Longueur de la moyenne mobile × nombre de jours de la bande de bruit")
code("""
fig = heatmap_panel(d, "ma_x_noise_days", "ma_len", "noise_days")
""")
md("#### Largeur de la bande de bruit (0 = pas de filtre) × longueur de l'efficiency ratio")
code("""
fig = heatmap_panel(d, "noise_mult_x_er_len", "noise_mult", "er_len")
""")
md("#### Fenêtre horaire de signal : première × dernière clôture de bougie autorisée")
code("""
fig = heatmap_panel(d, "window_start_x_end", "first_signal_close", "last_signal_close")
""")
md("""
**Lecture des heatmaps.**
- **2020+** : tout est bleu. Aucune combinaison testée ne perd de l'argent, ni sur MNQ ni sur NQ.
- **Attention à la heatmap stop × trailing : la taille du stop définit 1 R.** Un stop plus serré rend 1 R plus petit et gonfle mécaniquement le total en R. Les colonnes (taille du stop) ne se comparent donc pas entre elles. Seules les lignes, c'est-à-dire le choix du trailing à stop égal, se comparent.
- **À stop égal (2×), en 2020+, moins on traîne le stop, mieux c'est** : sans trailing +299 R, trailing 6× +294 R, trailing 3,5× +226 R, trailing 2× +122 R (MNQ). **Avant 2020, c'est le trailing de la vidéo (3,5×) qui fait le mieux** (+158 R contre +109 R sans trailing, NQ).
- **Les 20 premières minutes comptent.** Commencer les signaux à 10:30 au lieu de 9:40 coupe environ 60 % du résultat (MNQ +90 R contre +226 R). Arrêter les signaux à midi au lieu de 15:00 coupe environ 30 %.
- **Avant 2020 (NQ), la bande de bruit devient indispensable** : sans elle (`noise_mult` = 0) et avec un ER court (5 ou 10 barres), la stratégie perd de l'argent (−78 R et −24 R).
- Le panneau MNQ avant 2020 ne couvre que mai à décembre 2019 : il n'est pas montré.
""")

md("""
### 5.3 Toutes les combinaisons à la fois

On teste d'abord la **grille d'Algovibes** (80 combinaisons) : cassure {6, 8, 10, 12} × ER {0,30 … 0,50} × trailing {aucun, 2,5, 3,5, 4,5}. Puis un **voisinage de 729 combinaisons** (3⁶) : cassure, ER, stop, trailing, moyenne mobile et jours de bande de bruit, chacun pris à 3 valeurs.
""")
code("""
fig, tab80 = grid_distribution(d, "grid80")
display(Markdown("**Grille de 80 combinaisons (vidéo : 80/80 positives, la pire à +120 R)**"))
display(tab80)
""")
code("""
fig, tab729 = grid_distribution(d, "grid729")
display(Markdown("**Voisinage de 729 combinaisons**"))
display(tab729)
pbo = d["meta"]["pbo"]
display(Markdown(
    f"**PBO (CSCV, 10 blocs, Sharpe des R mensuels, 729 combinaisons)** : MNQ 2020+ = {pbo['MNQ']['pbo']:.2f} · "
    f"NQ 2020+ = {pbo['NQ_2020_plus']['pbo']:.2f} · NQ 2010-2026 = {pbo['NQ']['pbo']:.2f}. "
    "Le PBO mesure la probabilité que la meilleure combinaison sur une moitié des données finisse sous la médiane sur l'autre moitié : "
    "0,5 = sélection au hasard, proche de 0 = sélection fiable."))
""")
md("""
**Lecture.**
- **2020+** : 100 % des combinaisons sont positives, sur les deux grilles et les deux instruments. Pire cas : +131 R sur MNQ, +140 R sur NQ.
- **NQ 2010-2019** : 100 % des combinaisons sont encore positives, mais avec une médiane deux fois plus basse et un profit factor nettement plus mince.
- **PBO de 0,24 à 0,37** : choisir « le meilleur réglage » apporte peu d'information. Le plateau est large et plat ; c'est l'effet lui-même qui gagne, pas un réglage chanceux.
""")

md("""
### 5.4 Les coûts
""")
code("""
fig = costs_chart(d)
""")
code("""
fig = risk_points_by_year(d)
""")
md("""
**Lecture.**
- **Depuis 2020, la stratégie résiste aux coûts**, comme dans la vidéo : avec 1 point par fill (environ 4 fois le coût de référence), MNQ fait encore +178 R et NQ +185 R.
- **Avant 2020, c'est l'inverse.** Le même point par fill rend NQ très négatif (−231 R), et 2 ticks suffisent à ramener le résultat à +37 R.
- La raison est mécanique. Le stop vaut 2 × la taille moyenne d'une bougie de 5 minutes. Avec le Nasdaq à 2 000-4 000 points (2010-2013), cela représentait environ 6 points. Avec le Nasdaq vers 20 000, c'est 60 à 90 points. Un coût fixe en points coûte donc environ 10 fois plus de R avant 2020.
- Le test de coûts de la vidéo est rassurant **parce que l'indice est haut aujourd'hui**, pas parce que la stratégie serait insensible aux coûts en général.
""")

md("""
### 5.5 La sortie « bête » : stop initial puis clôture à 15:55
""")
code("""
fig = exit_equity(d, "MNQ", "2020-01-01", None, title="MNQ 2020+ · trailing de la vidéo contre sortie simple")
fig = exit_equity(d, "NQ", None, "2019-12-31", title="NQ 2010-2019 · trailing de la vidéo contre sortie simple")
""")
code("""
ev = d["exit_variants"].copy()
ev["period"] = ev["period"].map(PERIOD_LABELS)
ev.set_index(["symbol", "period", "variant"])[["trades", "total_r", "pf", "win_rate", "max_dd_r", "losing_streak", "days_between_highs"]].round(2)
""")
md("""
**Lecture.**
- Sur 2020+, nous retrouvons exactement le constat de la vidéo : la sortie simple fait mieux (MNQ +299 R contre +226 R, NQ +298 R contre +234 R) avec un drawdown plus faible (16 R contre 20 R).
- **Sur 2010-2019, la sortie simple fait moins bien** (+109 R contre +158 R) et creuse un drawdown plus profond (83 R).
- « Garder jusqu'à la clôture » est donc le meilleur choix d'un marché qui a fortement tendu en séance pendant 2020-2026. Ce n'est pas une règle universelle.
""")

md("""
## 6. Ce que ça fait de la trader
""")
code("""
fig = r_distribution(d, "MNQ")
fig = concentration_chart(d)
""")
code("""
fig = underwater(d, "MNQ", "2020-01-01", None)
""")
code("""
c = d["concentration"].copy()
c["period"] = c["period"].map(PERIOD_LABELS)
c["top_share_removed"] = (100 * c["top_share_removed"]).map(lambda x: f"{x:g} %")
c.pivot_table(index=["symbol", "period"], columns="top_share_removed", values="total_r", sort=False).round(0)
""")
md("""
**Lecture.**
- C'est le point que la vidéo souligne, et nous le retrouvons à l'identique : environ **40 % de trades gagnants, une médiane d'environ −0,5 R**. Tout le profit vient d'une poignée de gros jours de tendance.
- Retirer les 2,5 % meilleurs trades (environ 35 trades en 7 ans) ramène 2020+ de +226 R à +10 R sur MNQ, et de +234 R à +43 R sur NQ. Retirer les 5 % meilleurs rend le total négatif (MNQ −128 R, NQ −85 R).
- Rater quelques journées de tendance par an, ou les couper trop tôt, suffit à effacer l'avantage. L'exécution doit être **automatique et sans exception**.
- Séries vécues :
  - 2020+ : jusqu'à 13 pertes d'affilée et 295 jours sans nouveau plus haut.
  - Avant 2020 : 19 pertes d'affilée et près de 4 ans sous l'eau.
""")

md("""
## 7. En dollars (MNQ)

Même règle que l'auteur : 200 USD risqués par trade, convertis en nombre **entier** de contrats MNQ (2 USD par point). Quand le stop dépasse 100 points, même un contrat risquerait plus de 200 USD : le trade n'est pas pris (environ 11 % des trades depuis 2020, surtout en 2025-2026).
""")
code("""
fig, t_usd = usd_equity(d)
y = t_usd.groupby("year").agg(trades=("r", "size"), contrats_moyens=("contracts_usd", "mean"), usd=("usd", "sum")).round(1)
y
""")
md("""
Environ 39 500 USD de 2020 à novembre 2026 avec 200 USD de risque par trade, soit l'ordre de grandeur des 31 000 USD de l'auteur sur 2020-2025.

Les R ne se convertissent pas exactement en dollars, pour deux raisons : le nombre de contrats est arrondi vers le bas (le risque réel est souvent inférieur à 200 USD), et la commission fixe pèse plus quand on trade 1 contrat.
""")

md("""
## 8. Écarts et limites

| Point | Impact |
|---|---|
| Longueur de la moyenne mobile, de l'ER et de la taille moyenne des bougies : non données dans la vidéo | choisies a priori (50 / 10 / 14) ; les heatmaps montrent que le résultat bouge peu |
| Définition exacte de la bande de bruit | reprise de l'article académique cité dans la vidéo ; une bande plus large rapproche le nombre de trades de celui de la vidéo |
| Plusieurs trades par jour autorisés, une position à la fois | explique une partie des 50 % de trades en plus |
| NQ `c.0` : pas de vendredis d'expiration, et NQ s'arrête au 20 mars 2026 | 2026 n'est lu en entier que sur MNQ |
| Stops simulés sur les bougies de 5 minutes | pas d'ambiguïté d'ordre stop/objectif, la stratégie n'a pas d'objectif ; le trailing est mis à jour à la clôture de chaque bougie |
| Coûts : 1 tick + 1,25 USD par côté | stress jusqu'à 2 points par fill en section 5.4 |
| Indices hors Nasdaq (S&P, Russell) | non refaits ici ; la vidéo montre déjà que la stratégie ne marche pas sur le Russell |

## 9. Conclusion

1. **La réplication est réussie** : sur futures, de 2020 à 2026, on retrouve les chiffres de la vidéo, et le résultat ne tient ni au hasard, ni à un réglage chanceux, ni aux coûts.
2. **Le test d'avant 2020 tempère fortement le récit.** L'effet existe encore sur NQ 2010-2019, mais :
   - il est trois fois plus faible en R par trade ;
   - il perd 3 années sur 10 ;
   - il disparaît dès que le coût dépasse 1 à 2 ticks par fill ;
   - le choix de sortie qui paraît le meilleur après 2020 ne l'est plus avant.
3. **Pour un compte réel**, l'avantage repose sur une poignée de jours de tendance par an. Il exige :
   - une exécution automatique, sans jamais sauter un signal ;
   - d'accepter des séries de 13 à 19 pertes ;
   - d'accepter des mois, voire des années, sans nouveau plus haut.

Aucune modification du book n'est proposée. Si l'on voulait aller plus loin, la suite logique serait une campagne séparée, avec spécification gelée, sur l'agrégation de cette stratégie aux sleeves MNQ existantes (corrélation, drawdown commun). Elle irait contre le gel de recherche du 21/11 et demande donc une décision explicite.

*Fichiers : `research/algovibes_viewer_trend_replication_20261209/` (`FROZEN_SPECIFICATION.json`, `strategy.py`, `run_replication.py`, `results/`).*
""")


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.parent.mkdir(exist_ok=True)
    nbf.write(nb, NB)
    client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}})
    client.execute()
    nbf.write(nb, NB_EXEC)
    print("written", NB, NB_EXEC)


if __name__ == "__main__":
    main()
