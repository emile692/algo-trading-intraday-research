# Référence opérationnelle — neuf sleeves actives (avec N5)

Date de décision : **9 décembre 2026**. En vigueur à partir de la séance du **10 décembre 2026**. Statut : **LOCKED_ACTIVE_REFERENCE**. Identifiant : `nine_sleeve_equal_contract_reference_20261210`.

> **Ce qui change.** Les huit sleeves du lock du 21 novembre (`eight_sleeve_equal_contract_reference_20261121`) restent identiques : mêmes sources, mêmes données, mêmes seuils. **N5** (`mnq_viewer_trend`) s'ajoute, dimensionnée à 250 USD de risque par trade comme N1. Les codes sont renommés : N1–N5 pour MNQ, G1–G2 pour MGC, B1–B3 pour MBT. Les identifiants techniques et les noms de fichiers ne changent pas.
>
> **Réserves.** N5 entre **sans période de shadow**, par décision explicite. Ses paramètres ont été choisis par l'auteur de la stratégie sur 2020–2025 : la fenêtre de comparaison 2024–2026 est dans son échantillon, et les gains affichés sont optimistes. Son seul historique hors échantillon (NQ 2010–2019) est faible et sensible aux coûts. Fiche complète : [fiche 10](signal_sheets/10_mnq_viewer_trend.md).

## Sleeves verrouillées

| Code | Ancien code | Sleeve | Instrument | Copies | Définition exécutable |
|---|---|---|---|---:|---|
| N1 | S01 | `mnq_orb_vwap_atr` | MNQ | 1 (1 à 4 contrats, 250 USD de risque) | vote ATR de 18 modèles, seuils IS figés |
| N2 | S02 | `mnq_volatility_breakout` | MNQ | 1 | vote de 42 cellules |
| N3 | S03 | `mnq_compression_breakout` | MNQ | 1 | vote de 27 cellules |
| **N5** | — | `mnq_viewer_trend` | MNQ | 1 (`floor(250 / (R × 2))` contrats) | [spécification gelée](../strategy_registry/frozen_strategies/n5_mnq_viewer_trend_250.json) |
| G1 | S05 | `mgc_volatility_breakout` | MGC | 1 | vote de 9 cellules — `ACTIVE_UNDER_REVIEW` depuis le 15/11 |
| G2 | S06 | `mgc_gap_continuation` | MGC | 1 | vote de 9 cellules |
| B1 | S07 | `mbt_rolling_range_breakout` | MBT | 1 | vote de 6 cellules — `ACTIVE_UNDER_REVIEW` depuis le 15/11 |
| B2 | S08 | `mbt_trend_pullback_ma_structure` | MBT | 1 | vote de 9 cellules — `ACTIVE_UNDER_REVIEW` depuis le 15/11 |
| B3 | S09 | `mbt_volatility_breakout` | MBT | 1 | vote de 12 cellules — `ACTIVE_UNDER_REVIEW` depuis le 15/11 |
| N4 | S04 | `mnq_atr_trend_flip` | MNQ | **0** | **SHADOW_FORWARD_ONLY** |

## Chiffres de référence (2024-01-02 → 2026-03-19, 572 séances)

| | Book 8 (21/11) | Book 9 (10/12) |
|---|---:|---:|
| PnL net | 31 639 USD | 46 952 USD |
| Sharpe quotidien | 1,78 | 2,10 |
| Drawdown clôture / intraday | −5 458 / −6 089 USD | −5 462 / −5 972 USD |
| Topstep 50K, PASS à 60 jours (mêmes chemins) | 45,3 % | 49,9 % |
| Topstep 50K, MLL à 60 jours (mêmes chemins) | 45,9 % | 47,4 % |
| Topstep 50K, PASS à 35 jours (mêmes chemins) | 30,7 % | 42,1 % |

Sur ses propres séances, le book à 9 donne `50,7 %` de PASS à 60 jours. Le script reproduit d'abord au centime le lock du 21 novembre et son PASS publié. Détail : [Book, section 9](signal_sheets/BOOK.md).

## Exécution et protections

- **Netting** : MNQ = N1 + N2 + N3 + N5, MGC = G1 + G2, MBT = B1 + B2 + B3 ([règle r4](../strategy_registry/execution/netting_rule_20261210_r4.json)). La logique de r3 est inchangée. Le stop de N5 est un ordre indépendant, comme celui de N1 ; son prix est remplacé après chaque clôture 5 minutes.
- **Stop catastrophe** : inchangé, k = 3 × ATR14(J−1) sur la position nette ; jamais déclenché sur 2019–2026 avec N5 ([règle](../strategy_registry/execution/catastrophe_stop_20261210.json)).
- **Règle d'arrêt** : inchangée pour les huit sleeves ; seuils ajoutés pour N5 (R0 −1 949,50, R3 −1 361,03, R2 −6 220,53 USD à 250 séances) et pour le book à 9 ([règle](../strategy_registry/forward_monitoring/stop_rule_20261210.json)). Le suivi de N5 commence le 10 décembre 2026.

## Sources canoniques

- Configuration verrouillée : [`locked_nine_sleeve_config.json`](../research/locked_nine_sleeve_portfolio_20261210/locked_nine_sleeve_config.json), manifeste : [`lock_manifest.json`](../research/locked_nine_sleeve_portfolio_20261210/lock_manifest.json)
- PnL quotidien : [`daily_pnl.csv`](../research/locked_nine_sleeve_portfolio_20261210/daily_pnl.csv)
- Scripts : [`relock_nine_sleeves_20261210.py`](../research/locked_nine_sleeve_portfolio_20261210/relock_nine_sleeves_20261210.py), [`write_governance_20261210.py`](../research/locked_nine_sleeve_portfolio_20261210/write_governance_20261210.py)
- Ledger de référence de N5 : [`research/signal_sheet_10_n5_viewer_trend/`](../research/signal_sheet_10_n5_viewer_trend/)
- Transmission à l'exécution : [`HANDOFF_INTRADAY_EXECUTION.md`](../research/signal_sheet_10_n5_viewer_trend/HANDOFF_INTRADAY_EXECUTION.md)
- Référence remplacée, conservée intacte : [huit sleeves du 21 novembre](ACTIVE_EIGHT_SLEEVES.md) ([`SUPERSEDED.md`](../research/locked_eight_sleeve_portfolio_20261121/SUPERSEDED.md))
- Tests : [`test_locked_nine_sleeve_portfolio_20261210.py`](../tests/test_locked_nine_sleeve_portfolio_20261210.py)

## Gouvernance

- Aucun retuning de N5 : toute modification est une nouvelle spécification versionnée.
- Le premier test réellement prospectif de N5 commence le 10 décembre 2026. Les séances jusqu'au 19 novembre 2026 ont été lues lors de la réplication.
- Toute future promotion doit être versionnée et ne doit écraser aucune référence antérieure.
