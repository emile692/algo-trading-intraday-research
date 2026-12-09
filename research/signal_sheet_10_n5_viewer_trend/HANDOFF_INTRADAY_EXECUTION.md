# N5 `mnq_viewer_trend`: handoff to `algo-trading-intraday-execution`

Decided 2026-12-09, active from the session of **2026-12-10** in lock `nine_sleeve_equal_contract_reference_20261210`. This note is everything the execution repo needs to implement N5 and prove parity with research. Nothing in the execution repo has been changed; the YAML below is a draft for `configs/strategies/mnq_viewer_trend.yaml`.

## 1. Authoritative sources

| What | Path (research repo) | sha256 |
|---|---|---|
| Frozen specification (the rules) | `strategy_registry/frozen_strategies/n5_mnq_viewer_trend_250.json` | `bcaeadfe21d88e3799c032d51c7c489cd701ff99d36b13749b43f4d9dc88ec07` |
| Reference engine (indicators, signals) | `research/signal_sheet_10_n5_viewer_trend/n5_core.py` | `928079170ed1a9948a60663d3e909c7f0d26c5629068454ab70af92f496746fc` |
| Reference execution and ledger builder | `research/signal_sheet_10_n5_viewer_trend/build_n5.py` | `9faaf54e9e8a5dfa60cd2dc4363068bc94647d3985d411523570a1ff2ec34bb9` |
| Trades (1 652 virtual, 1 562 executed) | `research/signal_sheet_10_n5_viewer_trend/trades.csv` | `95b9ca92b88f4ebdb5923837c64a347e907b56e0d7c3f48c22d21aa124629f0e` |
| Stop level after every 5-minute close (34 767 rows) | `research/signal_sheet_10_n5_viewer_trend/stop_path.csv` | `4b111274414cc684f64915fbf57702d8b6ec1fa1f2434c6febfaf7c791e994aa` |
| Daily PnL | `research/signal_sheet_10_n5_viewer_trend/daily_results.csv` | `901c6eac4953104bbcb82461e6ff5ccc7338f5be16d8fff65023642f88f1e49e` |
| Minute data (MNQ.v.0 **unadjusted**, 2019-05-05 → 2026-11-19) | `data/downloaded/MNQ_v_0_1m_20190501_20261120.parquet` | `722338453215a5844ac22543371edad9dcaf92477fc983aaa79def77cd9bc74c` |
| Locked book | `research/locked_nine_sleeve_portfolio_20261210/locked_nine_sleeve_config.json` | `fd3ab5bffa141f8a0db3f5043c60203cebd1a62f883553fed22c3ac0426c1d1c` |
| Netting rule | `strategy_registry/execution/netting_rule_20261210_r4.json` | in the lock manifest |
| Client sheet | `docs/signal_sheets/10_mnq_viewer_trend.md` | — |

If the spec and this note ever disagree, the spec wins.

## 2. Points that differ from the existing MNQ sleeves

1. **New family.** N5 is not an ORB and not a vote ensemble: it is one rule on **5-minute bars** with a **trailing stop**. It needs its own signal module (suggested family name `trend_trailing_5m`).
2. **Unadjusted prices.** The ledger is on actual traded prices of MNQ.v.0. N1–N3 parity runs on the back-adjusted file; N5 parity must run on the unadjusted file above. (The research book shifts N5 by the roll offset only to draw intraday paths; PnL is identical.)
3. **Indicators restart at every contract switch.** 5-minute bars are built per contract (a bar never mixes two contracts). SMA50, ER10, 8-bar extremes and the 14-bar average range start from empty history on the new contract. On the roll day, `prev_close := today's RTH open` for the noise band. A live implementation that keeps a continuous series across the roll will diverge from research for about a day.
4. **Noise band needs 14 sessions of history at the same time of day**, current session excluded, minimum 10 values. Warm-up: load at least 15 prior RTH sessions of 5-minute closes on the current contract (or sessions of the previous contract: σ is a ratio to the RTH open, so it carries across the roll; only `prev_close` is reset).
5. **Zero-contract virtual trades.** Size = `floor(250 / (R × 2))`. If 0, **send no order but run the trade virtually** (same stop path, same exit) and refuse new N5 signals until its virtual exit. 90 of 1 652 trades are virtual; in 2026 it is 41 of 171 (the Nasdaq is high, R is often > 125 points). Getting this wrong changes which later trades are taken.
6. **Trailing stop replaced every 5 minutes.** After each 5-minute close k (entry bar included): `candidate = floor_to_tick(highest high since entry − 3.5 × avg_range_k)` for a long (`ceil_to_tick(lowest low + 3.5 × avg_range_k)` for a short); `stop = max(stop, candidate)` (long) / `min(stop, candidate)` (short). The new level applies from the next 1-minute bar. Never loosen the stop.
7. **Stop execution.** Resting stop-market order at the broker. Research fill: long `min(minute open, stop) − 1 tick`; short `max(minute open, stop) + 1 tick`.
8. **Second independent stop on MNQ.** Like N1's stop/target, N5's stop is an independent resting order on the netted MNQ account: quantity = the effect of N5's exit on the capped MNQ net target (MNQ = N1 + N2 + N3 + N5), recomputed every minute; price replaced after each 5-minute close.
9. **Size.** No cap inside the sleeve. Observed: 1–3 contracts in 2026, up to 5 in 2025, 8 in 2023–2024, 16 in 2020, 25 in 2019. Peak net MNQ position of the whole book on the lock window: 8 contracts. The Topstep lot caps of r4 (Combine 5 lots = 50 MNQ; XFA 2 lots = 20 MNQ below 1 500 USD balance) apply to the net position with the existing reduce-never-cut policy.
10. **Time exit at 15:55** (open of the 15:55 1-minute bar), not 16:00 or 16:08 like the other MNQ sleeves. Early-close sessions without a 15:55 bar: close of the last RTH bar.
11. **One position at a time.** A new signal is accepted only on a 5-minute bar starting at or after the 5-minute bar that contains the previous exit minute.

## 3. Parity tests to write

- **Trades**: replay 2019-05-06 → 2026-11-19 on the unadjusted file and match `trades.csv` exactly on `signal_time, entry_time, direction, quantity, entry_price, exit_time, exit_price, exit_reason, net_pnl_usd`, virtual trades included (`executed = False`, `quantity = 0`).
- **Stop path**: match `stop_path.csv` (`trade_id, bar_close_time, stop_level`) row for row. This is the order-level check for the trailing stop.
- **Roll days**: include at least the four 2025 roll weeks in a focused test (indicator reset, `prev_close` reset).
- **Netting**: the research aggregator run on the lock window gives the same gross PnL as separate sleeves (`57 519 USD` for the nine-sleeve book, `research/locked_nine_sleeve_portfolio_20261210/netting_check.json`).

## 4. Draft `configs/strategies/mnq_viewer_trend.yaml`

```yaml
schema_version: 1
name: mnq_viewer_trend
strategy_id: mnq_viewer_trend_250
code: N5
enabled: true
instrument: MNQ
asset_class: futures
contract_type: micro_e_mini_nasdaq
timeframe: 5m
base_timeframe: 1m
direction: both
quantity: null
quantity_mode: dynamic_risk_usd

research:
  specification: strategy_registry/frozen_strategies/n5_mnq_viewer_trend_250.json
  specification_sha256: bcaeadfe21d88e3799c032d51c7c489cd701ff99d36b13749b43f4d9dc88ec07
  locked_book: research/locked_nine_sleeve_portfolio_20261210/locked_nine_sleeve_config.json
  locked_book_sha256: fd3ab5bffa141f8a0db3f5043c60203cebd1a62f883553fed22c3ac0426c1d1c
  signal_sheet: docs/signal_sheets/10_mnq_viewer_trend.md
  result_directory: research/signal_sheet_10_n5_viewer_trend
  result_files_sha256:
    n5_core.py: 928079170ed1a9948a60663d3e909c7f0d26c5629068454ab70af92f496746fc
    build_n5.py: 9faaf54e9e8a5dfa60cd2dc4363068bc94647d3985d411523570a1ff2ec34bb9
    trades.csv: 95b9ca92b88f4ebdb5923837c64a347e907b56e0d7c3f48c22d21aa124629f0e
    stop_path.csv: 4b111274414cc684f64915fbf57702d8b6ec1fa1f2434c6febfaf7c791e994aa
    daily_results.csv: 901c6eac4953104bbcb82461e6ff5ccc7338f5be16d8fff65023642f88f1e49e
  minute_data: data/downloaded/MNQ_v_0_1m_20190501_20261120.parquet   # unadjusted
  minute_data_sha256: 722338453215a5844ac22543371edad9dcaf92477fc983aaa79def77cd9bc74c
  replay_start: "2019-05-06"
  replay_end: "2026-11-19"

instrument_spec:
  tick_size: 0.25
  tick_value_usd: 0.50
  point_value_usd: 2.00
  currency: USD
  exchange_timezone: America/New_York

data:
  input_timeframe: 1m
  bar_timeframe: 5m
  bar_alignment: "[hh:m0, hh:m5) New York"
  bars_per_contract: true          # a 5-minute bar never mixes two contracts
  reset_indicators_on_contract_change: true
  session: full_globex
  rth_start: "09:30:00"
  rth_end: "16:00:00"
  required_columns: [open, high, low, close, instrument_id]

signal:
  family: trend_trailing_5m
  evaluated_at: bar_close
  first_signal_bar_close: "09:40:00"
  last_signal_bar_close: "15:00:00"
  sma: {length: 50, slope_bars: 1}
  efficiency_ratio: {length: 10, min_exclusive: 0.40}
  breakout: {lookback_bars: 8, current_bar_excluded: true}
  noise_band:
    lookback_sessions: 14
    min_sessions: 10
    multiplier: 1.0
    move: abs(close_same_time / rth_open - 1)
    upper: max(rth_open, prev_rth_close) * (1 + sigma)
    lower: min(rth_open, prev_rth_close) * (1 - sigma)
    prev_close_on_contract_change: rth_open
  long_if_all:
    - close > sma50 and sma50 > sma50[-1]
    - close > max(high[-8:-1])
    - er10 > 0.40
    - close > noise_upper
  short_if_all:
    - close < sma50 and sma50 < sma50[-1]
    - close < min(low[-8:-1])
    - er10 > 0.40
    - close < noise_lower
  missing_indicator: no_signal
  one_position_at_a_time: true      # virtual positions included
  entry_timing: open_of_next_5m_bar
  live_order_type: market

risk:
  sizing_mode: fixed_risk_usd_from_initial_stop
  risk_budget_usd: 250.00
  average_range: mean(high - low, 14 bars, current bar included)
  r_points: 2.0 * average_range
  contracts_formula: floor(risk_budget_usd / (r_points * point_value_usd))
  zero_contract_policy: virtual_trade   # no order; track the virtual stop path and exit; block new N5 signals
  max_contracts: null                    # instrument lot caps of netting_rule_20261210_r4 apply to the net position

exit:
  initial_stop:
    long: floor_to_tick(entry_fill - r_points)
    short: ceil_to_tick(entry_fill + r_points)
  trailing_stop:
    enabled: true
    update_at: each_5m_close_including_entry_bar
    long: stop = max(stop, floor_to_tick(highest_high_since_entry - 3.5 * average_range))
    short: stop = min(stop, ceil_to_tick(lowest_low_since_entry + 3.5 * average_range))
    applies_from: next_1m_bar
  stop_order_type: stop_market         # resting at the broker, price replaced after each 5-minute close
  stop_check_timeframe: 1m
  take_profit: none
  time_exit: "15:55:00"                # open of the 15:55 1-minute bar
  early_close_time_exit: close_of_last_rth_bar

execution:
  commission_per_side_usd: 1.25
  assumed_slippage_ticks: 1
  netting:
    rule: strategy_registry/execution/netting_rule_20261210_r4.json
    instrument_target: MNQ = N1 + N2 + N3 + N5
    n5_stop: independent_resting_order   # quantity = effect of N5's exit on the capped net target, recomputed every minute

parity:
  trades: research/signal_sheet_10_n5_viewer_trend/trades.csv
  stop_path: research/signal_sheet_10_n5_viewer_trend/stop_path.csv
  compare_fields: [signal_time, entry_time, direction, quantity, entry_price, exit_time, exit_price, exit_reason, net_pnl_usd]
```

## 5. Monitoring from 2026-12-10

Stop rule `strategy_registry/forward_monitoring/stop_rule_20261210.json`: N5 R0 alert below `−1 949,50 USD` over 126 sessions, R3 alert below `−1 361,03 USD` over 120 sessions, R2 shadow trigger on the drawdown curve (`−6 220,53 USD` at h = 250). Log virtual trades in the forward record too: they are part of the sleeve's state.
