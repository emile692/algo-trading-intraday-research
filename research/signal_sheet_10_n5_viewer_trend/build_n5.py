"""N5 — MNQ viewer intraday trend, frozen executable reference (lock 20261210).

Signals: n5_core.py (frozen copy of research/algovibes_viewer_trend_replication_20261209/strategy.py), central
parameters of the video, 5-minute bars of the full Globex session, indicators reset at each contract switch.

Execution added at freeze time (2026-12-09), so that the ledger is what a broker would fill:
- entry at the open of the 5-minute bar following the signal bar (= open of its first 1-minute bar) + 1 tick;
- size = floor(250 USD / (R points x 2 USD)), R = 2 x average 5-minute range of the signal bar (rule of N1 / S01);
  quantity 0 = no order, but the sleeve keeps its virtual trade (one virtual position at a time);
- initial stop = entry -/+ R, rounded to the tick away from the price (floor for a long, ceil for a short);
- trailing level, recomputed at each 5-minute close from the highest high (lowest low) since entry and the current
  average range: HH - 3.5 x range, rounded the same way; the stop only moves in the trade's favour and the new
  level applies from the next 1-minute bar;
- the stop is a resting order checked on every 1-minute bar: fill = level, or the minute open if it gaps through,
  - 1 tick;
- flat at the open of the 15:55 1-minute bar (close of the last RTH bar on half days) - 1 tick;
- costs 1.25 USD per side per contract.

Outputs (this folder): trades.csv, stop_path.csv, daily_results.csv, summary.json.
Command: python research/signal_sheet_10_n5_viewer_trend/build_n5.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import n5_core as S  # noqa: E402

SLEEVE = "mnq_viewer_trend"
CODE = "N5"
BUDGET_USD = 250.0
TICK = 0.25
POINT_VALUE = 2.0
COMMISSION = 1.25
SLIP = 1 * TICK
DATA = S.DATA_FILES["MNQ"]
PERIODS = {
    "full": ("2019-05-06", "2026-11-19"),
    "author_search_2020_2025": ("2020-01-01", "2025-12-31"),
    "pre2020": ("2019-05-06", "2019-12-31"),
    "author_holdout_2026": ("2026-01-01", "2026-11-19"),
    "lock_window_2024_2026_03": ("2024-01-02", "2026-03-19"),
    "history_to_lock_cut": ("2019-05-06", "2026-03-19"),
    "after_lock_cut": ("2026-03-20", "2026-11-19"),
}


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def floor_tick(x: float) -> float:
    return math.floor(round(x / TICK, 9)) * TICK


def ceil_tick(x: float) -> float:
    return math.ceil(round(x / TICK, 9)) * TICK


def load_1m() -> pd.DataFrame:
    raw = pd.read_parquet(DATA, columns=["open", "high", "low", "close", "instrument_id"])
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    raw.index = raw.index.tz_convert("America/New_York")
    return raw


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = S.CENTRAL
    ind = S.Indicators("MNQ")
    b = ind.bars
    sig = S.signals(ind, p)
    atr = ind.atr(p.atr_len)
    flat_row, flat_open = ind.flat_row(p.flat_time)
    o5, h5, l5, c5 = ind.arrays()
    ts5 = b["ts"]
    seg5 = b["seg"].to_numpy()

    m1 = load_1m()
    t1 = m1.index
    o1, h1, l1, c1 = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
    id1 = m1["instrument_id"].to_numpy()
    start1 = t1.searchsorted(ts5)  # first 1-minute bar of each 5-minute bar
    end1 = np.append(start1[1:], len(t1))
    end1 = np.minimum(end1, t1.searchsorted(ts5 + pd.Timedelta(minutes=5)))

    trades, path = [], []
    next_allowed = -1
    for s in np.flatnonzero(sig != 0):
        if s < next_allowed:
            continue
        d = int(sig[s])
        e, f = s + 1, int(flat_row[s])
        if f < 0 or e > f or (flat_open[s] and e >= f):
            continue
        a0 = atr[s]
        if not np.isfinite(a0) or a0 <= 0:
            continue
        R = p.stop_mult * a0
        n = int(math.floor(BUDGET_USD / (R * POINT_VALUE)))
        raw_entry = o5[e]
        entry = raw_entry + d * SLIP
        stop = floor_tick(entry - R) if d > 0 else ceil_tick(entry + R)
        stop0 = stop
        last5 = f - 1 if flat_open[s] else f
        best = -np.inf
        exit_price = exit_time = raw_exit = None
        reason = "eod"
        for k in range(e, last5 + 1):
            # 1-minute checks inside 5-minute bar k, against the level known at the start of the bar
            for j in range(start1[k], end1[k]):
                if d > 0 and l1[j] <= stop:
                    raw_exit, exit_time = min(o1[j], stop), t1[j]
                elif d < 0 and h1[j] >= stop:
                    raw_exit, exit_time = max(o1[j], stop), t1[j]
                else:
                    continue
                reason = "stop" if stop == stop0 else "trail"
                break
            if exit_time is not None:
                break
            # 5-minute close: update the trailing level (applies from the next bar)
            best = max(best, h5[k]) if d > 0 else max(best, -l5[k])
            if p.trail_mult is not None and np.isfinite(atr[k]):
                if d > 0:
                    cand = floor_tick(best - p.trail_mult * atr[k])
                    stop = max(stop, cand)
                else:
                    cand = ceil_tick(-best + p.trail_mult * atr[k])
                    stop = min(stop, cand)
            path.append({"trade_id": len(trades) + 1, "bar_close_time": (ts5.iloc[k] + pd.Timedelta(minutes=5)).isoformat(),
                         "stop_level": stop})
        if exit_time is None:
            if flat_open[s]:
                raw_exit, exit_time = o5[f], ts5.iloc[f]
            else:
                raw_exit, exit_time = c5[f], ts5.iloc[f] + pd.Timedelta(minutes=4)
        exit_price = raw_exit - d * SLIP
        pts = d * (exit_price - entry)
        q = n
        trades.append({
            "trade_id": len(trades) + 1, "sleeve": SLEEVE, "code": CODE,
            "session_date": b["date"].iloc[e].strftime("%Y-%m-%d"),
            "direction": "long" if d > 0 else "short", "position": d, "quantity": q,
            "signal_time": (ts5.iloc[s] + pd.Timedelta(minutes=5)).isoformat(),
            "entry_time": ts5.iloc[e].isoformat(), "exit_time": pd.Timestamp(exit_time).isoformat(),
            "raw_entry_price": raw_entry, "entry_price": entry,
            "r_points": R, "avg_range_5m": a0, "initial_stop_price": stop0, "final_stop_price": stop,
            "raw_exit_price": raw_exit, "exit_price": exit_price, "exit_reason": reason,
            "risk_usd": q * abs(entry - stop0) * POINT_VALUE,
            "gross_pnl_usd": q * d * (raw_exit - raw_entry) * POINT_VALUE,
            "slippage_usd": q * 2 * SLIP * POINT_VALUE, "commissions_usd": q * 2 * COMMISSION,
            "net_pnl_usd": q * (pts * POINT_VALUE - 2 * COMMISSION),
            "points_per_contract": pts, "r_multiple": (pts - 2 * COMMISSION / POINT_VALUE) / R,
            "instrument_id": int(b["instrument_id"].iloc[e]),
            "holding_minutes": (pd.Timestamp(exit_time) - ts5.iloc[e]).total_seconds() / 60.0,
            "executed": q > 0,
        })
        next_allowed = _row_of(ts5, exit_time)
    return pd.DataFrame(trades), pd.DataFrame(path)


def _row_of(ts5: pd.Series, t) -> int:
    """5-minute row containing minute t (signals on that row's close may open the next trade)."""
    return int(ts5.searchsorted(pd.Timestamp(t).floor("5min"), side="left"))


def daily(trades: pd.DataFrame) -> pd.DataFrame:
    ind = S.Indicators("MNQ")
    b = ind.bars
    cal = pd.DatetimeIndex(sorted(b.loc[b["rth"], "date"].unique()))
    cal = cal[(cal >= PERIODS["full"][0]) & (cal <= PERIODS["full"][1])]
    ex = trades[trades["executed"]]
    g = ex.groupby(pd.to_datetime(ex["session_date"]))
    out = pd.DataFrame({"session_date": cal})
    out["daily_pnl_usd"] = g["net_pnl_usd"].sum().reindex(cal).fillna(0.0).to_numpy()
    out["trade_count"] = g.size().reindex(cal).fillna(0).astype(int).to_numpy()
    out["virtual_r"] = trades.groupby(pd.to_datetime(trades["session_date"]))["r_multiple"].sum().reindex(cal).fillna(0.0).to_numpy()
    return out


def metrics(dly: pd.DataFrame, trades: pd.DataFrame, a: str, b: str) -> dict:
    x = dly[(dly["session_date"] >= a) & (dly["session_date"] <= b)]
    t = trades[(trades["session_date"] >= a) & (trades["session_date"] <= b)]
    ex = t[t["executed"]]
    pnl = x["daily_pnl_usd"]
    eq = pnl.cumsum()
    p = ex["net_pnl_usd"]
    r = t["r_multiple"]
    return {
        "start": a, "end": b, "sessions": int(len(x)), "virtual_trades": int(len(t)), "executed_trades": int(len(ex)),
        "skipped_zero_contract": int((~t["executed"]).sum()), "net_pnl_usd": float(pnl.sum()),
        "sharpe_daily_usd": float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252)) if pnl.std() > 0 else None,
        "max_drawdown_usd": float((eq - eq.cummax()).min()), "worst_day_usd": float(pnl.min()),
        "profit_factor": float(p[p > 0].sum() / -p[p <= 0].sum()) if (p <= 0).any() else None,
        "win_rate_pct": float((p > 0).mean() * 100) if len(p) else None,
        "mean_contracts": float(ex["quantity"].mean()) if len(ex) else None,
        "max_contracts": int(ex["quantity"].max()) if len(ex) else 0,
        "total_r_virtual": float(r.sum()), "win_rate_r_pct": float((r > 0).mean() * 100) if len(r) else None,
    }


def main() -> None:
    trades, path = build()
    trades.to_csv(HERE / "trades.csv", index=False)
    path.to_csv(HERE / "stop_path.csv", index=False)
    dly = daily(trades)
    dly.to_csv(HERE / "daily_results.csv", index=False)
    summary = {
        "sleeve": SLEEVE, "code": CODE, "built": "2026-12-09",
        "inputs": {"minute_data": S.DATA_FILES["MNQ"].relative_to(ROOT).as_posix(), "minute_data_sha256": sha256(DATA),
                   "n5_core.py": sha256(HERE / "n5_core.py"), "build_n5.py": sha256(Path(__file__))},
        "outputs": {k: sha256(HERE / k) for k in ("trades.csv", "stop_path.csv", "daily_results.csv")},
        "metrics": {k: metrics(dly, trades, a, b) for k, (a, b) in PERIODS.items()},
        "contracts_by_year": trades[trades["executed"]].groupby(trades["session_date"].str[:4])["quantity"].describe().round(2).to_dict("index"),
        "exit_reasons": trades["exit_reason"].value_counts().to_dict(),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=1, default=float))


if __name__ == "__main__":
    main()
