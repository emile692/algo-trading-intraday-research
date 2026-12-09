"""Lock nine_sleeve_equal_contract_reference_20261210: the 2026-11-21 book + N5 (mnq_viewer_trend, 250 USD risk).

User decision of 2026-12-09 ("il faut que tu figes cette strat, on va l'intégrer dès demain au book"; sizing at
250 USD like N1).  Nothing of the eight existing sleeves changes.  Before writing anything the script reproduces
the 2026-11-21 lock exactly (daily PnL, risk metrics, Topstep PASS on the published paths), then adds N5:

- N5 executed trades from research/signal_sheet_10_n5_viewer_trend/trades.csv (unadjusted prices), shifted by the
  roll offset of their contract onto the back-adjusted MNQ v.0 file used by the book's intraday paths;
- book on the union calendar 2024-01-02 -> 2026-03-19 (572 sessions), Topstep 50K bootstrap (same harness, seed,
  paths: once on the 2026-11-21 sampler for a like-for-like comparison, once on the new book's own sampler);
- netting check (aggregator, MNQ = N1 + N2 + N3 + N5) and catastrophe-stop check (k = 1.5 / 2 / 3);
- stop-rule thresholds of N5 and of the nine-sleeve book (same rules as stop_rule_20261121).

Command: python research/locked_nine_sleeve_portfolio_20261210/relock_nine_sleeves_20261210.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
PREV = REPO / "research" / "locked_eight_sleeve_portfolio_20261121"
N5_DIR = REPO / "research" / "signal_sheet_10_n5_viewer_trend"
SPEC = REPO / "strategy_registry" / "frozen_strategies" / "n5_mnq_viewer_trend_250.json"
MNQ_RAW = REPO / "data" / "downloaded" / "MNQ_v_0_1m_20190501_20261120.parquet"
PORTFOLIO_ID = "nine_sleeve_equal_contract_reference_20261210"
SUPERSEDED_ID = "eight_sleeve_equal_contract_reference_20261121"
DECISION_DATE = "2026-12-09"
EFFECTIVE_DATE = "2026-12-10"
AUTH = ("explicit user decision of 2026-12-09: 'il faut que tu figes cette strat, on va l'intégrer dès demain si possible au book' "
        "(strategy of the Algovibes video, sized like N1 at 250 USD: 'relance avec 250 USD'); integrated without a shadow period")
N5 = "mnq_viewer_trend"
ET = "America/New_York"
SEED_STOP_N5 = 20261120 + 5 + 1000  # dedicated stream for the new series (the 2026-11-21 draws are not replayed)

CODES = {  # user naming of 2026-12-09
    "mnq_orb_vwap_atr": ("N1", "S01"), "mnq_volatility_breakout": ("N2", "S02"), "mnq_compression_breakout": ("N3", "S03"),
    "mnq_atr_trend_flip": ("N4", "S04"), N5: ("N5", "-"),
    "mgc_volatility_breakout": ("G1", "S05"), "mgc_gap_continuation": ("G2", "S06"),
    "mbt_rolling_range_breakout": ("B1", "S07"), "mbt_trend_pullback_ma_structure": ("B2", "S08"),
    "mbt_volatility_breakout": ("B3", "S09"),
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


LK = _load("relock_20261121_for_20261210", PREV / "relock_eight_sleeves_20261121.py")
R, T, E = LK.R, LK.T, LK.E
SLEEVES8 = list(LK.SLEEVES)
SLEEVES9 = SLEEVES8[:3] + [N5] + SLEEVES8[3:]
WINDOW = LK.WINDOW


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO).as_posix()


# ------------------------------------------------------------------------------------------- N5 ledger on the book prices
PRICE_COLS = ("raw_entry_price", "entry_price", "raw_exit_price", "exit_price", "initial_stop_price", "final_stop_price")


def n5_ledger() -> pd.DataFrame:
    """Executed N5 trades (unadjusted prices) plus the roll offset of their contract onto the back-adjusted v.0 file."""
    t = pd.read_csv(N5_DIR / "trades.csv")
    t = t[t["executed"]].copy()
    raw = pd.read_parquet(MNQ_RAW, columns=["close"])
    adj = pd.read_parquet(LK.MNQ_V0, columns=["close"])
    raw, adj = (x[~x.index.duplicated(keep="last")] for x in (raw, adj))
    offset = (adj["close"] - raw["close"].reindex(adj.index)).dropna()
    entry = pd.to_datetime(t["entry_time"], utc=True)
    t["roll_offset"] = offset.reindex(offset.index.union(entry)).ffill().reindex(entry).to_numpy()
    t["entry_ts_utc"] = entry
    t["exit_ts_utc"] = pd.to_datetime(t["exit_time"], utc=True)
    t["signed_quantity"] = t["position"] * t["quantity"]
    t["fees"] = t["commissions_usd"]
    return t


def n5_adjusted(t: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """N5 trades of [start, end] with every price shifted onto the back-adjusted file (PnL unchanged)."""
    d = pd.to_datetime(t["session_date"])
    w = t[(d >= start) & (d <= end)].copy()
    if w["roll_offset"].isna().any():
        raise RuntimeError("N5 trade without a roll offset")
    for c in PRICE_COLS:
        w[c] = w[c] + w["roll_offset"]
    return w


# ------------------------------------------------------------------------------------------- aggregator (netting, catastrophe)
def aggregator_run(n5: pd.DataFrame, start: str, end: str) -> dict[str, Any]:
    """The netting study's aggregator on [start, end]: 2026-11-21 inputs (v.0) + N5 as a ninth active sleeve on MNQ."""
    rs = _load(f"netting_run_study_20261210_{start}", LK.NETTING / "run_study.py")
    spec = rs.load_spec()
    for sleeve, sid in LK.NETTING_IDS.items():
        spec["sleeves"][sid] = dict(spec["sleeves"][sid], trades=f"research/{LK.DIRS[sleeve]}/trades.csv")
    spec["instruments"]["MNQ"] = dict(spec["instruments"]["MNQ"], bars_1m=LK.MNQ_V0.relative_to(REPO).as_posix())
    trades8 = rs.load_trades(spec)
    trades8 = trades8[(trades8.session_date >= rs.d(start)) & (trades8.session_date <= rs.d(end))]
    w = n5_adjusted(n5, start, end)
    pv, tick = 2.0, 0.25
    e, x = w["entry_ts_utc"].dt.tz_convert(ET), w["exit_ts_utc"].dt.tz_convert(ET)
    d, q = w["position"].to_numpy(), w["quantity"].to_numpy().astype(int)
    rows = pd.DataFrame({
        "sleeve": "N5", "s_idx": len(rs.SLEEVES), "instrument": "MNQ", "i_idx": 0,
        "session_date": pd.to_datetime(w["session_date"]).dt.date.to_numpy(),
        "m_entry": (e.dt.hour * 60 + e.dt.minute - rs.GRID_START_MIN).to_numpy(),
        "m_exit": (x.dt.hour * 60 + x.dt.minute - rs.GRID_START_MIN).to_numpy(),
        "direction": d, "qty_native": q, "raw_entry": w["raw_entry_price"].to_numpy(), "raw_exit": w["raw_exit_price"].to_numpy(),
        "entry_kind": rs.KIND_OPEN,
        "exit_kind": np.where(w["exit_reason"].isin(["stop", "trail"]), rs.KIND_INTRABAR, rs.KIND_OPEN),
        "gross_native": d * (w["raw_exit_price"].to_numpy() - w["raw_entry_price"].to_numpy()) * pv * q,
        "cost_native": w["commissions_usd"].to_numpy() + 2 * tick * pv * q,
        "net_native": w["net_pnl_usd"].to_numpy(), "net_per_contract": w["net_pnl_usd"].to_numpy() / q,
        "native_entry_fill": w["entry_price"].to_numpy(), "native_exit_fill": w["exit_price"].to_numpy(),
    })
    if not np.allclose(rows.gross_native - rows.cost_native, rows.net_native, atol=1e-6):
        raise RuntimeError("N5: gross - cost != net")
    if (rows.m_entry < 0).any() or (rows.m_exit >= rs.GRID_MINUTES).any():
        raise RuntimeError("N5 trade outside the 08:30-16:08 grid")
    trades = pd.concat([trades8, rows], ignore_index=True)
    si = np.append(rs.SLEEVE_INSTRUMENT, 0)
    sizes = np.where(trades.sleeve.isin(["S01", "N5"]), trades.qty_native, 1).astype(int)
    dates = rs.union_sessions(rs.load_calendars(spec)[0], rs.d(start), rs.d(end))
    import pyarrow.parquet as pq
    stop = pd.Timestamp(end, tz=ET) + pd.Timedelta(days=1)
    bars = {}
    for name in rs.INSTRUMENTS:
        path = REPO / spec["instruments"][name]["bars_1m"]
        col = next(c for c in ("timestamp", "ts_event") if c in pq.read_schema(path).names)
        tz = str(pq.read_schema(path).field(col).type.tz)
        b = pd.read_parquet(path, columns=["open", "high", "low", "close"], filters=[(col, "<", stop.tz_convert(tz))])
        b.index = b.index.tz_convert("UTC")
        bars[name] = b[~b.index.duplicated(keep="last")].sort_index()
    cube = rs.BarCube(bars, dates)
    events = rs.build_events(trades, sizes)
    specs = rs.instrument_specs(spec, 10)
    from src.portfolio.aggregator import RiskLimits, simulate_session
    res = [simulate_session(cube.session(x), events.get(x, rs.EMPTY_EVENTS), si, specs, RiskLimits(), keep_paths=True) for x in dates]
    if abs(float(trades["gross_native"].sum()) - float(sum(r.gross for r in res))) > 1e-6:
        raise RuntimeError("netting reconciliation failed (gross)")
    return {"rs": rs, "trades": trades, "dates": dates, "cube": cube, "specs": specs, "res": res}


def peak_mnq(res) -> int:
    peak = 0
    for r in res:
        p = 0
        for f in sorted((f for f in r.fills if f["instrument"] == 0), key=lambda f: f["minute"]):
            p += int(f["delta"])
            peak = max(peak, abs(p))
    return peak


def netting_check(n5: pd.DataFrame, daily9: pd.DataFrame) -> dict[str, Any]:
    run = aggregator_run(n5, *WINDOW)
    trades, res = run["trades"], run["res"]
    if len(run["dates"]) != len(daily9) or abs(float(trades["net_native"].sum()) - float(daily9[SLEEVES9].sum().sum())) > 1e-6:
        raise RuntimeError("netting trade ledger differs from the lock daily PnL")
    by = trades.groupby("sleeve")["net_native"].sum()
    return {"window": list(WINDOW), "sessions": len(run["dates"]),
            "separate_net_usd": float(trades["net_native"].sum()), "netted_net_usd": float(sum(r.final for r in res)),
            "gross_usd": float(sum(r.gross for r in res)), "separate_costs_usd": float(trades["cost_native"].sum()),
            "netted_costs_usd": float(sum(r.costs for r in res)), "peak_lots_uncapped": max(r.peak_units for r in res) / 10.0,
            "peak_mnq_net_contracts_uncapped": peak_mnq(res), "n5_separate_net_usd": float(by.get("N5", 0.0)),
            "engine": "src/portfolio/aggregator.py (unchanged); MNQ = N1 + N2 + N3 + N5 on MNQ v.0 back-adjusted; N5 prices shifted by the roll offset"}


def catastrophe_check(n5: pd.DataFrame) -> dict[str, Any]:
    """Same replay as research/locked_eight_sleeve_portfolio_20261121/catastrophe_stop_check_v0.py, with N5 in the book."""
    cat = _load("cat_check_20261121_for_20261210", PREV / "catastrophe_stop_check_v0.py")
    P10 = cat.P10
    run = aggregator_run(n5, *P10.WINDOW)
    dates, cube, specs, res = run["dates"], run["cube"], run["specs"], run["res"]
    atrs = {"MNQ": cat.mnq_atr_j1(), "MGC": P10.atr_j1("MGC"), "MBT": P10.atr_j1("MBT")}
    summary, triggers = [], []
    for k in P10.KS:
        for x, r in zip(dates, res):
            for i, n in enumerate(P10.NAMES):
                a = float(atrs[n].get(pd.Timestamp(x), np.nan))
                rec = P10.replay(r, cube.session(x), i, a, k, specs)
                if rec:
                    triggers.append({"k": k, "date": str(x), "instrument": n, "atr_j1": a, **rec,
                                     "pnl_evite": rec["stopped_pnl"] - rec["actual_pnl"]})
        row = {"k": k, "sessions": len(dates)}
        for n in P10.NAMES:
            sel = [t for t in triggers if t["k"] == k and t["instrument"] == n]
            row[f"triggers_{n}"] = len(sel)
            row[f"pnl_evite_{n}"] = float(sum(t["pnl_evite"] for t in sel))
        summary.append(row)
    prev = json.loads((PREV / "catastrophe_stop_check_v0.json").read_text(encoding="utf-8"))
    return {"book": f"{PORTFOLIO_ID} (MNQ v.0 back-adjusted, N5 added)", "window": list(P10.WINDOW), "sessions": len(dates),
            "net_usd": float(sum(r.final for r in res)), "summary": summary,
            "eight_sleeve_20261121_summary": prev["summary"], "triggers": triggers}


# ------------------------------------------------------------------------------------------- stop-rule thresholds
def stop_thresholds() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """N5 and Book 9 with the method of stop_rule_thresholds_v0.py (stationary bootstrap, block 20, 10 000 paths), on
    a dedicated seed; the eight sleeves and Book 8 keep their registered 2026-11-21 values."""
    SR = _load("stop_rule_v0_for_20261210", PREV / "stop_rule_thresholds_v0.py")
    P5 = SR.P5
    hist = SR.histories(v0=True)
    n5d = pd.read_csv(N5_DIR / "daily_results.csv", parse_dates=["session_date"]).set_index("session_date")["daily_pnl_usd"].astype(float)
    mnq_cal = hist["S02"].index
    extra = n5d[(n5d != 0) & (n5d.index >= mnq_cal.min()) & (n5d.index <= mnq_cal.max()) & ~n5d.index.isin(mnq_cal)]
    if len(extra):
        raise RuntimeError(f"N5 PnL on {len(extra)} sessions outside the MNQ calendar")
    n5h = n5d.reindex(mnq_cal).fillna(0.0)
    b8 = hist["Book 8"]
    if (n5d[(n5d != 0) & (n5d.index >= b8.index.min()) & (n5d.index <= b8.index.max())].index.difference(b8.index)).size:
        raise RuntimeError("N5 PnL outside the Book 8 calendar")
    series = {"N5": n5h, "Book 9": b8 + n5d.reindex(b8.index).fillna(0.0)}
    rng = np.random.default_rng(SEED_STOP_N5)
    rows, curves = [], {"h": np.arange(1, P5.LEN + 1)}
    for name, s in series.items():
        x = s.to_numpy(float)
        ref = x[SR.stationary_indices(len(x), P5.N_REF, P5.BLOCK, rng, length=P5.LEN)]
        dd = P5.running_maxdd(ref)
        p01 = np.percentile(dd, 1, axis=0)
        roll = s.rolling(126).sum().dropna()
        rows.append({"series": name, "sleeve": N5 if name == "N5" else "book_9",
                     "source": f"computed for the 20261210 lock (seed {SEED_STOP_N5})",
                     "R0_126_usd": float(roll.min()) if name == "N5" else None,
                     "R2_dd_p01_250_usd": round(float(p01[249]), 2),
                     "R3_pnl120_p05_usd": round(float(np.percentile(np.cumsum(ref, axis=1)[:, 119], 5)), 2),
                     "history": [str(s.index.min().date()), str(s.index.max().date()), int(len(s))]})
        curves[name] = np.round(p01, 2)
    prev_rows = pd.read_csv(PREV / "stop_rule_thresholds_v0.csv")
    table = pd.concat([prev_rows, pd.DataFrame(rows)], ignore_index=True)
    curve = pd.read_csv(PREV / "r2_threshold_curve_v0.csv").merge(pd.DataFrame(curves), on="h")
    return table, curve, n5h


# ------------------------------------------------------------------------------------------- main
def main() -> None:
    # 1. the 2026-11-21 lock, reproduced
    union = LK.union_calendar(LK.DIRS)
    daily, counts = LK.daily_frame(LK.DIRS, union)
    published = pd.read_csv(PREV / "daily_pnl.csv", parse_dates=["session_date"]).set_index("session_date")
    if float((published[SLEEVES8] - daily[SLEEVES8]).abs().max().max()) > 1e-6:
        raise RuntimeError("2026-11-21 daily PnL not reproduced")

    # 2. N5
    led = n5_ledger()
    n5w = n5_adjusted(led, *WINDOW)
    sd = pd.to_datetime(n5w["session_date"])
    if (~sd.isin(union)).any():
        raise RuntimeError("N5 trade on a session outside the union calendar")
    daily[N5] = n5w.groupby(sd)["net_pnl_usd"].sum().reindex(union).fillna(0.0)
    counts[N5] = n5w.groupby(sd).size().reindex(union).fillna(0).astype(int)

    timeline = LK.timeline_for(union)
    tdates = pd.Series(pd.to_datetime(timeline.tz_convert(ET).date), index=timeline)
    R.PRICE_SOURCES["MNQ"] = (LK.MNQ_V0, "timestamp")
    T.INSTRUMENT[N5] = "MNQ"
    ledgers = {s: LK.ledger(s, LK.DIRS) for s in SLEEVES8}
    ledgers[N5] = n5w
    path, adverse = R.intraday_paths(timeline, ledgers)
    R.reconcile(path, daily[SLEEVES9], tdates, "nine-sleeve book")
    books = {"eight_20261121": E.book(daily, adverse, counts, tdates, SLEEVES8),
             "nine_20261210": E.book(daily, adverse, counts, tdates, SLEEVES9)}
    ref_risk = pd.read_csv(PREV / "book_risk_comparison.csv").set_index("book").loc["eight_20261121"]
    for k in ("net_pnl_usd", "daily_sharpe", "worst_day_usd", "max_intraday_drawdown_usd"):
        if abs(float(books["eight_20261121"]["risk"][k]) - float(ref_risk[k])) > 1e-6:
            raise RuntimeError(f"2026-11-21 risk not reproduced: {k}")

    sampler8 = counts[SLEEVES8].gt(0).any(axis=1).to_numpy(bool)
    same_paths = R.bootstrap(books, sampler8)
    pooled_same = same_paths[same_paths["block"].astype(str).eq("pooled")].set_index(["scenario", "horizon"])
    published_ts = pd.read_csv(PREV / "topstep_reference_metrics.csv").set_index("horizon")
    for h in (35, 60):
        if abs(float(pooled_same.loc[("eight_20261121", h), "pass_probability"]) - float(published_ts.loc[h, "pass_probability"])) > 1e-12:
            raise RuntimeError(f"published Topstep PASS of the 2026-11-21 lock not reproduced at {h} days")
    sampler9 = counts[SLEEVES9].gt(0).any(axis=1).to_numpy(bool)
    own = R.bootstrap({"nine_20261210": books["nine_20261210"]}, sampler9)
    pooled_own = own[own["block"].astype(str).eq("pooled")].set_index(["scenario", "horizon"])
    same_paths.assign(sampler="eight_20261121_sessions").pipe(lambda x: pd.concat([x, own.assign(sampler="nine_20261210_sessions")])) \
        .to_csv(HERE / "topstep_summary.csv", index=False)
    ref = pooled_own.loc["nine_20261210"].reset_index().assign(method="moving_block_bootstrap", block="pooled",
                                                                scenario="equal_contract__nominal__nine__n5_250__mnq_v0_adj__union")
    ref = ref[["method", "scenario", "horizon", "block", "paths", "pass_probability", "mll_probability", "expiry_probability",
               "median_days_to_pass", "median_max_drawdown_usd", "p05_max_drawdown_usd"]]
    ref.to_csv(HERE / "topstep_reference_metrics.csv", index=False)
    pd.DataFrame([{"book": n, "calendar": f"union ({len(union)})", **v["risk"]} for n, v in books.items()]).to_csv(
        HERE / "book_risk_comparison.csv", index=False)

    # 3. daily PnL of the lock
    out = daily[SLEEVES9].copy()
    out["portfolio_pnl_usd"] = out[SLEEVES9].sum(axis=1)
    out.index.name = "session_date"
    out.reset_index().to_csv(HERE / "daily_pnl.csv", index=False, float_format="%.8f")

    # 4. netting and catastrophe stop
    netting = netting_check(led, daily)
    (HERE / "netting_check.json").write_text(json.dumps(netting, indent=2) + "\n", encoding="utf-8")
    catastrophe = catastrophe_check(led)
    (HERE / "catastrophe_stop_check.json").write_text(json.dumps(catastrophe, indent=2, default=float) + "\n", encoding="utf-8")

    # 5. stop rule: the eight sleeves keep their registered thresholds, N5 and Book 9 added
    new_thr, new_curve, n5h = stop_thresholds()
    new_thr.to_csv(HERE / "stop_rule_thresholds.csv", index=False)
    new_curve.to_csv(HERE / "r2_threshold_curve.csv", index=False)
    r0 = pd.read_csv(PREV / "sleeve_stop_rule_thresholds.csv")
    roll = n5h.rolling(126).sum().dropna()
    r0 = pd.concat([r0, pd.DataFrame([{
        "sleeve": N5, "status": "LOCKED_ACTIVE_REFERENCE", "history_start": str(n5h.index.min().date()),
        "history_end": str(n5h.index.max().date()), "history_sessions": int(len(n5h)), "window_sessions": 126,
        "rolling_windows": int(len(roll)), "threshold_usd": float(roll.min()), "historical_p01_usd": float(roll.quantile(0.01)),
        "historical_median_usd": float(roll.median()), "threshold_usd_c0_20261103": None}])], ignore_index=True)
    r0.insert(1, "code", r0["sleeve"].map(lambda s: CODES[s][0]))
    r0.to_csv(HERE / "sleeve_stop_rule_thresholds.csv", index=False)

    # 6. manifest and config
    man = pd.read_csv(PREV / "sleeve_manifest.csv")
    man = pd.concat([man, pd.DataFrame([{
        "sleeve": N5, "instrument": "MNQ", "integer_copies": 1, "source_type": "frozen_rule_risk_sized",
        "source": rel(N5_DIR / "trades.csv"), "status": "LOCKED_ACTIVE_REFERENCE", "data": rel(MNQ_RAW)}])], ignore_index=True)
    man.insert(0, "code", man["sleeve"].map(lambda s: CODES[s][0]))
    man.insert(1, "legacy_code", man["sleeve"].map(lambda s: CODES[s][1]))
    order = ["N1", "N2", "N3", "N4", "N5", "G1", "G2", "B1", "B2", "B3"]
    man = man.set_index("code").loc[order].reset_index()
    man.to_csv(HERE / "sleeve_manifest.csv", index=False)

    prev = json.loads((PREV / "locked_eight_sleeve_config.json").read_text(encoding="utf-8"))
    n5_summary = json.loads((N5_DIR / "summary.json").read_text(encoding="utf-8"))
    sources = dict(prev["sleeve_sources"])
    sources[N5] = {
        "type": "frozen_rule_risk_sized", "code": "N5", "specification": rel(SPEC), "specification_sha256": sha(SPEC),
        "signal_sheet": "docs/signal_sheets/10_mnq_viewer_trend.md",
        "reference_engine": rel(N5_DIR / "n5_core.py"), "reference_engine_sha256": sha(N5_DIR / "n5_core.py"),
        "builder": rel(N5_DIR / "build_n5.py"), "builder_sha256": sha(N5_DIR / "build_n5.py"),
        "data": rel(MNQ_RAW), "data_sha256": sha(MNQ_RAW),
        "data_note": "unadjusted MNQ.v.0 (actual traded prices); the book's intraday paths shift N5 prices by the roll offset of their contract onto the back-adjusted file (PnL unchanged)",
        "daily_source": rel(N5_DIR / "daily_results.csv"), "daily_source_sha256": sha(N5_DIR / "daily_results.csv"),
        "trades": rel(N5_DIR / "trades.csv"), "trades_sha256": sha(N5_DIR / "trades.csv"),
        "stop_path": rel(N5_DIR / "stop_path.csv"), "stop_path_sha256": sha(N5_DIR / "stop_path.csv"),
        "summary": rel(N5_DIR / "summary.json"), "summary_sha256": sha(N5_DIR / "summary.json"),
        "execution_requirement": "resting stop order at the broker, price replaced after each 5-minute close when the trailing level moves; size floor(250 / (R x 2)) contracts, 0 = no order but the virtual trade runs",
    }

    def hb(pooled, name: str, horizon: int) -> dict[str, float]:
        row = pooled.loc[(name, horizon)]
        return {k: float(row[k]) for k in ("pass_probability", "mll_probability", "expiry_probability", "median_days_to_pass")}

    risk9 = books["nine_20261210"]["risk"]
    eq = np.r_[0.0, out["portfolio_pnl_usd"].cumsum().to_numpy()]
    config = {
        "schema_version": "1.0", "portfolio_id": PORTFOLIO_ID, "status": "LOCKED_ACTIVE_REFERENCE",
        "decision_date": DECISION_DATE, "effective_from_session": EFFECTIVE_DATE, "decision_authority": AUTH,
        "supersedes_active_reference": SUPERSEDED_ID, "superseded_reference_retained_for_audit": rel(PREV),
        "changes_vs_superseded": [
            "N5 mnq_viewer_trend (frozen spec strategy_registry/frozen_strategies/n5_mnq_viewer_trend_250.json) added with one copy, 250 USD risk sizing like N1",
            "the eight existing sleeves, their sources, data and thresholds are unchanged",
            "naming: N1..N5 (MNQ), G1..G2 (MGC), B1..B3 (MBT); legacy S01..S09 codes kept in sleeve_manifest.csv; technical sleeve ids unchanged",
            "netting: MNQ = N1 + N2 + N3 + N5 (netting_rule_20261210_r4)",
        ],
        "naming": {s: {"code": c, "legacy_code": l} for s, (c, l) in CODES.items()},
        "allocation_family": "equal_contract", "mapping": {s: 1 for s in SLEEVES9},
        "portfolio_rule": "sum the executable PnL of one copy of each frozen sleeve (N1 and N5 at their native risk-sized 250 USD contracts, the others 1 contract); no fractional scaling",
        "mnq_data": prev["mnq_data"], "sleeve_sources": sources, "shadow_sleeves": prev["shadow_sleeves"],
        "calendar": {**prev["calendar"], "note": "same 572 sessions as the 2026-11-21 lock"},
        "book_window_metrics": {"net_pnl_usd": risk9["net_pnl_usd"], "daily_sharpe": risk9["daily_sharpe"],
                                "worst_day_usd": risk9["worst_day_usd"], "max_close_drawdown_usd": float((eq - np.maximum.accumulate(eq)).min()),
                                "max_intraday_drawdown_usd": risk9["max_intraday_drawdown_usd"]},
        "topstep_reference": {**{k: prev["topstep_reference"][k] for k in ("account", "rules", "method", "seed")},
                              "paths": int(pooled_own.loc[("nine_20261210", 60), "paths"]), "window": list(WINDOW),
                              "path_sampler": "sessions of the union calendar where at least one of the nine active sleeves trades",
                              "horizon_35d": hb(pooled_own, "nine_20261210", 35), "horizon_60d": hb(pooled_own, "nine_20261210", 60)},
        "comparison_same_paths": {"sampler": "the 2026-11-21 lock's sessions (published PASS reproduced exactly first)",
                                  "eight_20261121": {"horizon_35d": hb(pooled_same, "eight_20261121", 35), "horizon_60d": hb(pooled_same, "eight_20261121", 60),
                                                     "risk": books["eight_20261121"]["risk"]},
                                  "nine_20261210": {"horizon_35d": hb(pooled_same, "nine_20261210", 35), "horizon_60d": hb(pooled_same, "nine_20261210", 60)},
                                  "file": rel(HERE / "topstep_summary.csv")},
        "sleeve_stop_rule": {**{k: v for k, v in prev["sleeve_stop_rule"].items() if k not in ("note", "thresholds")},
                             "thresholds": rel(HERE / "sleeve_stop_rule_thresholds.csv"),
                             "r2_r3": rel(HERE / "stop_rule_thresholds.csv"), "r2_curve": rel(HERE / "r2_threshold_curve.csv"),
                             "note": "eight sleeves and Book 8 unchanged from the 2026-11-21 lock; N5 and Book 9 computed with the same rules on histories ending 2026-03-19 (MNQ calendar), dedicated seed"},
        "execution_rule": "strategy_registry/execution/netting_rule_20261210_r4.json",
        "netting_check": rel(HERE / "netting_check.json"), "catastrophe_stop_check": rel(HERE / "catastrophe_stop_check.json"),
        "governance": {**prev["governance"],
                       "sleeve_definition_change": "N5 added; the eight existing sleeves unchanged",
                       "prospective_start_after_n5": DECISION_DATE,
                       "n5_caveat": "N5's parameters were chosen by the video's author on 2020-2025: the lock window 2024-01-02 -> 2026-03-19 is in-sample for N5; N5 enters without a shadow period by explicit user decision",
                       "n5_data_discipline": "N5 sessions up to 2026-11-19 were read (replication, positioning) before this lock"},
        "n5_reference_metrics": n5_summary["metrics"],
        "locked_inputs": {"superseded_lock_manifest": {"path": rel(PREV / "lock_manifest.json"), "sha256": sha(PREV / "lock_manifest.json")},
                          "superseded_relock_script": {"path": rel(PREV / "relock_eight_sleeves_20261121.py"), "sha256": sha(PREV / "relock_eight_sleeves_20261121.py")},
                          "aggregator": {"path": "src/portfolio/aggregator.py", "sha256": sha(REPO / "src" / "portfolio" / "aggregator.py")},
                          "this_script": {"path": rel(Path(__file__)), "sha256": sha(Path(__file__))}},
    }
    (HERE / "locked_nine_sleeve_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    files = ("locked_nine_sleeve_config.json", "daily_pnl.csv", "sleeve_manifest.csv", "topstep_reference_metrics.csv",
             "sleeve_stop_rule_thresholds.csv", "stop_rule_thresholds.csv", "r2_threshold_curve.csv", "netting_check.json",
             "catastrophe_stop_check.json", "book_risk_comparison.csv", "topstep_summary.csv")
    (HERE / "lock_manifest.json").write_text(json.dumps({"portfolio_id": PORTFOLIO_ID, "status": "LOCKED_ACTIVE_REFERENCE",
                                                         "files": {rel(HERE / n): sha(HERE / n) for n in files}}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"risk": {k: v["risk"] for k, v in books.items()},
                      "same_paths": {n: {h: hb(pooled_same, n, h) for h in (35, 60)} for n in ("eight_20261121", "nine_20261210")},
                      "own_paths": {h: hb(pooled_own, "nine_20261210", h) for h in (35, 60)},
                      "netting": netting, "catastrophe": catastrophe["summary"],
                      "stop": new_thr.tail(2).to_dict("records")}, indent=2, default=float))


if __name__ == "__main__":
    main()
