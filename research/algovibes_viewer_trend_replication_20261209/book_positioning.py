"""Where does the viewer trend strategy sit next to the MNQ sleeves of the 20261121 lock?

Descriptive only: nothing here changes the lock.  The candidate ("V", one MNQ contract per trade, central
spec of the video) is compared with S01-S03 (active) and S04 (shadow) on

1. standalone metrics, 2019-05 -> 2026-03-19 (common MNQ history), split pre-lock / lock window;
2. daily correlations and minute-level position overlap (same / opposite direction);
3. marginal effect on the MNQ block and on the 8-sleeve book over the lock window 2024-01-02 -> 2026-03-19,
   including the lock's own Topstep 50K bootstrap harness on identical paths (it must reproduce the published
   PASS of the lock before anything is written);
4. the forward replay window 2026-03-20 -> 2026-10-02 for S02-S04 (already read, descriptive).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
OUT = HERE / "results" / "book_positioning"
OUT.mkdir(parents=True, exist_ok=True)

LOCK_DIR = REPO / "research" / "locked_eight_sleeve_portfolio_20261121"
spec = importlib.util.spec_from_file_location("relock_20261121_for_positioning", LOCK_DIR / "relock_eight_sleeves_20261121.py")
LK = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = LK
spec.loader.exec_module(LK)
R, T, E = LK.R, LK.T, LK.E

NEW = "mnq_viewer_trend"
NEW200 = "mnq_viewer_trend_risk200"
NEW200M1 = "mnq_viewer_trend_risk200_min1"
NEW250 = "mnq_viewer_trend_risk250"
ET = "America/New_York"
MNQ_RAW = REPO / "data" / "downloaded" / "MNQ_v_0_1m_20190501_20261120.parquet"
MNQ_ADJ = LK.MNQ_V0
MNQ_IDS = {"mnq_orb_vwap_atr": "S01", "mnq_volatility_breakout": "S02", "mnq_compression_breakout": "S03",
           "mnq_atr_trend_flip": "S04 (shadow)", NEW: "V (vidéo)"}
COMMISSION = 1.25
POINT_VALUE = 2.0


# ------------------------------------------------------------------------------------------- candidate ledger
def candidate_ledger() -> pd.DataFrame:
    t = pd.read_parquet(HERE / "results" / "trades_MNQ_central.parquet")
    t = t[t["date"] <= pd.Timestamp("2026-11-19")].copy()
    raw = pd.read_parquet(MNQ_RAW, columns=["close"])
    adj = pd.read_parquet(MNQ_ADJ, columns=["close"])
    raw = raw[~raw.index.duplicated(keep="last")]
    adj = adj[~adj.index.duplicated(keep="last")]
    offset = (adj["close"] - raw["close"].reindex(adj.index)).dropna()
    entry = pd.DatetimeIndex(t["entry_time"]).tz_localize(ET)
    exit_ = pd.DatetimeIndex(t["exit_time"]).tz_localize(ET)
    # offset is constant within a contract; use the last known offset at or before the entry minute
    off = offset.reindex(offset.index.union(entry)).ffill().reindex(entry).to_numpy()
    led = pd.DataFrame({
        "session_date": t["date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "entry_time": entry.astype(str), "exit_time": exit_.astype(str),
        "entry_ts_utc": entry.tz_convert("UTC"), "exit_ts_utc": exit_.tz_convert("UTC"),
        "direction": np.where(t["direction"] > 0, "long", "short"), "position": t["direction"].to_numpy(),
        "quantity": 1, "signed_quantity": t["direction"].to_numpy(),
        "entry_price_raw": t["entry"].to_numpy(), "entry_price": t["entry"].to_numpy() + off,  # back-adjusted like the lock's MNQ prices (NaN after 2026-03-20)
        "net_pnl_usd": t["points"].to_numpy() * POINT_VALUE - 2 * COMMISSION,
        "commissions_usd": 2 * COMMISSION, "fees": 2 * COMMISSION, "r": t["r"].to_numpy(),
        "holding_minutes": (exit_ - entry).total_seconds().to_numpy() / 60.0,
    })
    return led


def risk_sized(led: pd.DataFrame, min_one: bool = False, budget: float = 200.0) -> pd.DataFrame:
    """floor(budget / (1 R in USD)) contracts, trade skipped when 0 (min_one: at least 1 contract).
    budget 200 = the video author's rule; 250 = the book's S01 rule (0.5 % of a 50K account)."""
    t = pd.read_parquet(HERE / "results" / "trades_MNQ_central.parquet")
    t = t[t["date"] <= pd.Timestamp("2026-11-19")].reset_index(drop=True)
    out = led.reset_index(drop=True).copy()
    n = np.floor(budget / (t["risk_pts"].to_numpy() * POINT_VALUE)).astype(int)
    if min_one:
        n = np.maximum(n, 1)
    out["quantity"] = n
    out["signed_quantity"] = out["position"] * n
    out["net_pnl_usd"] = n * (t["points"].to_numpy() * POINT_VALUE - 2 * COMMISSION)
    out["commissions_usd"] = 2 * COMMISSION * n
    out["fees"] = out["commissions_usd"]
    return out[n > 0].reset_index(drop=True)


# ------------------------------------------------------------------------------------------- MNQ histories
def mnq_daily_history(led_new: pd.DataFrame) -> pd.DataFrame:
    cal = pd.read_csv(REPO / "research" / "signal_sheet_02_cluster_v0" / "daily_results.csv", parse_dates=["session_date"])["session_date"]
    cal = pd.DatetimeIndex(cal)
    out = pd.DataFrame(index=cal)
    dirs = {"mnq_orb_vwap_atr": "signal_sheet_01_atr18_v0", "mnq_volatility_breakout": "signal_sheet_02_cluster_v0",
            "mnq_compression_breakout": "signal_sheet_03_cluster_v0", "mnq_atr_trend_flip": "signal_sheet_04_cluster_v0"}
    for s, d in dirs.items():
        f = pd.read_csv(REPO / "research" / d / "daily_results.csv", parse_dates=["session_date"]).set_index("session_date")
        out[s] = f["daily_pnl_usd"].astype(float).reindex(cal).fillna(0.0)
    v = led_new.groupby(pd.to_datetime(led_new["session_date"]))["net_pnl_usd"].sum()
    out[NEW] = v.reindex(cal).fillna(0.0)
    return out


def mnq_ledgers(led_new: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dirs = {"mnq_orb_vwap_atr": "signal_sheet_01_atr18_v0", "mnq_volatility_breakout": "signal_sheet_02_cluster_v0",
            "mnq_compression_breakout": "signal_sheet_03_cluster_v0", "mnq_atr_trend_flip": "signal_sheet_04_cluster_v0"}
    out = {s: LK.ledger(s, dirs) if s == LK.S01 else R.vote_trades(d) for s, d in dirs.items()}
    out[NEW] = led_new
    return out


def metrics(x: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    eq = x.cumsum()
    dd = (eq - eq.cummax()).min()
    sd = x.std(ddof=1)
    out = {"pnl_usd": float(x.sum()), "sharpe": float(x.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
           "max_dd_usd": float(dd), "worst_day_usd": float(x.min()), "active_days_pct": float((x != 0).mean() * 100),
           "pnl_over_dd": float(x.sum() / -dd) if dd < 0 else np.nan}
    if trades is not None:
        p = trades["net_pnl_usd"]
        out.update({"trades": int(len(p)), "win_rate_pct": float((p > 0).mean() * 100),
                    "avg_trade_usd": float(p.mean()), "avg_loss_usd": float(p[p <= 0].mean()),
                    "pf": float(p[p > 0].sum() / -p[p <= 0].sum()),
                    "avg_hold_min": float(trades["holding_minutes"].mean()) if "holding_minutes" in trades else np.nan})
    return out


def in_window(t: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    d = pd.to_datetime(t["session_date"])
    return t[(d >= a) & (d <= b)]


# ------------------------------------------------------------------------------------------- overlap
def minute_positions(ledgers: dict[str, pd.DataFrame], start: str, end: str) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1), freq="1min")
    pos = {}
    for s, t in ledgers.items():
        t = in_window(t, start, end)
        arr = np.zeros(len(idx), dtype=np.int8)
        a = idx.searchsorted(pd.DatetimeIndex(t["entry_ts_utc"]).floor("min"))
        b = idx.searchsorted(pd.DatetimeIndex(t["exit_ts_utc"]).floor("min"))
        sign = np.sign(t["signed_quantity"].to_numpy()).astype(np.int8)
        for i, j, sg in zip(a, b, sign):
            arr[i:j] = sg
        pos[s] = arr
    return pd.DataFrame(pos, index=idx)


def overlap_table(pos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    v = pos[NEW].to_numpy()
    on = v != 0
    for s in pos.columns:
        if s == NEW:
            continue
        o = pos[s].to_numpy()
        rows.append({"sleeve": MNQ_IDS[s],
                     "V en position : sleeve flat (%)": 100 * float((o[on] == 0).mean()),
                     "même sens (%)": 100 * float((o[on] == v[on]).mean()),
                     "sens opposé (%)": 100 * float((o[on] == -v[on]).mean()),
                     "sleeve en position : V aussi (%)": 100 * float((v[o != 0] != 0).mean())})
    return pd.DataFrame(rows).set_index("sleeve")


# ------------------------------------------------------------------------------------------- main
def main() -> None:
    led = candidate_ledger()
    if led.loc[pd.to_datetime(led["session_date"]) <= "2026-03-19", "entry_price"].isna().any():
        raise RuntimeError("missing back-adjustment offset inside the lock data window")
    result: dict = {}

    # 1. standalone, full common MNQ history
    hist = mnq_daily_history(led)
    hist = hist[hist.index <= "2026-03-19"]
    leds = mnq_ledgers(led)
    rows = []
    for name, (a, b) in {"2019-05 → 2023-12": ("2019-05-01", "2023-12-31"), "fenêtre du lock 2024-01 → 2026-03": ("2024-01-02", "2026-03-19"),
                         "2019-05 → 2026-03": ("2019-05-01", "2026-03-19")}.items():
        for s in hist.columns:
            x = hist.loc[a:b, s]
            rows.append({"période": name, "sleeve": MNQ_IDS[s], **metrics(x, in_window(leds[s], a, b))})
        blk = hist.loc[a:b, ["mnq_orb_vwap_atr", "mnq_volatility_breakout", "mnq_compression_breakout"]].sum(axis=1)
        rows.append({"période": name, "sleeve": "Bloc MNQ actif (S01+S02+S03)", **metrics(blk)})
        rows.append({"période": name, "sleeve": "Bloc MNQ actif + V", **metrics(blk + hist.loc[a:b, NEW])})
    pd.DataFrame(rows).to_csv(OUT / "standalone.csv", index=False)

    # 2. correlations (daily) and position overlap
    corr = hist.rename(columns=MNQ_IDS).corr()
    corr.to_csv(OUT / "corr_daily_full.csv")
    hist.loc["2024-01-02":"2026-03-19"].rename(columns=MNQ_IDS).corr().to_csv(OUT / "corr_daily_lock_window.csv")
    pos = minute_positions(leds, "2019-05-06", "2026-03-19")
    overlap_table(pos).to_csv(OUT / "overlap.csv")
    hist.to_csv(OUT / "mnq_daily_history.csv")

    # 3. book over the lock window, with the lock's own harness
    union = LK.union_calendar(LK.DIRS)
    daily, counts = LK.daily_frame(LK.DIRS, union)
    published = pd.read_csv(LOCK_DIR / "daily_pnl.csv", parse_dates=["session_date"]).set_index("session_date")
    err = float((published[LK.SLEEVES] - daily[LK.SLEEVES]).abs().max().max())
    if err > 1e-6:
        raise RuntimeError(f"lock daily PnL not reproduced ({err})")
    led_w = in_window(led, "2024-01-02", "2026-03-19")
    vd = led_w.groupby(pd.to_datetime(led_w["session_date"]))["net_pnl_usd"].sum()
    off = vd[~vd.index.isin(union)]
    daily[NEW] = vd.reindex(union).fillna(0.0)
    counts[NEW] = led_w.groupby(pd.to_datetime(led_w["session_date"])).size().reindex(union).fillna(0).astype(int)
    led200_w = in_window(risk_sized(led), "2024-01-02", "2026-03-19")
    daily[NEW200] = led200_w.groupby(pd.to_datetime(led200_w["session_date"]))["net_pnl_usd"].sum().reindex(union).fillna(0.0)
    counts[NEW200] = led200_w.groupby(pd.to_datetime(led200_w["session_date"])).size().reindex(union).fillna(0).astype(int)
    led250_w = in_window(risk_sized(led, budget=250.0), "2024-01-02", "2026-03-19")
    daily[NEW250] = led250_w.groupby(pd.to_datetime(led250_w["session_date"]))["net_pnl_usd"].sum().reindex(union).fillna(0.0)
    counts[NEW250] = led250_w.groupby(pd.to_datetime(led250_w["session_date"])).size().reindex(union).fillna(0).astype(int)
    led1_w = in_window(risk_sized(led, min_one=True), "2024-01-02", "2026-03-19")
    daily[NEW200M1] = led1_w.groupby(pd.to_datetime(led1_w["session_date"]))["net_pnl_usd"].sum().reindex(union).fillna(0.0)
    counts[NEW200M1] = led1_w.groupby(pd.to_datetime(led1_w["session_date"])).size().reindex(union).fillna(0).astype(int)
    result["candidate_pnl_off_union_calendar_usd"] = float(off.sum())

    timeline = LK.timeline_for(union)
    tdates = pd.Series(pd.to_datetime(timeline.tz_convert(ET).date), index=timeline)
    R.PRICE_SOURCES["MNQ"] = (MNQ_ADJ, "timestamp")
    T.INSTRUMENT[NEW] = "MNQ"
    T.INSTRUMENT[NEW200] = "MNQ"
    T.INSTRUMENT[NEW200M1] = "MNQ"
    T.INSTRUMENT[NEW250] = "MNQ"
    ledgers = {s: LK.ledger(s, LK.DIRS) for s in LK.SLEEVES}
    ledgers[NEW] = led_w
    ledgers[NEW200] = led200_w
    ledgers[NEW200M1] = led1_w
    ledgers[NEW250] = led250_w
    path, adverse = R.intraday_paths(timeline, ledgers)
    R.reconcile(path, daily[LK.SLEEVES + [NEW, NEW200, NEW200M1, NEW250]], tdates, "lock + candidate")
    mnq_active = ["mnq_orb_vwap_atr", "mnq_volatility_breakout", "mnq_compression_breakout"]
    books = {
        "lock_20261121": E.book(daily, adverse, counts, tdates, LK.SLEEVES),
        "lock_plus_V": E.book(daily, adverse, counts, tdates, LK.SLEEVES + [NEW]),
        "lock_V_replaces_S01": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != LK.S01] + [NEW]),
        "lock_V_replaces_S02": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != "mnq_volatility_breakout"] + [NEW]),
        "lock_plus_V200": E.book(daily, adverse, counts, tdates, LK.SLEEVES + [NEW200]),
        "lock_V200_replaces_S02": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != "mnq_volatility_breakout"] + [NEW200]),
        "lock_V200_replaces_S03": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != "mnq_compression_breakout"] + [NEW200]),
        "lock_plus_V250": E.book(daily, adverse, counts, tdates, LK.SLEEVES + [NEW250]),
        "lock_V250_replaces_S02": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != "mnq_volatility_breakout"] + [NEW250]),
        "lock_V250_replaces_S03": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != "mnq_compression_breakout"] + [NEW250]),
        "lock_plus_V200min1": E.book(daily, adverse, counts, tdates, LK.SLEEVES + [NEW200M1]),
        "lock_V200min1_replaces_S02": E.book(daily, adverse, counts, tdates, [s for s in LK.SLEEVES if s != "mnq_volatility_breakout"] + [NEW200M1]),
    }
    ref = pd.read_csv(LOCK_DIR / "book_risk_comparison.csv").set_index("book").loc["eight_20261121"]
    for k in ("net_pnl_usd", "daily_sharpe", "max_intraday_drawdown_usd"):
        if abs(float(books["lock_20261121"]["risk"][k]) - float(ref[k])) > 1e-6:
            raise RuntimeError(f"lock risk metric not reproduced: {k}")
    sampler = counts[LK.SLEEVES].gt(0).any(axis=1).to_numpy(bool)
    summary = R.bootstrap(books, sampler)
    pooled = summary[summary["block"].astype(str).eq("pooled")]
    lock60 = float(pooled.set_index(["scenario", "horizon"]).loc[("lock_20261121", 60), "pass_probability"])
    published_ref = pd.read_csv(LOCK_DIR / "topstep_reference_metrics.csv").set_index("horizon").loc[60, "pass_probability"]
    if abs(lock60 - float(published_ref)) > 1e-12:
        raise RuntimeError(f"Topstep PASS of the lock not reproduced: {lock60} vs {published_ref}")
    pooled.to_csv(OUT / "topstep_pooled.csv", index=False)
    pd.DataFrame([{"book": n, **v["risk"]} for n, v in books.items()]).to_csv(OUT / "book_risk.csv", index=False)
    blk = daily[mnq_active].sum(axis=1)
    result["lock_window_V200"] = {
        "pnl_usd": float(daily[NEW200].sum()),
        "sharpe": metrics(daily[NEW200])["sharpe"],
        "max_dd_usd": metrics(daily[NEW200])["max_dd_usd"],
        "corr_vs_S02": float(daily[NEW200].corr(daily["mnq_volatility_breakout"])),
        "corr_vs_book": float(daily[NEW200].corr(daily[LK.SLEEVES].sum(axis=1))),
        "pnl_on_book_worst_20_days": float(daily.loc[daily[LK.SLEEVES].sum(axis=1).nsmallest(20).index, NEW200].sum()),
        "trades": int(len(led200_w)), "mean_contracts": float(led200_w["quantity"].mean()),
    }
    result["lock_window_V250"] = {
        "pnl_usd": float(daily[NEW250].sum()), "sharpe": metrics(daily[NEW250])["sharpe"],
        "max_dd_usd": metrics(daily[NEW250])["max_dd_usd"], "worst_day_usd": float(daily[NEW250].min()),
        "corr_vs_S02": float(daily[NEW250].corr(daily["mnq_volatility_breakout"])),
        "corr_vs_book": float(daily[NEW250].corr(daily[LK.SLEEVES].sum(axis=1))),
        "pnl_on_book_worst_20_days": float(daily.loc[daily[LK.SLEEVES].sum(axis=1).nsmallest(20).index, NEW250].sum()),
        "trades": int(len(led250_w)), "mean_contracts": float(led250_w["quantity"].mean()),
    }
    result["lock_window"] = {
        "corr_V_vs_book_ex_V": float(daily[NEW].corr(daily[LK.SLEEVES].sum(axis=1))),
        "corr_V_vs_mnq_block": float(daily[NEW].corr(blk)),
        "V_pnl_on_book_worst_20_days": float(daily.loc[daily[LK.SLEEVES].sum(axis=1).nsmallest(20).index, NEW].sum()),
        "V_pnl_lock_window": float(daily[NEW].sum()),
    }
    daily.to_csv(OUT / "lock_window_daily_with_V.csv")

    # 4. forward replay window (S02-S04 already read), candidate on the same sessions
    fw = {}
    for key, s in (("s02", "mnq_volatility_breakout"), ("s03", "mnq_compression_breakout"), ("s04", "mnq_atr_trend_flip")):
        f = pd.read_csv(REPO / "research" / "frozen_vote_forward_replay_20261101" / f"{key}_daily.csv", parse_dates=["session_date"])
        fw[s] = f.set_index("session_date")["daily_pnl_usd"].astype(float)
    fw = pd.DataFrame(fw).fillna(0.0)
    fw = fw[(fw.index >= "2026-03-20") & (fw.index <= "2026-10-02")]
    led_f = in_window(led, "2026-03-20", "2026-10-02")
    fw[NEW] = led_f.groupby(pd.to_datetime(led_f["session_date"]))["net_pnl_usd"].sum().reindex(fw.index).fillna(0.0)
    fw.to_csv(OUT / "forward_window_daily.csv")
    result["forward_window"] = {MNQ_IDS[s]: metrics(fw[s]) for s in fw.columns}
    result["forward_window"]["S02+S03"] = metrics(fw[["mnq_volatility_breakout", "mnq_compression_breakout"]].sum(axis=1))
    result["forward_window"]["S02+S03+V"] = metrics(fw[["mnq_volatility_breakout", "mnq_compression_breakout", NEW]].sum(axis=1))
    result["forward_window"]["corr"] = fw.rename(columns=MNQ_IDS).corr().round(3).to_dict()
    # after the forward replay window: candidate alone up to the last MNQ bar
    led_after = in_window(led, "2026-10-03", "2026-11-19")
    result["candidate_after_20261002"] = {"trades": int(len(led_after)), "pnl_usd": float(led_after["net_pnl_usd"].sum())}
    (OUT / "positioning.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
