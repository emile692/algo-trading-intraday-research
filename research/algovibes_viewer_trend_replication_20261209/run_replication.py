"""Run every test of FROZEN_SPECIFICATION.json and write the results consumed by the client notebook.

    .venv\\Scripts\\python.exe research\\algovibes_viewer_trend_replication_20261209\\run_replication.py
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strategy as S  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20261209
SYMBOLS = ["MNQ", "NQ"]
PERIODS = {
    "pre2020": (None, "2019-12-31"),
    "2020_2025": ("2020-01-01", "2025-12-31"),
    "2026": ("2026-01-01", None),
    "2020_plus": ("2020-01-01", None),
    "full": (None, None),
}
GRID_PERIODS = ["pre2020", "2020_plus"]


def light(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0, "total_r": 0.0, "pf": np.nan, "win_rate": np.nan, "max_dd_r": 0.0}
    r = t["r"].to_numpy()
    g, lo = r[r > 0].sum(), -r[r <= 0].sum()
    return {"trades": len(r), "total_r": float(r.sum()), "pf": float(g / lo) if lo > 0 else np.nan,
            "win_rate": float((r > 0).mean()), "max_dd_r": S.max_drawdown(r)}


def by_period(t: pd.DataFrame, periods=GRID_PERIODS) -> dict:
    out = {}
    for name in periods:
        a, b = PERIODS[name]
        for k, v in light(S.period(t, a, b)).items():
            out[f"{name}__{k}"] = v
    return out


def label(v):
    return "aucun" if v is None else v


def run_grid(ind: S.Indicators, combos: list[dict], tag: str, monthly: dict | None = None) -> pd.DataFrame:
    rows = []
    for i, kw in enumerate(combos):
        t = S.simulate(ind, S.CENTRAL.with_(**kw))
        rows.append({"grid": tag, **{k: label(v) for k, v in kw.items()}, **by_period(t)})
        if monthly is not None:
            monthly[i] = t.groupby(pd.DatetimeIndex(t["date"]).to_period("M"))["r"].sum()
    return pd.DataFrame(rows)


def monthly_matrix(monthly: dict, start: str | None) -> pd.DataFrame:
    M = pd.DataFrame(monthly).fillna(0.0).sort_index()
    return M if start is None else M[M.index >= pd.Period(start, "M")]


def pbo_cscv(M: np.ndarray, blocks: int = 10) -> dict:
    """Bailey et al. CSCV, Sharpe of monthly R as the metric (same routine as the earlier campaigns)."""
    T, N = M.shape
    edges = np.linspace(0, T, blocks + 1).astype(int)
    idx = [np.arange(edges[b], edges[b + 1]) for b in range(blocks)]

    def metric(rows):
        x = M[rows]
        sd = x.std(axis=0, ddof=1)
        return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1), -np.inf)

    logits = []
    for combo in itertools.combinations(range(blocks), blocks // 2):
        is_rows = np.concatenate([idx[b] for b in combo])
        oos_rows = np.concatenate([idx[b] for b in range(blocks) if b not in combo])
        best = int(np.argmax(metric(is_rows)))
        rank = pd.Series(metric(oos_rows)).rank(method="average").to_numpy()[best]
        omega = rank / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
    logits = np.array(logits)
    return {"pbo": float(np.mean(logits <= 0)), "splits": len(logits), "configs": N, "median_logit": float(np.median(logits))}


HEATMAPS = {
    "breakout_x_er": ("breakout", [4, 6, 8, 10, 12, 16, 20], "er_min", [0.2, 0.3, 0.4, 0.5, 0.6]),
    "stop_x_trail": ("stop_mult", [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], "trail_mult", [None, 2.0, 2.5, 3.0, 3.5, 4.5, 6.0]),
    "ma_x_noise_days": ("ma_len", [10, 20, 50, 100, 200], "noise_days", [5, 10, 14, 21, 30]),
    "noise_mult_x_er_len": ("noise_mult", [0.0, 0.5, 0.75, 1.0, 1.25, 1.5], "er_len", [5, 10, 14, 20]),
    "window_start_x_end": ("first_signal_close", [9 * 60 + 35, 9 * 60 + 40, 9 * 60 + 45, 10 * 60, 10 * 60 + 30],
                           "last_signal_close", [12 * 60, 13 * 60, 14 * 60, 15 * 60, 15 * 60 + 30]),
}
GRID80 = [dict(breakout=b, er_min=e, trail_mult=tr) for b in (6, 8, 10, 12) for e in (0.30, 0.35, 0.40, 0.45, 0.50)
          for tr in (None, 2.5, 3.5, 4.5)]
GRID729 = [dict(breakout=b, er_min=e, stop_mult=s, trail_mult=tr, ma_len=m, noise_days=n)
           for b in (6, 8, 10) for e in (0.3, 0.4, 0.5) for s in (1.5, 2.0, 2.5) for tr in (2.5, 3.5, 4.5)
           for m in (20, 50, 100) for n in (10, 14, 20)]
COSTS = {
    "sans_cout": dict(slippage_ticks=0.0, commission_usd=0.0),
    "1_tick_plus_commission": dict(slippage_ticks=1.0),
    "2_ticks_plus_commission": dict(slippage_ticks=2.0),
    "1_point_par_fill_plus_commission": dict(slippage_ticks=4.0),
    "2_points_par_fill_plus_commission": dict(slippage_ticks=8.0),
}
EXITS = {
    "central_trail_3.5": {},
    "sans_trailing": dict(trail_mult=None),
    "trail_2.5": dict(trail_mult=2.5),
    "trail_4.5": dict(trail_mult=4.5),
}


def main() -> None:
    t_start = time.time()
    meta = {"seed": SEED, "central": {k: label(v) for k, v in S.CENTRAL.__dict__.items()}, "pbo": {}}
    summaries, yearly, rnd, grids, costs, exits, conc, data_cov = [], [], [], [], [], [], [], []
    for sym in SYMBOLS:
        ind = S.Indicators(sym)
        b = ind.bars
        data_cov.append({"symbol": sym, "first_bar": str(b["ts"].iloc[0]), "last_bar": str(b["ts"].iloc[-1]),
                         "rth_sessions": int(b.loc[b["rth"], "date"].nunique()), "contracts": int(b["instrument_id"].nunique())})
        print(sym, "bars", len(b), flush=True)

        # T1 central replication
        t = S.simulate(ind, S.CENTRAL)
        t.to_parquet(OUT / f"trades_{sym}_central.parquet")
        for name, (a, z) in PERIODS.items():
            summaries.append({"symbol": sym, "period": name, **S.summary(S.period(t, a, z))})
        y = t.groupby("year").agg(trades=("r", "size"), total_r=("r", "sum"), win_rate=("r", lambda x: (x > 0).mean()),
                                  usd=("usd", "sum")).reset_index()
        y.insert(0, "symbol", sym)
        yearly.append(y)

        # T6 exits and T5 costs
        for name, kw in EXITS.items():
            tt = S.simulate(ind, S.CENTRAL.with_(**kw))
            tt.to_parquet(OUT / f"trades_{sym}_{name}.parquet")
            for per in ("pre2020", "2020_plus"):
                a, z = PERIODS[per]
                exits.append({"symbol": sym, "variant": name, "period": per, **S.summary(S.period(tt, a, z))})
        for name, kw in COSTS.items():
            tt = S.simulate(ind, S.CENTRAL.with_(**kw))
            costs.append({"symbol": sym, "scenario": name, **by_period(tt)})

        # T7 concentration
        for per in ("pre2020", "2020_plus"):
            a, z = PERIODS[per]
            tp = S.period(t, a, z)
            if tp.empty:
                continue
            r = np.sort(tp["r"].to_numpy())[::-1]
            for share in (0.0, 0.01, 0.025, 0.05, 0.10):
                k = int(round(share * len(r)))
                conc.append({"symbol": sym, "period": per, "top_share_removed": share, "trades_removed": k,
                             "total_r": float(r[k:].sum())})

        # T2 random direction
        sig = S.signals(ind, S.CENTRAL)
        n_sig = int((sig != 0).sum())
        rng = np.random.default_rng(SEED)
        for draw in range(200):
            dirs = rng.choice(np.array([-1, 1]), size=n_sig)
            tt = S.simulate(ind, S.CENTRAL, sig=sig, direction_override=dirs)
            rnd.append({"symbol": sym, "draw": draw, **by_period(tt)})
        print(sym, "random done", round(time.time() - t_start), "s", flush=True)

        # T3/T4 grids
        for hname, (px, vx, py, vy) in HEATMAPS.items():
            combos = [{px: x, py: yv} for x in vx for yv in vy]
            g = run_grid(ind, combos, hname)
            g.insert(0, "symbol", sym)
            grids.append(g)
        g = run_grid(ind, GRID80, "grid80")
        g.insert(0, "symbol", sym)
        grids.append(g)
        monthly: dict = {}
        g = run_grid(ind, GRID729, "grid729", monthly)
        g.insert(0, "symbol", sym)
        grids.append(g)
        print(sym, "grids done", round(time.time() - t_start), "s", flush=True)

        # PBO on the 729 neighbourhood, monthly R
        start = "2020-01-01" if sym == "MNQ" else None
        M = monthly_matrix(monthly, start)
        meta["pbo"][sym] = {**pbo_cscv(M.to_numpy()), "months": len(M), "start": str(M.index[0]), "end": str(M.index[-1])}
        if sym == "NQ":
            M2 = monthly_matrix(monthly, "2020-01-01")
            meta["pbo"]["NQ_2020_plus"] = {**pbo_cscv(M2.to_numpy()), "months": len(M2)}
        print(sym, "pbo", meta["pbo"][sym], flush=True)

    pd.DataFrame(summaries).to_csv(OUT / "summary_periods.csv", index=False)
    pd.concat(yearly).to_csv(OUT / "yearly.csv", index=False)
    pd.DataFrame(rnd).to_csv(OUT / "random_direction.csv", index=False)
    pd.concat(grids).to_csv(OUT / "grids.csv", index=False)
    pd.DataFrame(costs).to_csv(OUT / "costs.csv", index=False)
    pd.DataFrame(exits).to_csv(OUT / "exit_variants.csv", index=False)
    pd.DataFrame(conc).to_csv(OUT / "concentration.csv", index=False)
    pd.DataFrame(data_cov).to_csv(OUT / "data_coverage.csv", index=False)
    meta["runtime_s"] = round(time.time() - t_start, 1)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("done", meta["runtime_s"], "s")


if __name__ == "__main__":
    main()
