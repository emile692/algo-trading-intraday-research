"""Viewer intraday trend strategy (Algovibes video vP9YNnrftiA) on MNQ / NQ futures.

Rules and the assumptions for what the video does not say are in FROZEN_SPECIFICATION.json.
The module is deliberately self-contained: load -> 5-min bars -> indicators -> signals -> simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_FILES = {
    "MNQ": ROOT / "data" / "downloaded" / "MNQ_v_0_1m_20190501_20261120.parquet",
    "NQ": ROOT / "data" / "processed" / "parquet" / "NQ_c_0_1m_20260321_095036.parquet",
}
CONTRACTS = {
    "MNQ": {"tick": 0.25, "point_value": 2.0, "commission_usd": 1.25},
    "NQ": {"tick": 0.25, "point_value": 20.0, "commission_usd": 1.25},
}

RTH_START = 9 * 60 + 30
RTH_LAST_BAR = 15 * 60 + 55


@dataclass(frozen=True)
class Params:
    breakout: int = 8
    er_len: int = 10
    er_min: float = 0.40
    ma_len: int = 50
    noise_days: int = 14
    noise_mult: float = 1.0
    atr_len: int = 14
    stop_mult: float = 2.0
    trail_mult: float | None = 3.5
    first_signal_close: int = 9 * 60 + 40  # minutes after midnight, signal bar close time
    last_signal_close: int = 15 * 60
    flat_time: int = 15 * 60 + 55
    slippage_ticks: float = 1.0
    commission_usd: float | None = None  # None = contract default

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


CENTRAL = Params()


# ------------------------------------------------------------------------------------------- data
@lru_cache(maxsize=4)
def load_5m(symbol: str) -> pd.DataFrame:
    """Full-Globex 5-min bars per contract segment (no bar straddles a contract switch)."""
    raw = pd.read_parquet(DATA_FILES[symbol], columns=["open", "high", "low", "close", "volume", "instrument_id"])
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw.index = raw.index.tz_convert("America/New_York")
    seg = raw["instrument_id"].ne(raw["instrument_id"].shift()).cumsum().to_numpy()
    bucket = raw.index.floor("5min")
    g = raw.groupby([seg, bucket], sort=True)
    bars = pd.DataFrame(
        {
            "open": g["open"].first(),
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
            "instrument_id": g["instrument_id"].first(),
        }
    )
    bars.index = bars.index.set_names(["seg", "ts"])
    bars = bars.reset_index().sort_values("ts").reset_index(drop=True)
    ts = bars["ts"].dt
    bars["minute"] = ts.hour * 60 + ts.minute
    bars["date"] = ts.normalize().dt.tz_localize(None)
    bars["rth"] = (bars["minute"] >= RTH_START) & (bars["minute"] <= RTH_LAST_BAR)
    return bars


# ------------------------------------------------------------------------------------------- indicators
def _per_seg(bars: pd.DataFrame, s: pd.Series, fn) -> pd.Series:
    return s.groupby(bars["seg"], sort=False).transform(fn)


class Indicators:
    """Lazily computed indicator columns, cached per length."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bars = load_5m(symbol)
        self._cache: dict = {}

    def _get(self, key, builder):
        if key not in self._cache:
            self._cache[key] = builder()
        return self._cache[key]

    def arrays(self) -> tuple[np.ndarray, ...]:
        b = self.bars
        return self._get(("ohlc",), lambda: tuple(b[k].to_numpy() for k in ("open", "high", "low", "close")))

    def times(self) -> tuple[np.ndarray, np.ndarray]:
        """New York wall-clock timestamps (naive datetime64) and session dates."""
        b = self.bars
        return self._get(("times",), lambda: (b["ts"].dt.tz_localize(None).to_numpy(), b["date"].to_numpy()))

    def sma(self, n: int) -> np.ndarray:
        b = self.bars
        return self._get(("sma", n), lambda: _per_seg(b, b["close"], lambda x: x.rolling(n).mean()).to_numpy())

    def sma_prev(self, n: int) -> np.ndarray:
        b = self.bars
        return self._get(("sma_prev", n), lambda: _per_seg(b, pd.Series(self.sma(n)), lambda x: x.shift(1)).to_numpy())

    def er(self, n: int) -> np.ndarray:
        b = self.bars

        def build():
            c = b["close"]
            change = _per_seg(b, c, lambda x: (x - x.shift(n)).abs())
            path = _per_seg(b, c, lambda x: x.diff().abs().rolling(n).sum())
            return (change / path.replace(0.0, np.nan)).to_numpy()

        return self._get(("er", n), build)

    def hh(self, n: int) -> np.ndarray:
        b = self.bars
        return self._get(("hh", n), lambda: _per_seg(b, b["high"], lambda x: x.shift(1).rolling(n).max()).to_numpy())

    def ll(self, n: int) -> np.ndarray:
        b = self.bars
        return self._get(("ll", n), lambda: _per_seg(b, b["low"], lambda x: x.shift(1).rolling(n).min()).to_numpy())

    def atr(self, n: int) -> np.ndarray:
        b = self.bars
        return self._get(("atr", n), lambda: _per_seg(b, b["high"] - b["low"], lambda x: x.rolling(n).mean()).to_numpy())

    def day_frame(self) -> pd.DataFrame:
        """One row per RTH session: open, previous close (NaN on contract change), exit row."""

        def build():
            b = self.bars
            r = b[b["rth"]]
            first = r.groupby("date").head(1)
            first = first[first["minute"] == RTH_START]
            d = pd.DataFrame({"open": first.set_index("date")["open"], "seg_open": first.set_index("date")["seg"]})
            last = r.groupby("date").tail(1).set_index("date")
            d["close"] = last["close"]
            d["seg_close"] = last["seg"]
            prev_close = d["close"].shift(1)
            same = d["seg_open"].eq(d["seg_close"].shift(1))
            d["prev_close"] = prev_close.where(same)
            return d

        return self._get(("days",), build)

    def noise(self, days: int) -> tuple[np.ndarray, np.ndarray]:
        """sigma per bar (move expected by this bar's close) and the session reference prices."""

        def build():
            b = self.bars
            d = self.day_frame()
            r = b[b["rth"]]
            r = r[r["date"].isin(d.index)]
            move = (r["close"] / r["date"].map(d["open"]) - 1.0).abs()
            pv = pd.DataFrame({"date": r["date"], "minute": r["minute"], "m": move}).pivot(index="date", columns="minute", values="m")
            minp = max(1, int(round(0.7 * days)))
            sig = pv.shift(1).rolling(days, min_periods=minp).mean()
            sig_long = sig.stack().rename("sigma")
            key = pd.MultiIndex.from_arrays([r["date"], r["minute"]])
            sigma = np.full(len(b), np.nan)
            sigma[r.index.to_numpy()] = sig_long.reindex(key).to_numpy()
            return sigma

        return self._get(("noise", days), build)

    def band_refs(self) -> tuple[np.ndarray, np.ndarray]:
        def build():
            b = self.bars
            d = self.day_frame()
            o = b["date"].map(d["open"])
            pc = b["date"].map(d["prev_close"]).fillna(o)
            hi = np.fmax(o.to_numpy(), pc.to_numpy())
            lo = np.fmin(o.to_numpy(), pc.to_numpy())
            return hi, lo

        return self._get(("refs",), build)

    def flat_row(self, flat_time: int) -> np.ndarray:
        """Row index of the exit for the session of each bar; exit at its open if its minute == flat_time
        else at the close of that row (half days)."""

        def build():
            b = self.bars
            r = b[b["rth"]]
            out = np.full(len(b), -1, dtype=np.int64)
            flat_open = np.zeros(len(b), dtype=bool)
            for _, x in r.groupby("date"):
                idx = x.index.to_numpy()
                hit = idx[x["minute"].to_numpy() == flat_time]
                if len(hit):
                    out[idx] = hit[0]
                    flat_open[idx] = True
                else:
                    out[idx] = idx[-1]
            return out, flat_open

        return self._get(("flat", flat_time), build)


# ------------------------------------------------------------------------------------------- signals
def signals(ind: Indicators, p: Params) -> np.ndarray:
    """+1 long, -1 short, 0 none, per 5-min bar (evaluated at the bar close)."""
    b = ind.bars
    c = b["close"].to_numpy()
    close_min = b["minute"].to_numpy() + 5
    window = b["rth"].to_numpy() & (close_min >= p.first_signal_close) & (close_min <= p.last_signal_close)
    ma, ma_prev = ind.sma(p.ma_len), ind.sma_prev(p.ma_len)
    er = ind.er(p.er_len)
    hh, ll = ind.hh(p.breakout), ind.ll(p.breakout)
    sigma = ind.noise(p.noise_days)
    hi_ref, lo_ref = ind.band_refs()
    upper = hi_ref * (1.0 + p.noise_mult * sigma)
    lower = lo_ref * (1.0 - p.noise_mult * sigma)
    with np.errstate(invalid="ignore"):
        er_ok = er > p.er_min
        long_ = window & (c > ma) & (ma > ma_prev) & (c > hh) & er_ok & (c > upper)
        short = window & (c < ma) & (ma < ma_prev) & (c < ll) & er_ok & (c < lower)
    return long_.astype(np.int8) - short.astype(np.int8)


# ------------------------------------------------------------------------------------------- simulation
TRADE_COLS = ["signal_row", "entry_row", "exit_row", "direction", "entry", "exit", "risk_pts", "points", "cost_pts", "r", "exit_reason"]


def simulate(ind: Indicators, p: Params, sig: np.ndarray | None = None, direction_override: np.ndarray | None = None) -> pd.DataFrame:
    b = ind.bars
    spec = CONTRACTS[ind.symbol]
    if sig is None:
        sig = signals(ind, p)
    o, h, l, c = ind.arrays()
    atr = ind.atr(p.atr_len)
    flat_row, flat_open = ind.flat_row(p.flat_time)
    slip = p.slippage_ticks * spec["tick"]
    comm = p.commission_usd if p.commission_usd is not None else spec["commission_usd"]
    cost_pts = 2.0 * comm / spec["point_value"]

    rows = np.flatnonzero(sig != 0)
    dirs = sig[rows].astype(np.int64) if direction_override is None else direction_override.astype(np.int64)
    out = []
    next_allowed = -1
    for s, d in zip(rows, dirs):
        if s < next_allowed:
            continue
        e = s + 1
        f = flat_row[s]
        if f < 0 or e > f or (flat_open[s] and e >= f):
            continue
        a0 = atr[s]
        if not np.isfinite(a0) or a0 <= 0:
            continue
        last = f - 1 if flat_open[s] else f  # last bar on which a stop can trigger
        # transform to a long-only problem (slice first, then flip the sign for shorts)
        if d > 0:
            Hs, Ls, Os = h[e : last + 1], l[e : last + 1], o[e : last + 1]
            O_f, C_f = o[f], c[f]
        else:
            Hs, Ls, Os = -l[e : last + 1], -h[e : last + 1], -o[e : last + 1]
            O_f, C_f = -o[f], -c[f]
        entry = Os[0] + slip
        risk = p.stop_mult * a0
        stop0 = entry - risk
        if p.trail_mult is None:
            active = np.full(len(Hs), stop0)
        else:
            cand = np.maximum.accumulate(Hs) - p.trail_mult * atr[e : last + 1]
            trail = np.maximum.accumulate(np.concatenate(([-np.inf], cand[:-1])))
            active = np.maximum(stop0, trail)
        hit = np.flatnonzero(Ls <= active)
        if len(hit):
            k = hit[0]
            fill = min(Os[k], active[k]) - slip
            x_row, reason = e + k, "stop" if active[k] == stop0 else "trail"
        else:
            fill, x_row = (O_f if flat_open[s] else C_f) - slip, f
            reason = "eod"
        pts = fill - entry
        out.append((s, e, x_row, d, d * entry, d * fill, risk, pts, cost_pts, (pts - cost_pts) / risk, reason))
        next_allowed = x_row
    t = pd.DataFrame(out, columns=TRADE_COLS)
    if len(t):
        ts, dates = ind.times()
        t["entry_time"] = ts[t["entry_row"]]
        t["exit_time"] = ts[t["exit_row"]]
        t["date"] = dates[t["entry_row"]]
        t["year"] = pd.DatetimeIndex(t["date"]).year
        pv = spec["point_value"]
        if ind.symbol == "MNQ":
            n = np.floor(200.0 / (t["risk_pts"] * pv))
        else:
            n = pd.Series(1.0, index=t.index)
        t["contracts_usd"] = n
        t["usd"] = n * (t["points"] * pv - 2.0 * comm)
    return t


# ------------------------------------------------------------------------------------------- statistics
def max_drawdown(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    eq = np.concatenate(([0.0], np.cumsum(r)))
    return float((np.maximum.accumulate(eq) - eq).max())


def longest_losing_streak(r: np.ndarray) -> int:
    best = cur = 0
    for x in r:
        cur = cur + 1 if x <= 0 else 0
        best = max(best, cur)
    return best


def longest_days_between_highs(t: pd.DataFrame) -> int:
    if t.empty:
        return 0
    daily = t.groupby("date")["r"].sum()
    eq = daily.cumsum()
    peak_dates = eq.index[eq >= eq.cummax()]
    dates = list(peak_dates) + [eq.index[-1]]
    start = [eq.index[0]] + list(peak_dates)
    gaps = [(b_ - a).days for a, b_ in zip(start, dates)]
    return int(max(gaps)) if gaps else 0


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0, "total_r": 0.0, "pf": np.nan, "win_rate": np.nan, "avg_r": np.nan, "max_dd_r": 0.0}
    r = t["r"].to_numpy()
    gains, losses = r[r > 0].sum(), -r[r <= 0].sum()
    return {
        "trades": int(len(r)),
        "total_r": float(r.sum()),
        "avg_r": float(r.mean()),
        "pf": float(gains / losses) if losses > 0 else np.inf,
        "win_rate": float((r > 0).mean()),
        "median_r": float(np.median(r)),
        "max_dd_r": max_drawdown(r),
        "losing_streak": longest_losing_streak(r),
        "days_between_highs": longest_days_between_highs(t),
        "cost_r": float((t["cost_pts"] / t["risk_pts"]).mean()),
        "usd": float(t["usd"].sum()),
    }


def period(t: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    m = pd.Series(True, index=t.index)
    if start:
        m &= t["date"] >= pd.Timestamp(start)
    if end:
        m &= t["date"] <= pd.Timestamp(end)
    return t[m]
