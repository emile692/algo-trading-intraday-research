"""Side-by-side equity of the five MNQ sleeves (S01-S04 of the lock + the video strategy V).

Writes results/book_positioning/mnq_sleeves_side_by_side.png and v_sizing.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(HERE))
from nb_helpers import COLORS, style  # noqa: E402

OUT = HERE / "results" / "book_positioning"
NEW = "mnq_viewer_trend"
# reference categorical palette, fixed order (dataviz skill)
SLEEVES = [
    ("mnq_orb_vwap_atr", "S01 ORB VWAP ATR", "#257de0", "-"),
    ("mnq_volatility_breakout", "S02 volatility breakout", "#f47230", "-"),
    ("mnq_compression_breakout", "S03 compression breakout", "#00b894", "-"),
    ("mnq_atr_trend_flip", "S04 ATR trend flip (shadow)", "#f2a600", "--"),
    (NEW, "V vidéo (1 contrat)", "#e24d8b", "-"),
]
FWD_START, FWD_END = pd.Timestamp("2026-03-20"), pd.Timestamp("2026-10-02")


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    hist = pd.read_csv(OUT / "mnq_daily_history.csv", index_col=0, parse_dates=True)
    hist = hist[hist.index <= "2026-03-19"]
    fwd = pd.read_csv(OUT / "forward_window_daily.csv", index_col=0, parse_dates=True)
    t = pd.read_parquet(HERE / "results" / "trades_MNQ_central.parquet")
    v200 = t.groupby("date")["usd"].sum()
    return hist, fwd, v200


def end_labels(ax, items, min_gap):
    """Direct labels at line ends, nudged apart vertically so they never collide."""
    items = sorted(items, key=lambda z: z[1])
    placed = []
    for x, y, text, color in items:
        y_adj = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(y_adj)
        ax.annotate(text, (x, y), xytext=(x + pd.Timedelta(days=25), y_adj), color=COLORS["ink"], fontsize=8.5, va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))


def main() -> None:
    style()
    hist, fwd, v200 = load()

    fig, axes = plt.subplots(2, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [1, 1]})
    # (a) USD as traded in the book
    ax = axes[0]
    labels = []
    for col, name, color, ls in SLEEVES:
        x = hist[col]
        if col in fwd.columns:
            x = pd.concat([x, fwd[col]])
        eq = x.cumsum()
        ax.plot(eq.index, eq.values, color=color, ls=ls, lw=2.4 if col == NEW else 1.8, label=name)
        s_hist = sharpe(hist[col])
        labels.append((eq.index[-1], eq.iloc[-1], f"{name.split(' ')[0]}  {eq.iloc[-1]/1000:+.1f}k · Sharpe {s_hist:.2f}", color))
    end_labels(ax, labels, min_gap=1300)
    ax.axvspan(FWD_START, FWD_END, color="#efefef", lw=0, zorder=0)
    ax.text(FWD_START + pd.Timedelta(days=5), ax.get_ylim()[0], "forward\n20/03 → 02/10\n(S01 non calculée)", fontsize=8,
            color=COLORS["ink2"], va="bottom")
    ax.axhline(0, color=COLORS["axis"], lw=0.8)
    ax.set_ylabel("USD cumulés")
    ax.set_title("a) Tels que tradés dans le book : 1 contrat MNQ (S01 : sizing natif 1-4 contrats) · Sharpe sur mai 2019 → mars 2026")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax.set_xlim(hist.index[0], FWD_END + pd.Timedelta(days=330))

    # (b) same volatility for everyone: the slope is the Sharpe
    ax = axes[1]
    target = 1000.0  # annualised volatility of every line, USD
    labels = []
    for col, name, color, ls in SLEEVES:
        x = hist[col]
        k = target / (x.std(ddof=1) * np.sqrt(252))
        eq = (x * k).cumsum()
        ax.plot(eq.index, eq.values, color=color, ls=ls, lw=2.4 if col == NEW else 1.8)
        labels.append((eq.index[-1], eq.iloc[-1], name.split(" ")[0] if col != NEW else "V (1 contrat)", color))
    x = v200.reindex(hist.index).fillna(0.0)
    eq = (x * target / (x.std(ddof=1) * np.sqrt(252))).cumsum()
    ax.plot(eq.index, eq.values, color="#e24d8b", ls=":", lw=2.4)
    labels.append((eq.index[-1], eq.iloc[-1], f"V (200 USD de risque / trade) · Sharpe {sharpe(x):.2f}", "#e24d8b"))
    end_labels(ax, labels, min_gap=250)
    ax.axhline(0, color=COLORS["axis"], lw=0.8)
    ax.set_ylabel("PnL cumulé à volatilité égale")
    ax.set_title("b) Toutes les sleeves ramenées à la même volatilité : plus la pente est forte, plus le Sharpe est élevé")
    ax.set_xlim(hist.index[0], hist.index[-1] + pd.Timedelta(days=420))
    fig.tight_layout()
    fig.savefig(OUT / "mnq_sleeves_side_by_side.png", bbox_inches="tight")

    # V sizing explainer
    t = pd.read_parquet(HERE / "results" / "trades_MNQ_central.parquet")
    t = t[t["date"] <= "2026-03-19"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    ax = axes[0]
    ax.scatter(t["risk_pts"], t["points"] * 2 - 2.5, s=8, color="#e24d8b", alpha=0.35, lw=0)
    ax.axhline(0, color=COLORS["ink2"], lw=0.8)
    ax.set_xlabel("Distance du stop = 1 R (points MNQ)")
    ax.set_ylabel("PnL du trade à 1 contrat (USD)")
    ax.set_title("À 1 contrat, un trade avec un stop de 100 points pèse 5 fois un trade à 20 points")
    ax = axes[1]
    y = t.groupby("year").agg(r=("r", "sum"), usd1=("points", lambda p: (p * 2 - 2.5).sum()), stop=("risk_pts", "median"))
    xx = np.arange(len(y))
    ax.bar(xx - 0.2, y["r"] / y["r"].abs().max(), width=0.38, color="#9dc8f7", label="R (même risque par trade)")
    ax.bar(xx + 0.2, y["usd1"] / y["usd1"].abs().max(), width=0.38, color="#e24d8b", label="USD à 1 contrat")
    for i, (yr, row) in enumerate(y.iterrows()):
        ax.text(i, -0.12, f"stop\n{row['stop']:.0f} pts", ha="center", va="top", fontsize=7.5, color=COLORS["ink2"])
    ax.set_xticks(xx, y.index.astype(str))
    ax.axhline(0, color=COLORS["ink2"], lw=0.8)
    ax.set_ylim(-0.45, 1.1)
    ax.set_ylabel("Année / meilleure année")
    ax.set_title("V par année : régulière en R, irrégulière à 1 contrat")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "v_sizing.png", bbox_inches="tight")
    print("written", OUT / "mnq_sleeves_side_by_side.png", OUT / "v_sizing.png")


if __name__ == "__main__":
    main()
