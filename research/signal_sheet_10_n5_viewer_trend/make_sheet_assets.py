"""Figures of signal sheet 10 (N5 mnq_viewer_trend) and of the BOOK.md section on the nine-sleeve book.

Reads only frozen outputs: research/signal_sheet_10_n5_viewer_trend (trades, stop path, daily), the replication grids
(research/algovibes_viewer_trend_replication_20261209/results/grids.csv) and the 2026-12-10 lock daily PnL.
Writes PNGs to docs/signal_sheets/assets/ and two small CSVs used by the interactive HTML export.
Command: python research/signal_sheet_10_n5_viewer_trend/make_sheet_assets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
ASSETS = ROOT / "docs" / "signal_sheets" / "assets"
GRIDS = ROOT / "research" / "algovibes_viewer_trend_replication_20261209" / "results" / "grids.csv"
LOCK = ROOT / "research" / "locked_nine_sleeve_portfolio_20261210"
EXAMPLE_TRADE = 1353  # 2025-05-13 long, trailing exit
LOCK_CUT = pd.Timestamp("2026-03-20")
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, GREEN, ORANGE, RED, GRAY = "#1769aa", "#25855a", "#eb6834", "#c45a4a", "#8a8f98"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#b3261e", "#ec4647", "#f4a5a5", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold"})


def fr(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


# ------------------------------------------------------------------------------------------- equity
def equity() -> None:
    d = pd.read_csv(HERE / "daily_results.csv", parse_dates=["session_date"])
    d["eq"] = d["daily_pnl_usd"].cumsum()
    post = d[d["session_date"] >= LOCK_CUT].copy()
    post["eq"] = post["daily_pnl_usd"].cumsum()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    a = ax[0]
    a.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2025-12-31"), color="#f1f1f1", lw=0, zorder=0)
    a.axvspan(pd.Timestamp("2024-01-02"), pd.Timestamp("2026-03-19"), color="#dbe8f4", alpha=.55, lw=0, zorder=0)
    a.step(d["session_date"], d["eq"], where="post", color=BLUE, lw=1.8)
    a.axvline(LOCK_CUT, color=RED, ls="--", lw=1.2, label=f"Fin des données du lock : {LOCK_CUT - pd.Timedelta(days=1):%d/%m/%Y}")
    a.axhline(0, color=GRAY, lw=.8)
    a.text(pd.Timestamp("2020-02-01"), .97, "fenêtre de recherche\nde l'auteur 2020–2025", transform=a.get_xaxis_transform(), va="top", fontsize=8, color=INK2)
    a.text(pd.Timestamp("2024-02-01"), .80, "fenêtre\ndu lock", transform=a.get_xaxis_transform(), va="top", fontsize=8, color=BLUE)
    a.set_title("FS — 06/05/2019 → 19/11/2026")
    a.legend(loc="lower right", fontsize=8, frameon=True)
    b = ax[1]
    b.step(post["session_date"], post["eq"], where="post", color=GREEN, lw=1.8)
    b.axhline(0, color=GRAY, lw=.8)
    b.set_title("Après la fin des données du lock (déjà lu)")
    b.text(.02, .05, f"PnL de période : {fr(post['daily_pnl_usd'].sum())} USD", transform=b.transAxes, fontsize=9,
           bbox={"facecolor": "white", "edgecolor": "#c5d0dc"})
    for x in ax:
        x.set_ylabel("PnL cumulé (USD)")
        x.grid(axis="y", color=GRID)
        x.xaxis.set_major_formatter(mdates.ConciseDateFormatter(x.xaxis.get_major_locator()))
    fig.suptitle("Equity curves nettes — 10 · N5 MNQ viewer trend (250 USD de risque par trade)", fontweight="bold")
    fig.text(.99, .01, "Contrats entiers, coûts inclus (1,25 USD/côté + 1 tick/côté) ; chaque courbe démarre à 0 USD",
             ha="right", fontsize=8, color=GRAY)
    fig.tight_layout(rect=(0, .03, 1, .95))
    fig.savefig(ASSETS / "10_equity_curve.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- example day
def example_day() -> pd.DataFrame:
    import n5_core as C

    t = pd.read_csv(HERE / "trades.csv").set_index("trade_id").loc[EXAMPLE_TRADE]
    ind = C.Indicators("MNQ")
    p = C.Params()
    b = ind.bars
    sigma = ind.noise(p.noise_days)
    hi_ref, _ = ind.band_refs()
    frame = pd.DataFrame({"ts": b["ts"].dt.tz_localize(None), "date": b["date"], "minute": b["minute"],
                          "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"],
                          "sma50": ind.sma(p.ma_len), "hh8": ind.hh(p.breakout), "er10": ind.er(p.er_len),
                          "noise_upper": hi_ref * (1 + p.noise_mult * sigma), "avg_range": ind.atr(p.atr_len)})
    day = frame[(frame["date"] == pd.Timestamp(t["session_date"])) & frame["minute"].between(9 * 60 + 30, 15 * 60 + 55)].copy()
    sp = pd.read_csv(HERE / "stop_path.csv")
    sp = sp[sp["trade_id"] == EXAMPLE_TRADE].copy()
    sp["ts"] = pd.to_datetime(sp["bar_close_time"]).dt.tz_localize(None)
    # stop level in force during the 5-minute bar that OPENS at ts (the level set at the previous close)
    day["stop_level"] = (sp.set_index("ts")["stop_level"].reindex(day["ts"] + pd.Timedelta(minutes=0), method="ffill").to_numpy())
    entry = pd.Timestamp(t["entry_time"]).tz_localize(None)
    exit_ = pd.Timestamp(t["exit_time"]).tz_localize(None)
    day.loc[day["ts"] < entry, "stop_level"] = np.nan
    day.loc[day["ts"] > exit_, "stop_level"] = np.nan
    day["entry_time"], day["entry_price"] = entry, t["entry_price"]
    day["exit_time"], day["exit_price"] = exit_, t["exit_price"]
    day["initial_stop"], day["quantity"], day["net_pnl_usd"] = t["initial_stop_price"], t["quantity"], t["net_pnl_usd"]
    day.to_csv(HERE / "sheet_example_day.csv", index=False)

    fig, (a, e) = plt.subplots(2, 1, figsize=(11.5, 6.4), dpi=200, sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    x = day["ts"]
    w = pd.Timedelta(minutes=3.4)
    up = day["close"] >= day["open"]
    a.vlines(x, day["low"], day["high"], color=np.where(up, "#6b7a8c", "#b9c2cc"), lw=.8, zorder=2)
    a.bar(x, (day["close"] - day["open"]).abs().clip(lower=.5), bottom=np.minimum(day["open"], day["close"]), width=w,
          color=np.where(up, "#6b7a8c", "#dfe4ea"), edgecolor="#6b7a8c", lw=.5, zorder=3)
    a.plot(x, day["sma50"], color=ORANGE, lw=1.6, label="SMA 50 (5 min)", zorder=4)
    a.plot(x, day["noise_upper"], color=BLUE, lw=1.4, ls="--", label="Bande de bruit haute", zorder=4)
    a.step(x, day["hh8"], where="mid", color=INK2, lw=1, ls=":", label="Plus haut des 8 barres précédentes", zorder=4)
    a.step(x, day["stop_level"], where="post", color=RED, lw=1.8, label="Stop (initial puis suiveur)", zorder=5)
    a.scatter([entry], [t["entry_price"]], marker="^", s=90, color=GREEN, zorder=6, label="Entrée")
    a.scatter([exit_], [t["exit_price"]], marker="v", s=90, color=RED, zorder=6, label="Sortie (stop suiveur)")
    a.annotate(f"entrée {fr(t['entry_price'])}\n{int(t['quantity'])} contrats (R = {fr(t['r_points'], 1)} pts)",
               (entry, t["entry_price"]), xytext=(15, -38), textcoords="offset points", fontsize=8, color=INK,
               arrowprops={"arrowstyle": "-", "color": GRAY})
    a.annotate(f"sortie {fr(t['exit_price'])}\n{fr(t['r_multiple'], 2)} R · {fr(t['net_pnl_usd'])} USD net",
               (exit_, t["exit_price"]), xytext=(10, 22), textcoords="offset points", fontsize=8, color=INK,
               arrowprops={"arrowstyle": "-", "color": GRAY})
    a.set_ylabel("Prix MNQ (points)")
    a.grid(axis="y", color=GRID)
    a.legend(loc="lower right", fontsize=7.5, ncol=2, frameon=True)
    a.set_title(f"Une journée réelle de N5 — {pd.Timestamp(t['session_date']):%d/%m/%Y}, long")
    e.plot(x, day["er10"], color=BLUE, lw=1.4)
    e.axhline(.4, color=RED, ls="--", lw=1)
    e.text(x.iloc[1], .42, "seuil 0,4", color=RED, fontsize=8, va="bottom")
    e.set_ylabel("Efficiency ratio 10")
    e.set_ylim(0, 1)
    e.grid(axis="y", color=GRID)
    e.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    fig.savefig(ASSETS / "10_indicator_viewer_trend.png")
    plt.close(fig)
    return day


# ------------------------------------------------------------------------------------------- parameter heatmaps
def heatmaps() -> None:
    g = pd.read_csv(GRIDS)
    specs = [("breakout_x_er", "breakout", "er_min", "barres du breakout", "ER minimum", (8, .4)),
             ("ma_x_noise_days", "ma_len", "noise_days", "longueur de la SMA", "jours de la bande de bruit", (50, 14)),
             ("stop_x_trail", "stop_mult", "trail_mult", "stop initial (× range moyen)", "stop suiveur (× range moyen)", (2, 3.5))]
    rows = [("MNQ", "2020_plus", "MNQ 2020 → 2026 (fenêtre de l'auteur + 2026)"), ("NQ", "pre2020", "NQ 2010 → 2019 (avant la fenêtre de l'auteur)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.8), dpi=200, gridspec_kw={"hspace": .5, "wspace": .42})
    norm = TwoSlopeNorm(1.0, .6, 1.4)
    for r, (sym, per, label) in enumerate(rows):
        for c, (grid, xa, ya, xl, yl, cur) in enumerate(specs):
            sub = g[(g["symbol"] == sym) & (g["grid"] == grid)].copy()
            sub[ya] = sub[ya].astype(str)
            pv = sub.pivot(index=ya, columns=xa, values=f"{per}__pf")
            pv = pv.loc[sorted(pv.index, key=lambda v: float("inf") if v == "aucun" else float(v))]
            pv.index = [v if v == "aucun" else float(v) for v in pv.index]
            ax = axes[r, c]
            im = ax.imshow(pv.to_numpy(), cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
            ax.set_xticks(range(len(pv.columns)), [f"{v:g}" for v in pv.columns], fontsize=7.5)
            ax.set_yticks(range(len(pv.index)), [v if isinstance(v, str) else f"{v:g}" for v in pv.index], fontsize=7.5)
            for i in range(pv.shape[0]):
                for j in range(pv.shape[1]):
                    v = pv.iat[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.3,
                                color="white" if abs(v - 1) > .2 else INK)
            if cur[0] in pv.columns and cur[1] in pv.index:
                j, i = list(pv.columns).index(cur[0]), list(pv.index).index(cur[1])
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=2))
            ax.set_xlabel(xl, fontsize=8.5)
            ax.set_ylabel(yl, fontsize=8.5)
            if c == 1:
                ax.set_title(label, fontsize=10.5, pad=8)
    cb = fig.colorbar(im, ax=axes, shrink=.6, pad=.015)
    cb.set_label("Profit factor (1 contrat, coûts inclus)")
    fig.suptitle("Grilles de paramètres — profit factor ; le carré noir est la valeur gelée", fontweight="bold")
    fig.savefig(ASSETS / "10_viewer_trend_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- book 9 figures
def book9() -> pd.DataFrame:
    d = pd.read_csv(LOCK / "daily_pnl.csv", parse_dates=["session_date"]).set_index("session_date")
    sleeves = [c for c in d.columns if c != "portfolio_pnl_usd"]
    book8 = d[[c for c in sleeves if c != "mnq_viewer_trend"]].sum(axis=1)
    out = pd.DataFrame({"session_date": d.index, "book8": book8.cumsum().to_numpy(), "book9": d["portfolio_pnl_usd"].cumsum().to_numpy(),
                        "n5": d["mnq_viewer_trend"].cumsum().to_numpy(),
                        "book8_day": book8.to_numpy(), "book9_day": d["portfolio_pnl_usd"].to_numpy()})
    out.to_csv(LOCK / "book9_vs_book8_equity.csv", index=False)
    fig, ax = plt.subplots(figsize=(11.5, 4.4), dpi=200)
    ax.step(out["session_date"], out["book9"], where="post", color="#102b4e", lw=2, label="Book 9 actif (lock 10/12/2026)")
    ax.step(out["session_date"], out["book8"], where="post", color=GRAY, lw=1.6, label="Book 8 (lock 21/11/2026)")
    ax.step(out["session_date"], out["n5"], where="post", color=ORANGE, lw=1.4, label="N5 seule")
    for col, color in (("book9", "#102b4e"), ("book8", GRAY), ("n5", ORANGE)):
        ax.annotate(f"{fr(out[col].iloc[-1], 0)} USD", (out["session_date"].iloc[-1], out[col].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=color, va="center")
    ax.axhline(0, color=GRAY, lw=.8)
    ax.set_ylabel("PnL cumulé (USD)")
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("Fenêtre du lock, 02/01/2024 → 19/03/2026 (572 séances), PnL quotidien net, sleeves séparées")
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.set_xlim(out["session_date"].iloc[0], out["session_date"].iloc[-1] + pd.Timedelta(days=75))
    fig.tight_layout()
    fig.savefig(ASSETS / "book9_equity_lock_window.png")
    plt.close(fig)
    return d


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    equity()
    heatmaps()
    book9()
    example_day()
    print("written:", *(p.name for p in sorted(ASSETS.glob("10_*.png"))), "book9_equity_lock_window.png")


if __name__ == "__main__":
    main()
