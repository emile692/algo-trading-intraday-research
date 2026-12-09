"""Loading and plotting helpers for the client notebook (keeps the notebook cells short)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE))
import strategy as S  # noqa: E402

# reference palette (dataviz skill): categorical slots 1-2, diverging blue <-> red with gray midpoint
COLORS = {"MNQ": "#257de0", "NQ": "#f47230", "random": "#b4b4b4", "ink": "#191919", "ink2": "#666666",
          "grid": "#e7e7e7", "axis": "#c2c2c2", "neg": "#dc3c3d", "pos": "#1b64be"}
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#b3261e", "#ec4647", "#f4a5a5", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"])

PERIOD_LABELS = {"pre2020": "Avant 2020", "2020_2025": "2020-2025", "2026": "2026", "2020_plus": "2020 → fin", "full": "Tout"}


def style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "axes.edgecolor": COLORS["axis"], "axes.linewidth": 0.8, "axes.labelcolor": COLORS["ink2"],
        "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlecolor": COLORS["ink"], "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": COLORS["grid"],
        "grid.linewidth": 0.6, "xtick.color": COLORS["ink2"], "ytick.color": COLORS["ink2"], "legend.frameon": False,
        "lines.linewidth": 2.0,
    })
    pd.set_option("display.precision", 2)


def load() -> dict:
    d = {name: pd.read_csv(RES / f"{name}.csv") for name in
         ("summary_periods", "yearly", "random_direction", "grids", "costs", "exit_variants", "concentration", "data_coverage")}
    d["meta"] = json.loads((RES / "meta.json").read_text(encoding="utf-8"))
    d["trades"] = {sym: pd.read_parquet(RES / f"trades_{sym}_central.parquet") for sym in ("MNQ", "NQ")}
    d["trades_no_trail"] = {sym: pd.read_parquet(RES / f"trades_{sym}_sans_trailing.parquet") for sym in ("MNQ", "NQ")}
    return d


# ------------------------------------------------------------------------------------------- tables
def video_vs_us(d: dict) -> pd.DataFrame:
    s = d["summary_periods"].set_index(["symbol", "period"])

    def g(sym, per, k):
        try:
            return s.loc[(sym, per), k]
        except KeyError:
            return np.nan

    rows = [
        ("Trades 2020 → fin", "1 020", g("MNQ", "2020_plus", "trades"), g("NQ", "2020_plus", "trades")),
        ("R total 2020-2025", "+154 (auteur) / +156 (Algovibes)", g("MNQ", "2020_2025", "total_r"), g("NQ", "2020_2025", "total_r")),
        ("R total 2026", "+33 (auteur) / +41 (Algovibes)", g("MNQ", "2026", "total_r"), g("NQ", "2026", "total_r")),
        ("R total 2020 → fin", "+197", g("MNQ", "2020_plus", "total_r"), g("NQ", "2020_plus", "total_r")),
        ("Profit factor 2020 → fin", "1.4", g("MNQ", "2020_plus", "pf"), g("NQ", "2020_plus", "pf")),
        ("% trades gagnants", "40 %", 100 * g("MNQ", "2020_plus", "win_rate"), 100 * g("NQ", "2020_plus", "win_rate")),
        ("Drawdown max (R)", "21", g("MNQ", "2020_plus", "max_dd_r"), g("NQ", "2020_plus", "max_dd_r")),
        ("Pertes consécutives max", "12", g("MNQ", "2020_plus", "losing_streak"), g("NQ", "2020_plus", "losing_streak")),
        ("Jours max sans nouveau plus haut", "304", g("MNQ", "2020_plus", "days_between_highs"), g("NQ", "2020_plus", "days_between_highs")),
    ]
    t = pd.DataFrame(rows, columns=["Mesure", "Vidéo", "MNQ (nous)", "NQ (nous)"]).set_index("Mesure")
    for c in ("MNQ (nous)", "NQ (nous)"):
        t[c] = t[c].map(lambda v: "—" if pd.isna(v) else (f"{v:+.0f}" if abs(v) >= 10 and not float(v).is_integer() else f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"))
    return t


def period_table(d: dict) -> pd.DataFrame:
    s = d["summary_periods"].copy()
    s["Période"] = s["period"].map(PERIOD_LABELS)
    s = s[s["trades"] > 0]
    cols = {"trades": "Trades", "total_r": "R total", "avg_r": "R moyen", "pf": "Profit factor", "win_rate": "% gagnants",
            "max_dd_r": "DD max (R)", "losing_streak": "Pertes d'affilée", "days_between_highs": "Jours sans plus haut",
            "cost_r": "Coût moyen (R)"}
    out = s.set_index(["symbol", "Période"])[list(cols)].rename(columns=cols)
    out["% gagnants"] = (100 * out["% gagnants"]).round(1)
    return out.round(2)


# ------------------------------------------------------------------------------------------- charts
def _daily(t: pd.DataFrame) -> pd.Series:
    return t.groupby("date")["r"].sum().sort_index()


def equity(d: dict, start: str | None = None, end: str | None = None, symbols=("MNQ", "NQ"), title: str = "", shade: bool = False, key: str = "trades"):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for sym in symbols:
        t = S.period(d[key][sym], start, end)
        if t.empty:
            continue
        eq = _daily(t).cumsum()
        ax.plot(eq.index, eq.values, color=COLORS[sym], label=sym)
        ax.annotate(f"{sym}  {eq.iloc[-1]:+.0f} R", (eq.index[-1], eq.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    color=COLORS["ink"], va="center", fontsize=9)
    if shade:
        ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2025-12-31"), color="#f1f1f1", zorder=0, lw=0)
        last = max(pd.Timestamp(d[key][s]["date"].max()) for s in symbols)
        ax.axvspan(pd.Timestamp("2026-01-01"), last, color="#e2e2e2", zorder=0, lw=0)
        y0 = ax.get_ylim()[0]
        for x, txt in ((pd.Timestamp("2010-09-01"), "Avant 2020 : jamais testé"), (pd.Timestamp("2020-03-01"), "Recherche de l'auteur 2020-2025"),
                       (pd.Timestamp("2026-01-10"), "2026")):
            ax.text(x, y0, txt, color=COLORS["ink2"], fontsize=8.5, va="bottom")
    ax.axhline(0, color=COLORS["axis"], lw=0.8)
    ax.set_ylabel("R cumulés (net de coûts)")
    ax.set_title(title)
    if len(symbols) > 1:
        ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def yearly_bars(d: dict, symbols=("MNQ", "NQ")):
    y = d["yearly"].pivot(index="year", columns="symbol", values="total_r").reindex(columns=list(symbols))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.38
    x = np.arange(len(y))
    for i, sym in enumerate(symbols):
        vals = y[sym].to_numpy()
        ax.bar(x + (i - 0.5) * w, np.nan_to_num(vals), width=w - 0.04, color=COLORS[sym], label=sym)
    ax.set_xticks(x, y.index.astype(str))
    ax.axhline(0, color=COLORS["ink2"], lw=0.8)
    ax.set_ylabel("R net de l'année")
    ax.set_title("R par année civile (2019 MNQ = mai-déc. ; 2026 MNQ = jusqu'au 19/11, NQ = jusqu'au 20/03)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def random_hist(d: dict, sym: str, per: str = "2020_plus"):
    r = d["random_direction"]
    r = r[r["symbol"] == sym][f"{per}__total_r"]
    real = d["summary_periods"].set_index(["symbol", "period"]).loc[(sym, per), "total_r"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(r, bins=30, color=COLORS["random"], edgecolor="white", linewidth=1.5)
    ax.axvline(real, color=COLORS[sym], lw=2.5)
    ax.axvline(r.median(), color=COLORS["ink2"], lw=1, ls="--")
    ax.text(real, ax.get_ylim()[1] * 0.95, f"  stratégie {real:+.0f} R", color=COLORS["ink"], va="top")
    ax.text(r.median(), ax.get_ylim()[1] * 0.80, f"  médiane hasard {r.median():+.0f} R", color=COLORS["ink2"], va="top")
    ax.set_xlabel("R total avec une direction tirée à pile ou face (mêmes signaux, mêmes sorties)")
    ax.set_ylabel("Tirages")
    ax.set_title(f"{sym} · {PERIOD_LABELS[per]} · 200 tirages aléatoires de la direction")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig, float((r >= real).mean()), float(r.median()), float(r.max())


def _fmt_axis(vals, name):
    out = []
    for v in vals:
        if name in ("first_signal_close", "last_signal_close"):
            v = int(float(v))
            out.append(f"{v // 60}:{v % 60:02d}")
        elif v == "aucun":
            out.append("aucun")
        else:
            f = float(v)
            out.append(f"{f:g}")
    return out


def heatmap(ax, g: pd.DataFrame, px: str, py: str, value: str, central: dict, title: str, fmt="{:+.0f}", vlim=None):
    def order(col):
        vals = g[col].unique().tolist()
        num = [v for v in vals if v != "aucun"]
        try:
            num = sorted(num, key=float)
        except (TypeError, ValueError):
            num = sorted(num)
        return (["aucun"] if "aucun" in vals else []) + num

    xs, ys = order(px), order(py)
    M = g.pivot_table(index=py, columns=px, values=value, aggfunc="first").reindex(index=ys, columns=xs)
    v = M.to_numpy(dtype=float)
    lim = vlim or max(1.0, np.nanmax(np.abs(v)))
    ax.imshow(v, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto", origin="lower")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                shade = abs(v[i, j]) / lim
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=8.5,
                        color="white" if shade > 0.6 else COLORS["ink"])
    ax.set_xticks(range(len(xs)), _fmt_axis(xs, px))
    ax.set_yticks(range(len(ys)), _fmt_axis(ys, py))
    ax.set_xlabel(px)
    ax.set_ylabel(py)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cx, cy = central.get(px), central.get(py)
    try:
        j = [str(x) for x in _fmt_axis(xs, px)].index(_fmt_axis([cx], px)[0])
        i = [str(y) for y in _fmt_axis(ys, py)].index(_fmt_axis([cy], py)[0])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=COLORS["ink"], lw=2))
    except (ValueError, IndexError):
        pass
    ax.set_title(title, fontsize=10)


def heatmap_panel(d: dict, name: str, px: str, py: str, value_suffix: str = "total_r"):
    g = d["grids"]
    g = g[g["grid"] == name]
    central = {k: ("aucun" if v is None or v == "aucun" else v) for k, v in d["meta"]["central"].items()}
    panels = [("MNQ", "2020_plus", "MNQ · 2020 → nov. 2026"), ("NQ", "2020_plus", "NQ · 2020 → mars 2026"),
              ("NQ", "pre2020", "NQ · 2010 → 2019 (jamais testé)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.2 + 0.32 * g[py].nunique()))
    for ax, (sym, per, title) in zip(axes, panels):
        gg = g[g["symbol"] == sym]
        heatmap(ax, gg, px, py, f"{per}__{value_suffix}", central, title)
    fig.suptitle(f"R total net selon {px} × {py}  ·  cadre noir = réglage de la vidéo", x=0.01, ha="left",
                 fontsize=11.5, fontweight="semibold", color=COLORS["ink"])
    fig.tight_layout()
    return fig


def grid_distribution(d: dict, name: str):
    g = d["grids"]
    g = g[g["grid"] == name]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.4), sharey=False)
    panels = [("MNQ", "2020_plus", "MNQ · 2020 → fin"), ("NQ", "2020_plus", "NQ · 2020 → fin"), ("NQ", "pre2020", "NQ · 2010-2019")]
    stats = []
    for ax, (sym, per, title) in zip(axes, panels):
        v = g[g["symbol"] == sym][f"{per}__total_r"]
        ax.hist(v, bins=30, color=COLORS[sym], edgecolor="white", linewidth=1.2)
        ax.axvline(0, color=COLORS["ink"], lw=1)
        ax.set_title(f"{title} · {(v > 0).mean():.0%} positives", fontsize=10)
        ax.set_xlabel("R total net")
        ax.grid(axis="x", visible=False)
        stats.append({"Panneau": title, "Combinaisons": len(v), "% positives": round(100 * (v > 0).mean(), 1),
                      "Pire": round(v.min(), 1), "Médiane": round(v.median(), 1), "Meilleure": round(v.max(), 1)})
    fig.tight_layout()
    return fig, pd.DataFrame(stats).set_index("Panneau")


def costs_chart(d: dict):
    c = d["costs"]
    labels = {"sans_cout": "Aucun coût", "1_tick_plus_commission": "1 tick + commission\n(référence)",
              "2_ticks_plus_commission": "2 ticks + commission", "1_point_par_fill_plus_commission": "1 point par fill\n(×4, test vidéo)",
              "2_points_par_fill_plus_commission": "2 points par fill\n(×8)"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, per, title in ((axes[0], "2020_plus", "2020 → fin"), (axes[1], "pre2020", "Avant 2020 (NQ 2010-2019 ; MNQ = mai-déc. 2019 seulement)")):
        x = np.arange(len(labels))
        for i, sym in enumerate(("MNQ", "NQ")):
            cc = c[c["symbol"] == sym].set_index("scenario").reindex(list(labels))[f"{per}__total_r"]
            ax.bar(x + (i - 0.5) * 0.38, cc.fillna(0).to_numpy(), width=0.34, color=COLORS[sym], label=sym)
            for xi, v in zip(x, cc.to_numpy()):
                if np.isfinite(v) and v != 0:
                    ax.text(xi + (i - 0.5) * 0.38, v, f"{v:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=8, color=COLORS["ink"])
        ax.set_xticks(x, list(labels.values()), fontsize=8.5)
        ax.axhline(0, color=COLORS["ink2"], lw=0.8)
        ax.set_title(f"R total net · {title}")
        ax.legend()
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def underwater(d: dict, sym: str, start=None, end=None):
    t = S.period(d["trades"][sym], start, end)
    eq = _daily(t).cumsum()
    dd = eq - eq.cummax()
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.fill_between(dd.index, dd.values, 0, color=COLORS["neg"], alpha=0.35, lw=0)
    ax.plot(dd.index, dd.values, color=COLORS["neg"], lw=1)
    ax.set_ylabel("Sous le plus haut (R)")
    ax.set_title(f"{sym} · distance au dernier plus haut d'equity")
    fig.tight_layout()
    return fig


def concentration_chart(d: dict):
    c = d["concentration"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for sym, per, ls in (("MNQ", "2020_plus", "-"), ("NQ", "2020_plus", "-"), ("NQ", "pre2020", "--")):
        cc = c[(c["symbol"] == sym) & (c["period"] == per)]
        ax.plot(100 * cc["top_share_removed"], cc["total_r"], color=COLORS[sym], ls=ls, marker="o", ms=6,
                label=f"{sym} · {PERIOD_LABELS[per]}")
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_xlabel("% des meilleurs trades retirés")
    ax.set_ylabel("R total restant")
    ax.set_title("Dépendance aux gros jours de tendance")
    ax.legend()
    fig.tight_layout()
    return fig


def r_distribution(d: dict, sym: str, per="2020_plus"):
    a, b = {"2020_plus": ("2020-01-01", None), "pre2020": (None, "2019-12-31")}[per]
    r = S.period(d["trades"][sym], a, b)["r"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    bins = np.arange(-1.6, max(6.0, r.max()) + 0.2, 0.2)
    ax.hist(r.clip(upper=bins[-1]), bins=bins, color=COLORS[sym], edgecolor="white", linewidth=1)
    ax.axvline(0, color=COLORS["ink"], lw=0.8)
    ax.axvline(r.median(), color=COLORS["ink2"], ls="--", lw=1)
    ax.text(r.median(), ax.get_ylim()[1] * 0.92, f"  médiane {r.median():+.2f} R", color=COLORS["ink2"])
    ax.set_xlabel("R par trade (net)")
    ax.set_ylabel("Trades")
    ax.set_title(f"{sym} · {PERIOD_LABELS[per]} · distribution des trades")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def usd_equity(d: dict):
    t = S.period(d["trades"]["MNQ"], "2020-01-01", None)
    eq = t.groupby("date")["usd"].sum().cumsum()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(eq.index, eq.values, color=COLORS["MNQ"])
    ax.annotate(f"{eq.iloc[-1]:,.0f} USD".replace(",", " "), (eq.index[-1], eq.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center")
    ax.axhline(0, color=COLORS["axis"], lw=0.8)
    ax.set_ylabel("USD cumulés")
    ax.set_title("MNQ · 200 USD risqués par trade, contrats entiers (0 contrat = trade non pris)")
    fig.tight_layout()
    return fig, t


def risk_points_by_year(d: dict):
    """Median stop distance (= 1 R) in index points, per year: explains why a fixed cost in points weighs more before 2020."""
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for sym in ("NQ", "MNQ"):
        t = d["trades"][sym]
        m = t.groupby("year")["risk_pts"].median()
        ax.plot(m.index, m.values, color=COLORS[sym], marker="o", ms=6, label=sym)
    ax.set_ylabel("1 R médian (points d'indice)")
    ax.set_title("Taille du stop (1 R) en points : environ 10 fois plus petite en 2010-2013 qu’en 2025")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def exit_equity(d: dict, sym: str, start=None, end=None, title=""):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for key, lab, color in (("trades", "Trailing 3,5 × range (vidéo)", COLORS[sym]), ("trades_no_trail", "Sans trailing : stop initial + sortie 15:55", COLORS["ink2"])):
        t = S.period(d[key][sym], start, end)
        eq = _daily(t).cumsum()
        ax.plot(eq.index, eq.values, color=color, label=lab)
        ax.annotate(f"{eq.iloc[-1]:+.0f} R", (eq.index[-1], eq.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axhline(0, color=COLORS["axis"], lw=0.8)
    ax.set_ylabel("R cumulés")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig
