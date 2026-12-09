"""Lock nine_sleeve_equal_contract_reference_20261210: the eight sleeves of 2026-11-21 + N5 mnq_viewer_trend (250 USD)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "research" / "locked_nine_sleeve_portfolio_20261210"
PREV = ROOT / "research" / "locked_eight_sleeve_portfolio_20261121"
N5_DIR = ROOT / "research" / "signal_sheet_10_n5_viewer_trend"
REGISTRY = ROOT / "strategy_registry" / "forward_monitoring" / "registry.json"
R4 = ROOT / "strategy_registry" / "execution" / "netting_rule_20261210_r4.json"
R3 = ROOT / "strategy_registry" / "execution" / "netting_rule_20261121_r3.json"
STOP = ROOT / "strategy_registry" / "forward_monitoring" / "stop_rule_20261210.json"
CAT = ROOT / "strategy_registry" / "execution" / "catastrophe_stop_20261210.json"
SPEC = ROOT / "strategy_registry" / "frozen_strategies" / "n5_mnq_viewer_trend_250.json"
N5 = "mnq_viewer_trend"
SHADOW = "mnq_atr_trend_flip"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _config() -> dict:
    return _json(LOCK / "locked_nine_sleeve_config.json")


def test_manifest_hashes() -> None:
    for path, expected in _json(LOCK / "lock_manifest.json")["files"].items():
        assert _sha256(ROOT / path) == expected, f"{path} changed since the lock"


def test_config_adds_only_n5() -> None:
    config, prev = _config(), _json(PREV / "locked_eight_sleeve_config.json")
    assert config["status"] == "LOCKED_ACTIVE_REFERENCE"
    assert config["supersedes_active_reference"] == prev["portfolio_id"]
    assert set(config["mapping"]) == set(prev["mapping"]) | {N5} and SHADOW not in config["mapping"]
    for sleeve, src in prev["sleeve_sources"].items():
        assert config["sleeve_sources"][sleeve] == src
    assert config["naming"][N5]["code"] == "N5" and config["naming"]["mnq_orb_vwap_atr"]["code"] == "N1"
    assert config["naming"][SHADOW]["code"] == "N4"


def test_n5_sources_are_frozen() -> None:
    src = _config()["sleeve_sources"][N5]
    for key in ("specification", "reference_engine", "builder", "data", "daily_source", "trades", "stop_path", "summary"):
        assert _sha256(ROOT / src[key]) == src[f"{key}_sha256"], f"N5 {key} changed"
    spec = _json(SPEC)
    assert spec["sizing"]["budget_usd"] == 250.0


def test_daily_pnl_extends_the_previous_lock_exactly() -> None:
    new = pd.read_csv(LOCK / "daily_pnl.csv", parse_dates=["session_date"]).set_index("session_date")
    old = pd.read_csv(PREV / "daily_pnl.csv", parse_dates=["session_date"]).set_index("session_date")
    assert new.index.equals(old.index) and len(new) == 572
    eight = [c for c in old.columns if c != "portfolio_pnl_usd"]
    assert np.allclose(new[eight].to_numpy(), old[eight].to_numpy(), atol=1e-6)
    assert np.allclose(new["portfolio_pnl_usd"], new[eight + [N5]].sum(axis=1), atol=1e-6)
    trades = pd.read_csv(N5_DIR / "trades.csv")
    d = pd.to_datetime(trades["session_date"])
    window = trades[trades["executed"] & (d >= "2024-01-02") & (d <= "2026-03-19")]
    assert abs(window["net_pnl_usd"].sum() - new[N5].sum()) < 1e-6
    assert abs(new[N5].sum() - 15313.0) < 1e-6


def test_previous_lock_reproduced_on_the_same_paths() -> None:
    summary = pd.read_csv(LOCK / "topstep_summary.csv")
    same = summary[(summary["sampler"] == "eight_20261121_sessions") & (summary["block"].astype(str) == "pooled")]
    published = pd.read_csv(PREV / "topstep_reference_metrics.csv").set_index("horizon")
    for h in (35, 60):
        row = same[(same["scenario"] == "eight_20261121") & (same["horizon"] == h)].iloc[0]
        assert row["pass_probability"] == published.loc[h, "pass_probability"]
    risk = pd.read_csv(LOCK / "book_risk_comparison.csv").set_index("book")
    assert abs(risk.loc["eight_20261121", "net_pnl_usd"] - 31639.46) < 1e-6


def test_netting_and_catastrophe() -> None:
    check = _json(LOCK / "netting_check.json")
    assert check["sessions"] == 572 and abs(check["n5_separate_net_usd"] - 15313.0) < 1e-6
    assert abs(check["gross_usd"] - (check["separate_net_usd"] + check["separate_costs_usd"])) < 1e-6
    cat = _json(LOCK / "catastrophe_stop_check.json")
    k3 = next(r for r in cat["summary"] if r["k"] == 3.0)
    assert all(k3[f"triggers_{i}"] == 0 for i in ("MNQ", "MGC", "MBT"))


def test_governance_files() -> None:
    r4, r3 = _json(R4), _json(R3)
    assert r4["applies_to_portfolio"] == _config()["portfolio_id"] and r4["supersedes_rule"]["sha256"] == _sha256(R3)
    assert "N5" in r4["rule"]["net_target"]
    for key in ("caps", "cap_policy", "overlays"):
        assert r4["rule"][key] == r3["rule"][key]
    for path, expected in r4["frozen_files"].items():
        assert _sha256(ROOT / path) == expected, f"{path} changed since the r4 netting rule was frozen"
    stop = _json(STOP)
    assert "N5" in stop["thresholds"] and stop["applies_to_portfolio"] == _config()["portfolio_id"]
    old_stop = _json(ROOT / "strategy_registry" / "forward_monitoring" / "stop_rule_20261121.json")
    for code, t in old_stop["thresholds"].items():
        assert stop["thresholds"][code] == t
    cat = _json(CAT)
    assert cat["rule"]["k"] == 3.0 and cat["applies_to_portfolio"] == _config()["portfolio_id"]


def test_registry_points_to_this_lock() -> None:
    ref = _json(REGISTRY)["active_reference"]
    assert ref["portfolio_id"] == _config()["portfolio_id"]
    assert ref["canonical_lock"]["path"] == "research/locked_nine_sleeve_portfolio_20261210/locked_nine_sleeve_config.json"
    assert _sha256(ROOT / ref["canonical_lock"]["path"]) == ref["canonical_lock"]["sha256"]
    assert ref["execution_rule"] == "strategy_registry/execution/netting_rule_20261210_r4.json"
    assert ref["stop_rule"] == "strategy_registry/forward_monitoring/stop_rule_20261210.json"
    assert ref["protective_orders"] == ["strategy_registry/execution/catastrophe_stop_20261210.json"]
    assert ref["superseded_reference"]["portfolio_id"] == "eight_sleeve_equal_contract_reference_20261121"
    assert _sha256(ROOT / ref["superseded_reference"]["path"]) == ref["superseded_reference"]["sha256"]
    assert SHADOW not in ref["members"] and sorted(ref["members"]) == sorted(_config()["mapping"])
    assert ref["member_codes"][N5] == "N5"
