"""Versioned governance files for the 2026-12-10 lock (eight sleeves of 2026-11-21 + N5), and the registry pointer.

New files (earlier ones are never overwritten):
  strategy_registry/execution/netting_rule_20261210_r4.json      r3 logic, MNQ = N1 + N2 + N3 + N5, N5 resting trailing stop
  strategy_registry/forward_monitoring/stop_rule_20261210.json   same rules; N5 and Book 9 thresholds added
  strategy_registry/execution/catastrophe_stop_20261210.json     same order (k = 3); evidence re-checked with N5
and strategy_registry/forward_monitoring/registry.json: active_reference re-pointed to the new lock (members + N5),
the 2026-11-21 lock recorded as superseded.  Also writes SUPERSEDED.md in the 2026-11-21 lock folder.
Run after relock_nine_sleeves_20261210.py.
Command: python research/locked_nine_sleeve_portfolio_20261210/write_governance_20261210.py
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REG = ROOT / "strategy_registry"
PREV_DIR = ROOT / "research" / "locked_eight_sleeve_portfolio_20261121"
LOCK_ID = "nine_sleeve_equal_contract_reference_20261210"
PREV_ID = "eight_sleeve_equal_contract_reference_20261121"
DATE = "2026-12-09"
EFFECTIVE = "2026-12-10"
AUTH = ("explicit user decision of 2026-12-09 ('il faut que tu figes cette strat, on va l'intégrer dès demain si possible au book'; "
        "N5 = Algovibes viewer trend at 250 USD risk; naming N/G/B)")
NETTING_OLD = REG / "execution" / "netting_rule_20261121_r3.json"
NETTING_NEW = REG / "execution" / "netting_rule_20261210_r4.json"
STOP_OLD = REG / "forward_monitoring" / "stop_rule_20261121.json"
STOP_NEW = REG / "forward_monitoring" / "stop_rule_20261210.json"
CAT_OLD = REG / "execution" / "catastrophe_stop_20261121.json"
CAT_NEW = REG / "execution" / "catastrophe_stop_20261210.json"
REGISTRY = REG / "forward_monitoring" / "registry.json"
SPEC = REG / "frozen_strategies" / "n5_mnq_viewer_trend_250.json"
N5 = "mnq_viewer_trend"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_lf(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, data: dict) -> None:
    if path.exists():
        raise SystemExit(f"{rel(path)} exists: versioned files are never overwritten")
    with path.open("w", encoding="utf-8", newline="\n") as f:  # LF: strategy_registry files are hashed on LF bytes
        f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    config_path = HERE / "locked_nine_sleeve_config.json"
    config = load(config_path)
    assert config["portfolio_id"] == LOCK_ID
    n5src = config["sleeve_sources"][N5]
    netting = load(HERE / "netting_check.json")

    # --- netting rule r4
    old = load(NETTING_OLD)
    new = copy.deepcopy(old)
    frozen = {k: v for k, v in old["frozen_files"].items() if "locked_eight_sleeve_portfolio_20261121" not in k}
    for p in (config_path, HERE / "netting_check.json", SPEC, ROOT / n5src["trades"], ROOT / n5src["stop_path"],
              ROOT / n5src["reference_engine"], ROOT / n5src["builder"]):
        frozen[rel(p)] = sha(p)
    rule = dict(old["rule"])
    rule.update({
        "net_target": "per instrument, sum of the signed positions of its active sleeves: MNQ = N1 + N2 + N3 + N5, MGC = G1 + G2, MBT = B1 + B2 + B3; N4 shadow excluded",
        "sizing": "1 contract per sleeve, except N1 (native 1-4 contracts) and N5 (floor(250 / (R x 2)) contracts, R = 2 x mean 5-minute range; 0 = no order while the virtual N5 trade still blocks new N5 signals)",
        "orders": old["rule"]["orders"] + "; N5 stop as an independent resting stop order sized by the effect of the N5 exit on the capped net target, its price replaced after each 5-minute close when the trailing level moves (never loosened); N5 flat at 15:55 by the open of the 15:55 minute",
    })
    new.update({
        "rule_id": "instrument_netting_nine_sleeves_20261210_r4", "status": "ACTIVE_EXECUTION_RULE", "decision_date": DATE,
        "effective_from_session": EFFECTIVE, "decision_authority": AUTH,
        "supersedes_rule": {"rule_id": old["rule_id"], "path": rel(NETTING_OLD), "sha256": sha(NETTING_OLD),
                            "reason": "the superseded rule applies to eight_sleeve_equal_contract_reference_20261121; same logic, N5 added to the MNQ net"},
        "applies_to_portfolio": LOCK_ID, "rule": rule,
        "naming": config["naming"],
        "n5_order_note": f"N5 = mnq_viewer_trend, frozen spec {rel(SPEC)}; parity reference: {n5src['stop_path']} (stop level after each 5-minute close)",
        "frozen_files": frozen,
        "open_points": old["open_points"] + [
            f"N5 adds up to {netting['peak_mnq_net_contracts_uncapped']} MNQ contracts on the lock window (peak net MNQ, all sleeves) and up to 25 contracts in 2019-2020: the 5-lot Combine cap (50 MNQ) and the XFA 2-lot tier (20 MNQ) can bind; the cap policy above applies unchanged",
        ],
    })
    new["evidence"] = dict(old["evidence"], netting_reconciliation_new_book=rel(HERE / "netting_check.json"))
    dump(NETTING_NEW, new)

    # --- stop rule
    sold = load(STOP_OLD)
    th = pd.read_csv(HERE / "stop_rule_thresholds.csv").set_index("series")
    snew = copy.deepcopy(sold)
    snew.update({"rule_id": "sleeve_stop_rule_r2_shadow_20261210", "decision_date": DATE, "decision_authority": AUTH,
                 "applies_to_portfolio": LOCK_ID,
                 "supersedes": {"rule_id": sold["rule_id"], "path": rel(STOP_OLD), "sha256": sha(STOP_OLD),
                                "reason": "same rules and thresholds for the eight sleeves; N5 and Book 9 thresholds added"}})
    snew["rules"] = copy.deepcopy(sold["rules"])
    snew["rules"]["R2_shadow"]["threshold_curve"] = rel(HERE / "r2_threshold_curve.csv")
    snew["rules"]["R2_shadow"]["trigger"] = sold["rules"]["R2_shadow"]["trigger"] + f"; N5 and Book 9 curves added with seed {th.loc['N5', 'source'].split('seed ')[-1].rstrip(')')} (research/locked_nine_sleeve_portfolio_20261210/relock_nine_sleeves_20261210.py)"
    snew["rules"]["R0_alert"]["thresholds_file"] = rel(HERE / "sleeve_stop_rule_thresholds.csv")
    snew["thresholds"]["N5"] = {"sleeve": N5, "R0_126_usd": float(th.loc["N5", "R0_126_usd"]),
                                "R3_120_p05_usd": float(th.loc["N5", "R3_pnl120_p05_usd"]),
                                "R2_maxdd_p01_at_250_usd": float(th.loc["N5", "R2_dd_p01_250_usd"]), "source": th.loc["N5", "source"]}
    snew["code_mapping"] = {k: v["code"] for k, v in config["naming"].items()}
    snew["book_thresholds"] = {"R3_120_p05_usd": float(th.loc["Book 9", "R3_pnl120_p05_usd"]),
                               "R2_maxdd_p01_at_250_usd": float(th.loc["Book 9", "R2_dd_p01_250_usd"]),
                               "source": th.loc["Book 9", "source"], "series": "Book 9 (eight sleeves of 2026-11-21 + N5), 2021-05-03 -> 2026-03-19",
                               "note": "the Book 9 R3 p5 is positive (+857 USD): the book alert fires when the last 120 sessions earn less than that; alert only, no automatic action",
                               "book_8_superseded": sold["book_thresholds"]}
    snew["tracking_start_n5"] = f"first session on or after {EFFECTIVE}"
    snew["evidence_sha256_lf"] = {**sold["evidence_sha256_lf"],
                                  **{rel(HERE / n): sha_lf(HERE / n) for n in ("r2_threshold_curve.csv", "stop_rule_thresholds.csv",
                                                                                 "sleeve_stop_rule_thresholds.csv", "relock_nine_sleeves_20261210.py")}}
    snew["limits"] = sold["limits"] + "; N5 thresholds come from a history in-sample for its author's parameter choice (2020-2025): they are optimistic"
    dump(STOP_NEW, snew)

    # --- catastrophe stop
    cat = load(CAT_OLD)
    chk = load(HERE / "catastrophe_stop_check.json")
    by_k = {r["k"]: r for r in chk["summary"]}
    if any(by_k[3.0][f"triggers_{i}"] for i in ("MNQ", "MGC", "MBT")):
        raise RuntimeError("k = 3 triggers with N5 in the book: the catastrophe stop needs a new decision")
    newcat = copy.deepcopy(cat)
    newcat.update({"rule_id": "catastrophe_stop_k3_20261210", "decision_date": DATE,
                   "decision_authority": AUTH + "; the order itself is unchanged (k = 3, decided 2026-11-15)",
                   "applies_to_portfolio": LOCK_ID, "execution_rule": rel(NETTING_NEW),
                   "supersedes": {"rule_id": cat["rule_id"], "path": rel(CAT_OLD), "sha256": sha(CAT_OLD),
                                  "reason": "same order; re-attached to the nine-sleeve lock, evidence re-checked with N5 in the MNQ net"}})
    newcat["evidence"] = dict(cat["evidence"], n5_recheck={
        "script": rel(HERE / "relock_nine_sleeves_20261210.py"), "output": rel(HERE / "catastrophe_stop_check.json"),
        "sessions": chk["sessions"],
        **{f"triggers_k{str(k).replace('.', '_').replace('_0', '')}": {i: by_k[k][f"triggers_{i}"] for i in ("MNQ", "MGC", "MBT")} for k in (1.5, 2.0, 3.0)}})
    newcat["evidence_sha256_lf"] = {**cat["evidence_sha256_lf"],
                                    **{rel(HERE / n): sha_lf(HERE / n) for n in ("relock_nine_sleeves_20261210.py", "catastrophe_stop_check.json")}}
    dump(CAT_NEW, newcat)

    # --- registry (living file, updated in place as in previous relocks)
    reg = load(REGISTRY)
    ref = reg["active_reference"]
    if ref["portfolio_id"] != PREV_ID:
        raise SystemExit(f"registry points to {ref['portfolio_id']}, expected {PREV_ID}")
    earlier = ref.get("earlier_superseded_references", [])
    earlier.append(ref["superseded_reference"])
    members = list(ref["members"])
    members.insert(3, N5)
    ref.update({"portfolio_id": LOCK_ID, "canonical_lock": {"path": rel(config_path), "sha256": sha(config_path)},
                "execution_rule": rel(NETTING_NEW), "protective_orders": [rel(CAT_NEW)], "stop_rule": rel(STOP_NEW),
                "members": members, "member_codes": {m: config["naming"][m]["code"] for m in members},
                "prospective_start_after_n5": DATE,
                "superseded_reference": {"portfolio_id": PREV_ID, "path": rel(PREV_DIR / "locked_eight_sleeve_config.json"),
                                         "sha256": sha(PREV_DIR / "locked_eight_sleeve_config.json")},
                "earlier_superseded_references": earlier,
                "note": "This registry does not copy or modify the sleeve definitions; the linked canonical lock remains authoritative."})
    for entry in reg["forward_monitoring"]:
        if entry["id"] == "mnq_atr_trend_flip":
            entry["code"] = "N4"
    with REGISTRY.open("w", encoding="utf-8", newline="\n") as f:  # the registry is LF
        f.write(json.dumps(reg, indent=2, ensure_ascii=False) + "\n")

    sup = PREV_DIR / "SUPERSEDED.md"
    if not sup.exists():
        sup.write_text(
            f"# Superseded on {DATE}\n\n"
            f"This lock ({PREV_ID}) is no longer the active reference. It is superseded by "
            f"`{LOCK_ID}` (research/locked_nine_sleeve_portfolio_20261210/), effective from the session of {EFFECTIVE}: "
            "the same eight sleeves plus N5 `mnq_viewer_trend` (250 USD risk).\n\n"
            "Nothing in this folder is modified; it stays for audit and is reproduced exactly by the new lock script.\n",
            encoding="utf-8", newline="\n")
    print("written:", rel(NETTING_NEW), rel(STOP_NEW), rel(CAT_NEW), "registry re-pointed,", rel(sup))


if __name__ == "__main__":
    main()
