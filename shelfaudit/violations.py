"""F5: seeded violation injection - make non-compliant cases with known answers.

GP-180 photos match their planograms, so there is nothing to detect.  We
therefore *edit the planogram* (never the image) and keep a record of every
edit.  After an edit the unchanged photo violates the edited planogram at
exactly the edited places:

========  ======================================  ==================================
edit      what happens to the planogram           what the audit should report
========  ======================================  ==================================
swap      two neighbouring, different SKUs are    both slots: *misplaced*
          exchanged
insert    an extra expected SKU is added          the new slot: *missing*
remove    one slot is deleted                     the product standing there: *extra*
========  ======================================  ==================================

Each shelf row receives at most one edit.  With two edits in one row the answer
would not be unique (a removal followed by an insertion looks exactly like "all
products in between shifted by one"), and A5 needs known answers.  All
randomness comes from one seed.
"""
from __future__ import annotations

import math
import random

from .planogram import CORRECT

EXPECTED_REPORT = {"swap": "misplaced", "insert": "missing", "remove": "extra"}


def inject_violations(planogram: dict, seed, rate_range=(0.10, 0.20), kinds=("swap", "remove", "insert"),
                      catalogue: list[str] | None = None):
    """Edit ``planogram`` at a random rate inside ``rate_range``.

    Returns ``(edited_planogram, truth)``.  ``truth`` lists what was changed::

        {"target_rate": 0.14, "rate": 0.15, "violations": 3,
         "slots":   [{"row": r, "position": p, "kind": "unchanged" | "swap" | "insert", "origin": p_old | None}, ...],
         "removed": [{"row": r, "origin": p_old, "sku": ..., "run": [p_old, ...]}, ...]}

    ``slots`` describes every slot of the *edited* planogram; ``origin`` is its position in
    the original row.  ``run`` holds the original positions of the removed slot and of its
    direct neighbours showing the same SKU (any of these facings may be reported as the extra one).
    """
    rng = random.Random(str(seed))
    rows = [list(row) for row in planogram["rows"]]
    total = sum(len(row) for row in rows)
    rate = rng.uniform(float(rate_range[0]), float(rate_range[1]))
    budget = max(1, round(rate * total))            # number of slots to violate
    # keep the ACTUAL rate inside rate_range whenever a whole number of slots allows it (F5: 10-20 %);
    # plain rounding gave e.g. 1/14 = 7 % or 2/9 = 22 %.  Planograms with < 5 slots cannot reach the range.
    low, high = math.ceil(float(rate_range[0]) * total - 1e-9), math.floor(float(rate_range[1]) * total + 1e-9)
    if 1 <= low <= high:
        budget = min(max(budget, low), high)

    swaps, removes, inserts = {}, set(), {}         # the chosen edits, keyed by (row, original position)
    planogram_skus = sorted({sku for row in rows for sku in row})
    violations = 0
    row_order = list(range(len(rows)))
    rng.shuffle(row_order)

    for r in row_order:                             # one edit per row, rows visited in random order
        if violations >= budget:
            break
        row = rows[r]
        feasible = []
        for kind in kinds:
            if kind == "swap" and budget - violations >= 2 and any(row[p] != row[p + 1] for p in range(len(row) - 1)):
                feasible.append(kind)
            elif kind == "remove" and len(row) >= 2:        # never empty a row completely
                feasible.append(kind)
            elif kind == "insert":
                feasible.append(kind)
        if not feasible:
            continue
        kind = rng.choice(feasible)
        if kind == "swap":
            p = rng.choice([p for p in range(len(row) - 1) if row[p] != row[p + 1]])
            swaps[(r, p)], swaps[(r, p + 1)] = row[p + 1], row[p]
            violations += 2
        elif kind == "remove":
            removes.add((r, rng.randrange(len(row))))
            violations += 1
        else:
            g = rng.randrange(len(row) + 1)         # the new slot goes in front of original position g
            neighbours = {row[g - 1] if g > 0 else None, row[g] if g < len(row) else None}
            pool = [s for s in planogram_skus if s not in neighbours] or \
                   [s for s in (catalogue or []) if s not in neighbours]
            if not pool:
                continue
            inserts[(r, g)] = rng.choice(pool)      # a product that does not stand there on the shelf
            violations += 1

    new_rows, slot_truth, removed_truth = [], [], []
    for r, row in enumerate(rows):
        new_row = []
        for p in range(len(row) + 1):
            if (r, p) in inserts:
                slot_truth.append({"row": r, "position": len(new_row), "kind": "insert", "origin": None})
                new_row.append(inserts[(r, p)])
            if p == len(row):
                break
            if (r, p) in removes:
                run = [p]
                while run[0] - 1 >= 0 and row[run[0] - 1] == row[p]:
                    run.insert(0, run[0] - 1)
                while run[-1] + 1 < len(row) and row[run[-1] + 1] == row[p]:
                    run.append(run[-1] + 1)
                removed_truth.append({"row": r, "origin": p, "sku": row[p], "run": run})
                continue
            kind = "swap" if (r, p) in swaps else "unchanged"
            slot_truth.append({"row": r, "position": len(new_row), "kind": kind, "origin": p})
            new_row.append(swaps.get((r, p), row[p]))
        new_rows.append(new_row)

    truth = {"target_rate": round(rate, 4), "rate": round(violations / total, 4), "violations": violations,
             "slots": slot_truth, "removed": removed_truth}
    return {"rows": new_rows}, truth


def score_injection(truth: dict, report: dict, baseline_report: dict) -> dict:
    """Compare an audit report with the known answers of one injected planogram (A5).

    * swap / insert: detected if the edited slot is flagged (any status except *correct*).
    * remove: detected if the product that stood in the removed slot is now reported as
      *extra*.  "The product" is the detection that the audit of the ORIGINAL planogram
      (``baseline_report``) had aligned with that slot or with a same-SKU neighbour.
    * false alarm: an unchanged slot that is flagged.
    """
    status = {(s["row"], s["position"]): s["status"] for s in report["slots"]}
    baseline_detection = {(s["row"], s["position"]): s["detection"] for s in baseline_report["slots"]}
    extra_detections = {e["detection"] for e in report["extras"]}

    result = {"injected": 0, "detected": 0, "unchanged": 0, "false_alarms": 0, "exact_type": 0,
              "by_kind": {k: {"injected": 0, "detected": 0} for k in ("swap", "insert", "remove")},
              "confusion": {}}                                  # "<truth kind> -> <reported status>": count

    def tally(kind: str, reported: str) -> None:
        key = f"{kind} -> {reported}"
        result["confusion"][key] = result["confusion"].get(key, 0) + 1

    def count(kind: str, detected: bool, exact: bool) -> None:
        result["injected"] += 1
        result["detected"] += int(detected)
        result["exact_type"] += int(exact)
        result["by_kind"][kind]["injected"] += 1
        result["by_kind"][kind]["detected"] += int(detected)

    for slot in truth["slots"]:
        found = status[(slot["row"], slot["position"])]
        tally(slot["kind"], found)
        if slot["kind"] == "unchanged":
            result["unchanged"] += 1
            result["false_alarms"] += int(found != CORRECT)
        else:
            count(slot["kind"], found != CORRECT, found == EXPECTED_REPORT[slot["kind"]])
    for removed in truth["removed"]:
        candidates = {baseline_detection.get((removed["row"], p)) for p in removed["run"]} - {None}
        hits = sorted(candidates & extra_detections)
        if hits:
            extra_detections.discard(hits[0])       # one reported extra can explain only one removal
        count("remove", bool(hits), bool(hits))
        tally("remove", "extra" if hits else "not reported")
    return result
