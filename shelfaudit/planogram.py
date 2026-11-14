"""F4 (part 2): align the detected rows with the planogram and give every slot a status.

The planogram is a list of rows (top to bottom); each row is a list of expected
SKU ids (left to right).  The shelf photo gives a list of observed rows; each
row is a list of detections.  Both levels are compared with the classic
**Needleman-Wunsch global sequence alignment** (dynamic programming, the same
family as edit distance):

* inner alignment - slots of one planogram row against detections of one
  observed row.  A pair scores +1 when the detection agrees with the expected
  SKU and ``-mismatch_penalty`` otherwise; leaving a slot without a detection
  (*missing*) or a detection without a slot (*extra*) costs ``gap_penalty``.
* outer alignment - planogram rows against observed rows, using the inner
  score as the similarity of two rows.  This keeps the audit usable when the
  detector misses a whole row or finds an extra one.

Statuses of a planogram slot (requirement F4):

==========  ===================================================================
correct     a detection is aligned with the slot and agrees with the expected SKU
misplaced   a detection is aligned with the slot but shows another known product
unknown     a detection is aligned with the slot but was rejected by the open-set test
missing     no detection is aligned with the slot (gap / out of stock)
==========  ===================================================================

Detections that are aligned with no slot are reported separately as *extra*.
"""
from __future__ import annotations

from typing import Callable

CORRECT, MISPLACED, MISSING, UNKNOWN = "correct", "misplaced", "missing", "unknown"
STATUSES = (CORRECT, MISPLACED, MISSING, UNKNOWN)

_DIAG, _UP, _LEFT = 0, 1, 2


def align_sequences(n_a: int, n_b: int, pair_score: Callable[[int, int], float],
                    gap_a: Callable[[int], float], gap_b: Callable[[int], float]):
    """Needleman-Wunsch alignment of sequence A (length ``n_a``) with sequence B (length ``n_b``).

    ``pair_score(i, j)`` is the score for aligning ``A[i]`` with ``B[j]``;
    ``gap_a(i)`` / ``gap_b(j)`` are the (positive) costs of leaving ``A[i]`` /
    ``B[j]`` unaligned.  Returns ``(best_score, pairs)`` where ``pairs`` is the
    left-to-right list of ``(i or None, j or None)``.
    """
    score = [[0.0] * (n_b + 1) for _ in range(n_a + 1)]
    move = [[_DIAG] * (n_b + 1) for _ in range(n_a + 1)]
    for i in range(1, n_a + 1):
        score[i][0], move[i][0] = score[i - 1][0] - gap_a(i - 1), _UP
    for j in range(1, n_b + 1):
        score[0][j], move[0][j] = score[0][j - 1] - gap_b(j - 1), _LEFT
    for i in range(1, n_a + 1):
        for j in range(1, n_b + 1):
            options = (
                (score[i - 1][j - 1] + pair_score(i - 1, j - 1), _DIAG),  # align A[i-1] with B[j-1]
                (score[i - 1][j] - gap_a(i - 1), _UP),                    # A[i-1] stays alone
                (score[i][j - 1] - gap_b(j - 1), _LEFT),                  # B[j-1] stays alone
            )
            score[i][j], move[i][j] = max(options, key=lambda option: option[0])  # ties: first option wins
    pairs, i, j = [], n_a, n_b
    while i > 0 or j > 0:  # walk back from the bottom-right corner
        step = move[i][j]
        if step == _DIAG:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == _UP:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return score[n_a][n_b], pairs


def align_planogram(expected_rows, observed_rows, agree: Callable[[str, int], bool],
                    mismatch_penalty: float = 1.0, gap_penalty: float = 2.0):
    """Two-level alignment.  Returns ``[(expected_row or None, observed_row or None, pairs), ...]``.

    ``agree(sku, detection_index)`` tells whether a detection may be the expected SKU.
    ``pairs`` is the slot/detection alignment of the two rows (``None`` when a row is unmatched).
    """

    def align_two_rows(e: int, o: int):
        slots, detections = expected_rows[e], observed_rows[o]
        return align_sequences(
            len(slots), len(detections),
            pair_score=lambda i, j: 1.0 if agree(slots[i], detections[j]) else -mismatch_penalty,
            gap_a=lambda i: gap_penalty, gap_b=lambda j: gap_penalty)

    inner = [[align_two_rows(e, o) for o in range(len(observed_rows))] for e in range(len(expected_rows))]
    _, row_pairs = align_sequences(
        len(expected_rows), len(observed_rows),
        pair_score=lambda e, o: inner[e][o][0],
        gap_a=lambda e: gap_penalty * len(expected_rows[e]),      # a whole planogram row is missing
        gap_b=lambda o: gap_penalty * len(observed_rows[o]))      # a whole observed row is extra
    return [(e, o, inner[e][o][1] if e is not None and o is not None else None) for e, o in row_pairs]


def audit_planogram(planogram: dict, observations: list[dict], observed_rows: list[list[int]],
                    agree: Callable[[str, int], bool], mismatch_penalty: float = 1.0,
                    gap_penalty: float = 2.0) -> dict:
    """Compare a planogram with the observed shelf and return the compliance report.

    ``observations[k]`` needs the keys ``box``, ``sku`` (best match), ``known`` (open-set
    decision) and ``score``.  ``observed_rows`` holds indices into ``observations``.
    """
    expected_rows = planogram["rows"]
    slots, extras = [], []

    def add_slot(row, position, status, k=None):
        obs = observations[k] if k is not None else None
        expected = expected_rows[row][position]
        if status == CORRECT:
            observed = expected                       # the detection was confirmed to be the expected product
        else:
            observed = obs["sku"] if obs and obs["known"] else None
        slots.append({
            "row": row, "position": position, "expected": expected, "status": status, "observed": observed,
            "score": (obs["score"] if obs else None), "box": (obs["box"] if obs else None), "detection": k,
        })

    def add_extra(row, before_position, k):
        obs = observations[k]
        extras.append({
            "row": row, "before_position": before_position, "observed": (obs["sku"] if obs["known"] else None),
            "score": obs["score"], "box": obs["box"], "detection": k,
        })

    for e, o, pairs in align_planogram(expected_rows, observed_rows, agree, mismatch_penalty, gap_penalty):
        if o is None:                                   # nothing was detected for this planogram row
            for position in range(len(expected_rows[e])):
                add_slot(e, position, MISSING)
        elif e is None:                                 # an observed row that the planogram does not contain
            for k in observed_rows[o]:
                add_extra(None, None, k)
        else:
            next_slot = 0                               # position of the next planogram slot in this row
            for i, j in pairs:
                k = observed_rows[o][j] if j is not None else None
                if i is None:
                    add_extra(e, next_slot, k)
                    continue
                if k is None:
                    status = MISSING
                elif agree(expected_rows[e][i], k):
                    status = CORRECT
                elif not observations[k]["known"]:
                    status = UNKNOWN
                else:
                    status = MISPLACED
                add_slot(e, i, status, k)
                next_slot = i + 1

    slots.sort(key=lambda s: (s["row"], s["position"]))
    counts = {status: sum(s["status"] == status for s in slots) for status in STATUSES}
    summary = {
        "slots": len(slots), **counts, "extra": len(extras),
        "compliance_pct": round(100.0 * counts[CORRECT] / len(slots), 2) if slots else 0.0,
    }
    return {"slots": slots, "extras": extras, "summary": summary}
