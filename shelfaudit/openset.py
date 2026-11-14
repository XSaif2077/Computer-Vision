"""F3: open-set confidence rules and the validation protocols used to choose them.

Two score matrices are involved (``[n_crops, n_products]``):

* ``S_rank`` decides WHICH product a crop shows - its arg-max is the *anchor* product;
* ``S_os``   decides HOW SURE we are.  It may weight the cues (DINOv2, CLIP, colour)
  differently from the ranking, because the cue mix that ranks best is not always
  the one that separates known from unknown products best.

Rules (``a`` = open-set score of the anchor product, ``o`` = best score of any other product):

==========  =====================================================  ==========================
rule        confidence                                             idea
==========  =====================================================  ==========================
margin      ``a + m * (a - o)``                                     high and unambiguous match
ratio       ``1 - o / a``     (one minus the top-2/top-1 ratio)     scale-free ambiguity
znorm       margin rule on ``z = (s - mu_p) / sigma_p``             class-wise calibration
==========  =====================================================  ==========================

For ``znorm``, ``mu_p`` and ``sigma_p`` are the mean and standard deviation of product
``p``'s similarity to every OTHER gallery product.  A product that looks like many others
(plain white box, flavour family) gets a higher bar automatically - one threshold then
behaves like a per-class threshold without needing per-class training data.

A crop is accepted as *known* when ``confidence >= threshold``.

Validation protocols (thresholds and rules are chosen on validation data only, C4):

* **held-out** - the official A4 protocol: the products of ``splits/gallery_unknown.txt``
  are removed; their crops should be rejected.  Only ~37 validation crops are unknown.
* **leave-product-out (LPO)** - every validation crop is scored twice: once with the full
  gallery (a *known* crop) and once with its own product removed (an *unknown* crop).
  Same question, six times more unknown samples, so the choice is far less noisy.
"""
from __future__ import annotations

import numpy as np

RULES = ("margin", "ratio", "znorm")


def combine(components: dict, weights: dict) -> np.ndarray:
    """Weighted sum of component score matrices (components with weight 0 are skipped)."""
    total = None
    for name, weight in weights.items():
        if not weight:
            continue
        part = float(weight) * components[name]
        total = part if total is None else total + part
    if total is None:
        raise ValueError("all weights are zero")
    return total.astype(np.float32, copy=False)


def cohort_stats(gallery_components: dict, weights: dict, keep=None):
    """Per-product mean / std of the similarity to all other gallery products (for ``znorm``)."""
    matrix = combine(gallery_components, weights).astype(np.float64)
    if keep is not None:
        matrix = matrix[np.ix_(keep, keep)]
    np.fill_diagonal(matrix, np.nan)                       # a product is not its own impostor
    mu = np.nanmean(matrix, axis=0)
    sigma = np.maximum(np.nanstd(matrix, axis=0), 1e-6)
    return mu.astype(np.float32), sigma.astype(np.float32)


def confidence(s_rank: np.ndarray, s_os: np.ndarray, rule: str = "margin", margin: float = 0.0,
               stats=None, exclude=None, anchor: str = "ranking") -> np.ndarray:
    """Open-set confidence of every crop (see module docstring).

    ``anchor="ranking"`` scores the product chosen by the ranking; ``anchor="self"`` scores the
    best product under the open-set scores themselves.  ``exclude[i]`` (optional) is a product
    column treated as absent for crop ``i`` (``-1`` = none): the leave-product-out protocol.
    """
    if rule not in RULES:
        raise ValueError(f"unknown open-set rule {rule!r}; choose one of {RULES}")
    n, n_products = s_rank.shape
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    rows = np.arange(n)
    ranking = s_rank
    scores = s_os
    if rule == "znorm":
        mu, sigma = stats
        scores = (s_os - mu[None, :]) / sigma[None, :]
    if exclude is not None:
        exclude = np.asarray(exclude)
        hit = exclude >= 0
        ranking = ranking.copy()
        scores = scores.copy() if scores is s_os else scores
        ranking[rows[hit], exclude[hit]] = -np.inf
        scores[rows[hit], exclude[hit]] = -np.inf
    anchor = (ranking if anchor == "ranking" else scores).argmax(axis=1)
    best = scores[rows, anchor].astype(np.float64)
    if n_products < 2:
        other = best.copy()
    else:
        others = scores.copy() if scores is s_os else scores
        others[rows, anchor] = -np.inf
        other = others.max(axis=1).astype(np.float64)
        other = np.where(np.isfinite(other), other, best)   # only one product left
    if rule == "ratio":
        safe = np.where(best > 0, best, 1.0)
        return np.where(best > 0, 1.0 - other / safe, -np.inf).astype(np.float32)
    return (best + float(margin) * (best - other)).astype(np.float32)


# --------------------------------------------------------------------------- protocols
def label_columns(skus: list[str], labels: list[str]) -> np.ndarray:
    column = {sku: j for j, sku in enumerate(skus)}
    return np.array([column.get(label, -1) for label in labels], dtype=np.int64)


def lpo_view(s_rank, s_os, skus, labels, rule, margin, stats=None, anchor="ranking") -> dict:
    """Leave-product-out view of a split (every crop is known once and unknown once)."""
    columns = label_columns(skus, labels)
    return {
        "known_conf": confidence(s_rank, s_os, rule, margin, stats, anchor=anchor),
        "correct": s_rank.argmax(axis=1) == columns,
        "unknown_conf": confidence(s_rank, s_os, rule, margin, stats, exclude=columns, anchor=anchor),
    }


def heldout_view(s_rank, s_os, skus, labels, held_out: set, rule, margin, gallery_components=None,
                 weights=None, anchor="ranking") -> dict:
    """Official A4 protocol: remove the held-out products from the gallery."""
    keep = np.array([sku not in held_out for sku in skus])
    kept = [sku for sku in skus if sku not in held_out]
    ranking, scores = s_rank[:, keep], s_os[:, keep]
    stats = cohort_stats(gallery_components, weights, keep) if rule == "znorm" else None
    is_unknown = np.array([label in held_out for label in labels])
    predicted = ranking.argmax(axis=1)
    correct = np.array([kept[p] == label for p, label in zip(predicted, labels)])
    conf = confidence(ranking, scores, rule, margin, stats, anchor=anchor)
    return {"known_conf": conf[~is_unknown], "correct": correct[~is_unknown], "unknown_conf": conf[is_unknown],
            "conf": conf, "is_unknown": is_unknown}


def threshold_for_drop(view: dict, max_drop_pp: float) -> float:
    """Highest threshold that loses at most ``max_drop_pp`` points of known top-1 accuracy."""
    known, correct = view["known_conf"], view["correct"]
    if len(known) == 0:
        return float("-inf")
    allowed = int(np.floor(max_drop_pp / 100.0 * len(known) + 1e-9))   # correct crops we may reject
    kept_scores = np.sort(known[correct])
    if len(kept_scores) == 0:
        return float("-inf")
    if allowed >= len(kept_scores):
        return float(kept_scores[-1]) + 1e-6
    return float(kept_scores[allowed])          # crops strictly below this value are rejected


def auc(view: dict) -> float:
    """P(confidence of a correctly recognised known crop > confidence of an unknown crop)."""
    positive = view["known_conf"][view["correct"]].astype(np.float64)
    negative = view["unknown_conf"].astype(np.float64)
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    greater = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(greater + 0.5 * ties)


def metrics(view: dict, threshold: float) -> dict:
    known, correct, unknown = view["known_conf"], view["correct"], view["unknown_conf"]
    n = max(1, len(known))
    before = correct.sum() / n
    after = (correct & (known >= threshold)).sum() / n
    rejected = float((unknown < threshold).mean()) if len(unknown) else float("nan")
    return {
        "threshold": round(float(threshold), 4),
        "known_top1_before_pct": round(100 * float(before), 2), "known_top1_after_pct": round(100 * float(after), 2),
        "known_top1_drop_pp": round(100 * float(before - after), 2),
        "unknown_rejected_pct": round(100 * rejected, 2),
        "known_crops": int(len(known)), "unknown_crops": int(len(unknown)), "auc": round(auc(view), 4),
    }


def curve(view: dict, points: int = 61) -> list[dict]:
    """Rejection of unknown crops vs. known top-1 drop for a sweep of thresholds (report figure)."""
    values = np.concatenate([view["known_conf"], view["unknown_conf"]])
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return []
    out = []
    for t in np.unique(np.quantile(values, np.linspace(0.0, 1.0, points))):
        m = metrics(view, float(t))
        out.append({"threshold": m["threshold"], "drop_pp": m["known_top1_drop_pp"],
                    "rejected_pct": m["unknown_rejected_pct"]})
    return out


# --------------------------------------------------------------------------- candidate rules
def candidates(ranking_weights: dict, backbones: list[str], base_margin: float) -> dict:
    """Open-set settings tried on validation for the main method.  Name -> settings."""
    weight_sets = {"ranking": dict(ranking_weights)}
    first, rest = backbones[0], backbones[1:]
    for second, layout, hue in [(0.5, 0.0, 0.5), (0.5, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 0.0),
                                (1.0, 0.5, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.5)]:
        weights = {first: 1.0, **{b: second for b in rest}, "layout": layout, "hue": hue}
        key = "+".join(f"{k}{v:g}" for k, v in weights.items() if v)
        if weights != weight_sets["ranking"] and key not in weight_sets:
            weight_sets[key] = weights
    out = {}
    for weight_name, weights in weight_sets.items():
        for rule, margins in (("margin", [0.0, 1.0, 2.0, 4.0]), ("ratio", [0.0]), ("znorm", [0.0, 1.0])):
            for m in margins:
                for anchor in ("ranking", "self"):
                    if weight_name == "ranking" and anchor == "self":
                        continue                              # identical to the ranking anchor
                    name = f"{weight_name}|{rule}" + (f"|m{m:g}" if rule != "ratio" else "") + \
                        ("|self" if anchor == "self" else "")
                    out[name] = {"weights": weights, "rule": rule, "margin_weight": m, "anchor": anchor}
    default = f"ranking|margin|m{float(base_margin):g}"
    if default not in out:
        out[default] = {"weights": dict(ranking_weights), "rule": "margin", "margin_weight": float(base_margin),
                        "anchor": "ranking"}
    return out
