"""How much to trust a judge: agreement, bias, calibration, and selective evaluation.

Selective evaluation: let the judge decide only when it is confident, send the rest to a
person, and pick the confidence threshold so that the error rate on the judge's decisions is
at most epsilon with probability at least 1 - delta. The threshold is chosen on a calibration
split by fixed-sequence testing (Learn-then-Test, Angelopoulos et al., 2021): thresholds are
tried from strictest to loosest, each must have a Clopper-Pearson upper bound on its error rate
at or below epsilon, and the search stops at the first that does not. Thresholds come from a
fixed grid (steps of 0.05). A naive rule (the
loosest threshold whose observed calibration error is at most epsilon) is shown beside it.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.stats import beta

GRID = np.round(np.arange(1.0, -0.001, -0.05), 2)  # thresholds tried, strictest first


def agreement(pred: list[str], gold: list[str]) -> dict:
    """With ties counted as a third class, and without ties (pairs where either side said tie dropped)."""
    p, g = np.array(pred), np.array(gold)
    no_tie = (p != "tie") & (g != "tie")
    from sklearn.metrics import cohen_kappa_score

    return {
        "n": int(len(p)), "with_ties": round(float(np.mean(p == g)), 4),
        "without_ties": round(float(np.mean(p[no_tie] == g[no_tie])), 4) if no_tie.any() else None, "n_without_ties": int(no_tie.sum()),
        "kappa": round(float(cohen_kappa_score(g, p, labels=["A", "B", "tie"])), 4) if len(set(g) | set(p)) > 1 else None,
    }  # fmt: skip


def human_human(items: list[dict]) -> dict:
    """Agreement between pairs of experts who judged the same comparison."""
    pairs = [(a, b) for it in items for a, b in combinations(it["human"], 2)]
    if not pairs:
        return {"pairs": 0}
    a, b = zip(*pairs)
    out = agreement(list(a), list(b))
    out["pairs"] = out.pop("n")
    return out


def position_bias(calls: list[dict]) -> dict:
    """calls: {'first': verdict when shown in the item's order, 'second': verdict with answers swapped
    (already mapped back to the item's A/B)}. A judge without position bias picks the first-shown
    answer half the time among its decisive calls."""
    shown_first = 0
    decisive = 0
    for c in calls:
        for v, swapped in ((c["first"], False), (c["second"], True)):
            if v in ("A", "B"):
                decisive += 1
                shown_first += (v == "A") != swapped
    consistent = np.mean([c["first"] == c["second"] for c in calls])
    return {
        "consistency": round(float(consistent), 4),
        "prefers_first_shown": round(shown_first / max(decisive, 1), 4),
        "decisive_calls": decisive,
    }


def length_bias(items: list[dict], verdicts: dict[str, str], ratio: float = 1.3) -> dict:
    """Among comparisons where one answer is at least `ratio` times longer: how often the judge and
    the experts pick the longer one."""
    from .data import render

    judge_longer, human_longer = [], []
    for it in items:
        la, lb = (len(render(it[f"conversation_{s}"], it["turn"])[1]) for s in ("a", "b"))
        if max(la, lb) < ratio * max(min(la, lb), 1):
            continue
        longer = "A" if la > lb else "B"
        v = verdicts.get(it["id"])
        if v in ("A", "B"):
            judge_longer.append(v == longer)
        if it["human_majority"] in ("A", "B"):
            human_longer.append(it["human_majority"] == longer)
    return {
        "judge_picks_longer": round(float(np.mean(judge_longer)), 4) if judge_longer else None, "judge_n": len(judge_longer),
        "experts_pick_longer": round(float(np.mean(human_longer)), 4) if human_longer else None, "experts_n": len(human_longer),
    }  # fmt: skip


def ece(conf, correct, bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(conf[idx == b].mean() - correct[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def reliability(conf, correct, bins: int = 5) -> list[dict]:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return [{"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int((idx == b).sum()), "mean_confidence": round(float(conf[idx == b].mean()), 3),
             "accuracy": round(float(correct[idx == b].mean()), 3)} for b in range(bins) if (idx == b).any()]  # fmt: skip


def cross_fitted_isotonic(conf, correct, folds: int = 5, seed: int = 0) -> np.ndarray:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import KFold

    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    out = np.zeros_like(conf)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(conf):
        out[te] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(conf[tr], correct[tr]).predict(conf[te])
    return out


def clopper_pearson_upper(errors: int, n: int, delta: float) -> float:
    return 1.0 if n == 0 else float(beta.ppf(1 - delta, errors + 1, n - errors)) if errors < n else 1.0


def ltt_threshold(conf, correct, eps: float, delta: float, grid=None, min_n: int = 20) -> float:
    """Loosest grid threshold reached by fixed-sequence testing, strictest first; inf if none passes.
    The sequence starts at the strictest threshold that accepts at least `min_n` calibration
    comparisons (a choice that looks only at confidences, not at whether the judge was right)."""
    conf, wrong = np.asarray(conf, float), 1 - np.asarray(correct, float)
    grid = GRID if grid is None else grid
    chosen, started = float("inf"), False
    for t in grid:
        acc = conf >= t
        if not started and acc.sum() < min_n:
            continue
        started = True
        if clopper_pearson_upper(int(wrong[acc].sum()), int(acc.sum()), delta) > eps:
            break
        chosen = float(t)
    return chosen


def naive_threshold(conf, correct, eps: float, grid=None, min_n: int = 20) -> float:
    """Loosest grid threshold whose observed calibration error is at most eps (no confidence bound)."""
    conf, wrong = np.asarray(conf, float), 1 - np.asarray(correct, float)
    grid = GRID if grid is None else grid
    ok = [t for t in grid if (conf >= t).sum() >= min_n and wrong[conf >= t].mean() <= eps]
    return float(min(ok)) if ok else float("inf")


def selective(conf, correct, eps: float, delta: float = 0.1, splits: int = 500, seed: int = 0) -> dict:
    """Repeated calibration/test splits: how much the judge may decide alone, and how often its
    error on those decisions ends up above eps, for the guaranteed and the naive rule."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    rng = np.random.default_rng(seed)
    res = {"ltt": [], "naive": []}
    for _ in range(splits):
        idx = rng.permutation(len(conf))
        cal, te = idx[: len(idx) // 2], idx[len(idx) // 2 :]
        for name, t in (
            ("ltt", ltt_threshold(conf[cal], correct[cal], eps, delta)),
            ("naive", naive_threshold(conf[cal], correct[cal], eps)),
        ):
            acc = conf[te] >= t
            res[name].append((acc.mean(), acc.sum(), (1 - correct[te][acc]).sum()))
    out = {"epsilon": eps, "delta": delta, "splits": splits}
    for name, rows in res.items():
        cov, n_acc, n_wrong = np.array(rows).T
        err = np.divide(n_wrong, n_acc, out=np.zeros_like(n_wrong), where=n_acc > 0)
        out[name] = {
            "automated_share": round(float(cov.mean()), 4),
            # pooled over splits: wrong automated decisions / automated decisions
            "error_on_automated": round(float(n_wrong.sum() / n_acc.sum()), 4) if n_acc.sum() else None,
            "share_of_splits_above_eps": round(float(np.mean(err > eps)), 4),
            "splits_automating_nothing": round(float(np.mean(n_acc == 0)), 4),
        }
    return out


def jury_score(verdict: str, consistent: bool, other: str | None) -> float:
    """1 when the judge gives a position-consistent winner and a second judge names the same winner,
    0.5 when only the first judge commits, 0 when it does not."""
    if verdict not in ("A", "B") or not consistent:
        return 0.0
    return 1.0 if other == verdict else 0.5


def analyse(items: list[dict], rows: list[dict], epsilons=(0.1, 0.15, 0.2), delta: float = 0.1) -> dict:
    by = {r["id"]: r for r in rows}
    its = [it for it in items if it["id"] in by]
    if len(its) < 20:
        raise SystemExit(f"only {len(its)} judged comparisons: run `judge run` first")
    gold = [it["human_majority"] for it in its]
    combined = [by[it["id"]]["combined"]["verdict"] for it in its]
    first = [by[it["id"]]["first"]["verdict"] for it in its]
    with_gpt4 = [it for it in its if it["gpt4_verdict"]]
    rep = {
        "comparisons": len(its), "expert_votes": sum(len(it["human"]) for it in its), "label_mix": dict(Counter(gold)),
        "agreement_with_experts": {
            "Gemini judge (both orders)": agreement(combined, gold),
            "Gemini judge (single call)": agreement(first, gold),
            "gpt-4 (MT-Bench paper's verdicts)": agreement([it["gpt4_verdict"] for it in with_gpt4], [it["human_majority"] for it in with_gpt4]) if with_gpt4 else None,
        },
        "human_human": human_human(its),
        "position_bias": position_bias([{"first": by[it["id"]]["first"]["verdict"], "second": by[it["id"]]["second"]["verdict"]} for it in its]),
        "length_bias": length_bias(its, {it["id"]: v for it, v in zip(its, combined)}),
        "cost": {"calls": 2 * len(its),
                 "mean_seconds_per_call": round(float(np.mean([by[it["id"]][k]["seconds"] for it in its for k in ("first", "second")])), 2),
                 "mean_tokens_per_call": round(float(np.mean([by[it["id"]][k]["tokens"] for it in its for k in ("first", "second")])))},
    }  # fmt: skip

    # Trust is measured where the experts named a winner: there "wrong" is unambiguous. Where the
    # experts' majority is a tie, even two experts agree only about as often as chance allows.
    dec = [it for it in its if it["human_majority"] in ("A", "B")]
    verdict = [by[it["id"]]["combined"]["verdict"] for it in dec]
    consistent = [by[it["id"]]["combined"]["consistent"] for it in dec]
    correct = np.array([v == it["human_majority"] for v, it in zip(verdict, dec)], float)
    policies = {
        "stated confidence": np.array([by[it["id"]]["combined"]["confidence"] for it in dec]),
        "two-judge jury (Gemini + GPT-4)": np.array([jury_score(v, c, it["gpt4_verdict"]) for v, c, it in zip(verdict, consistent, dec)]),
    }
    conf = policies["stated confidence"]
    iso = cross_fitted_isotonic(conf, correct)
    committed = np.array([v in ("A", "B") and c for v, c in zip(verdict, consistent)])
    jury = policies["two-judge jury (Gemini + GPT-4)"] == 1.0
    rep["decisive"] = {
        "comparisons": len(dec),
        "judge_commits": {"share": round(float(committed.mean()), 4), "error": round(float(1 - correct[committed].mean()), 4)},
        "jury_agrees": {"share": round(float(jury.mean()), 4), "error": round(float(1 - correct[jury].mean()), 4) if jury.any() else None},
    }
    rep["calibration"] = {"ece_raw": round(ece(conf, correct), 4), "reliability_raw": reliability(conf, correct),
                          "ece_isotonic": round(ece(iso, correct), 4), "reliability_isotonic": reliability(iso, correct)}  # fmt: skip
    rep["selective"] = {"comparisons": len(dec), "delta": delta,
                        "policies": {name: [selective(score, correct, e, delta) for e in epsilons] for name, score in policies.items()}}  # fmt: skip
    rep["per_item"] = [{"id": it["id"], "gold": it["human_majority"], "verdict": by[it["id"]]["combined"]["verdict"],
                        "confidence": round(float(by[it["id"]]["combined"]["confidence"]), 3), "gpt4": it["gpt4_verdict"]} for it in its]  # fmt: skip
    return rep
