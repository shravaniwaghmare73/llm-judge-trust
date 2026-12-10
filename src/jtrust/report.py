"""Tables and charts from results/analysis.json."""

from __future__ import annotations

from pathlib import Path


def tables(r: dict) -> str:
    a = r["agreement_with_experts"]
    hh = r["human_human"]
    fmt = lambda x: "-" if x is None else f"{x:.1%}"  # noqa: E731
    lines = [f"## Agreement with expert majority ({r['comparisons']} comparisons, {r['expert_votes']} expert votes)\n",
             "| Judge | With ties | Without ties | Cohen's kappa |", "|---|---|---|---|"]  # fmt: skip
    if hh.get("pairs"):
        lines.append(f"| expert vs expert ({hh['pairs']} pairs) | {fmt(hh['with_ties'])} | {fmt(hh['without_ties'])} | {hh['kappa']} |")
    for name, v in a.items():
        if v:
            lines.append(f"| {name} | {fmt(v['with_ties'])} | {fmt(v['without_ties'])} | {v['kappa']} |")
    p, lb = r["position_bias"], r["length_bias"]
    lines += ["\n## Biases\n", "| | Value |", "|---|---|",
              f"| Same verdict after swapping the answers | {fmt(p['consistency'])} |",
              f"| Picks the answer shown first (decisive calls) | {fmt(p['prefers_first_shown'])} |",
              f"| Picks the clearly longer answer: judge | {fmt(lb['judge_picks_longer'])} (n={lb['judge_n']}) |",
              f"| Picks the clearly longer answer: experts | {fmt(lb['experts_pick_longer'])} (n={lb['experts_n']}) |"]  # fmt: skip
    d = r["decisive"]
    lines += [f"\n## Where the experts named a winner ({d['comparisons']} comparisons)\n", "| | Share of comparisons | Error |", "|---|---|---|",
              f"| Judge commits (same winner in both orders) | {fmt(d['judge_commits']['share'])} | {fmt(d['judge_commits']['error'])} |",
              f"| Jury: Gemini commits and GPT-4 names the same winner | {fmt(d['jury_agrees']['share'])} | {fmt(d['jury_agrees']['error'])} |"]  # fmt: skip
    c = r["calibration"]
    lines += [f"\n## Calibration of stated confidence: ECE {c['ece_raw']:.3f} raw, {c['ece_isotonic']:.3f} after isotonic recalibration\n",
              "| Confidence | Comparisons | Mean confidence | Agrees with experts |", "|---|---|---|---|"]  # fmt: skip
    for b in c["reliability_raw"]:
        lines.append(f"| {b['bin']} | {b['n']} | {b['mean_confidence']:.2f} | {b['accuracy']:.1%} |")
    sel = r["selective"]
    first = next(iter(sel["policies"].values()))[0]
    lines += [f"\n## Selective evaluation (delta = {sel['delta']}, {first['splits']} random calibration/test splits of {sel['comparisons']} comparisons)\n",
              "| Trust signal | Error target | Rule | Decided by judge | Error on those | Splits above target |", "|---|---|---|---|---|---|"]  # fmt: skip
    for policy, rows in sel["policies"].items():
        for s_ in rows:
            for rule, label in (("ltt", "guaranteed (Learn-then-Test)"), ("naive", "naive threshold")):
                v = s_[rule]
                lines.append(
                    f"| {policy} | {s_['epsilon']:.0%} | {label} | {fmt(v['automated_share'])} | {fmt(v['error_on_automated'])} | {fmt(v['share_of_splits_above_eps'])} |"
                )
    return "\n".join(lines) + "\n"


def plot(r: dict, out: Path = Path("docs")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.3))
    names, w_t, wo_t = [], [], []
    hh = r["human_human"]
    if hh.get("pairs"):
        names.append("expert vs expert")
        w_t.append(hh["with_ties"])
        wo_t.append(hh["without_ties"] or 0)
    for k, v in r["agreement_with_experts"].items():
        if v:
            names.append(k.replace(" (MT-Bench paper's verdicts)", "").replace(" (", "\n("))
            w_t.append(v["with_ties"])
            wo_t.append(v["without_ties"] or 0)
    x = np.arange(len(names))
    a.bar(x - 0.2, np.array(w_t) * 100, 0.4, color="#9aa0a6", label="with ties")
    a.bar(x + 0.2, np.array(wo_t) * 100, 0.4, color="#1a73e8", label="without ties")
    a.set_xticks(x, names, fontsize=8)
    a.set_ylim(0, 100)
    a.set_ylabel("agreement with expert majority (%)")
    a.set_title("Who agrees with the experts?")
    a.legend(frameon=False, fontsize=8)

    for key, color, label in (
        ("reliability_raw", "#d93025", "stated confidence"),
        ("reliability_isotonic", "#188038", "after isotonic recalibration"),
    ):
        rel = r["calibration"][key]
        b.plot([x["mean_confidence"] for x in rel], [x["accuracy"] for x in rel], "o-", color=color, label=label)
    b.plot([0, 1], [0, 1], "--", color="#bbb")
    b.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="share agreeing with experts", title="Calibration")
    b.legend(frameon=False, fontsize=8)

    sel = r["selective"]
    styles = {"stated confidence": "#9aa0a6", "two-judge jury (Gemini + GPT-4)": "#1a73e8"}
    for policy, rows in sel["policies"].items():
        eps = [x["epsilon"] * 100 for x in rows]
        color = styles.get(policy, "#188038")
        c.plot(eps, [x["ltt"]["automated_share"] * 100 for x in rows], "o-", color=color, label=f"{policy}: guaranteed")
        c.plot(eps, [x["naive"]["automated_share"] * 100 for x in rows], "o:", color=color, alpha=0.7, label=f"{policy}: naive (unsafe)")
    c.set(xlabel="error target epsilon (%)", ylabel="share decided by the judge (%)", title="How much can be automated")
    c.legend(frameon=False, fontsize=7)
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "judge_trust.png", dpi=150)
    plt.close(fig)
