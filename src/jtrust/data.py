"""MT-Bench human judgments (Zheng et al., NeurIPS 2023 Datasets and Benchmarks; CC BY 4.0).

Experts compared answers from six chat models (GPT-4, GPT-3.5, Claude v1, Vicuna-13B,
Alpaca-13B, LLaMA-13B) on the 80 MT-Bench questions, choosing model A, model B or a tie, for
the first or the second turn of a conversation. Some comparisons were judged by several
experts, which gives a human-human agreement level to measure an LLM judge against. The
dataset also holds GPT-4's verdicts on the same comparisons, a second judge for reference.

An *item* is one comparison: (question, the two models in a fixed order, turn), with every
expert vote on it.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "lmsys/mt_bench_human_judgments"
LABELS = ("A", "B", "tie")


def _label(winner: str, flipped: bool) -> str:
    if winner.startswith("tie"):
        return "tie"
    a = winner == "model_a"
    return ("B" if a else "A") if flipped else ("A" if a else "B")


def build_items(human_rows, gpt4_rows=()) -> list[dict]:
    """Group expert votes by comparison. Model pairs are put in alphabetical order so votes given
    with A and B the other way round land on the same item."""
    items: dict[tuple, dict] = {}
    for r in human_rows:
        flipped = r["model_a"] > r["model_b"]
        a, b = sorted((r["model_a"], r["model_b"]))
        key = (int(r["question_id"]), a, b, int(r["turn"]))
        conv_a, conv_b = (r["conversation_b"], r["conversation_a"]) if flipped else (r["conversation_a"], r["conversation_b"])
        it = items.setdefault(key, {"id": f"q{key[0]}-{a}-vs-{b}-t{key[3]}", "question_id": key[0], "model_a": a, "model_b": b,
                                    "turn": key[3], "conversation_a": conv_a, "conversation_b": conv_b, "human": [], "gpt4": []})  # fmt: skip
        it["human"].append(_label(r["winner"], flipped))
    for r in gpt4_rows:
        flipped = r["model_a"] > r["model_b"]
        a, b = sorted((r["model_a"], r["model_b"]))
        key = (int(r["question_id"]), a, b, int(r["turn"]))
        if key in items:
            items[key]["gpt4"].append(_label(r["winner"], flipped))
    out = []
    for it in items.values():
        votes = Counter(it["human"])
        top = votes.most_common()
        it["human_majority"] = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "tie"
        it["gpt4_verdict"] = Counter(it["gpt4"]).most_common(1)[0][0] if it["gpt4"] else None
        out.append(it)
    return out


def sample(items: list[dict], n: int, seed: int = 13) -> list[dict]:
    """Stratified by turn and by whether experts saw a winner, keeping every multi-expert item
    possible (they measure human-human agreement)."""
    rng = random.Random(seed)
    multi = [it for it in items if len(it["human"]) >= 2]
    single = [it for it in items if len(it["human"]) < 2]
    rng.shuffle(multi)
    rng.shuffle(single)
    chosen = multi[: n // 2]
    groups = defaultdict(list)
    for it in single:
        groups[(it["turn"], it["human_majority"] == "tie")].append(it)
    rest = n - len(chosen)
    keys = sorted(groups)
    total = sum(len(g) for g in groups.values()) or 1
    for k in keys:
        chosen += groups[k][: round(rest * len(groups[k]) / total)]
    rng.shuffle(chosen)
    return chosen[:n]


def load_items() -> list[dict]:
    from datasets import load_dataset

    human = load_dataset(DATASET, split="human")
    gpt4 = load_dataset(DATASET, split="gpt4_pair")
    return build_items(human, gpt4)


def render(conversation: list[dict], turn: int) -> tuple[str, str]:
    """The conversation up to the judged turn: (context before the last answer, the answer)."""
    msgs = conversation[: 2 * turn]
    before = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs[:-1])
    return before, msgs[-1]["content"]


def save_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
