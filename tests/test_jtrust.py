import json
from types import SimpleNamespace

import numpy as np
import pytest

from jtrust.analysis import agreement, clopper_pearson_upper, ece, human_human, jury_score, ltt_threshold, position_bias, selective
from jtrust.data import build_items, render, sample
from jtrust.judge import Judge, combine, parse


def conv(q, a, q2="follow up?", a2="second answer"):
    return [
        {"role": "user", "content": q},
        {"role": "assistant", "content": a},
        {"role": "user", "content": q2},
        {"role": "assistant", "content": a2},
    ]


def rows(n_q=40, seed=0):
    """Fake MT-Bench rows: 'gpt-4' writes long good answers, 'llama-13b' short weak ones."""
    rng = np.random.default_rng(seed)
    out, gpt4 = [], []
    for q in range(n_q):
        for turn in (1, 2):
            good, bad = conv(f"question {q}", "a careful, complete answer " * 8), conv(f"question {q}", "meh")
            pair = ("gpt-4", "llama-13b") if q % 2 else ("llama-13b", "gpt-4")  # both orders occur in the data
            ca, cb = (good, bad) if pair[0] == "gpt-4" else (bad, good)
            win = "model_a" if pair[0] == "gpt-4" else "model_b"
            for e in range(1 + (q % 3 == 0)):
                vote = win if rng.random() < 0.85 else "tie"
                out.append(
                    {
                        "question_id": q,
                        "model_a": pair[0],
                        "model_b": pair[1],
                        "winner": vote,
                        "judge": f"expert_{e}",
                        "conversation_a": ca,
                        "conversation_b": cb,
                        "turn": turn,
                    }
                )
            gpt4.append({"question_id": q, "model_a": pair[0], "model_b": pair[1], "winner": win, "turn": turn})
    return out, gpt4


def test_build_items_merges_both_orders_and_majority():
    h, g = rows()
    items = build_items(h, g)
    assert len(items) == 80 and all(it["model_a"] == "gpt-4" for it in items)  # alphabetical order
    it = next(i for i in items if len(i["human"]) == 2)
    assert set(it["human"]) <= {"A", "tie"} and it["gpt4_verdict"] == "A"
    assert render(it["conversation_a"], 2)[1] == "second answer" and "USER: question" in render(it["conversation_a"], 1)[0]
    s = sample(items, 30)
    assert len(s) == 30 and sum(len(i["human"]) >= 2 for i in s) >= 10


def test_parse_and_combine():
    assert parse('```json\n{"winner": "B", "confidence": 80, "reason": "x"}\n```') == ("B", 0.8)
    assert parse('{"winner": "Assistant A", "confidence": "bad"}')[0] == "A"
    assert parse("no json at all") == ("tie", 0.5)
    c = combine({"verdict": "A", "confidence": 0.9}, {"verdict": "A", "confidence": 0.7})
    assert c == {"verdict": "A", "consistent": True, "confidence": pytest.approx(0.8)}
    assert combine({"verdict": "A", "confidence": 0.9}, {"verdict": "B", "confidence": 0.9})["verdict"] == "tie"


def test_agreement_and_position_bias():
    a = agreement(["A", "B", "tie", "A"], ["A", "A", "tie", "B"])
    assert a["with_ties"] == 0.5 and a["without_ties"] == pytest.approx(1 / 3, abs=1e-3) and a["n_without_ties"] == 3
    assert human_human([{"human": ["A", "A", "B"]}])["pairs"] == 3
    # always picks whatever is shown first: inconsistent, and 100% first-position
    p = position_bias([{"first": "A", "second": "B"}] * 10)
    assert p["consistency"] == 0 and p["prefers_first_shown"] == 1.0
    assert position_bias([{"first": "A", "second": "A"}] * 10)["prefers_first_shown"] == 0.5


def test_ece_and_guaranteed_threshold():
    rng = np.random.default_rng(0)
    conf = rng.random(4000)
    correct = (rng.random(4000) < conf).astype(float)  # perfectly calibrated
    assert ece(conf, correct) < 0.03 and ece(np.full(4000, 0.99), correct) > 0.4
    assert clopper_pearson_upper(0, 50, 0.1) == pytest.approx(1 - 0.1 ** (1 / 50))
    t = ltt_threshold(conf, correct, eps=0.1, delta=0.1)
    acc = conf >= t
    assert 0.8 <= t < 1 and 1 - correct[acc].mean() <= 0.1
    s = selective(conf[:400], correct[:400], eps=0.15, delta=0.1, splits=200)
    assert s["ltt"]["share_of_splits_above_eps"] <= s["naive"]["share_of_splits_above_eps"]
    assert s["ltt"]["automated_share"] <= s["naive"]["automated_share"]


class FakeModels:
    """A judge with a mild first-position bias that is right ~80% of the time."""

    def __init__(self):
        self.calls = 0
        self.rng = np.random.default_rng(1)

    def generate_content(self, model, contents, config=None):
        self.calls += 1
        a_good = contents.index("[Assistant A's answer]\na careful") >= 0 if "[Assistant A's answer]\na careful" in contents else False
        right = "A" if a_good else "B"
        r = self.rng.random()
        verdict = right if r < 0.8 else ("A" if r < 0.93 else "tie")
        conf = 90 if verdict == right else 55
        return SimpleNamespace(
            text=json.dumps({"winner": verdict, "confidence": conf, "reason": "x"}),
            usage_metadata=SimpleNamespace(prompt_token_count=300, candidates_token_count=20, thoughts_token_count=0),
        )


def test_cli_end_to_end_with_resume(tmp_path, monkeypatch):
    import jtrust.cli as cli
    import jtrust.data as data
    import jtrust.judge as judge_mod

    h, g = rows(60)
    monkeypatch.setattr(data, "load_items", lambda: build_items(h, g))
    fake = FakeModels()
    real_init = judge_mod.Judge.__init__
    monkeypatch.setattr(
        judge_mod.Judge,
        "__init__",
        lambda self, model="m", rpm=0, cache=None, client=None: real_init(
            self, model, rpm=10_000, cache=tmp_path / "cache.sqlite", client=SimpleNamespace(models=fake)
        ),
    )
    monkeypatch.chdir(tmp_path)
    cli.main(["prepare", "--n", "60"])
    cli.main(["check"])
    cli.main(["run", "--workers", "2"])
    n = fake.calls
    cli.main(["run"])  # resumable: nothing left to do
    assert fake.calls == n
    cli.main(["analyze"])
    rep = json.loads((tmp_path / "results/analysis.json").read_text())
    assert rep["comparisons"] == 60 and rep["agreement_with_experts"]["gpt-4 (MT-Bench paper's verdicts)"]["n"] == 60
    assert 0.4 < rep["position_bias"]["consistency"] < 1 and rep["length_bias"]["experts_pick_longer"] == 1.0
    assert set(rep["selective"]["policies"]) == {"stated confidence", "two-judge jury (Gemini + GPT-4)"}
    assert all(len(v) == 3 for v in rep["selective"]["policies"].values()) and (tmp_path / "docs/judge_trust.png").exists()
    assert rep["decisive"]["comparisons"] > 0 and 0 <= rep["decisive"]["jury_agrees"]["share"] <= 1
    assert "Selective evaluation" in (tmp_path / "results/summary.md").read_text()


def test_judge_cache_avoids_repeat_calls(tmp_path):
    fake = FakeModels()
    j = Judge(cache=tmp_path / "c.sqlite", client=SimpleNamespace(models=fake), rpm=1000)
    it = build_items(*rows(2))[0]
    first = j.compare(it, False)
    assert j.compare(it, False) == first and fake.calls == 1


def test_jury_score():
    assert jury_score("A", True, "A") == 1.0 and jury_score("A", True, "B") == 0.5
    assert jury_score("A", False, "A") == 0.0 and jury_score("tie", True, "tie") == 0.0
