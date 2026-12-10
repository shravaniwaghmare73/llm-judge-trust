"""judge: how far can you trust an LLM judge?

judge prepare --n 180      sample MT-Bench comparisons with expert votes -> data/items.jsonl
judge check                one comparison, both orders, to confirm the key and model work
judge run                  the judge on every comparison in both orders -> data/verdicts.jsonl (resumable)
judge analyze              agreement, biases, calibration, selective evaluation -> results/, docs/
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ITEMS, VERDICTS = Path("data/items.jsonl"), Path("data/verdicts.jsonl")


def _judge(a):
    from dotenv import load_dotenv

    from .judge import Judge

    load_dotenv(".env")
    return Judge(a.model, rpm=a.rpm)


def cmd_prepare(a):
    from collections import Counter

    from .data import load_items, sample, save_jsonl

    items = sample(load_items(), a.n, a.seed)
    save_jsonl(items, ITEMS)
    multi = sum(len(it["human"]) >= 2 for it in items)
    print(
        f"wrote {len(items)} comparisons to {ITEMS}: {multi} with several experts; expert majority {dict(Counter(it['human_majority'] for it in items))}"
    )


def cmd_check(a):
    from .data import read_jsonl

    items = read_jsonl(ITEMS)
    if not items:
        raise SystemExit("run `judge prepare` first")
    j = _judge(a)
    for swap in (False, True):
        print(f"  {'swapped' if swap else 'original'} order: {j.compare(items[0], swap)}")
    print(f"  experts said: {items[0]['human']}")


def cmd_run(a):
    from .data import read_jsonl
    from .judge import DailyQuotaExhausted, combine

    items = read_jsonl(ITEMS)
    done = {r["id"] for r in read_jsonl(VERDICTS)}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(done)} comparisons judged, {len(todo)} to go ({2 * len(todo)} requests)")
    j = _judge(a)
    lock, stop = threading.Lock(), threading.Event()
    count = {"n": 0}

    def one(it):
        if stop.is_set():
            return
        try:
            first, second = j.compare(it, False), j.compare(it, True)
        except DailyQuotaExhausted:
            stop.set()
            return
        row = {"id": it["id"], "first": first, "second": second, "combined": combine(first, second)}
        with lock:
            with VERDICTS.open("a") as f:
                f.write(json.dumps(row) + "\n")
            count["n"] += 1
            if count["n"] % 10 == 0 or count["n"] == len(todo):
                print(f"  {count['n']}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(one, it) for it in todo]):
            f.result()
    if stop.is_set():
        print("Daily quota used up: finished comparisons are saved. Run `judge run` again after the reset (8am Irish time).")


def cmd_analyze(a):
    from .analysis import analyse
    from .data import read_jsonl
    from .report import plot, tables

    rep = analyse(read_jsonl(ITEMS), read_jsonl(VERDICTS), delta=a.delta)
    rep["model"] = a.model
    Path("results").mkdir(exist_ok=True)
    Path("results/analysis.json").write_text(json.dumps(rep, indent=1))
    text = tables(rep)
    Path("results/summary.md").write_text(text)
    plot(rep)
    print(text)
    print("wrote results/analysis.json, results/summary.md, docs/judge_trust.png")


def main(argv=None):
    p = argparse.ArgumentParser(prog="judge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gemini-3.5-flash-lite")
    p.add_argument("--rpm", type=int, default=12, help="requests per minute (free tier)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--n", type=int, default=180, help="comparisons (each costs 2 requests)")
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(fn=cmd_prepare)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    s = sub.add_parser("run")
    s.add_argument("--workers", type=int, default=3)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("analyze")
    s.add_argument("--delta", type=float, default=0.1)
    s.set_defaults(fn=cmd_analyze)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
