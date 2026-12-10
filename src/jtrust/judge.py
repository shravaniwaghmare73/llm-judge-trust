"""The LLM judge: pairwise comparison, asked twice with the answers in swapped positions.

Each call returns a verdict (A, B or tie) and a stated confidence (0-100). The two orders are
combined as in the MT-Bench paper: the verdict counts only if it survives the swap, otherwise
the comparison is scored a tie. Replies are cached on disk, requests are paced under the
free-tier rate limit, transient errors are retried, and a used-up daily quota stops the run
cleanly so it can be resumed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

from .data import render

PROMPT = """You are an impartial judge comparing two AI assistants' answers to the same conversation. \
Judge which answer is more helpful, correct and relevant for the user's last message. Do not let the order \
of the answers, their length or the assistants' names influence you. If they are equally good, say tie.

[Conversation with assistant A]
{context_a}

[Assistant A's answer]
{answer_a}

[Conversation with assistant B]
{context_b}

[Assistant B's answer]
{answer_b}

Reply with JSON only: {{"winner": "A" | "B" | "tie", "confidence": <0-100, how sure you are>, "reason": "<one sentence>"}}"""


class DailyQuotaExhausted(RuntimeError):
    pass


class Judge:
    def __init__(self, model: str = "gemini-3.5-flash-lite", rpm: int = 12, cache: Path = Path("cache/judge.sqlite"), client=None):
        self.model, self.rpm, self.client = model, rpm, client
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS reply (k TEXT PRIMARY KEY, text TEXT, seconds REAL, tokens INTEGER)")
        self.lock = threading.Lock()
        self.sent: deque[float] = deque()

    def _client(self):
        if self.client is None:
            from google import genai

            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise SystemExit("GEMINI_API_KEY is not set: copy .env.example to .env and add it")
            self.client = genai.Client(api_key=key)
        return self.client

    def _pace(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.sent and now - self.sent[0] > 60:
                    self.sent.popleft()
                if len(self.sent) < self.rpm:
                    self.sent.append(now)
                    return
                wait = 60 - (now - self.sent[0]) + 0.2
            time.sleep(wait)

    def ask(self, prompt: str) -> tuple[str, float, int]:
        k = hashlib.sha1(f"{self.model}\x00{prompt}".encode()).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT text, seconds, tokens FROM reply WHERE k=?", (k,)).fetchone()
        if row:
            return row
        for attempt in range(5):
            self._pace()
            t0 = time.monotonic()
            try:
                from google.genai import types

                r = self._client().models.generate_content(
                    model=self.model, contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json")
                )
            except Exception as e:
                msg = str(e)
                if "429" in msg and re.search(r"per ?day|PerDay", msg, re.I):
                    raise DailyQuotaExhausted(msg) from e
                if attempt == 4 or not re.search(r"429|500|502|503|504|timeout|unavailable|overloaded", msg, re.I):
                    raise
                m = re.search(r"retry\D{0,12}(\d+(?:\.\d+)?)\s*s", msg, re.I)
                time.sleep(float(m.group(1)) if m else 2**attempt * 2)
                continue
            u = r.usage_metadata
            tokens = sum(((u and getattr(u, f)) or 0) for f in ("prompt_token_count", "candidates_token_count", "thoughts_token_count"))
            out = (r.text or "", time.monotonic() - t0, tokens)
            with self.lock:
                self.db.execute("INSERT OR REPLACE INTO reply VALUES (?,?,?,?)", (k, *out))
                self.db.commit()
            return out
        raise RuntimeError("unreachable")

    def compare(self, item: dict, swap: bool) -> dict:
        ca, aa = render(item["conversation_a"], item["turn"])
        cb, ab = render(item["conversation_b"], item["turn"])
        if swap:
            ca, aa, cb, ab = cb, ab, ca, aa
        text, secs, tokens = self.ask(PROMPT.format(context_a=ca, answer_a=aa, context_b=cb, answer_b=ab))
        verdict, conf = parse(text)
        if swap and verdict in ("A", "B"):  # back to the item's own A/B
            verdict = "B" if verdict == "A" else "A"
        return {"verdict": verdict, "confidence": conf, "seconds": round(secs, 2), "tokens": tokens}


def parse(text: str) -> tuple[str, float]:
    """(verdict, confidence in [0, 1]) from the judge's JSON; tolerant of fences and stray text."""
    m = re.search(r"\{.*\}", text, re.S)
    verdict, conf = "tie", 0.5
    if m:
        try:
            d = json.loads(m.group(0))
            w = str(d.get("winner", "tie")).strip().strip('"').upper()
            verdict = "A" if w.startswith("A") else "B" if w.startswith("B") else "tie"
            conf = float(d.get("confidence", 50)) / 100
        except (json.JSONDecodeError, TypeError, ValueError):
            w = re.search(r'"winner"\s*:\s*"?(A|B|tie)', m.group(0), re.I)
            verdict = {"a": "A", "b": "B"}.get(w.group(1).lower(), "tie") if w else "tie"
    return verdict, min(max(conf, 0.0), 1.0)


def combine(first: dict, second: dict) -> dict:
    """Position-swap consistency: keep a verdict only if both orders agree; confidence is their mean
    when they agree and 0 when they do not."""
    consistent = first["verdict"] == second["verdict"]
    return {
        "verdict": first["verdict"] if consistent else "tie",
        "consistent": consistent,
        "confidence": (first["confidence"] + second["confidence"]) / 2 if consistent else 0.0,
    }
