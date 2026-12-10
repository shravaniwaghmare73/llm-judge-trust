# llm-judge-trust

LLM judges now grade most model and agent evaluations. This project asks **how far a judge's verdicts can be trusted, and which of them**, then turns the answer into a policy: let the judge decide where it is reliable, send the rest to a person, with a **guaranteed bound on the error rate of the automated part**.

The judge (Gemini 3.5 Flash-Lite on the free tier) compares pairs of chatbot answers that human experts have already compared. Its verdicts are measured against the experts, against the experts' agreement with each other, and against GPT-4's verdicts on the same comparisons.

## Data

The [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) (Zheng et al., NeurIPS 2023, CC BY 4.0) are expert pairwise votes (A better, B better, or tie) on answers from six chat models: GPT-4, GPT-3.5, Claude v1, Vicuna-13B, Alpaca-13B and LLaMA-13B. They cover the 80 multi-turn MT-Bench questions, judged on the first or second turn. Some comparisons were voted on by several experts, which gives a human-to-human agreement level. GPT-4's own verdicts are included as a second judge.

180 comparisons are sampled: half from those with several expert votes, the rest stratified by turn and by whether the experts saw a winner. The reference label is the expert majority.

## Method

**Two calls per comparison.** Each comparison is judged twice, the second time with the answers in swapped positions. A verdict stands only if it survives the swap; otherwise the comparison is scored a tie (the MT-Bench paper's convention). The judge also states a confidence from 0 to 100.

| Question | Measure |
|---|---|
| Does it agree with the experts? | agreement with the expert majority, with ties as a third class and with ties set aside; Cohen's kappa, beside expert-vs-expert and GPT-4 |
| Is it swayed by position? | share of comparisons whose verdict survives the swap; share of decisive calls that pick whichever answer was shown first (50% = no bias) |
| Is it swayed by length? | where one answer is at least 1.3 times longer, how often the judge picks it, against how often the experts do |
| Does its confidence mean anything? | reliability by confidence bin and expected calibration error (ECE), raw and after cross-fitted isotonic recalibration |
| How much can be automated safely? | selective evaluation: the judge decides only when a trust signal is high enough, and the threshold keeps the error on its decisions within a target ε with probability 1 − δ |

**Where "wrong" is measured.** Trust and automation are measured on the comparisons where the expert majority named a winner. Where the majority is a tie, a pair of experts gets the same answer only about as often as chance allows, so "wrong" has no clear meaning there. Two trust signals are compared:
- the judge's **stated confidence** (0 when its verdict does not survive the swap);
- a **two-judge jury**: Gemini commits to a winner in both orders *and* GPT-4 (the dataset's own judge verdicts) names the same winner.

**The guarantee.** The threshold is chosen by Learn-then-Test (Angelopoulos et al., 2021):
1. Confidence thresholds from a fixed grid are tested from strictest to loosest on a calibration split.
2. Each one must have a Clopper-Pearson upper bound on its error rate of at most ε.
3. The search stops at the first threshold that fails.

This is compared with a naive rule: take the loosest threshold whose observed calibration error is at most ε. Both are evaluated on held-out comparisons over 500 random calibration/test splits. The report shows how much each automates, and how often its error ends up above the target.

## Results

The run judged 180 comparisons (325 expert votes) in both orders: 360 requests to `gemini-3.5-flash-lite` on the free tier, at about 900 tokens each.

![judge trust](docs/judge_trust.png)

**Agreement with the expert majority:**

| Judge | With ties | Without ties | Cohen's kappa |
|---|---|---|---|
| expert vs expert (226 pairs of experts on the same comparison) | 62.0% | 83.8% | 0.40 |
| **Gemini judge, both orders** | 61.7% | 84.6% | 0.41 |
| Gemini judge, single call | 62.8% | 82.7% | 0.42 |
| GPT-4 (verdicts in the dataset) | 64.4% | 88.6% | 0.45 |

**Biases:**

| | |
|---|---|
| Same verdict after swapping the answers | 87.8% |
| Picks the answer shown first (decisive calls) | 50.1% |
| Picks the clearly longer answer: judge / experts | 70.3% / 76.8% |

**Where the experts named a winner** (130 comparisons):

| | Share of comparisons | Error |
|---|---|---|
| Gemini commits (same winner in both orders) | 90.0% | 15.4% |
| Jury: Gemini commits and GPT-4 names the same winner | 76.9% | **9.0%** |

**Selective evaluation**, over 500 random calibration/test splits with δ = 0.1. "Splits above target" is how often the error on the automated part ended up above ε; the guarantee allows at most 10%.

| Trust signal | Error target ε | Rule | Decided by the judge | Error on those | Splits above target |
|---|---|---|---|---|---|
| stated confidence | 20% | guaranteed | 6.0% | 22.0% | 7.0% |
| stated confidence | 20% | naive | 87.0% | 17.9% | **19.0%** |
| two-judge jury | 15% | guaranteed | 22.4% | 12.6% | 1.8% |
| two-judge jury | 15% | naive | 83.3% | 12.8% | **44.8%** |
| two-judge jury | 20% | guaranteed | **67.5%** | 11.7% | 6.2% |
| two-judge jury | 20% | naive | 91.5% | 17.2% | **19.0%** |

The full table, including ε = 10%, is in `results/summary.md`.

What the run shows:
- **The judge is as reliable as a second expert.** It agrees with the expert majority as often as experts agree with each other: 61.7% against 62.0%, or 84.6% against 83.8% when ties are set aside. GPT-4's verdicts are a few points higher.
- **No position bias, and no extra length bias.** With answers swapped, 87.8% of verdicts stand. Of its decisive calls, 50.1% go to whichever answer was shown first, which is exactly chance. It picks the clearly longer answer less often than the experts do (70% against 77%).
- **Its stated confidence carries almost no information.** It says 90–100% on nearly every comparison it commits to, and is right 85% of the time. Recalibration fixes the numbers (ECE 0.12 to 0.02) but cannot create the ranking that is missing. Gated on stated confidence, the guaranteed rule can automate only 6% of decisions even at a 20% error target.
- **Agreement between independent judges is the useful trust signal.** Where Gemini and GPT-4 name the same winner (77% of comparisons), the error falls from 15% to 9%. With the guarantee, that jury can decide **two-thirds of comparisons** at a 20% error target, and a fifth at 15%. The rest go to a person.
- **The naive threshold looks better and breaks its promise.** It automates far more, but its error exceeds the target in 19–45% of splits, against at most 10% for the guaranteed rule. With 65 calibration comparisons per split, a guarantee has to be cautious, so more calibration data would allow more automation at the same safety.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q        # offline, with a simulated judge
cp .env.example .env       # add GEMINI_API_KEY
judge prepare              # 180 comparisons -> data/items.jsonl
judge check                # one comparison in both orders
judge run                  # 360 requests, about 30 min at the free tier's pace; resumable
judge analyze              # -> results/analysis.json, results/summary.md, docs/judge_trust.png
```

Replies are cached, so `judge analyze` can be re-run for free. If the daily quota runs out, `judge run` stops cleanly and carries on the next day.

## Layout

```
src/jtrust/
  data.py       MT-Bench judgments -> comparisons with expert votes and GPT-4 verdicts; sampling
  judge.py      pairwise prompt, both orders, JSON parsing, cached and paced Gemini client
  analysis.py   agreement, kappa, position and length bias, ECE, isotonic recalibration, Learn-then-Test
  report.py     tables and chart
  cli.py        judge command
```

## Limitations

- **The answers are from 2023 models.** Today's judges may find these easier to rank than answers from current models.
- **The expert majority is itself noisy.** Several comparisons rest on a single expert, which is why expert-vs-expert agreement is reported alongside.
- **180 comparisons give wide intervals.** The guarantee accounts for this: with few calibration comparisons, it automates less.
- **The jury's second judge is GPT-4's recorded 2023 verdicts.** In production, both judges would be called live, which doubles the cost of each judgment.
- **The guarantee assumes new comparisons resemble the calibration ones.** A new domain, judge prompt or judge model needs a new calibration set.

## Licence

MIT. MT-Bench human judgments: CC BY 4.0, downloaded at run time.
