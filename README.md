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
| How much can be automated safely? | selective evaluation: the judge decides only above a confidence threshold, and the threshold keeps the error on its decisions within a target ε with probability 1 − δ |

**The guarantee.** The threshold is chosen by Learn-then-Test (Angelopoulos et al., 2021):
1. Confidence thresholds from a fixed grid are tested from strictest to loosest on a calibration split.
2. Each one must have a Clopper-Pearson upper bound on its error rate of at most ε.
3. The search stops at the first threshold that fails.

This is compared with a naive rule: take the loosest threshold whose observed calibration error is at most ε. Both are evaluated on held-out comparisons over 500 random calibration/test splits. The report shows how much each automates, and how often its error ends up above the target.

## Results

<!-- results go here after the run -->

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
- **The guarantee assumes new comparisons resemble the calibration ones.** A new domain, judge prompt or judge model needs a new calibration set.

## Licence

MIT. MT-Bench human judgments: CC BY 4.0, downloaded at run time.
