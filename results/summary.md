## Agreement with expert majority (180 comparisons, 325 expert votes)

| Judge | With ties | Without ties | Cohen's kappa |
|---|---|---|---|
| expert vs expert (226 pairs) | 62.0% | 83.8% | 0.3998 |
| Gemini judge (both orders) | 61.7% | 84.6% | 0.4112 |
| Gemini judge (single call) | 62.8% | 82.7% | 0.4222 |
| gpt-4 (MT-Bench paper's verdicts) | 64.4% | 88.6% | 0.4537 |

## Biases

| | Value |
|---|---|
| Same verdict after swapping the answers | 87.8% |
| Picks the answer shown first (decisive calls) | 50.1% |
| Picks the clearly longer answer: judge | 70.3% (n=128) |
| Picks the clearly longer answer: experts | 76.8% (n=112) |

## Where the experts named a winner (130 comparisons)

| | Share of comparisons | Error |
|---|---|---|
| Judge commits (same winner in both orders) | 90.0% | 15.4% |
| Jury: Gemini commits and GPT-4 names the same winner | 76.9% | 9.0% |

## Calibration of stated confidence: ECE 0.122 raw, 0.019 after isotonic recalibration

| Confidence | Comparisons | Mean confidence | Agrees with experts |
|---|---|---|---|
| 0.0-0.2 | 13 | 0.00 | 0.0% |
| 0.8-1.0 | 117 | 0.97 | 84.6% |

## Selective evaluation (delta = 0.1, 500 random calibration/test splits of 130 comparisons)

| Trust signal | Error target | Rule | Decided by judge | Error on those | Splits above target |
|---|---|---|---|---|---|
| stated confidence | 10% | guaranteed (Learn-then-Test) | 0.0% | - | 0.0% |
| stated confidence | 10% | naive threshold | 8.5% | 21.9% | 11.4% |
| stated confidence | 15% | guaranteed (Learn-then-Test) | 0.7% | 23.7% | 0.8% |
| stated confidence | 15% | naive threshold | 47.7% | 18.0% | 55.8% |
| stated confidence | 20% | guaranteed (Learn-then-Test) | 6.0% | 22.0% | 7.0% |
| stated confidence | 20% | naive threshold | 87.0% | 17.9% | 19.0% |
| two-judge jury (Gemini + GPT-4) | 10% | guaranteed (Learn-then-Test) | 1.7% | 15.2% | 2.2% |
| two-judge jury (Gemini + GPT-4) | 10% | naive threshold | 50.4% | 11.2% | 32.4% |
| two-judge jury (Gemini + GPT-4) | 15% | guaranteed (Learn-then-Test) | 22.4% | 12.6% | 1.8% |
| two-judge jury (Gemini + GPT-4) | 15% | naive threshold | 83.3% | 12.8% | 44.8% |
| two-judge jury (Gemini + GPT-4) | 20% | guaranteed (Learn-then-Test) | 67.5% | 11.7% | 6.2% |
| two-judge jury (Gemini + GPT-4) | 20% | naive threshold | 91.5% | 17.2% | 19.0% |
