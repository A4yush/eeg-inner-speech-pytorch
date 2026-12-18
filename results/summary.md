## 1. Within-person decoding (5-fold CV, 10 people)

Chance is 25% (four balanced classes). Mean ± SD across people.

| Condition | Real EEG | Shuffled labels (control) | Noise input (control) | People above chance (p<0.05) |
|---|---|---|---|---|
| inner | 24.4 ± 2.4 | 26.6 ± 3.8 | 24.6 ± 2.6 | 0 of 10 |
| pronounced | 32.2 ± 8.2 | 25.0 ± 3.4 | 25.0 ± 3.4 | 4 of 10 |

## 4. Int8 weight quantisation (within-person models)

| Condition | fp32 accuracy | int8 accuracy | Weight storage fp32 → int8 |
|---|---|---|---|
| inner | 24.4 ± 2.4 | 24.3 ± 2.5 | 12.6 KB → 3.4 KB |
| pronounced | 32.2 ± 8.2 | 32.1 ± 8.1 | 12.6 KB → 3.4 KB |

## 2. Across sessions (train on two sessions, test on the held-out one)

| Condition | Held-out session accuracy | Within-person CV accuracy (from table 1) |
|---|---|---|
| inner | 24.9 ± 2.5 | 24.4 ± 2.4 |
| pronounced | 30.2 ± 5.9 | 32.2 ± 8.2 |

## 3. New person: leave-one-person-out, then calibrate with k trials per class


**inner speech** (mean ± SD across 10 held-out people, 2 calibration draws each)

| Method | k=5 | k=10 | k=20 |
|---|---|---|---|
| Shared model, no calibration | 24.9 ± 3.9 | 24.5 ± 4.5 | 25.0 ± 4.3 |
| Train from scratch on k trials | 24.3 ± 1.9 | 23.6 ± 1.6 | 23.6 ± 2.5 |
| Fine-tune classifier only | 25.4 ± 3.9 | 24.8 ± 3.1 | 25.9 ± 2.7 |
| Low-rank channel adapter (r=4) + classifier | 25.2 ± 3.0 | 23.9 ± 3.1 | 24.9 ± 2.5 |
| Fine-tune whole model | 25.0 ± 3.3 | 24.7 ± 2.5 | 24.4 ± 2.9 |

**pronounced speech** (mean ± SD across 10 held-out people, 2 calibration draws each)

| Method | k=5 | k=10 | k=20 |
|---|---|---|---|
| Shared model, no calibration | 28.1 ± 4.0 | 27.0 ± 3.3 | 25.6 ± 5.9 |
| Train from scratch on k trials | 27.2 ± 3.7 | 29.3 ± 4.5 | 36.4 ± 8.0 |
| Fine-tune classifier only | 28.6 ± 3.3 | 30.6 ± 4.6 | 30.5 ± 7.0 |
| Low-rank channel adapter (r=4) + classifier | 31.2 ± 3.6 | 32.9 ± 4.4 | 32.6 ± 8.0 |
| Fine-tune whole model | 29.8 ± 2.7 | 31.0 ± 4.7 | 35.1 ± 6.9 |
