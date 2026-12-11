# Keep-going pairs for hard problems

This experiment stopped at its own stop rule, before any training, because the release produced too few of the
pairs it needed.

## Idea

At a 40,960-token context the release gives a finished but wrong answer more often than the base: 25 of 120 HMMT
replies against 8, and 23 against 9 on AIME. A keep-going pair prefers the shortest correct reply over a shorter,
finished, wrong reply to the same problem, so DPO on such pairs should teach the model to keep reasoning when it
has not solved the problem yet. The plan was DPO from the release at learning rate 1e-6 with a 24,576-token
length, and to stop if fewer than 400 pairs came out.

## Data

- Hard problems from public sources (older AIME, AMC, Omni-MATH, MATH level 5), checked against every eval set
  with `scripts/before_training/check_eval_overlap.py`, which dropped 93.
- 1,002 new problem variants written through Nebius Token Factory (`scripts/concise_reasoning/nebius_variants.py`).
  `deepseek-ai/DeepSeek-V4.1-Flash-1017` wrote each variant, and it was kept only when two other models
  (`openai/gpt-oss-120b` and `zai-org/GLM-5.3-Flash`) solved it blind to the same integer answer. About $25.

## Probe

256 problems, four samples each from the release, 24,576-token cap, on 4× H200 (`modal_hard_pairs.py`):

| Source | Problems | Accuracy | Cut off | Keep-going pairs |
|---|---|---|---|---|
| Older AIME | 75 | 71% | 24% | 3 |
| Omni-MATH | 50 | 44% | 42% | 4 |
| Nebius variants | 83 | 87% | 11% | 4 |
| MATH level 5 | 44 | 85% | 4% | 4 |
| AMC | 4 | 94% | 6% | 0 |

That is 15 pairs from 1,024 replies. Only 64 replies were finished and wrong. The release mostly fails by not
finishing, not by stopping early with a wrong answer.

## Decision

Stopped. At about $1 of H200 time per pair, 400 pairs would have cost about $300, and the whole pool would have
given about 290. This finding led to the next two experiments.
