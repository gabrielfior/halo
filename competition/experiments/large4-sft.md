# Fine-tuning on Mistral Large 4 solutions

Fine-tuning the release on a larger Mistral model's solutions lowered accuracy on hard problems, from 0.743 to
0.544–0.618, so it was dropped.

## Idea

Mistral Large 4 solves hard problems with far shorter reasoning than the release (median about 2.7k tokens against
about 12k on a 20-problem test, 19 of 19 correct). Supervised fine-tuning on its correct solutions might teach the
release to reason long enough, and well, on hard problems.

## Data

`scripts/concise_reasoning/mistral_teacher.py` asked `mistral-large-4-0` for 2,646 problems (older AIME, Omni-MATH,
AMC and the Nebius variants), up to 22,000 tokens at temperature 0.7: 2,322 through the Mistral API and 324 through
OpenRouter. Math-Verify graded every reply, and 2,283 were correct. The training set is 2,280 of them plus 752
short replies from step 2, so the model keeps its concise style on easy problems.

## Training

`examples/sft/ministral3/sft-ministral3-8b-reasoning-large4-teacher.yaml`, from the release, LoRA on attention and
MLP, learning rate 5e-5, one epoch of 186 steps, 24,576-token length, one H200.

## Results

Dev set: 148 hard problems (37 each from older AIME, AMC, MATH level 5 and Omni-MATH), two seeds, 40,960-token
context, graded by Math-Verify.

| Model | Accuracy | Finished but wrong | Cut off | Mean reasoning tokens |
|---|---|---|---|---|
| Base | 0.693 | 23 | 68 | 19,570 |
| Release | 0.743 | 43 | 34 | 13,103 |
| Checkpoint 50 | 0.544 | 28 | 108 | 17,784 |
| Checkpoint 100 | 0.618 | 27 | 86 | 15,682 |
| Checkpoint 186 | 0.595 | 31 | 89 | 15,906 |

The model copied Large 4's long hand arithmetic without its accuracy, so it ran out of context far more often
(86–108 of 296 replies cut off, against 34). About 10% of the cut-off replies were loops.

## Decision

Dropped. Commit `554ca843` holds the teacher script and recipe.
