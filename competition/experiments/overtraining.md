# Training either step longer

Both released steps were stopped early on purpose. Past the released checkpoints, reasoning kept getting shorter
and accuracy fell, in step 1 and in step 2.

## How checkpoints were scored

Every checkpoint was scored on the gate: 250 MATH-500 problems and 250 GSM8K test problems, two samples each at a
16,384-token context. The result's eval set leaves these problems out. Reasoning tokens are counted on the problems
the base model solves.

## Step 1, online self-distillation

Recipe `examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise.yaml` ran on 4× H200, with 7,981 prompts from MATH (no level 5), GSM8K, RLVR-IFeval and ARC. The teacher is the live
policy given the brevity rules, so the pull toward shorter reasoning compounds as training goes on.

At learning rate 2e-5 (the released run), mean reply length fell from 2,610 to 431 tokens by step 14. The accuracy
reward fell to 0.26–0.40 and the KL to the base rose from 0.07 at step 10 to 0.26 at step 14. Gate, seed 0:

| Checkpoint | MATH-500 accuracy | MATH-500 reasoning tokens | GSM8K accuracy | GSM8K reasoning tokens |
|---|---|---|---|---|
| Base | 0.762 | 2,850 | 0.852 | 1,662 |
| Base told to think efficiently | 0.792 | 2,035 | 0.860 | 1,435 |
| 5 | 0.774 | 2,559 | 0.888 | 1,121 |
| **10 (released)** | **0.818** | **1,312** | **0.928** | **237** |
| 15 | 0.658 | 453 | 0.886 | 132 |

A second run halved the learning rate to 1e-5, raised the KL weight to 0.05 and applied the distillation term
only on positive-advantage samples (commit `39d666f4`). It moved more slowly and never got as good: its checkpoints
10 to 25 scored 0.788–0.810 on MATH-500, below checkpoint 10 of the first run at both seeds. Commit `5b8c40ca`
restored the first run's recipe.

## Step 2, DPO

Recipe `examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml` on one H200, 2,616 pairs, one
epoch of 161 steps.

| Learning rate | Checkpoint | MATH-500 accuracy | MATH-500 reasoning tokens | GSM8K accuracy |
|---|---|---|---|---|
| 5e-6 | 25 | 0.796 | 910 | 0.906 |
| 5e-6 | 50 | 0.732 | 482 | 0.858 |
| 5e-6 | 100 | 0.568 | 390 | 0.826 |
| 5e-6 | 161 | 0.556 | 442 | 0.828 |
| 1e-6 | **80 (released)** | **0.818** | **1,011** | **0.910** |
| 1e-6 | 161 | 0.804 | not recorded | 0.896 |

Seed 0 shown; seed 1 agrees (5e-6: 0.804, 0.738, 0.576, 0.574 on MATH-500). Commit `210fbba2` holds the 5e-6 run
and `85929105` the change to 1e-6.

## Decision

The release is step 1 at checkpoint 10, then DPO at 1e-6, checkpoint 80. Both recipes save every few steps so
the checkpoint can be picked by the gate.
