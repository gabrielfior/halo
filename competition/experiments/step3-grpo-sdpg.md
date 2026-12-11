# Reinforcement learning on hard problems

Four runs tried to improve the release on hard problems with online GRPO or self-distillation. None beat it. Each
one traded replies cut off at the context limit for finished but wrong answers.

## Common setup

All runs start from the release on 4× H200 (vLLM on one GPU, torchrun on three), with LoRA on attention, eight
samples per prompt and replies up to 15,360 tokens. Each run's reward is 1 for a correct boxed answer and 0
otherwise, from Halo's accuracy reward; commit `545c68a8` added an opt-in LaTeX normalization so fraction and root
answers grade correctly. Scores are on the dev set described in [large4-sft.md](large4-sft.md): 148 hard problems,
two seeds, 40,960-token context, Math-Verify. The release scores 0.743 there, with 43 finished but wrong and 34 cut
off.

## Runs

| Run | Recipe | What changed | Best checkpoint | Accuracy | Finished but wrong | Cut off |
|---|---|---|---|---|---|---|
| Release | | | | 0.743 | 43 | 34 |
| 1 | `online-sdpg-ministral3-8b-concise-hard.yaml` | GRPO, cut replies score 0, learning rate 1e-5 | 25 | 0.561 | 110 | 20 |
| 2 | `online-grpo-ministral3-8b-concise-hard-masked.yaml` | cut replies left out of the loss, learning rate 5e-6 | 15 | 0.743 | 40 | 37 |
| 3 | `online-grpo-ministral3-8b-concise-hard-mid.yaml` | only the 234 problems the release answers both ways, learning rate 1.5e-5 | 10 | 0.750 | 49 | 26 |
| 4 | `online-sdpg-ministral3-8b-concise-hard-hint.yaml` | self-distillation whose teacher sees a Large 4 solution | 5 | 0.703 | 58 | 30 |

Recipes are under `examples/grpo/online/ministral3/`.

- **Run 1** collapsed: replies that run out of context score 0, so the cheapest way to raise the reward was to stop
  reasoning early. Finished replies shrank to about 450 tokens, and a KL watchdog stopped the run at step 38.
- **Run 2** was stable but barely moved. Its later checkpoint 35 scored 0.726.
- **Run 3** scored 0.750 at checkpoint 10, within noise of the release (about ±0.025): 14 questions better and 13
  worse. Checkpoint 20 scored 0.736.
- **Run 4** collapsed toward confident guessing: checkpoint 10 scored 0.649 with 84 finished but wrong.

The prompts of runs 3 and 4 were checked against every eval set with
`scripts/concise_reasoning/modal_eval_data.py::audit` and hold no duplicate. One dev problem (AIME 2016 I-14) was
removed from run 3's data as a duplicate; it may have been in the data of runs 1 and 2.

A fifth run with a 24,576-token reply budget did not start. Past 16,384 positions Ministral 3 scales its attention
queries, and Halo's startup check refuses a vLLM window past 16,384 for this model unless it can confirm that the
server applies the same scale. It could not confirm it for our server, and lifting the check needs a change to
Halo's weight-sync code that I did not make.

## Decision

The release stays. On hard problems it mostly fails by running out of context, and every reward signal tried here
removed cut-offs by making the model commit to an answer sooner, right or wrong.
