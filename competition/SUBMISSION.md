# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Reasoning-2512
- Best-use tracks: modal, openrouter
- Team lead: @gabrielfior
- Branch of the public fork that holds the final code: work

## What changed and why

Ministral 3 8B Reasoning keeps reasoning after it already knows the answer. The model is trained in two Halo
steps, with LoRA on its attention projections only. First, online self-distillation (Halo's online SDPG,
`examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise.yaml`): the model samples its own reasoning, and
each token is pulled toward the same model told to think efficiently, with a KL anchor to the base. Second, DPO
(`examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml`) on 2,616 pairs of two correct answers
from the step-1 model, where the shorter reasoning is preferred. Since both answers in a pair are correct, the pairs
teach length, never correctness. Every training reply is the model's own, and the prompts come from public train splits. The data, training and eval code is in
`scripts/concise_reasoning/`.

## Result

On held-out MATH and GSM8K test problems, reasoning fell from 2223.5 to 576.4 tokens per problem, counted on the
problems the base model solves at every seed. Base model `mistralai/Ministral-3-8B-Reasoning-2512` against
`gabrielfior/Ministral-3-8B-Reasoning-Concise`.

Conditions: 2,039 test problems (971 MATH, 1,068 GSM8K). None was used to pick checkpoints, and none is an exact or
near duplicate of a training prompt. One sample per problem at temperature 0.7 and top-p 0.95, seeds 0, 1 and 2
(3 repeats), with a 16,384-token context on one H200 under vLLM 0.32.0.

Each point below gives the base model first, then the trained model:

| Point | Base | Trained |
|---|---|---|
| Accuracy, MATH and GSM8K | 0.8368 | 0.8834 |
| Accuracy, MATH | 0.8122 | 0.8617 |
| Accuracy, GSM8K | 0.8592 | 0.9032 |
| Reasoning tokens on base-solved problems, MATH | 2793.3 | 965.8 |
| Reasoning tokens on base-solved problems, GSM8K | 1705.3 | 222.3 |
| Total tokens per problem, MATH and GSM8K | 3657.2 | 1345.8 |
| Share cut off at the context limit, MATH | 0.1129 | 0.0439 |
| Share cut off at the context limit, GSM8K | 0.0131 | 0.0 |
| IFEval prompt-level strict accuracy (seed 0 only, in-domain) | 0.7061 | 0.7745 |
| IFEval instruction-level strict accuracy (seed 0 only, in-domain) | 0.7914 | 0.8309 |
| MMLU-Pro accuracy, 1,000 test questions (seed 0 only) | 0.671 | 0.686 |
| IFBench prompt-level loose accuracy, 300 prompts (3 seeds, held out) | 0.3244 | 0.3567 |
| IFBench prompt-level strict accuracy, 300 prompts (3 seeds, held out) | 0.2544 | 0.3078 |
| Reasoning tokens, IFBench (3 seeds) | 4468.4 | 1772.9 |
| Accuracy, AIME 2024 and 2025, 60 problems (8 seeds) | 0.2437 | 0.4229 |
| Accuracy, HMMT February 2025, 30 problems (8 seeds) | 0.0875 | 0.2125 |
| Reasoning tokens, AIME 2024 and 2025 (8 seeds) | 13863.3 | 11447.4 |
| Reasoning tokens, HMMT February 2025 (8 seeds) | 14720.2 | 13357.8 |
| Share cut off at the 16k limit, AIME 2024 and 2025 (8 seeds) | 0.7542 | 0.5458 |
| Share cut off at the 16k limit, HMMT February 2025 (8 seeds) | 0.9 | 0.725 |
| Accuracy, AIME 2024 and 2025, 40,960-token context (4 seeds) | 0.6333 | 0.6458 |
| Accuracy, HMMT February 2025, 40,960-token context (4 seeds) | 0.4583 | 0.3917 |
| Reasoning tokens, AIME 2024 and 2025, on the problems the base solves at all 4 seeds, 40,960-token context | 15830 | 9280 |
| Share cut off at the 40,960 limit, AIME 2024 and 2025 (4 seeds) | 0.3292 | 0.2583 |

The base model told to think efficiently (`--hint`) scores below the trained model, again base row first:

| Point | Told to think efficiently | Trained |
|---|---|---|
| Accuracy, MATH and GSM8K | 0.8499 | 0.8834 |
| Accuracy, MATH | 0.828 | 0.8617 |
| Accuracy, GSM8K | 0.8699 | 0.9032 |
| Reasoning tokens on base-solved problems, MATH and GSM8K | 1571.8 | 576.4 |

The records for every point are in `competition/artifacts/`.

## How to reproduce

```bash
python scripts/training/preference/dpo.py examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml --report_to=none --output_dir=/tmp/dpo-ministral3-concise
```

This retrains step 2 on one GPU from the published step-1 model and pairs: 104 minutes on an H200. Step 1 ran
through `modal run --detach scripts/concise_reasoning/modal_online_sdpg.py`, with 4× H200: vLLM on one GPU and
`torchrun` on the other three.

The eval scores one model at one seed, in Halo's public vLLM image
(`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, run with `--entrypoint python` and the checkout at
`/workspace`):

```bash
python scripts/concise_reasoning/eval_concise.py --model <model> --seed <seed>
```

Add `--hint` for the base model told to think efficiently.

## What it builds on

The two-step recipe of Caveman's Caveling 2 Mini
([Introducing Caveling 2 Mini](https://caveman.so/news/introducing-caveling-2-mini)), rebuilt on Halo for Ministral 3.
Caveling distills the model toward itself given concision rules, then runs preference optimization on pairs of two
verified-correct answers, updating only the attention layers. What this entry adds:

- the recipe on Halo, run on Modal: both released steps train with Halo's own trainers (online SDPG with its vLLM
  weight sync, then DPO) and LoRA path, from the two recipes under `examples/`, and every eval serves the model in
  Halo's public vLLM 0.32.0 image;
- additions to Halo itself, each with CPU tests: a per-row teacher hint for online SDPG (`sdpg_hint_field`), the
  verified length-pair builder (`scripts/before_training/build_length_pairs.py`) with its reply graders, the
  Llama 4 query scale in exported Ministral 3 configs (vLLM read none past 16,384 positions), the train/eval overlap
  check behind the audit (`scripts/before_training/check_eval_overlap.py`), the
  [concise-reasoning recipe page](../agent-docs/training-methods/distillation/concise-reasoning.md) and a
  [cookbook](../human-docs/cookbooks/halo-ministral3-concise-cookbook.md);
- a different model and different data;
- the pair rule (shortest against longest correct reply);
- a held-out eval set.

## Limits

- Tested on math (MATH, GSM8K), instruction following (IFEval, IFBench) and knowledge (MMLU-Pro) only. Tool use,
  coding and long-context tasks were not tested, and the IFEval and MMLU-Pro checks ran at one seed.
- IFBench is the held-out instruction-following check: Ai2's 58 constraint types, none of them in RLVR-IFeval, graded
  by Ai2's own `evaluation_lib`, and the audit finds no overlap with any training file. Part of its gain is fewer
  replies cut off at the context limit (8.6% to 3.9%).
- Part of the accuracy gain is fewer replies cut off at the 16,384-token limit.
- Both steps overshoot when trained longer: past the released checkpoints, the reasoning kept shrinking and
  accuracy fell. The released steps were picked by eval on 250 MATH-500 problems and 250 GSM8K test problems, which the result's
  eval set leaves out.
- Competition math (AIME, HMMT) runs into the 16,384-token context. The base model is cut off on 75% of its AIME
  replies and 90% of its HMMT replies, so those points mostly measure which model finishes in time. With a
  40,960-token context the gain disappears: AIME is level with the base (0.633 to 0.646) and below the base told to
  think efficiently (0.704), and HMMT drops from 0.458 to 0.392. Shorter reasoning costs accuracy on the hardest
  problems. HMMT's symbolic answers are graded by string
  match, which undercounts both models alike. GPQA Diamond was not run, because it is gated on the Hub.
- IFEval is an in-domain check, not a held-out test. Step 1 trained on 1,500 prompts from `allenai/RLVR-IFeval`, which
  uses IFEval's constraint types. IFEval's checks never graded them: step 1's reward is a boxed answer, these rows have
  none and score 0 in every sample, so they only get the pull toward the model told to be brief. The audit
  (`scripts/concise_reasoning/modal_eval_data.py::audit`, report in `competition/artifacts/decontamination.json`)
  compares every training file with every eval set and finds no training prompt that is the same problem as an eval
  item. 4 IFEval items share a constraint sentence with a training prompt of the released model; without them (537
  items) IFEval reads 0.7058 to 0.7747 at prompt level and 0.7906 to 0.8305 at instruction level, as reported.
- One model size (8B) only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @gabrielfior, 2026-12-04
