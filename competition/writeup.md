# Think Less, Score More: Ministral 3 8B reasons 74% shorter and beats its base on math, via self-distillation + DPO

Team lead: @gabrielfior

Model: [gabrielfior/Ministral-3-8B-Reasoning-Concise](https://huggingface.co/gabrielfior/Ministral-3-8B-Reasoning-Concise)
· Datasets: [train](https://huggingface.co/datasets/gabrielfior/ministral3-concise-reasoning-train),
[eval](https://huggingface.co/datasets/gabrielfior/ministral3-concise-reasoning-eval)
· Code: [gabrielfior/halo, branch `work`](https://github.com/gabrielfior/halo/tree/work)
· Track: `ft-mistral`, White Circle Halo Competition

## 1. What and why

### 1.1 The problem

Ministral 3 8B Reasoning uses 2,793 reasoning tokens on a MATH problem it solves. The trained model solves the same
problems with 966 tokens and gets more of them right, so most of that reasoning is not needed. Telling the base
model to think efficiently only brings it down to 1,947. Section 1.3 has the full table.

### 1.2 The goal

The goal is to reason less without losing accuracy, because every generated token costs serving time and money.
The trained model generates 63% fewer tokens per problem than the base model.

### 1.3 The result in short

On 2,039 held-out MATH and GSM8K test problems, the trained model uses 74% fewer reasoning tokens than the base
model and scores 4.7 points higher. It also beats the base model told to think efficiently on both counts.

| | Base | Base told to think efficiently | Trained | Trained against base |
|---|---|---|---|---|
| Accuracy, MATH and GSM8K | 0.837 | 0.850 | **0.883** | +4.7 points |
| Accuracy, MATH | 0.812 | 0.828 | **0.862** | +5.0 points |
| Accuracy, GSM8K | 0.859 | 0.870 | **0.903** | +4.4 points |
| Reasoning tokens, MATH and GSM8K | 2,224 | 1,572 | **576** | −74% |
| Reasoning tokens, MATH | 2,793 | 1,947 | **966** | −65% |
| Reasoning tokens, GSM8K | 1,705 | 1,231 | **222** | −87% |
| All generated tokens per problem, MATH and GSM8K | 3,657 | 2,739 | **1,346** | −63% |
| Cut off at the 16,384-token limit, MATH | 11.3% | 8.6% | **4.4%** | −6.9 points |

Reasoning tokens count only the 1,537 problems the base model solves at every seed, so all three models face the
same problems. Each number averages three samples per problem, seeds 0 to 2, at temperature 0.7 and top-p 0.95,
with a 16,384-token context on one H200 under vLLM 0.32.0. The records are in [`competition/artifacts/eval/`](https://github.com/gabrielfior/halo/tree/work/competition/artifacts/eval).

Halo trains the model in two steps, with LoRA on the attention projections only. Step 1 is online
self-distillation toward the same model told to be concise. Step 2 is DPO on pairs of two correct answers, where
the shorter one wins. Section 2 describes both.

The gain disappears on competition math with a 40,960-token context. The trained model is level with the base on
AIME 2024 and 2025, 0.646 against 0.633, and below it on HMMT February 2025, 0.392 against 0.458. Section 7 covers
this limit.

## 2. Method

### 2.1 Starting point

The base model is Mistral AI's Ministral 3 8B Reasoning,
[`mistralai/Ministral-3-8B-Reasoning-2512`](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512), and
every training step starts from it. The recipe follows Caveman's
[Caveling 2 Mini](https://caveman.so/news/introducing-caveling-2-mini), which first distills a model toward itself
given concision rules and then runs preference optimization on pairs of two correct answers. I rebuilt both steps on
Halo for Mistral's model, with my own data and pair rule. Each step trains a rank-64 LoRA on the attention
projections and merges it into the weights.

### 2.2 Step 1, online self-distillation

Halo's online SDPG trains the model on its own samples. The model writes four replies per prompt. The teacher is the
same model with one instruction added to the prompt:

> Think efficiently: reason only as much as the problem needs. Do not restate the problem, do not re-check steps you
> are already sure of, and stop thinking as soon as you know the answer.

The loss pulls every token of the student's reply toward the teacher's distribution, so the model learns to act as
if it had read the instruction. A reward of 1 for a correct boxed answer keeps accuracy in the objective, and a KL
penalty of weight 0.02 keeps the model close to the base.

The 7,981 prompts come from public train splits: 2,981 MATH problems below level 5, 2,000 GSM8K, 1,500 ARC and
1,500 RLVR-IFeval. The instruction-following rows have no boxed answer, so they only get the pull toward the teacher.
Training used learning rate 2e-5 and replies up to 8,192 tokens in one 4× H200 Modal container. vLLM generates on
one GPU, training runs on the other three, and Halo pushes the new weights to vLLM after every step. Checkpoint 10 is
the released step 1.

### 2.3 Step 2, DPO on verified length pairs

The step-1 model answers 6,481 training prompts from MATH levels 1 to 4, GSM8K and ARC, four times each. A prompt
with at least two correct replies makes a pair. The shortest correct reasoning is chosen and the longest rejected,
kept only when the rejected reasoning is at least 1.5 times and 100 tokens longer. Both replies are correct, so a
pair teaches length and never correctness. A reply counts as correct when its last boxed answer matches the
train set's reference answer.

That check is the same answer-matching function the eval uses, so I regraded every pair with Math-Verify, an
independent grader. It accepts 5,220 of the 5,232 replies. I read the other 12, and all are correct answers in a
form Math-Verify does not parse, such as the letter list `B, C` or `43_5` in base 5. The report is in
[`step2-pairs-math-verify.json`](https://github.com/gabrielfior/halo/blob/work/competition/artifacts/training/step2-pairs-math-verify.json), from
[`scripts/concise_reasoning/regrade_pairs.py`](https://github.com/gabrielfior/halo/blob/work/scripts/concise_reasoning/regrade_pairs.py).

That gives 2,616 pairs: 1,482 MATH, 617 GSM8K and 517 ARC. The median chosen reply reasons for 277 tokens and the
median rejected one for 603. DPO runs one epoch of 161 steps on one H200, with beta 0.1 and learning rate 1e-6.
Checkpoint 80 is the released model.

### 2.4 Checkpoint selection

Both steps save every few steps, because training longer keeps shortening the reasoning and then costs accuracy.
I scored each checkpoint on 250 MATH-500 problems and 250 GSM8K test problems at two seeds, and the result's eval set leaves all of
these out. The numbers are in [`competition/experiments/overtraining.md`](https://github.com/gabrielfior/halo/blob/work/competition/experiments/overtraining.md).

### 2.5 What this entry adds to Halo

Each addition comes with CPU tests.

- A per-row teacher hint for online SDPG, `sdpg_hint_field`, so each prompt can carry its own instruction:
  [`halo/trainers/distillation/sdpg.py`](https://github.com/gabrielfior/halo/blob/work/halo/trainers/distillation/sdpg.py) and
  [`halo/configs/grpo_online.py`](https://github.com/gabrielfior/halo/blob/work/halo/configs/grpo_online.py).
- The verified length-pair builder,
  [`scripts/before_training/build_length_pairs.py`](https://github.com/gabrielfior/halo/blob/work/scripts/before_training/build_length_pairs.py) with its
  driver [`halo/data/length_pairs.py`](https://github.com/gabrielfior/halo/blob/work/halo/data/length_pairs.py), and graders for math, IFEval constraints, tool
  calls and JSON in [`halo/rewards/graders/reply_checks.py`](https://github.com/gabrielfior/halo/blob/work/halo/rewards/graders/reply_checks.py).
- Exported Ministral 3 configs now carry the Llama 4 query scale under `llama_4_scaling`, the key vLLM reads,
  [`halo/checkpoint/config_export.py`](https://github.com/gabrielfior/halo/blob/work/halo/checkpoint/config_export.py). Without it, vLLM served a merged
  checkpoint with no scale past 16,384 positions.
- An opt-in LaTeX normalization in Halo's accuracy reward, so fraction and root answers grade correctly,
  [`halo/rewards/graders/verifiable.py`](https://github.com/gabrielfior/halo/blob/work/halo/rewards/graders/verifiable.py).
- The train and eval overlap check behind the audit in section 3,
  [`scripts/before_training/check_eval_overlap.py`](https://github.com/gabrielfior/halo/blob/work/scripts/before_training/check_eval_overlap.py) with its
  driver [`halo/data/decontamination.py`](https://github.com/gabrielfior/halo/blob/work/halo/data/decontamination.py).
- The [concise-reasoning recipe page](https://github.com/gabrielfior/halo/blob/work/agent-docs/training-methods/distillation/concise-reasoning.md) and a
  [cookbook for Ministral 3](https://github.com/gabrielfior/halo/blob/work/human-docs/cookbooks/halo-ministral3-concise-cookbook.md).

## 3. Data and decontamination

### 3.1 Training data

The released model trained only on its own replies. The prompts and reference answers come from public train
splits, and the one hand-written text is the teacher's instruction quoted in section 2.2.

| Step | Rows | Source |
|---|---|---|
| 1 | 2,981 | MATH train below level 5, `DigitalLearningGmbH/MATH-lighteval` |
| 1 | 2,000 | GSM8K train, `openai/gsm8k` |
| 1 | 1,500 | ARC Challenge and Easy train, `allenai/ai2_arc` |
| 1 | 1,500 | `allenai/RLVR-IFeval` |
| 2 | 2,616 pairs | Replies of the step-1 model to the step-1 math and ARC prompts |

Both steps are in the [train dataset](https://huggingface.co/datasets/gabrielfior/ministral3-concise-reasoning-train).
The prompt builder drops any prompt that matches a MATH-500, GSM8K test, IFEval or MMLU-Pro prompt before step 1.
The experiments in section 6 did use outside text, Mistral Large 4 solutions and problem variants written through
Nebius, and none of it reached the released model.

### 3.2 Eval set and overlap audit

The result's eval set holds 971 MATH and 1,068 GSM8K test problems, and none of them was used to pick a checkpoint.
It started from 2,069 candidates. I removed the 30 that share half of their word 8-grams with a step-1 prompt.

[`scripts/before_training/check_eval_overlap.py`](https://github.com/gabrielfior/halo/blob/work/scripts/before_training/check_eval_overlap.py) then compared
every training file with every eval set. It flags exact matches, one text inside the other, a shared word 13-gram,
half of either side's word 8-grams, or a 0.8 character ratio on short texts, and it ignores wording found in three or
more rows, such as an answer-format sentence. A flag with the same numbers on both sides is a duplicate, and one with
other numbers is a sibling.

For the released model's files against the result's eval set, the audit finds no exact match. It flags one
duplicate, and I read it: the two MATH problems share their opening sentence and ask for the minimum of different
expressions. The rest are 35 siblings in step 1 and 24 in step 2, the same kind of problem with other values. Against
the MATH-500 problems used to pick checkpoints, the audit flags 4 more duplicates, and each is a different question
on a shared setup, such as θ = c against z = c in cylindrical coordinates. The
full report, with both texts of every flag, is
[`competition/artifacts/decontamination.json`](https://github.com/gabrielfior/halo/blob/work/competition/artifacts/decontamination.json).

IFEval is an in-domain check, not a held-out one. Step 1 trained on 1,500 RLVR-IFeval prompts, which use IFEval's
constraint types. IFEval's checks never graded them: these rows have no boxed answer, so they score 0 in every sample
and only get the pull toward the teacher. The audit flags 4 IFEval items that share a constraint sentence with a
training prompt, and section 5 reports IFEval without them too. IFBench is the held-out instruction-following check,
and the audit finds no overlap with it.

## 4. Evaluation setup

### 4.1 Eval sets

| Eval | Items | Samples per item | Context | Role |
|---|---|---|---|---|
| MATH and GSM8K test, held out | 971 and 1,068 | 3 seeds | 16,384 | The main result |
| IFEval | 541 | 1 seed | 16,384 | Instruction following, in-domain |
| IFBench | 300 | 3 seeds | 16,384 | Instruction following, held out |
| MMLU-Pro test | 1,000 | 1 seed | 16,384 | Knowledge |
| AIME 2024 and 2025 | 60 | 8 seeds, then 4 | 16,384, then 40,960 | Competition math |
| HMMT February 2025 | 30 | 8 seeds, then 4 | 16,384, then 40,960 | Competition math |

Every eval scores the base model and the trained model on the same items. The math evals also score the base model
with the instruction from section 2.2 added to each prompt. The MATH and GSM8K set is published as the
[eval dataset](https://huggingface.co/datasets/gabrielfior/ministral3-concise-reasoning-eval).

### 4.2 Conditions

Each sample uses temperature 0.7 and top-p 0.95, the release's recommended sampling, with a fixed seed per run. vLLM
0.32.0 serves each model on one H200, in Halo's public image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
Ministral 3 scales its attention queries past 16,384 positions. The base model's `config.json` keeps that scale
under a key vLLM does not read, so the eval passes it to vLLM as an override for every model, and both models attend
the same way at long context.

Reasoning tokens are the tokens before the model's `[/THINK]` marker. A reply that hits the context limit before
it closes its reasoning counts as cut off and scores 0, so running out of room costs both accuracy and length.

### 4.3 Grading

MATH, GSM8K, AIME and HMMT compare the last boxed answer with the reference after light LaTeX normalization, in
[`scripts/concise_reasoning/grading.py`](https://github.com/gabrielfior/halo/blob/work/scripts/concise_reasoning/grading.py). HMMT has symbolic answers that
this string match undercounts for both models alike. lm-eval's IFEval checker grades IFEval, Ai2's own
`evaluation_lib` at a pinned commit grades IFBench, and MMLU-Pro compares the boxed letter. All graders read only the
answer after `[/THINK]`.

One command scores a model on the main set:

```bash
python scripts/concise_reasoning/eval_concise.py --model <model> --seed <seed>   # add --hint for the instructed base
```

## 5. Results

### 5.1 MATH and GSM8K

![Reasoning tokens against accuracy on MATH and GSM8K. The trained model sits up and to the left of the base model and of the base model told to think efficiently, on both datasets.](https://raw.githubusercontent.com/gabrielfior/halo/work/competition/writeup-assets/tokens-vs-accuracy.png)

The table in section 1.3 holds the main result. The gain is larger than the seed noise: the trained model's worst
seed beats the base model's best seed on MATH, 0.858 against 0.817, and on GSM8K, 0.901 against 0.868. It also
beats the best seed of the base model told to think efficiently, 0.834 on MATH and 0.878 on GSM8K.

Part of the MATH gain comes from fewer replies cut off at the context limit. The cut-off share fell by 6.9 points
while accuracy rose by 5.0, and a cut-off reply always scores 0. GSM8K shows the gain without that effect: the base
model is cut off on only 1.3% of it, and accuracy still rose by 4.4 points.

Counted over every problem rather than only those the base model solves, reasoning falls from 4,507 to 2,183 tokens
on MATH and from 2,254 to 257 on GSM8K.

### 5.2 Instruction following and knowledge

| Eval | Base | Trained | Reasoning tokens, base to trained |
|---|---|---|---|
| IFEval, prompt-level strict, 1 seed | 0.706 | **0.774** | 1,941 to 852 |
| IFEval, instruction-level strict, 1 seed | 0.791 | **0.831** | |
| IFBench, prompt-level loose, 3 seeds | 0.324 | **0.357** | 4,468 to 1,773 |
| IFBench, prompt-level strict, 3 seeds | 0.254 | **0.308** | |
| MMLU-Pro, 1,000 test questions, 1 seed | 0.671 | **0.686** | 4,446 to 2,125 |

Shorter reasoning did not cost instruction following or knowledge on these checks. IFBench is the held-out one, and
part of its gain is again fewer cut-offs, 8.6% to 3.9%. IFEval is in-domain, as section 3.2 explains. Without the
4 IFEval items the audit flags, it reads 0.706 to 0.775 at prompt level and 0.791 to 0.831 at instruction level,
within 0.001 of the full set. IFEval and MMLU-Pro ran at one seed only.

### 5.3 Competition math

| | Base | Base told to think efficiently | Trained |
|---|---|---|---|
| AIME 2024 and 2025, 16,384 context, 8 seeds | 0.244 | 0.304 | **0.423** |
| HMMT February 2025, 16,384 context, 8 seeds | 0.088 | 0.113 | **0.213** |
| Cut off, AIME, 16,384 context | 75.4% | 69.6% | **54.6%** |
| AIME 2024 and 2025, 40,960 context, 4 seeds | 0.633 | **0.704** | 0.646 |
| HMMT February 2025, 40,960 context, 4 seeds | 0.458 | **0.467** | 0.392 |
| Reasoning tokens, AIME, 40,960 context | 15,830 | 14,098 | **9,280** |
| Reasoning tokens, HMMT, 40,960 context | 18,758 | 18,114 | **13,821** |

Reasoning tokens count the problems the base model solves at every seed.

At 16,384 tokens the trained model wins mostly because it finishes in time: the base model is cut off on three
quarters of its AIME replies. At 40,960 tokens, where most replies finish, the gain disappears. The trained model
still reasons 26% to 41% less, but it only matches the base on AIME and loses 6.7 points on HMMT. With 30 HMMT
problems and four seeds that drop is about the size of the seed spread (0.333 to 0.467 for the trained model), but
it points the same way as the experiments in section 6: on the hardest problems, shorter reasoning costs accuracy.

The records for every eval are in [`competition/artifacts/`](https://github.com/gabrielfior/halo/tree/work/competition/artifacts).

## 6. What did not work

Five ideas did not make it into the release. The first came up while building it; the other four came after and
aimed at the hardest problems, where section 5.3 shows the cost of shorter reasoning. None beat the release. Each page linked below has the recipe, the numbers and the decision.

- Training either step longer. Reasoning keeps getting shorter and accuracy falls. Step 1 dropped from 0.818
  to 0.658 on MATH-500 between checkpoints 10 and 15, and step 2 at learning rate 5e-6 fell to 0.556.
  [overtraining.md](https://github.com/gabrielfior/halo/blob/work/competition/experiments/overtraining.md)
- Per-row teacher hints and pairs from more domains. Hard problems got no brevity instruction, and step 2 added
  tool-call and JSON pairs. It tied or trailed the release. [v2-per-row-hint.md](https://github.com/gabrielfior/halo/blob/work/competition/experiments/v2-per-row-hint.md)
- Pairs that reward reasoning longer on hard problems. The release gave only 15 usable pairs from 1,024
  replies, because it mostly fails on hard problems by running out of context rather than by stopping early, so I
  stopped before training. [v3-keep-going-pairs.md](https://github.com/gabrielfior/halo/blob/work/competition/experiments/v3-keep-going-pairs.md)
- Fine-tuning on Mistral Large 4 solutions. Accuracy on 148 hard problems fell from 0.743 to 0.544–0.618: the
  model copied Large 4's long hand arithmetic and ran out of context up to three times as often.
  [large4-sft.md](https://github.com/gabrielfior/halo/blob/work/competition/experiments/large4-sft.md)
- Reinforcement learning on hard problems. Four runs of GRPO or self-distillation, one with Large 4's solution
  shown to the teacher. Every one traded cut-off replies for finished but wrong answers, and the best tied the
  release at 0.750 against 0.743. [step3-grpo-sdpg.md](https://github.com/gabrielfior/halo/blob/work/competition/experiments/step3-grpo-sdpg.md)

On hard problems the release mostly fails by running out of context. Every signal I tried removed those cut-offs
by making the model commit to an answer sooner, right or wrong.

## 7. Limits

- The hardest problems lose accuracy. With a 40,960-token context the trained model only matches the base on AIME,
  trails the base told to think efficiently there (0.646 against 0.704), and drops from 0.458 to 0.392 on HMMT.
  Shorter reasoning is the wrong trade when a problem needs long reasoning.
- Part of every gain at 16,384 tokens comes from fewer replies cut off at the limit, which score 0. GSM8K, where
  the base model is rarely cut off, shows the gain holds without that effect.
- The reported evals cover math, instruction following and knowledge. Tool use, coding and long-context tasks are
  not part of them, and GPQA Diamond was not run because it is gated on the Hub.
- IFEval and MMLU-Pro ran at one seed. IFEval is in-domain, as section 3.2 explains.
- HMMT's symbolic answers are graded by string match, which undercounts both models.
- Each step was trained once, and its checkpoint was picked on MATH-500 and GSM8K problems. Both steps lose accuracy
  if trained past the released checkpoint, so a rerun needs the same checkpoint selection.
- One model, at 8B parameters.

## 8. How to reproduce

Everything runs from the public fork, branch `work`. The eval scores one model at one seed on one GPU, in Halo's
public vLLM image:

```bash
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace --entrypoint python \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 scripts/concise_reasoning/eval_concise.py \
    --model gabrielfior/Ministral-3-8B-Reasoning-Concise --seed 0
```

Run it for seeds 0, 1 and 2, on the base model `mistralai/Ministral-3-8B-Reasoning-2512` too, and add `--hint` for
the base model told to think efficiently.

Step 2 retrains from the published step-1 model and pairs on one GPU, in about 104 minutes on an H200:

```bash
python scripts/training/preference/dpo.py \
    examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml --report_to=none \
    --output_dir=/tmp/dpo-ministral3-concise
```

Step 1 runs on Modal, in one 4× H200 container with vLLM on one GPU and torchrun on the other three. It reads its
prompts from the public train dataset and keeps its checkpoints on a Modal volume named `concise-reasoning`, which
the launcher creates. It needs a Modal secret named `hf-gabrielfior` holding any HuggingFace token as `HF_TOKEN`:

```bash
modal run --detach scripts/concise_reasoning/modal_online_sdpg.py --run /vol/online/repro
```

It saves a checkpoint every 5 steps, and the release is checkpoint 10, merged with
`modal run scripts/concise_reasoning/modal_online_sdpg.py::merge --run online/repro --step 10`. The
[cookbook](https://github.com/gabrielfior/halo/blob/work/human-docs/cookbooks/halo-ministral3-concise-cookbook.md) walks through both steps outside Modal,
including merging the LoRA after each step.

## 9. Third-party materials

Models:

| Model | Use |
|---|---|
| `mistralai/Ministral-3-8B-Reasoning-2512` at revision `f92c85ca`, Mistral AI | Base model of every step |
| `mistral-large-4-0`, Mistral AI, through the Mistral API and OpenRouter | Teacher solutions, section 6 only |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `openai/gpt-oss-120b`, `zai-org/GLM-5.3-Flash`, through Nebius | Problem variants and their checks, section 6 only |

Datasets, at the Hub revision each had when this work ran; none has changed since:

| Dataset | Revision | Use |
|---|---|---|
| `DigitalLearningGmbH/MATH-lighteval`, train and test | `0530c786` | Step 1 and 2 prompts, and the MATH eval problems |
| `openai/gsm8k`, `main`, train and test | `740312ad` | Step 1 and 2 prompts, and the GSM8K eval problems |
| `allenai/ai2_arc`, ARC-Challenge and ARC-Easy, train | `210d026f` | Step 1 and 2 prompts |
| `allenai/RLVR-IFeval`, train | `47c03c73` | Step 1 prompts |
| `HuggingFaceH4/MATH-500`, test | `6e4ed1a2` | Checkpoint selection |
| `google/IFEval` | `966cd895` | Eval |
| `allenai/IFBench`, from GitHub | commit `36e538d6` | Eval |
| `TIGER-Lab/MMLU-Pro`, test | `b189ec76` | Eval |
| `HuggingFaceH4/aime_2024`, `MathArena/aime_2025`, `MathArena/hmmt_feb_2025` | `2fe88a2f`, `c94da77e`, `6fdc4277` | Eval |
| `di-zhang-fdu/AIME_1983_2024`, `AI-MO/aimo-validation-amc`, `KbsdJames/Omni-MATH` | `3e2cc863`, `69d78a4a`, `40ba231d` | Hard problems, section 6 only |
| `NousResearch/hermes-function-calling-v1` | `dae3e1d2` | Tool-call and JSON pairs, section 6 only |

Software: Halo by White Circle and its public images `halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`,
vLLM 0.32.0, Math-Verify 0.9.0, lm-eval 0.4.9 for the IFEval checker, and Ai2's IFBench `evaluation_lib` at commit
`36e538d6`.

Method: Caveman's [Caveling 2 Mini](https://caveman.so/news/introducing-caveling-2-mini) recipe, credited in
section 2.1.

## 10. Platforms used

### 10.1 Modal

Modal ran every GPU job of this entry, all on H200s, with Halo's public images. Step 1 ran in one 4× H200 container:
Halo's Hopper training image with the vLLM image's packages beside it, vLLM on one GPU, torchrun on three, and
weight sync over loopback NCCL. Step 2's pair sampling, the DPO run and every eval ran on one H200 each. Checkpoints,
data and results lived on one Modal volume. The launchers are the `modal_*.py` scripts in
[`scripts/concise_reasoning/`](https://github.com/gabrielfior/halo/tree/work/scripts/concise_reasoning).

Modal billed 617.03 USD in all, from the first run to the last experiment. When I picked the released checkpoint the
total was 105.34 USD, and that figure already includes the failed runs in section 6's first page. The rest went to
the three-seed evals and the section 6 experiments.

### 10.2 OpenRouter

OpenRouter served Mistral Large 4 (`mistralai/mistral-large-4-0`) for 324 of the 2,646 teacher solutions behind
two section 6 experiments: the fine-tune on Large 4 solutions and the self-distillation run whose teacher saw them.
It billed 7.81 USD. Grading never ran there; Math-Verify graded every solution locally. The released model trained
on none of this text.

### 10.3 Mistral API

The Mistral API served the other 2,322 Large 4 solutions for the same experiments. The 100 USD credit ran out
during the batch; the exact spend was not recorded.

### 10.4 Nebius Token Factory

Nebius generated 1,002 hard-problem variants for section 6, written by `deepseek-ai/DeepSeek-V4.1-Flash-1017` and
kept only when `openai/gpt-oss-120b` and `zai-org/GLM-5.3-Flash` reached the same answer blind. It cost about 25
USD by token count. It is listed for disclosure, not as a partner track.

### 10.5 HuggingFace and Daytona

The model, the step-1 model and both datasets are on HuggingFace, and this writeup is on a HuggingFace Space. One
Daytona CPU sandbox, on free credits, regraded section 6's replies with Math-Verify.

## 11. References and acknowledgments

- Caveman, [Introducing Caveling 2 Mini](https://caveman.so/news/introducing-caveling-2-mini): the two-step recipe
  this entry rebuilds, with self-distillation toward the model given concision rules, then preference optimization
  on pairs of two correct answers, updating attention only.
- Mistral AI, for [Ministral 3 8B Reasoning](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512), the
  base model, and Mistral Large 4, the teacher in section 6.
- White Circle, for [Halo](https://github.com/whitecircle/halo), which runs both training steps and serves every
  eval, and for the competition.
- Agents: I worked with Claude Code on Claude Opus 5.5 for code, runs and this writeup's drafts.
