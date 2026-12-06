# Concise reasoning

A two-step recipe that shortens a reasoning model's thinking while keeping its answers: [online SDPG](online-sdpg.md) toward the same model told to reason briefly, then [DPO](../preference/dpo.md) on verified length pairs. It follows Caveling 2 Mini's published recipe. Both steps train a LoRA on the attention projections and merge it.

## Step 1: self-distillation with per-row hints

The policy samples its own reasoning, and the OPD term pulls each token toward the same policy with a hint appended. The hint comes from each row's own column (`sdpg_hint_template: "{hint}"`, `sdpg_hint_field: <column>`). Easy and medium prompts carry the brevity rules. Hard prompts carry a blank hint, so their teacher is the plain policy and OPD leaves their reasoning alone while the accuracy reward still trains them. The KL anchor to the base model is the policy with its adapter disabled.

The teacher is the live policy, so distillation compounds: lengths keep falling as training runs, and accuracy falls with them past a point. Save often and pick the checkpoint by eval on problems the result's eval set leaves out.

Recipe: [`online-sdpg-ministral3-8b-concise-hinted.yaml`](../../../examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise-hinted.yaml).

## Step 2: DPO on verified length pairs

Sample each prompt several times from the step-1 model and grade every reply. A prompt the model solves at least `--min_correct` times makes a pair: its shortest correct reply by total tokens is chosen and its longest rejected. The pair is kept when the rejected reply is at least `--min_ratio` times and `--min_gap` tokens longer, the chosen reply reasons no longer, and the longer pair fits `--max_length`. Both replies are correct, so a pair teaches length, never correctness.

`scripts/before_training/build_length_pairs.py` (driver `halo/data/length_pairs.py`) builds the pairs from sampled replies in Mistral 3's reasoning wire form. Each record's `check` picks the grader (`halo/rewards/graders/reply_checks.py`):

| `check` | Domain | Correct when |
|---|---|---|
| `answer` | Math, multiple choice | The last `\boxed{}` matches the answer (`is_correct_answer`) |
| `id`, `kwargs`, `prompt` | Instruction following | lm-eval's strict IFEval check passes; needs `pip install 'lm-eval[ifeval]'` |
| `calls` | Native tool calls | The `[TOOL_CALLS]` calls equal the reference as a multiset, arguments compared as sorted JSON |
| `gold` | JSON output | The reply, a code fence stripped, parses to the reference object |

`resolve_ifeval_check` maps an `allenai/RLVR-IFeval` row onto lm-eval's checker. Types whose RLVR wording lm-eval does not test (keyword and letter frequency, "choose from", the "around" quantifier) map to `None` and are left out. A tool-call reply keeps its sampled arguments text in `tool_calls`, and its row carries the tool definitions as a JSON string, read through `tools_field: tools`.

Recipe: [`dpo-ministral3-8b-reasoning-concise-mix.yaml`](../../../examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise-mix.yaml).

## Decontamination

`scripts/before_training/check_eval_overlap.py` (driver `halo/data/decontamination.py`) checks each training file against each eval set. A training prompt is flagged when, after whitespace and case folding, it equals an eval item, one contains the other (both 40 characters or longer), it shares half of either side's word 8-grams or any word 13-gram, or, below 8 words, it matches at a 0.8 character ratio. Wording found in three or more rows of either side, such as IFEval's constraint sentences or a JSON-schema preamble, is a template and counts for neither. An n-gram match that holds the same numbers is a duplicate; with other numbers it is a sibling, the same problem shape with new values.

```bash
python scripts/before_training/check_eval_overlap.py \
    --training step1=prompts.jsonl step2=pairs.jsonl \
    --eval held_out=eval.jsonl ifbench=ifbench.jsonl \
    --output decontamination.json
```

A row's prompt is its `problem`, its `prompt` (text or chat messages) or its first user message. The report lists every flagged pair with both texts, per pair of files.

## Measured on Ministral 3 8B Reasoning

The version trained without per-row hints, on math and multiple-choice pairs, was evaluated over three seeds on 2,039 held-out MATH and GSM8K test problems. Its recipes are [`online-sdpg-ministral3-8b-concise.yaml`](../../../examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise.yaml) and [`dpo-ministral3-8b-reasoning-concise.yaml`](../../../examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml):

| Point | Base | Trained |
|---|---|---|
| Accuracy, MATH | 0.812 | 0.862 |
| Accuracy, GSM8K | 0.859 | 0.903 |
| Reasoning tokens on problems the base solves at every seed | 2,223.5 | 576.4 |

At a 40,960-token context, that version loses on the hardest problems: HMMT February 2025 accuracy falls from 0.458 to 0.392 over four seeds. Per-row hints exist to keep the long reasoning those problems need. The version trained with them and the mixed-domain pairs did not beat it on the checkpoint-selection problems.
