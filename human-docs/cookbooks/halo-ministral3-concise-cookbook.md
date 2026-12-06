# Concise Reasoning Cookbook

[Ministral 3 8B Reasoning](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) keeps thinking after it
already knows the answer. This cookbook shortens that thinking in two Halo steps and keeps the answers: online
self-distillation toward the same model told to think efficiently, then DPO on pairs of two correct replies where the
shorter one wins. It follows Caveling 2 Mini's published recipe. How each step works, what each `check` grades and
what the trained model scored: [Concise reasoning](../../agent-docs/training-methods/distillation/concise-reasoning.md).

## Support

- **Checkpoint:** `mistralai/Ministral-3-8B-Reasoning-2512`, a dense `mistral3` model with an image tower. Both steps
  train a LoRA on the language model's attention projections and leave the tower alone.
- **GPUs:** step 1 needs one GPU for the vLLM server and one or more for the trainer; the run behind the results
  used four H200s, one serving and three training. Step 2 needs one GPU.
- **Engine:** vLLM, in `halo:vllm-0.32.0`.

## Recipes

Run these in the [training container](README.md#start-the-training-container), except the vLLM server.

### 1. Check the data against the eval

Before training, check every training file against every eval set you will report. A flagged pair lists both texts:

```bash
python scripts/before_training/check_eval_overlap.py \
  --training step1=/data/concise/prompts.jsonl \
  --eval held_out=/data/concise/eval.jsonl \
  --output /data/concise/decontamination.json
```

Drop a flagged duplicate from the training file before step 1. A sibling holds the same problem with other numbers:
keep it only if you say so beside the result.

### 2. Self-distillation

On the host, run the setup in [Serve from the host](README.md#serve-from-the-host) once, then start the server on
GPU 0:

```bash
VLLM_MODEL=mistralai/Ministral-3-8B-Reasoning-2512 VLLM_CUDA_DEVICES=0 VLLM_TOOL_CALLING_FLAGS= \
  VLLM_EXTRA_ARGS="--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

Give the trainer the server's NCCL transport ([Before a GRPO run](README.md#before-a-grpo-run)), then train on the
other GPUs:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 \
  halo launch grpo/online examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise.yaml -n 3 \
  --output_dir=/data/checkpoints/concise-step1
```

The recipe saves every 5 steps and keeps every checkpoint, because the best one comes early: the teacher is the live
policy, so lengths keep falling and accuracy falls with them past a point. Score each checkpoint on problems your
reported eval leaves out, then merge the one you pick:

```bash
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /data/checkpoints/concise-step1/checkpoint-10 \
  --output_dir /data/checkpoints/concise-step1-merged
```

### 3. Verified length pairs and DPO

Sample each training prompt several times from the merged step-1 model, grade every reply and build the pairs. The
input format and each flag: [Concise reasoning → Step 2](../../agent-docs/training-methods/distillation/concise-reasoning.md#step-2-dpo-on-verified-length-pairs).

```bash
python scripts/before_training/build_length_pairs.py \
  --input /data/concise/samples.jsonl --output /data/concise/pairs.jsonl --max_length 9216
```

Point `model_name_or_path` at the step-1 merge and `dataset` at the pairs in a copy of the recipe, then train on one
GPU and merge the checkpoint you pick, as in step 2:

```bash
halo launch dpo examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml \
  --output_dir=/data/checkpoints/concise-step2
```

## Settings that matter

- **`max_steps` is a ceiling, not the target.** Step 1 is picked by eval, and the released step-1 model is its
  checkpoint 10. Step 2 at `learning_rate: 5e-6` lost accuracy after step 25, so the recipe trains at `1e-6` over the
  whole epoch.
- **`sdpg_hint_template`** is the instruction the teacher sees. It holds no answer, so the teacher is the same model
  with a nudge, not a stronger one. `sdpg_hint_field` gives each row its own hint, such as none on the hardest
  problems ([Concise reasoning → Step 1](../../agent-docs/training-methods/distillation/concise-reasoning.md#step-1-self-distillation-with-per-row-hints)).
- **`max_prompt_length` plus `max_completion_length`** stays within the server's `--max-model-len` of 16,384, where
  Ministral 3's long-context query scale starts.

## Limits

- Shorter reasoning costs accuracy on the hardest problems: at a 40,960-token context the trained model loses on
  HMMT ([Concise reasoning → Measured](../../agent-docs/training-methods/distillation/concise-reasoning.md#measured-on-ministral-3-8b-reasoning)).
- The recipes have run only on Ministral 3 8B Reasoning, on H200s.

## Export and serve

`merge_peft_adapters.py` writes a full checkpoint with `llama_4_scaling` in its `config.json`, so vLLM applies the
long-context query scale through the `config.json` route as well as Mistral's `params.json` route
([Dense mistral3 towers](../../agent-docs/infrastructure/rollout-servers.md#dense-mistral3-towers)). Serve it like
the base model.

## Reference

- [Online SDPG](../../agent-docs/training-methods/distillation/online-sdpg.md)
- [DPO](../../agent-docs/training-methods/preference/dpo.md)
- [Caveling 2 Mini](https://caveman.so/news/introducing-caveling-2-mini)
