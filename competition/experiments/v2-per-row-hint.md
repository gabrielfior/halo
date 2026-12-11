# Per-row teacher hints and mixed-domain pairs

A second version of the two-step recipe tied or trailed the release, so it was not released. The records are in
`competition/artifacts/v2-candidate/summary.json`.

## Idea

The release loses accuracy on the hardest problems at a 40,960-token context. Giving the step-1 teacher a hint per
row should keep long reasoning where it is needed: easy rows get the brevity rules, and MATH level 5 rows get no
hint. Step 2 would then train on pairs from more domains.

## Setup

- Step 1: `examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise-hinted.yaml`, using the per-row hint
  this entry added to Halo (`sdpg_hint_field`). Checkpoint 10 was picked.
- Pairs: `scripts/concise_reasoning/modal_pairs_mix.py`, 2,086 pairs (math 1,000, ARC 400, GSM8K 400, JSON 211,
  tool calls 75). An earlier set held 800 IFEval-graded pairs and was rebuilt without them, so that no training
  data is graded with an eval's own checker.
- DPO: `examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise-mix.yaml`, learning rate 1e-6,
  128 steps, checkpoints 60, 100 and 128 scored.

## Results

On the gate (two seeds), the best checkpoint (60) scored 0.814 and 0.818 on MATH-500 against the release's 0.818
and 0.824, with longer reasoning (1,093 and 1,174 tokens against 1,011 and 1,075). On held-out tool-call and JSON
prompts it was not shorter than the release (501 against 484 reasoning tokens on tool calls). On the hard set at a
40,960-token context it was within seed noise of the release: AIME 0.658 against 0.646, HMMT 0.425 against 0.392,
four seeds.

## Decision

Not released. It did not meet the rule agreed before the run: no worse on the gate and shorter on tool calls and
JSON.
