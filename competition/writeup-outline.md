# Writeup outline (draft for review)

Covers what the manifest's `writeup` comment and AGENTS.md require: what and why, method, before/after results,
how to reproduce, third-party materials, the team-lead line and a "Platforms used" section. Judges mark padding
down, so each section stays short. Hosted on a HuggingFace Space.

**Title (pick one):**
- A. Think Less, Score More: Ministral 3 8B reasons 74% shorter and beats its base on math, via self-distillation + DPO
- B. Same Model, Shorter Thoughts: self-distillation + DPO cut Ministral 3 8B's reasoning by 74% and lift its math accuracy over the base
- C. Ministral 3 8B, Minus the Overthinking: 74% fewer reasoning tokens, +4.7 pts math accuracy vs the base, self-distillation + DPO in Halo

"Higher accuracy" is against the base model `mistralai/Ministral-3-8B-Reasoning-2512` (MATH + GSM8K: 0.837 → 0.883).

`Team lead: @gabrielfior`, plus links to the HF model, the datasets and the public fork branch `work`.

## 1. What and why
- 1.1 The problem: Ministral 3 8B Reasoning keeps thinking after it already has the answer.
- 1.2 The goal: shorter reasoning at the same or better accuracy, so fewer tokens per answer, which means lower
  serving cost and latency (total tokens per problem 3,657 → 1,346 on MATH + GSM8K).
- 1.3 Headline numbers in one line: reasoning down 74% on base-solved MATH/GSM8K, accuracy 0.837 → 0.883.

## 2. Method
- 2.1 Starting point: Caveman's Caveling 2 Mini two-step recipe, rebuilt on Halo (credit, see section 11).
- 2.2 Step 1, online self-distillation (online SDPG): the student samples, and the teacher is the same model told
  to be concise, with a KL anchor. Covers the prompt mix and LoRA on attention only.
- 2.3 Step 2, DPO on verified length pairs: 2,616 pairs of two correct replies, shortest preferred over longest,
  so the pairs teach length and never correctness.
- 2.4 Checkpoint selection: by eval on MATH-500 and GSM8K slices kept out of the result set.
- 2.5 What I added to Halo: per-row teacher hint (`sdpg_hint_field`), the length-pair builder and its graders, the
  Llama 4 query-scale fix for exported Ministral 3 configs, the overlap checker, the recipe page and the cookbook.

## 3. Data and decontamination
- 3.1 Training data of the released model (v1):
  - Prompts come from public train splits: MATH (`DigitalLearningGmbH/MATH-lighteval`, train), GSM8K
    (`openai/gsm8k`, train) and `allenai/RLVR-IFeval`.
  - Every reply trained on was sampled from the model itself: step 1 from the base during online SDPG, step 2's
    pairs from the step-1 model. The teacher's concision instruction is hand-written text, not model output.
  - So "all training replies are the model's own" holds for v1 only. The experiments in section 6 did use outside
    text (Mistral Large 4 solutions via the Mistral API and OpenRouter, problem variants written via Nebius), and
    none of them shipped. The writeup says so there.
- 3.2 Overlap audit against every eval set (exact and near duplicates), and the IFEval in-domain caveat.

## 4. Evaluation setup
- 4.1 Eval sets: MATH, GSM8K, IFEval, IFBench, MMLU-Pro, AIME 24/25, HMMT Feb 25.
- 4.2 Conditions: seeds, temperature and top-p, 16k and 40,960 contexts, vLLM 0.32.0, one H200.
- 4.3 Grading: Math-Verify, and Ai2's grader for IFBench.

## 5. Results (before → after)
- 5.1 Main table: accuracy, reasoning tokens, cut-off share.
- 5.2 Against the base model prompted to be concise (`--hint`).
- 5.3 Instruction following and knowledge: IFEval, IFBench, MMLU-Pro.
- 5.4 Competition math at 16k and at 40,960: the gain at 16k disappears at 40,960.
- 5.5 Optional chart: reasoning tokens vs accuracy, base vs trained.

## 6. What didn't work (short; each line links a page in the repo)
One line per experiment with its result, linking its page under `competition/experiments/`:
- 6.1 Overtraining either step: reasoning keeps shrinking and accuracy falls.
  → `competition/experiments/overtraining.md`
- 6.2 v2, per-row teacher hint and mixed-domain pairs: tied or trailed v1.
  → `competition/experiments/v2-per-row-hint.md`
- 6.3 v3, "think long when needed" keep-going pairs: too few pairs (15 of 1,024 samples), stopped.
  → `competition/experiments/v3-keep-going-pairs.md`
- 6.4 SFT on Mistral Large 4 solutions: dev accuracy 0.743 → 0.54–0.62, mostly from cut-offs.
  → `competition/experiments/large4-sft.md`
- 6.5 Step-3 GRPO and SDPG with Large 4 solution hints: traded cut-offs for finished-but-wrong answers, and none
  beat v1. → `competition/experiments/step3-grpo-sdpg.md`

## 7. Limits
Taken from SUBMISSION.md: domains not tested, single-seed checks, an accuracy cost on the hardest problems, 8B
only.

## 8. How to reproduce
- 8.1 Eval command and image.
- 8.2 Step 1 and step 2 training commands on Modal.
- 8.3 Rough time and cost per step.

## 9. Third-party materials
Base model, datasets with their versions, Math-Verify, Ai2's IFBench `evaluation_lib`, and Mistral Large 4
(section 6 experiments only).

## 10. Platforms used
- 10.1 Modal: what ran there (step 1 on 4× H200, pairs, DPO, evals, and the section 6 runs), GPU-hours and
  dollars.
- 10.2 OpenRouter (partner track): Mistral Large 4 teacher solutions for the section 6 experiments (324 of
  2,646), 7.81 USD. No answer checks or judging ran there.
- 10.3 Mistral API: Large 4 teacher solutions for the section 6 experiments.
- 10.4 Nebius Token Factory: hard-problem variants for the section 6 experiments. Listed for disclosure, not as a
  partner track.

## 11. References and acknowledgments
- Caveman, "Introducing Caveling 2 Mini": https://caveman.so/news/introducing-caveling-2-mini. The recipe this
  entry rebuilds: on-policy self-distillation toward the model given concision rules, then preference
  optimization on pairs of two verified-correct answers, attention-only updates.
- Any other Caveman recipe pages to cite (only the link above is on file).
- Halo by White Circle, with links to the recipe page and cookbook added in this entry.
- Agents used: Claude Code, with the model named.

---

## Follow-ups from the decisions
- Add `openrouter` to `partner_tracks`, extend `partner.used` with the OpenRouter work, and update the
  "Best-use tracks" line in `SUBMISSION.md` to match.
- Write the five pages under `competition/experiments/`.
- Cutoff: Dec 13, 11:59 PM PT. The public fork with the App installed must exist before it.
