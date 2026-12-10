# Writeup outline (draft for review)

Covers what the manifest's `writeup` comment and AGENTS.md require: what and why, method, before/after results,
how to reproduce, third-party materials, the team-lead line and a "Platforms used" section. Judges mark padding
down, so each section stays short.

**Title:** Ministral 3 8B Reasoning, concise: 74% fewer reasoning tokens, higher accuracy, trained with Halo

`Team lead: @gabrielfior`, plus links to the HF model, the datasets and the public fork branch `work`.

## 1. What and why
- 1.1 The problem: Ministral 3 8B Reasoning keeps thinking after it already has the answer.
- 1.2 The goal: shorter reasoning at the same or better accuracy, on the `ft-mistral` track.
- 1.3 Headline numbers in one line: reasoning down 74% on base-solved MATH/GSM8K, accuracy 0.837 → 0.883.

## 2. Method
- 2.1 Starting point: Caveling 2 Mini's two-step recipe, rebuilt on Halo (credit).
- 2.2 Step 1, online self-distillation (online SDPG): the student samples, and the teacher is the same model told
  to be concise, with a KL anchor. Covers the prompt mix and LoRA on attention only.
- 2.3 Step 2, DPO on verified length pairs: 2,616 pairs of two correct replies, shortest preferred over longest,
  so the pairs teach length and never correctness.
- 2.4 Checkpoint selection: by eval on MATH-500 and GSM8K slices kept out of the result set.
- 2.5 What I added to Halo: per-row teacher hint (`sdpg_hint_field`), the length-pair builder and its graders, the
  Llama 4 query-scale fix for exported Ministral 3 configs, the overlap checker, the recipe page and the cookbook.

## 3. Data and decontamination
- 3.1 Training prompts and their sources, and the fact that all training text is the model's own.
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

## 6. What didn't work (optional, short)
- 6.1 Overtraining either step: reasoning keeps shrinking and accuracy falls.
- 6.2 SFT on Mistral Large 4 traces: dev accuracy 0.743 → 0.54–0.62, mostly from cut-offs.
- 6.3 Step-3 GRPO and hinted SDPG: they traded cut-offs for finished-but-wrong answers, and none beat v1.

## 7. Limits
Taken from SUBMISSION.md: domains not tested, single-seed checks, an accuracy cost on the hardest problems, 8B
only.

## 8. How to reproduce
- 8.1 Eval command and image.
- 8.2 Step 1 and step 2 training commands on Modal.
- 8.3 Rough time and cost per step.

## 9. Third-party materials
Base model, datasets with their versions, Math-Verify, Ai2's IFBench `evaluation_lib`, and the Caveling 2 Mini
credit.

## 10. Platforms used
- 10.1 Modal: what ran there (step 1 on 4× H200, pairs, DPO, evals), GPU-hours and dollars.
- 10.2 Optional: Mistral API, OpenRouter and Nebius, used only in the experiments of section 6. Listing them is
  needed for those partner tracks.

## 11. Acknowledgments / agents used
Claude Code, with the model named.

---

## Open decisions
- **Sections 6 and 10.2.** Keeping them is honest and shows rigor, but it brings Large 4, Nebius and OpenRouter
  into the writeup. Suggestion: keep 6 short; leave 10.2 out unless you want those partner tracks.
- **Hosting:** an HF Space (fits the other artifacts) or Lovable (counts toward a partner track).
- **Cutoff:** the local AGENTS.md says Dec 10 CET; upstream says Dec 13, 11:59 PM PT. Confirm. Either way, the
  public fork with the App installed must exist before it.
