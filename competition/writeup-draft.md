# Think Less, Score More: Ministral 3 8B reasons 74% shorter and beats its base on math, via self-distillation + DPO

Team lead: @gabrielfior

Model: [gabrielfior/Ministral-3-8B-Reasoning-Concise](https://huggingface.co/gabrielfior/Ministral-3-8B-Reasoning-Concise)
· Code: public fork of Halo, branch `work` (link to add)
· Track: `ft-mistral`, White Circle Halo Competition

## 1. What and why

### 1.1 The problem

Ministral 3 8B Reasoning (`mistralai/Ministral-3-8B-Reasoning-2512`) uses 2,793 reasoning tokens on an average
MATH test problem that it solves, and 1,705 on a GSM8K grade-school word problem. The model I trained solves those
same problems with 966 and 222 tokens while answering more of them correctly, so most of the base model's reasoning
was not needed to reach its answer. Long reasoning also runs into the context limit. At 16,384 tokens the base model
is cut off before it answers on 11.3% of MATH problems.

Telling the base model to think efficiently helps only part of the way. With that instruction it still uses
1,572 reasoning tokens per MATH or GSM8K problem, counted on the problems the base model solves.

### 1.2 The goal

The goal is a model that reasons for less without losing accuracy. Every reasoning token is generated, billed and
waited for, so shorter reasoning means lower serving cost and lower latency for each answer. Across MATH and GSM8K,
the trained model generates 1,346 tokens per problem in total, reasoning and answer together, against the base
model's 3,657, which is 63% fewer generated tokens per answer.

### 1.3 The result in short

On 2,039 held-out MATH and GSM8K test problems, the trained model uses 74% fewer reasoning tokens than the base
model (576 against 2,224 per problem, on the problems the base solves), and its accuracy rises from 0.837 to 0.883.
It also reasons 63% less than the base model told to think efficiently (1,572 tokens), which scores 0.850. These are
three samples per problem (seeds 0, 1 and 2) at temperature 0.7, with a 16,384-token context on one H200 under
vLLM 0.32.0.

The training is two steps in Halo, with LoRA on the attention projections only: online self-distillation toward
the same model told to be concise, then DPO on pairs of two correct answers where the shorter one wins. Section 2
describes both.

The gain does not hold everywhere. On competition math with a 40,960-token context, the trained model is level
with the base on AIME 2024 and 2025 (0.646 against 0.633) and below it on HMMT February 2025 (0.392 against 0.458).
Sections 5 and 7 give the details.
