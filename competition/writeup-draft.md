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

The table in section 1.3 puts these numbers side by side.

Telling the base model to think efficiently helps only part of the way. With that instruction it still uses
1,572 reasoning tokens per MATH or GSM8K problem, counted on the problems the base model solves.

### 1.2 The goal

The goal is a model that reasons for less without losing accuracy. Every reasoning token is generated, billed and
waited for, so shorter reasoning means lower serving cost and lower latency for each answer. Across MATH and GSM8K,
the trained model generates 1,346 tokens per problem in total, reasoning and answer together, against the base
model's 3,657, which is 63% fewer generated tokens per answer.

### 1.3 The result in short

On 2,039 held-out MATH and GSM8K test problems, the trained model uses 74% fewer reasoning tokens than the base
model and answers more problems correctly. It also beats the base model told to think efficiently on both counts.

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

Reasoning tokens are counted on the 1,537 problems the base model solves at every seed, so all three models are
measured on the same problems. All generated tokens cover reasoning and answer on every problem. Each number is the
mean of three samples per problem (seeds 0, 1 and 2) at temperature 0.7 and top-p 0.95, with a 16,384-token context
on one H200 under vLLM 0.32.0. The records are in `competition/artifacts/eval/`.

The training is two steps in Halo, with LoRA on the attention projections only: online self-distillation toward
the same model told to be concise, then DPO on pairs of two correct answers where the shorter one wins. Section 2
describes both.

The gain does not hold everywhere. On competition math with a 40,960-token context, the trained model is level
with the base on AIME 2024 and 2025 (0.646 against 0.633) and below it on HMMT February 2025 (0.392 against 0.458).
Sections 5 and 7 give the details.
