# Think Less, Score More: Ministral 3 8B reasons 74% shorter and beats its base on math, via self-distillation + DPO

Team lead: @gabrielfior

Model: [gabrielfior/Ministral-3-8B-Reasoning-Concise](https://huggingface.co/gabrielfior/Ministral-3-8B-Reasoning-Concise)
· Code: public fork of Halo, branch `work` (link to add)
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
with a 16,384-token context on one H200 under vLLM 0.32.0. The records are in `competition/artifacts/eval/`.

Halo trains the model in two steps, with LoRA on the attention projections only. Step 1 is online
self-distillation toward the same model told to be concise. Step 2 is DPO on pairs of two correct answers, where
the shorter one wins. Section 2 describes both.

The gain disappears on competition math with a 40,960-token context. The trained model is level with the base on
AIME 2024 and 2025, 0.646 against 0.633, and below it on HMMT February 2025, 0.392 against 0.458. Section 7 covers
this limit.
