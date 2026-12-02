# Formal results generated from case records

Source of truth: [cases.csv](cases.csv). Every result cell links to its run ID. Counts use the frozen test cohort, including cases with no binary outcome. The supplied paper reference is preserved separately.

## Table 1. Main benchmark results

| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t1-01-base` | gpt-oss-20B | lite | Baseline test | Base | 150 | — | 44/150 | 29.33% | 0 |
| `t1-01-at` | gpt-oss-20B | lite | agentracer_locator_only | AT | 97 | 17/106 | 61/150 | 40.67% | 9 |
| `t1-01-judge` | gpt-oss-20B | lite | llmjudge_locator_only | Judge | 101 | 19/106 | 63/150 | 42.00% | 5 |
| `t1-01-adamast` | gpt-oss-20B | lite | AdaMAST | AdaMAST | 106 | 5/106 | 49/150 | 32.67% | 0 |
| `t1-01-l1-at` | gpt-oss-20B | lite | agentracer_mi_skills | L1-AT | 104 | 31/106 | 75/150 | 50.00% | 4 |
| `t1-01-l1-j` | gpt-oss-20B | lite | llmjudge_mi_skills | L1-J | 100 | 26/106 | 70/150 | 46.67% | 7 |
| `t1-01-l3-1` | gpt-oss-20B | lite | L3 self-experience r0016 + targeted retries | L3 (1) | 150 | — | 64/150 | 42.67% | 0 |
| `t1-01-l3-2` | gpt-oss-20B | lite | L3 generalized r0016 | L3 (2) | 150 | — | 50/150 | 33.33% | 0 |
| `t1-02-base` | gpt-oss-20B | verified | Baseline test | Base | 50 | — | 17/50 | 34.00% | 0 |
| `t1-02-at` | gpt-oss-20B | verified | historical rounds regrade | AT | 33 | 4/33 | 21/50 | 42.00% | 0 |
| `t1-02-judge` | gpt-oss-20B | verified | LLM-as-Judge | Judge | 33 | 4/33 | 21/50 | 42.00% | 0 |
| `t1-02-adamast` | gpt-oss-20B | verified | AdaMAST | AdaMAST | 29 | 6/33 | 23/50 | 46.00% | 4 |
| `t1-02-l1-at` | gpt-oss-20B | verified | 33-case validation reporting rerun | L1-AT | 33 | 6/33 | 23/50 | 46.00% | 0 |
| `t1-02-l1-j` | gpt-oss-20B | verified | generated rounds with embedded testspec validator | L1-J | 33 | 5/33 | 22/50 | 44.00% | 0 |
| `t1-02-l3-1` | gpt-oss-20B | verified | L3 self-experience r0016 + targeted retries | L3 (1) | 50 | — | 21/50 | 42.00% | 1 |
| `t1-02-l3-2` | gpt-oss-20B | verified | L3 generalized r0016 | L3 (2) | 50 | — | 20/50 | 40.00% | 0 |
| `t1-04-base` | Qwen3.6-35B-A3B | lite | Baseline test | Base | 150 | — | 86/150 | 57.33% | 0 |
| `t1-04-at` | Qwen3.6-35B-A3B | lite | AgentTracer | AT | 62 | 15/64 | 101/150 | 67.33% | 2 |
| `t1-04-judge` | Qwen3.6-35B-A3B | lite | LLM-as-Judge | Judge | 64 | 11/64 | 97/150 | 64.67% | 0 |
| `t1-04-l1-at` | Qwen3.6-35B-A3B | lite | L1-AgentTracer | L1-AT | 64 | 19/64 | 105/150 | 70.00% | 0 |
| `t1-04-l1-j` | Qwen3.6-35B-A3B | lite | L1-LLMJudge | L1-J | 64 | 20/64 | 106/150 | 70.67% | 0 |
| `t1-04-l3-1` | Qwen3.6-35B-A3B | lite | L3 self-experience r0016 + targeted retries | L3 (1) | 150 | — | 92/150 | 61.33% | 0 |
| `t1-04-l3-2` | Qwen3.6-35B-A3B | lite | L3 generalized r0016 | L3 (2) | 150 | — | 92/150 | 61.33% | 0 |
| `t1-05-base` | Qwen3.6-35B-A3B | verified | Baseline test | Base | 50 | — | 27/50 | 54.00% | 0 |
| `t1-05-at` | Qwen3.6-35B-A3B | verified | AgentTracer | AT | 23 | 3/23 | 30/50 | 60.00% | 0 |
| `t1-05-judge` | Qwen3.6-35B-A3B | verified | LLM-as-Judge | Judge | 23 | 3/23 | 30/50 | 60.00% | 0 |
| `t1-05-adamast` | Qwen3.6-35B-A3B | verified | AdaMAST | AdaMAST | 23 | 5/23 | 32/50 | 64.00% | 0 |
| `t1-05-l1-at` | Qwen3.6-35B-A3B | verified | qwen36_35b_a3b | L1-AT | 23 | 4/23 | 31/50 | 62.00% | 0 |
| `t1-05-l1-j` | Qwen3.6-35B-A3B | verified | qwen36_35b_a3b | L1-J | 23 | 5/23 | 32/50 | 64.00% | 0 |
| `t1-05-l3-1` | Qwen3.6-35B-A3B | verified | L3 self-experience r0016 + targeted retries | L3 (1) | 50 | — | 30/50 | 60.00% | 0 |
| `t1-05-l3-2` | Qwen3.6-35B-A3B | verified | L3 generalized r0016 | L3 (2) | 50 | — | 28/50 | 56.00% | 0 |
| `t1-07-base` | Qwen3.5-4B | lite | Baseline test | Base | 150 | — | 74/150 | 49.33% | 0 |
| `t1-07-at` | Qwen3.5-4B | lite | AgentTracer | AT | 75 | 6/76 | 80/150 | 53.33% | 1 |
| `t1-07-judge` | Qwen3.5-4B | lite | LLM-as-Judge | Judge | 75 | 4/76 | 78/150 | 52.00% | 1 |
| `t1-07-adamast` | Qwen3.5-4B | lite | AdaMAST | AdaMAST | 75 | 7/76 | 81/150 | 54.00% | 1 |
| `t1-07-l1-at` | Qwen3.5-4B | lite | L1-AgentTracer | L1-AT | 75 | 9/76 | 83/150 | 55.33% | 1 |
| `t1-07-l1-j` | Qwen3.5-4B | lite | L1-LLMJudge | L1-J | 75 | 9/76 | 83/150 | 55.33% | 1 |
| `t1-07-l3-1` | Qwen3.5-4B | lite | L3 self-experience r0016 + targeted retries | L3 (1) | 150 | — | 76/150 | 50.67% | 1 |
| `t1-07-l3-2` | Qwen3.5-4B | lite | L3 generalized r0016 + targeted retries | L3 (2) | 150 | — | 75/150 | 50.00% | 0 |
| `t1-08-base` | Qwen3.5-4B | verified | Baseline test | Base | 50 | — | 22/50 | 44.00% | 0 |
| `t1-08-at` | Qwen3.5-4B | verified | AgentTracer | AT | 28 | 5/28 | 27/50 | 54.00% | 0 |
| `t1-08-judge` | Qwen3.5-4B | verified | LLM-as-Judge | Judge | 28 | 5/28 | 27/50 | 54.00% | 0 |
| `t1-08-adamast` | Qwen3.5-4B | verified | AdaMAST | AdaMAST | 28 | 7/28 | 29/50 | 58.00% | 0 |
| `t1-08-l1-at` | Qwen3.5-4B | verified | L1-AgentTracer (protected final selection) | L1-AT | 28 | 6/28 | 28/50 | 56.00% | 0 |
| `t1-08-l1-j` | Qwen3.5-4B | verified | L1-LLMJudge (protected final selection) | L1-J | 28 | 6/28 | 28/50 | 56.00% | 0 |
| `t1-08-l3-1` | Qwen3.5-4B | verified | L3 self-experience r0016 + targeted retries | L3 (1) | 50 | — | 24/50 | 48.00% | 1 |
| `t1-08-l3-2` | Qwen3.5-4B | verified | L3 generalized r0016 | L3 (2) | 50 | — | 24/50 | 48.00% | 0 |
| `t1-10-base` | Qwen3.5-9B | lite | Baseline test | Base | 150 | — | 60/150 | 40.00% | 0 |
| `t1-10-at` | Qwen3.5-9B | lite | AgentTracer | AT | 90 | 23/90 | 83/150 | 55.33% | 0 |
| `t1-10-judge` | Qwen3.5-9B | lite | LLM-as-Judge | Judge | 90 | 16/90 | 76/150 | 50.67% | 0 |
| `t1-10-adamast` | Qwen3.5-9B | lite | AdaMAST (Oct 9 + Oct 14 retry) | AdaMAST | 75 | 7/90 | 67/150 | 44.67% | 15 |
| `t1-10-l1-at` | Qwen3.5-9B | lite | L1-AgentTracer | L1-AT | 90 | 12/90 | 72/150 | 48.00% | 0 |
| `t1-10-l1-j` | Qwen3.5-9B | lite | L1-LLMJudge | L1-J | 90 | 20/90 | 80/150 | 53.33% | 0 |
| `t1-10-l3-1` | Qwen3.5-9B | lite | L3 self-experience r0016 + targeted retries | L3 (1) | 150 | — | 66/150 | 44.00% | 0 |
| `t1-10-l3-2` | Qwen3.5-9B | lite | L3 generalized r0016 | L3 (2) | 150 | — | 66/150 | 44.00% | 0 |
| `t1-11-base` | Qwen3.5-9B | verified | Baseline test | Base | 50 | — | 16/50 | 32.00% | 0 |
| `t1-11-at` | Qwen3.5-9B | verified | AgentTracer (closed) | AT | 34 | 4/34 | 20/50 | 40.00% | 0 |
| `t1-11-judge` | Qwen3.5-9B | verified | LLM-as-Judge (closed) | Judge | 34 | 4/34 | 20/50 | 40.00% | 0 |
| `t1-11-adamast` | Qwen3.5-9B | verified | AdaMAST | AdaMAST | 34 | 5/34 | 21/50 | 42.00% | 1 |
| `t1-11-l1-at` | Qwen3.5-9B | verified | matrix terminal | L1-AT | 34 | 6/34 | 22/50 | 44.00% | 0 |
| `t1-11-l1-j` | Qwen3.5-9B | verified | L1-LLMJudge (same-patch audit) | L1-J | 34 | 4/34 | 20/50 | 40.00% | 0 |
| `t1-11-l3-1` | Qwen3.5-9B | verified | L3 self-experience r0016 + targeted retries | L3 (1) | 50 | — | 22/50 | 44.00% | 1 |
| `t1-11-l3-2` | Qwen3.5-9B | verified | L3 generalized r0016 | L3 (2) | 50 | — | 20/50 | 40.00% | 0 |

## Table 2. L1 sensitivity to the maximum Act step budget

| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t2-01-agentracer` | gpt-oss-20B | lite | 300 | agentracer | 98 | 26/106 | 70/150 | 46.67% | 8 |
| `t2-02-llmjudge` | gpt-oss-20B | lite | 300 | llmjudge | 97 | 23/106 | 67/150 | 44.67% | 10 |
| `t2-03-agentracer` | gpt-oss-20B | lite | 400 | agentracer | 95 | 20/106 | 64/150 | 42.67% | 11 |
| `t2-04-llmjudge` | gpt-oss-20B | lite | 400 | llmjudge | 96 | 18/106 | 62/150 | 41.33% | 10 |
| `t2-05-agentracer` | gpt-oss-20B | lite | 500 | agentracer | 104 | 31/106 | 75/150 | 50.00% | 4 |
| `t2-06-llmjudge` | gpt-oss-20B | lite | 500 | llmjudge | 100 | 26/106 | 70/150 | 46.67% | 7 |

## Table 3. L1 sensitivity to the number of retrieved skills

| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t3-01-agentracer` | gpt-oss-20B | lite | 1 | agentracer | 106 | 24/106 | 68/150 | 45.33% | 0 |
| `t3-02-llmjudge` | gpt-oss-20B | lite | 1 | llmjudge | 106 | 16/106 | 60/150 | 40.00% | 0 |
| `t3-03-agentracer` | gpt-oss-20B | lite | 3 (reused run) | agentracer | 104 | 31/106 | 75/150 | 50.00% | 4 |
| `t3-04-llmjudge` | gpt-oss-20B | lite | 3 (reused run) | llmjudge | 100 | 26/106 | 70/150 | 46.67% | 7 |
| `t3-05-agentracer` | gpt-oss-20B | lite | 5 | agentracer | 106 | 17/106 | 61/150 | 40.67% | 0 |
| `t3-06-llmjudge` | gpt-oss-20B | lite | 5 | llmjudge | 105 | 23/106 | 67/150 | 44.67% | 2 |
| `t3-07-agentracer` | gpt-oss-20B | lite | 7 | agentracer | 106 | 25/106 | 69/150 | 46.00% | 0 |
| `t3-08-llmjudge` | gpt-oss-20B | lite | 7 | llmjudge | 105 | 21/106 | 65/150 | 43.33% | 1 |

## Table 4. Cumulative resolutions by maximum Act step budget

| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t4-01-baseline` | gpt-oss-20B | lite | 300 | baseline | 87 | — | 39/150 | 26.00% | 63 |
| `t4-01-agentracer` | gpt-oss-20B | lite | 300 | agentracer | 101 | — | 47/150 | 31.33% | 49 |
| `t4-01-llmjudge` | gpt-oss-20B | lite | 300 | llmjudge | 98 | — | 50/150 | 33.33% | 53 |
| `t4-02-baseline` | gpt-oss-20B | lite | 400 | baseline | 82 | — | 31/150 | 20.67% | 68 |
| `t4-02-agentracer` | gpt-oss-20B | lite | 400 | agentracer | 101 | — | 44/150 | 29.33% | 50 |
| `t4-02-llmjudge` | gpt-oss-20B | lite | 400 | llmjudge | 95 | — | 45/150 | 30.00% | 56 |
| `t4-03-baseline` | gpt-oss-20B | lite | 500 | baseline | 79 | — | 34/150 | 22.67% | 71 |
| `t4-03-agentracer` | gpt-oss-20B | lite | 500 | agentracer | 92 | — | 44/150 | 29.33% | 59 |
| `t4-03-llmjudge` | gpt-oss-20B | lite | 500 | llmjudge | 93 | — | 39/150 | 26.00% | 57 |

## Table 5. Cumulative recoveries by skill retrieval setting

| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t5-01-agentracer` | gpt-oss-20B | lite | Top-k = 1 | agentracer | 106 | 24/106 | 68/150 | 45.33% | 0 |
| `t5-01-llmjudge` | gpt-oss-20B | lite | Top-k = 1 | llmjudge | 106 | 16/106 | 60/150 | 40.00% | 0 |
| `t5-02-agentracer` | gpt-oss-20B | lite | Top-k = 3 (reused run) | agentracer | 104 | 31/106 | 75/150 | 50.00% | 4 |
| `t5-02-llmjudge` | gpt-oss-20B | lite | Top-k = 3 (reused run) | llmjudge | 100 | 26/106 | 70/150 | 46.67% | 7 |
| `t5-03-agentracer` | gpt-oss-20B | lite | Top-k = 5 | agentracer | 106 | 17/106 | 61/150 | 40.67% | 0 |
| `t5-03-llmjudge` | gpt-oss-20B | lite | Top-k = 5 | llmjudge | 105 | 23/106 | 67/150 | 44.67% | 2 |
| `t5-04-agentracer` | gpt-oss-20B | lite | Top-k = 7 | agentracer | 106 | 25/106 | 69/150 | 46.00% | 0 |
| `t5-04-llmjudge` | gpt-oss-20B | lite | Top-k = 7 | llmjudge | 105 | 21/106 | 65/150 | 43.33% | 1 |

## Table 6. L1 component ablations and similarity thresholds

| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `t6-01-agentracer` | gpt-oss-20B | lite | Localization feedback only | agentracer | 97 | 17/106 | 61/150 | 40.67% | 9 |
| `t6-01-llmjudge` | gpt-oss-20B | lite | Localization feedback only | llmjudge | 101 | 19/106 | 63/150 | 42.00% | 5 |
| `t6-02-agentracer` | gpt-oss-20B | lite | MI only | agentracer | 103 | 25/106 | 69/150 | 46.00% | 4 |
| `t6-02-llmjudge` | gpt-oss-20B | lite | MI only | llmjudge | 98 | 25/106 | 69/150 | 46.00% | 10 |
| `t6-03-agentracer` | gpt-oss-20B | lite | Skills only | agentracer | 105 | 19/106 | 63/150 | 42.00% | 1 |
| `t6-03-llmjudge` | gpt-oss-20B | lite | Skills only | llmjudge | 96 | 17/106 | 61/150 | 40.67% | 10 |
| `t6-04-agentracer` | gpt-oss-20B | lite | MI + skills (full) | agentracer | 104 | 31/106 | 75/150 | 50.00% | 4 |
| `t6-04-llmjudge` | gpt-oss-20B | lite | MI + skills (full) | llmjudge | 100 | 26/106 | 70/150 | 46.67% | 7 |
| `t6-05-agentracer` | gpt-oss-20B | lite | LLM-only analysis | agentracer | 101 | 19/106 | 63/150 | 42.00% | 6 |
| `t6-05-llmjudge` | gpt-oss-20B | lite | LLM-only analysis | llmjudge | 100 | 22/106 | 66/150 | 44.00% | 7 |
| `t6-06-agentracer` | gpt-oss-20B | lite | Full, similarity threshold 0.20 | agentracer | 101 | 23/106 | 67/150 | 44.67% | 5 |
| `t6-06-llmjudge` | gpt-oss-20B | lite | Full, similarity threshold 0.20 | llmjudge | 98 | 20/106 | 64/150 | 42.67% | 8 |
| `t6-07-agentracer` | gpt-oss-20B | lite | Full, similarity threshold 0.40 | agentracer | 104 | 19/106 | 63/150 | 42.00% | 2 |
| `t6-07-llmjudge` | gpt-oss-20B | lite | Full, similarity threshold 0.40 | llmjudge | 102 | 19/106 | 63/150 | 42.00% | 4 |
