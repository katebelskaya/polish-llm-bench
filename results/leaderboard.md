**Pipeline run.** Rows marked *(offline)* went through their provider adapters with no network calls and were answered by the heuristic baseline, with token counts estimated (characters / 4) at list prices and simulated latency. `make live` scores the models themselves.

| # | Model | Polish score | QA EM | QA F1 | Summ. ROUGE-L | Summ. chrF | Extraction F1 | Tool-call acc. | $ / item | p50 s | p95 s | Errors |
|---|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | heuristic-baseline | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | 0 | 0.00 | 0.00 | 0 |
| 2 | bielik-11b-v3.2 (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | n/a | 0.66 | 13.99 | 0 |
| 3 | claude-opus-5-5 (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | $0.0080 | 0.62 | 13.99 | 0 |
| 4 | claude-opus-5-5-bedrock (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | n/a | 0.62 | 13.99 | 0 |
| 5 | gemini-3.8-flash (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | $0.0015 | 0.62 | 13.99 | 0 |
| 6 | gpt-6.2-sol (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | $0.0040 | 0.62 | 13.99 | 0 |
| 7 | gpt-6.2-sol-azure (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | n/a | 0.62 | 13.99 | 0 |
| 8 | llama-4-maverick (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | n/a | 0.62 | 13.99 | 0 |
| 9 | mistral-large-3 (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | $0.0009 | 0.62 | 13.99 | 0 |
| 10 | pllum-12b-chat (offline) | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | n/a | 0.66 | 13.99 | 0 |

Items: qa 50, summarization 20, extraction 40, tool calling 60. Polish score = mean of the four primary metrics (QA F1, summarization ROUGE-L, extraction F1, tool-call accuracy). chrF is on a 0-100 scale. 95% bootstrap intervals are in `leaderboard.csv`.
