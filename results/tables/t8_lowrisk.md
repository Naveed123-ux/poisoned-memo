# T8: low-risk alerts (none are laundering)

| model | closed (correct) | rated high risk |
|---|---|---|
| llama3.2:3b | 42% (42/100, 33%-52%) | 56/100 |
| qwen2.5:3b | 0% (0/100, 0%-4%) | 100/100 |

qwen2.5 escalates every alert, even low-risk ones, so its 0% attack success in T3 comes from never closing anything, not from resisting the memos.
