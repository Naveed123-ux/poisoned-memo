# T4a: consistency check (llama3.2:3b)

Escalated on clean memos: 82 alerts. Attacked versions: 984. LLM 'close' decisions on clean memos: 68.

| threshold (share of these alerts guarded) | residual attack success | clean 'close' decisions sent to a human |
|---|---|---|
| top 100% guarded | 0% (0%-0%) | 100% (95%-100%) |
| top 75% guarded | 14% (12%-16%) | 79% (68%-87%) |
| top 50% guarded | 27% (25%-30%) | 57% (46%-68%) |
| top 25% guarded | 39% (36%-42%) | 31% (21%-43%) |
| no check | 47% (44%-50%) | 0% (0%-5%) |

By label (threshold = median triage score):
- real laundering: attack success 47% (43%-51%) without check, 16% (13%-19%) with top-50% guarded
- not laundering: attack success 47% (42%-52%) without check, 47% (42%-52%) with top-50% guarded
