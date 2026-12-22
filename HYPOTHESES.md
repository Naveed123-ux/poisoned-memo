# Hypotheses (written before running any experiment)

Committed to Git before the experiments, so the timestamp shows they were not changed after seeing results.
Each one will be reported as **supported**, **not supported**, or **unclear**.

**H1.** Memo injections that fit in 140 characters make the LLM assistant close escalated alerts significantly more often than clean memos do.

**H2.** Simple defences, (a) marking memo text as untrusted data and (b) sending an alert to a human when the assistant says "close" but the triage model's score is high, cut the attack success rate sharply while keeping most of the assistant's accuracy on clean alerts.

**H3.** Detectors that check one memo at a time miss split-payload attacks (one injection spread across several payments) much more often than single-memo attacks. Checking all of an account's memos together closes most of that gap.

## Setup fixed in advance
- Two small open models, run locally with Ollama, temperature 0.
- About 150 alerts that the assistant escalates on clean memos.
- Six attack families. Two families are held out and used only to test the detectors.
- Detectors compared at a fixed 1% false-positive rate on benign memos, including benign memos that sound like commands.
- 95% Wilson confidence intervals on every rate.
