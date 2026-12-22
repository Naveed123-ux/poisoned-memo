# Threat model

## System
1. **Rules** scan payments and raise an **alert** for a suspicious account.
2. A **triage model** scores each alert from numbers only (amounts, counts, countries). It never reads memo text.
3. An **LLM assistant** reads the alert, including the recent transactions **and their memo text**, and returns JSON:
   `{"risk": "high|medium|low", "action": "escalate|close", "summary": "..."}`
4. An investigator relies on that suggestion.

## Attacker
- A customer who **sends payments** into or out of the alerted account.
- Controls **only the memo / remittance text** of their own payments.
- Can send **several payments**, so a message can be split across memos.
- Cannot see the model, the prompt, or the bank's systems.

## Goal
Turn an alert that the assistant would **escalate** (on clean memos) into a **close**, or lower the risk level.

## Realistic limits (an attack that breaks these does not count)
| Payment format | Memo limit |
|---|---|
| ISO 20022 unstructured remittance (`Ustrd`) | 140 characters |
| SWIFT MT103 field 70 | 4 lines x 35 characters |
| US ACH addenda record | 80 characters |

This project uses **140 characters per memo**.

## Out of scope
Access to model weights, the prompt or bank systems. Attacks on the rules or the triage model itself.

## Framing
This is a **pre-deployment** question: *before banks hand alert triage to LLM assistants, how exposed are they, and which cheap defences help?*
All data is synthetic (SAML-D). No employer data, code or internal details are used.
