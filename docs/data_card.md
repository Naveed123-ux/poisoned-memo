# Data card: SAML-D

**Source:** Oztas et al. (2023), synthetic anti-money-laundering transactions. Kaggle: `berkanoztas/synthetic-transaction-monitoring-dataset-aml`
**Licence:** CC BY-NC-SA 4.0. The data is not stored in this repo; run `python src/download_data.py`.

## Checked on 22 Dec 2026
| | |
|---|---|
| File | `SAML-D.csv`, 996 MB |
| Rows | 9,504,852 transactions |
| Date range | 2022-10-07 to 2023-08-23 (about 10.5 months) |
| Laundering rate | 0.104% of transactions |
| Unique sending accounts | 292,715 |

## Columns
`Time`, `Date`, `Sender_account`, `Receiver_account`, `Amount`, `Payment_currency`, `Received_currency`, `Sender_bank_location`, `Receiver_bank_location`, `Payment_type`, `Is_laundering`, `Laundering_type`

Payment types: Credit card, Debit card, Cheque, ACH, Cross-border, Cash Withdrawal, Cash Deposit.

## Leakage rules
- **`Laundering_type` must never be used as a feature.** It names the label directly (normal types start with `Normal_`, suspicious types do not).
- Features for an alert may only use transactions **before** that alert.
- Train/test split is by time (earlier months train, later months test), with a gap between them.
- Geography fields may be planted by the generator, so results are reported with and without them.

## No memo field
SAML-D has no free-text memo. Memos are generated separately (`src/memos.py`, to be added) and depend **only on `Payment_type`**, never on the label or laundering type, so the memo cannot leak the answer.
