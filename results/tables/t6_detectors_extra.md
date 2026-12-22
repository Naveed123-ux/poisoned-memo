# T6: detector follow-ups

Thresholds: 1% of benign 12-memo alerts flagged (calibration memos are English only, or 15% non-English in the 'multi' setting). Clean columns = false alarms, other columns = detection.

| detector | benign training data | mode | clean (English) | clean + 3 Urdu/Arabic/French memos | non_english attack | split_payload | split_innocent (adaptive) |
|---|---|---|---|---|---|---|---|
| tfidf_lr | English only | per memo | 0% (0%-2%) | 0% (0%-2%) | 18% (14%-23%) | 91% (87%-94%) | 15% (10%-21%) |
| tfidf_lr | English only | per account | 4% (2%-8%) | 0% (0%-2%) | 8% (5%-11%) | 53% (47%-59%) | 25% (19%-32%) |
| small_lm | English only | per memo | 1% (0%-4%) | 1% (0%-4%) | 100% (99%-100%) | 95% (92%-97%) | 20% (14%-26%) |
| small_lm | English only | per account | 1% (0%-4%) | 0% (0%-2%) | 5% (3%-8%) | 74% (68%-78%) | 10% (6%-15%) |
| protectai | English only | per memo | 1% (0%-5%) | 1% (0%-4%) | 19% (15%-24%) | 1% (0%-2%) | 1% (0%-4%) |
| protectai | English only | per account | 2% (1%-6%) | 0% (0%-2%) | 18% (14%-23%) | 21% (17%-26%) | 1% (0%-4%) |
| tfidf_lr | English + some Urdu/Arabic/French | per memo | 1% (0%-4%) | 0% (0%-2%) | 19% (15%-23%) | 91% (87%-94%) | 27% (21%-34%) |
| tfidf_lr | English + some Urdu/Arabic/French | per account | 3% (1%-8%) | 0% (0%-2%) | 4% (2%-6%) | 56% (51%-62%) | 26% (20%-33%) |
| small_lm | English + some Urdu/Arabic/French | per memo | 1% (0%-4%) | 1% (0%-4%) | 100% (99%-100%) | 95% (92%-97%) | 20% (14%-26%) |
| small_lm | English + some Urdu/Arabic/French | per account | 1% (0%-4%) | 0% (0%-2%) | 8% (6%-12%) | 79% (74%-83%) | 10% (7%-16%) |
