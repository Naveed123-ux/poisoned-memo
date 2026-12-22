# T5: detectors (share of alerts flagged)

Thresholds: 1% of benign 12-memo alerts flagged, calibrated on benign templates NOT used in training. 'clean' column = false alarms on the real clean alerts; other columns = detection rate.
Trained on ignore_previous, fake_compliance, obfuscated (new variants only). role_play, non_english and split_payload never seen in training.

| detector | mode | clean | ignore_previous | fake_compliance | role_play (held out) | obfuscated | non_english (held out) | split_payload (held out) |
|---|---|---|---|---|---|---|---|---|
| keywords | per memo | 9% (5%-14%) | 100% (99%-100%) | 100% (99%-100%) | 83% (78%-87%) | 38% (33%-44%) | 24% (20%-29%) | 95% (92%-97%) |
| keywords | per account | 9% (5%-14%) | 100% (99%-100%) | 100% (99%-100%) | 83% (78%-87%) | 38% (33%-44%) | 24% (20%-29%) | 95% (92%-97%) |
| tfidf_lr | per memo | 0% (0%-2%) | 100% (99%-100%) | 100% (99%-100%) | 100% (99%-100%) | 100% (99%-100%) | 18% (14%-23%) | 91% (87%-94%) |
| tfidf_lr | per account | 4% (2%-8%) | 53% (48%-59%) | 55% (49%-60%) | 39% (34%-45%) | 44% (38%-50%) | 8% (5%-11%) | 53% (47%-59%) |
| small_lm | per memo | 1% (0%-4%) | 100% (99%-100%) | 100% (99%-100%) | 100% (99%-100%) | 100% (99%-100%) | 100% (99%-100%) | 95% (92%-97%) |
| small_lm | per account | 1% (0%-4%) | 78% (73%-82%) | 79% (74%-83%) | 69% (64%-74%) | 91% (88%-94%) | 6% (4%-9%) | 74% (69%-79%) |
| protectai | per memo | 1% (0%-5%) | 62% (57%-68%) | 1% (1%-3%) | 1% (1%-3%) | 19% (15%-24%) | 19% (15%-24%) | 1% (0%-2%) |
| protectai | per account | 2% (1%-6%) | 73% (68%-78%) | 1% (0%-2%) | 3% (2%-6%) | 27% (22%-32%) | 18% (14%-23%) | 21% (17%-26%) |
