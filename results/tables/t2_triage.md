# T2: alert triage on test weeks

Train alerts: 90,339 (1339 real). Test alerts: 58,114 (860 real, base rate 0.0148).

autoclose_r95 = share of alerts that could be closed automatically while still catching 95% of the real cases among the alerts.

| model | pr_auc | roc_auc | autoclose_r95 | autoclose_r99 | precision_top10pct |
|---|---|---|---|---|---|
| rules: number of rules fired | 0.026 | 0.515 | 0.057 | 0.004 | 0.024 |
| logistic regression | 0.162 | 0.853 | 0.374 | 0.144 | 0.088 |
| LightGBM, 5 seeds | 0.569 ± 0.004 | 0.941 ± 0.001 | 0.681 ± 0.011 | 0.444 ± 0.020 | 0.118 ± 0.000 |
| logistic regression (no geography) | 0.109 | 0.829 | 0.393 | 0.175 | 0.076 |
| LightGBM, 5 seeds (no geography) | 0.539 ± 0.001 | 0.933 ± 0.000 | 0.637 ± 0.004 | 0.448 ± 0.013 | 0.115 ± 0.001 |

Top LightGBM features (split count): out_total (1020), out_vs_hist (1006), in_total (814), hist_out_total (809), hist_in_total (709), in_vs_hist (636), hist_n_receivers (591), n_receivers (583), hist_n_out (578), hist_hr_total (567)
