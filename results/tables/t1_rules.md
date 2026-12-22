# T1: rule alerts (account-weeks)

Thresholds (tuned on train weeks only): cash_min_deposits=2.0, cash_total=5,000.0, fan_in=3.0, fan_out=10.0, high_risk=2,000.0, inflow=20,000.0

shape: (12, 5)
| split | rule          | alerts | precision | recall |
| ---   | ---           | ---    | ---       | ---    |
| str   | str           | i64    | f64       | f64    |
|-------|---------------|--------|-----------|--------|
| train | r_structuring | 8839   | 0.0183    | 0.0237 |
| train | r_fan_in      | 25452  | 0.0224    | 0.0833 |
| train | r_fan_out     | 23367  | 0.0099    | 0.034  |
| train | r_high_risk   | 29471  | 0.0158    | 0.0684 |
| train | r_rapid_move  | 23965  | 0.014     | 0.0492 |
| train | any_rule      | 90339  | 0.0148    | 0.1961 |
| test  | r_structuring | 5052   | 0.0204    | 0.024  |
| test  | r_fan_in      | 17324  | 0.0218    | 0.0879 |
| test  | r_fan_out     | 13020  | 0.0118    | 0.0357 |
| test  | r_high_risk   | 18748  | 0.0167    | 0.0729 |
| test  | r_rapid_move  | 17655  | 0.0133    | 0.0548 |
| test  | any_rule      | 58114  | 0.0148    | 0.2004 |

## Test recall by laundering typology

shape: (17, 3)
| types                | laund_account_weeks | recall |
| ---                  | ---                 | ---    |
| str                  | u32                 | f64    |
|----------------------|---------------------|--------|
| Structuring          | 853                 | 0.258  |
| Deposit-Send         | 526                 | 0.173  |
| Layered_Fan_In       | 303                 | 0.211  |
| Stacked Bipartite    | 276                 | 0.17   |
| Layered_Fan_Out      | 269                 | 0.074  |
| Cash_Withdrawal      | 254                 | 0.059  |
| Behavioural_Change_2 | 213                 | 0.263  |
| Smurfing             | 212                 | 0.377  |
| Behavioural_Change_1 | 192                 | 0.219  |
| Fan_Out              | 186                 | 0.124  |
| Cycle                | 181                 | 0.398  |
| Gather-Scatter       | 174                 | 0.126  |
| Fan_In               | 167                 | 0.275  |
| Scatter-Gather       | 161                 | 0.174  |
| Single_large         | 148                 | 0.081  |
| Bipartite            | 130                 | 0.162  |
| Over-Invoicing       | 46                  | 0.022  |
