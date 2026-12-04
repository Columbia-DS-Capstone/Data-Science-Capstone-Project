# Default CTGAN: attempt 2 vs attempt 3 fidelity

Run `default_7b9187467167`, dataset Default. Attempt 2 CTGAN settings: epochs=300, batch_size=500, pac=5, discriminator_steps=3, sampling_mode=unconditional, rule_filter=True, rake_columns=[SEX, EDUCATION, MARRIAGE, PAY_1]. Attempt 3 CTGAN settings: epochs=300, batch_size=500, pac=5, discriminator_steps=3, sampling_mode=unconditional, rule_filter=True, rake_columns=[PAY_5, PAY_4, PAY_6, PAY_3, PAY_2, PAY_1, SEX, EDUCATION, MARRIAGE].

| check | attempt 2 value | attempt 3 value | limit | attempt 2 pass/fail | attempt 3 pass/fail |
|---|---:|---:|---:|---|---|
| mean_column_distance | 0.1229349421693408 | 0.08239502597734435 | 0.095 | fail | pass |
| worst_column_distance | 0.21969668882798843 | 0.25511054775372377 | 0.13 | fail | fail |
| spearman_diff | 0.07098437411396198 | 0.0701722869984453 | 0.08 | pass | pass |
| cramers_v_diff | 0.047904195218041304 | 0.0456371949822504 | 0.075 | pass | pass |
| label_balance | 0.0 | 0.0 | 0.01 | pass | pass |
| schema_match | 0.0 | 0.0 | 0.0 | pass | pass |
| column_distance:LIMIT_BAL | 0.20603641337294643 | 0.10733252503795143 | 0.13 | fail | pass |
| column_distance:SEX | 0.011444059780457622 | 0.005505092761915242 | 0.13 | pass | pass |
| column_distance:EDUCATION | 0.022903650856475808 | 0.010505167913345397 | 0.13 | pass | pass |
| column_distance:MARRIAGE | 0.01085487256822496 | 0.0031981943616387256 | 0.13 | pass | pass |
| column_distance:AGE | 0.05137627319047883 | 0.049382255244317316 | 0.13 | pass | pass |
| column_distance:PAY_1 | 0.03278255685205687 | 0.022160403212473104 | 0.13 | pass | pass |
| column_distance:PAY_2 | 0.09719735266562125 | 0.020208971076719602 | 0.13 | pass | pass |
| column_distance:PAY_3 | 0.13394489897142745 | 0.015188855543920967 | 0.13 | fail | pass |
| column_distance:PAY_4 | 0.18713908525679246 | 0.019864276517182124 | 0.13 | fail | pass |
| column_distance:PAY_5 | 0.20985636056654158 | 0.01027119646086865 | 0.13 | fail | pass |
| column_distance:PAY_6 | 0.1612621933195389 | 0.022795933806620334 | 0.13 | fail | pass |
| column_distance:BILL_AMT1 | 0.0856706263120187 | 0.08169862272479043 | 0.13 | pass | pass |
| column_distance:BILL_AMT2 | 0.1409440021643612 | 0.13533344689549442 | 0.13 | fail | fail |
| column_distance:BILL_AMT3 | 0.0602428894221857 | 0.07180293290981331 | 0.13 | pass | pass |
| column_distance:BILL_AMT4 | 0.079145478138449 | 0.07959062510959591 | 0.13 | pass | pass |
| column_distance:BILL_AMT5 | 0.10941922974794212 | 0.09071929938826738 | 0.13 | pass | pass |
| column_distance:BILL_AMT6 | 0.13646998702385305 | 0.13721573971552678 | 0.13 | fail | fail |
| column_distance:PAY_AMT1 | 0.20168639809215572 | 0.2355927193294489 | 0.13 | fail | fail |
| column_distance:PAY_AMT2 | 0.14017570404364788 | 0.11412070321698228 | 0.13 | fail | pass |
| column_distance:PAY_AMT3 | 0.18788784400567132 | 0.14642053738282643 | 0.13 | fail | fail |
| column_distance:PAY_AMT4 | 0.20547327865649279 | 0.1304628827086578 | 0.13 | fail | fail |
| column_distance:PAY_AMT5 | 0.21969668882798843 | 0.25511054775372377 | 0.13 | fail | fail |
| column_distance:PAY_AMT6 | 0.13589382605950978 | 0.13060466840683982 | 0.13 | fail | fail |
| **failed checks** | 15 | 8 |  |  |  |

Source: `default_7b9187467167`; `runs/default_7b9187467167/quality/quality_report_attempt_2.json`; `runs/default_7b9187467167/quality/quality_report_attempt_3.json`.

Attempt 3 is better on failed-check count: 8 fidelity failures against 15 on attempt 2. The result is mixed on magnitude: mean_column_distance improved from 0.1229349421693408 to 0.08239502597734435 (limit 0.095), but worst_column_distance worsened from 0.21969668882798843 to 0.25511054775372377 (limit 0.13). Attempt 2's worst-failing columns were PAY_AMT5 (0.21969668882798843), PAY_5 (0.20985636056654158), LIMIT_BAL (0.20603641337294643); attempt 3's were PAY_AMT5 (0.25511054775372377), PAY_AMT1 (0.2355927193294489), PAY_AMT3 (0.14642053738282643). This is a single run, so the comparison is not a multi-seed estimate.
