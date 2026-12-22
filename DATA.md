# Data, decisions and verification

## Inputs

The six archive URLs and SHA-256 digests are in [audit/inputs.json](audit/inputs.json). The full command checks existing archives and downloads only missing ones. Alternatively, place the original ZIP files unchanged in `audit/raw/` with the file names below. If a provider changes an archive, obtain the listed version before comparing results. This release supplies no original rows.

| File | Provider and task | Predictor inputs |
| --- | --- | --- |
| tet.zip | [UCI Tetouan](https://archive.ics.uci.edu/dataset/849), zone 1 consumption | Five weather variables and demand in zones 2 and 3 |
| appl.zip | [UCI Appliances](https://archive.ics.uci.edu/dataset/374), appliance use | T1, RH_1 through T9, RH_9 |
| co2.zip | [UCI Occupancy](https://archive.ics.uci.edu/dataset/357), office CO₂ | Temperature, humidity and light. Concatenate the supplied files, sort stably by date and keep the first row per timestamp. |
| air.zip | [UCI Beijing](https://archive.ics.uci.edu/dataset/501), PM2.5 | Aotizhongxin only. PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN and WSPM. |
| elec.zip | [Elec2](https://maxhalford.github.io/files/datasets/electricity.zip), class UP | Lag nswprice, nswdemand, vicprice, vicdemand and transfer by one row. Use current day and period. Drop the first row. |
| bank.zip | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222), subscription | bank-additional-full. Remove duration and the outcome. Define categories on the first half before dummy encoding. |

For the first four tasks include the sine and cosine of local time of day and omit rows missing any required field. Preserve the resulting order. The six usable sample counts in the order above are 52,416, 19,735, 20,560, 31,876, 45,311 and 41,188. The first and last columns of source files can refer to identifiers or labels. Use the explicit column rules in `audit/code/fit.py`.

## Splits and feedback

For n usable rows the zero-based boundaries are `n//2`, `6*n//10`, `7*n//10`. The four consecutive slices are training, regression error tolerance, calibration and replay. For each regression task the 80th percentile of the forest's absolute error on slice two defines the tolerance for all three predictors. Classifiers use 0.5. The four calibration features are the prediction, the root mean square and the maximum absolute standardized input, and distance from the training target mean or from 0.5. They are standardized on the calibration slice, clipped at ±8 and given a constant column. The penalty is 0.01 times the squared norm including the intercept.

Split the final slice into 12 consecutive windows and each window into 16 blocks with numpy.array_split. Each division assigns extra elements to the earliest groups. A generator seeded by [schedule, task index] draws the eligibility indicators at rate 0.85, then a 12 by 16 matrix of Gumbel scores. The task index starts at zero in the order tet, appl, co2, air, elec, bank. Schedules are 4101, 4102 and 4103. Rank within windows. The uniform schedule selects the highest 0, 4, 8, 12 or 16 ranks by score. The stress schedule first subtracts four times the block's forest error rate. It uses archived outcomes and serves only as a diagnostic.

For an update at zero-based block j, use calibration rows and returned eligible rows in blocks j−33 through j−2 inclusive. Score the next four blocks. History carries across windows. A revealed ineligible row contributes zero. An unresolved disagreement can have either error status and may be eligible unless eligibility is known. The cost threshold is 0.8 at an error cost of five. The other threshold is the 20th percentile of baseline calibration scores.

## A trace from the original file

A rebuild creates `analysis/trace_elec.csv` locally. Look up the boosted tree, schedule 4101, window 4, 50% to 75% random return, cost threshold and unknown eligibility. Source row 1 follows the header of electricity.csv. The window covers rows 35,118 through 36,250, with 1,133 predictions. Each current row uses the preceding lag row. The one-based ranks at most 8 and 12 determine the returned blocks.

Sum U_start, U_middle and U_end to obtain −6, −13 and +13. Refitting adds two units on resolved rows and 24 units on unresolved rows. Six new unresolved releases at rows 35153, 35269, 35271, 35274, 35539 and 35543 each cost four units in the worst case. All six predictions were correct. Row 35271 was ineligible. Actual excess loss fell from −13 to −16. The trace is generated only for local verification.

## Paper checks

| Result | Saved file or test |
| --- | --- |
| Splits, fixed and refitted paths | evidence/frozen/audit/results/models.csv and paths.csv.gz |
| Prefix conditions, comparisons and six-task breakdown | reference/quota_exact.csv, design_account.csv, paired_2592.csv and task_table.csv |
| Two-query exclusions | reference/budget.csv and extra_19.csv |
| Tolerance and region comparisons | evidence/frozen/regions/data/cases.csv.gz and reference/scalar_584.csv |
| Sign of the 28 difficult cases | reference/joint_28.csv, certificates.json, arb_all.csv and segments_all.csv |

The case key identifies task, predictor, schedule, final return percentage, window and cutoff. B denotes the cost cutoff and Q the calibration quantile. In joint_28, lower is attained by a feasible point and upper includes conflict bounds. A zero lower bound already rules out strict certification on the outer ellipsoid. The verification only needs the sign. The 128-bit calculations enclose arithmetic starting from stored features, thresholds and coefficients, including the 584 primary comparisons and their 2,336 segments. They do not bound errors in generating the training inputs or in other training runs.
