# Fuel Efficiency of Vessels - EDA Report

## Project Overview
This project explores a vessel dataset cleaning and exploratory data analysis (EDA) workflow to understand the factors related to fuel efficiency, vessel size, operating characteristics, and data quality. The work was carried out using Python, Pandas, Matplotlib, and Seaborn.

## What I Did
1. Loaded the original vessel dataset and reviewed its size and structure.
2. Removed duplicate columns and kept the useful vessel-level variables.
3. Handled missing values and reduced the missing data footprint.
4. Converted selected numeric fields such as dimensions, power, speed, and consumption columns.
5. Flagged outliers using the IQR method.
6. Produced descriptive statistics and distribution checks for the cleaned data.
7. Saved the summary tables and outputs in the `EDA_Output` folder.

## Dataset Summary
- Original dataset size: 43 rows x 350 columns
- Final dataset size: 43 rows x 29 columns
- Original missing values: 12,780
- Missing values handled: 558
- Original duplicate rows: 0
- Removed duplicate columns: 56
- Removed columns count: 321
- Rows removed as duplicates after selection: 0
- Rows flagged as IQR outliers: 52
- Vessel type: mixed fleet with vessel-level records retained in the cleaned output

## Key Findings
- The cleaning step reduced the dataset from 350 columns to 29 final variables while preserving all 43 rows.
- The highest-priority missing fields were `Main Engine Power Output` and `ECO Speed at 83 RPM`, which remained unavailable.
- Several operational variables still show outlier behavior, especially `speed_eco`, `speed_mss`, `m_e_power`, `dwt`, and `design_draft`.
- The strongest numeric transformations were applied to vessel dimensions, power, speed, and consumption fields.
- The final dataset is compact enough for analysis, but still requires careful interpretation because outliers remain present.

## Interpretation
The analysis shows that the raw vessel dataset contained a very large amount of redundant and incomplete information. After cleaning, the dataset became much narrower and more usable, with 43 vessel rows and 29 final variables. Because several operational metrics still contain outliers, median-based summaries and careful feature checks are more reliable than simple averages.

## Outputs Generated
- Missing values summary
- Outlier summary using IQR
- Final cleaned variable list
- Numeric conversion summary
- Cleaning report
- Skewness and kurtosis table
- Histogram and boxplot visualizations for numeric variables
- Excel summary files saved in `notebooks/member1_omesha/EDA_Output`

## Conclusion
This cleaning and EDA workflow produced a structured vessel dataset with 43 rows and 29 usable variables from a much larger raw table. The main takeaway is that the original dataset had extensive redundancy and missingness, but the cleaned result is now suitable for analysis, provided the remaining outliers and unavailable fields are handled carefully.
