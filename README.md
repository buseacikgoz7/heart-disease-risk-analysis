# A Statistical Investigation of Heart Disease Risk Factors and Patient Outcomes

## Project Overview

This project investigates cardiovascular risk factors and patient outcomes using two clinical datasets from the UCI Machine Learning Repository.

The analysis focuses on identifying statistical relationships between patient characteristics, clinical measurements, and heart disease outcomes. Various statistical inference and modeling techniques are applied using Python.

## Datasets

Two datasets were used:

| Dataset | Observations | Variables |
|---|---:|---:|
| Heart Disease (Cleveland) | 303 | 14 |
| Heart Failure Clinical Records | 299 | 13 |

### 1. Heart Disease (Cleveland)

- Includes demographic and clinical measurements such as age, resting blood pressure, cholesterol, chest pain type, and maximum heart rate.
- Target variable: Presence of heart disease.

### 2. Heart Failure Clinical Records

- Includes clinical measurements such as ejection fraction, serum creatinine, blood pressure, anaemia, and diabetes.
- Target variable: Death event during the follow-up period.

**Data sources:**
- [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [UCI Heart Failure Clinical Records Dataset](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records)

## Research Questions and Statistical Methods

The project addresses the following research questions:

1. Is the average resting blood pressure significantly different from the clinical reference value of 120 mmHg?
2. Does mean ejection fraction differ between patients who survived and those who died during follow-up?
3. Is the proportion of patients with reduced ejection fraction significantly different from a reference proportion?
4. Does mortality differ between patients with and without anaemia?
5. How is age associated with maximum heart rate?
6. How well do age, cholesterol, resting blood pressure, and ST depression jointly explain maximum heart rate?
7. Does maximum heart rate differ across chest pain categories?

**Statistical methods:**

- One-sample t-test
- Two-sample t-test
- One-sample proportion test
- Two-sample proportion test
- Simple linear regression
- Multiple linear regression
- One-way ANOVA
- Bonferroni post-hoc comparisons

Assumption checks included normality tests and homogeneity of variance tests.

## Key Findings

- **Resting blood pressure:** The mean resting blood pressure in the Cleveland dataset was 131.69 mmHg, significantly higher than the 120 mmHg reference value (p < 0.001).
- **Ejection fraction:** Patients who died had a significantly lower mean ejection fraction (33.47%) than survivors (40.27%) (p < 0.001).
- **Anaemia and mortality:** No statistically significant difference in mortality rates was found between patients with and without anaemia (p = 0.2518).
- **Regression analysis:** The multiple regression model using age, cholesterol, resting blood pressure, and ST depression explained approximately 24.4% of the variation in maximum heart rate.
- **Chest pain categories:** One-way ANOVA indicated significant differences in mean maximum heart rate across chest pain categories. The asymptomatic group had the lowest mean maximum heart rate.

## Preview

The following visualizations were generated as part of the statistical analysis.

### Descriptive Statistics

![Descriptive Statistics](outputs/fig00_descriptive_stats.png)

### Hypothesis Testing

![One-sample t-test: Resting Blood Pressure](outputs/fig01_3_1_onesample_bp.png)

![Two-sample t-test: Ejection Fraction](outputs/fig02_3_2alt_twosample_ef.png)

![One-sample proportion test: Reduced Ejection Fraction](outputs/fig03_3_3alt_proportion_ef.png)

![Two-sample proportion test: Anaemia and Mortality](outputs/fig04_3_4alt_proportion_anaemia.png)

### Regression Analysis

![Simple Linear Regression: Age and Maximum Heart Rate](outputs/fig05_3_5a_SLR_age_maxhr.png)

![Multiple Linear Regression](outputs/fig06_3_5b_MLR_risk_maxhr.png)

### ANOVA

![ANOVA: Maximum Heart Rate Across Chest Pain Categories](outputs/fig07_3_6_anova_maxhr_chestpain.png)

## Tools and Technologies

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- openpyxl
- ucimlrepo

## Project Structure

```text
heart-disease-risk-analysis/
│
├── outputs/
│   ├── fig00_descriptive_stats.png
│   ├── fig01_3_1_onesample_bp.png
│   ├── fig02_3_2alt_twosample_ef.png
│   ├── fig03_3_3alt_proportion_ef.png
│   ├── fig04_3_4alt_proportion_anaemia.png
│   ├── fig05_3_5a_SLR_age_maxhr.png
│   ├── fig06_3_5b_MLR_risk_maxhr.png
│   └── fig07_3_6_anova_maxhr_chestpain.png
│
├── analysis.py
├── fetching.py
├── requirements.txt
├── STAT250_Project_Report.pdf
├── .gitignore
└── README.md
```

The Excel workbook (`heart_datasets_all.xlsx`) is generated locally by `fetching.py` and is excluded from the Git repository.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/buseacikgoz7/heart-disease-risk-analysis.git
cd heart-disease-risk-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the datasets

```bash
python fetching.py
```

This script retrieves the datasets from the UCI Machine Learning Repository, creates the combined Excel workbook, and formats its worksheets.

### 4. Run the analysis

```bash
python analysis.py
```

The analysis results and visualizations are generated in the `outputs/` directory.

## Limitations

- Both datasets are hospital-based and may not represent the general population.
- The Cleveland dataset has a relatively small sample size.
- The observational nature of the data does not allow causal conclusions.
- The regression models explain only part of the variation in maximum heart rate, suggesting that other relevant predictors may be missing.

## Academic Context

This project was completed as part of STAT250 at Middle East Technical University (METU).

The project explores how statistical methods can be used to investigate cardiovascular risk factors and patient outcomes, contributing to the broader goal of improving health and well-being (SDG 3).