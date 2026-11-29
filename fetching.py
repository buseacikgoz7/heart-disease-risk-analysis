from ucimlrepo import fetch_ucirepo
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# ── 1. Fetch all datasets ─────────────────────────────────────────────────────
print("Fetching datasets...")

heart_disease = fetch_ucirepo(id=45)
heart_failure = fetch_ucirepo(id=519)

# ── 2. Build dataframes ───────────────────────────────────────────────────────

# --- Dataset 1: Heart Disease (Cleveland) ------------------------------------
df1 = pd.concat([heart_disease.data.features, heart_disease.data.targets], axis=1)
df1.columns = [
    "age", "sex", "chest_pain_type", "resting_blood_pressure",
    "cholesterol", "fasting_blood_sugar", "resting_ecg",
    "max_heart_rate", "exercise_induced_angina", "st_depression",
    "st_slope", "num_major_vessels", "thalassemia", "target"
]

# --- Dataset 2: Heart Failure Clinical Records --------------------------------
df2 = pd.concat([heart_failure.data.features, heart_failure.data.targets], axis=1)
df2.columns = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time",
    "death_event"
]

# ── 3. Variable description tables ───────────────────────────────────────────

info1 = pd.DataFrame({
    "Variable": df1.columns,
    "Type": [
        "Discrete","Categorical","Categorical","Continuous",
        "Continuous","Categorical","Categorical","Continuous",
        "Categorical","Continuous","Categorical","Discrete",
        "Categorical","Categorical"
    ],
    "Description": [
        "Age in years",
        "1=male, 0=female",
        "1=typical angina, 2=atypical, 3=non-anginal, 4=asymptomatic",
        "Resting blood pressure (mm Hg)",
        "Serum cholesterol (mg/dl)",
        "Fasting blood sugar >120 mg/dl (1=true, 0=false)",
        "0=normal, 1=ST-T abnormality, 2=left ventricular hypertrophy",
        "Maximum heart rate achieved",
        "Exercise induced angina (1=yes, 0=no)",
        "ST depression induced by exercise relative to rest",
        "Slope of peak exercise ST segment (1=up, 2=flat, 3=down)",
        "Number of major vessels colored by fluoroscopy (0-3)",
        "3=normal, 6=fixed defect, 7=reversable defect",
        "0=no disease, 1-4=presence of disease"
    ]
})

info2 = pd.DataFrame({
    "Variable": df2.columns,
    "Type": [
        "Discrete","Categorical","Continuous","Categorical",
        "Continuous","Categorical","Continuous",
        "Continuous","Continuous","Categorical","Categorical","Continuous",
        "Categorical"
    ],
    "Description": [
        "Age in years",
        "Decrease of red blood cells (1=yes, 0=no)",
        "Level of CPK enzyme in blood (mcg/L)",
        "Whether the patient has diabetes (1=yes, 0=no)",
        "Percentage of blood leaving the heart each contraction",
        "Patient has hypertension (1=yes, 0=no)",
        "Platelets in the blood (kiloplatelets/mL)",
        "Level of creatinine in blood (mg/dL)",
        "Level of sodium in blood (mEq/L)",
        "1=male, 0=female",
        "Whether the patient smokes (1=yes, 0=no)",
        "Follow-up period (days)",
        "Whether the patient died during follow-up (1=yes, 0=no)"
    ]
})

# ── 4. Combined summary ───────────────────────────────────────────────────────
summary = pd.DataFrame({
    "Dataset": [
        "Heart Disease (Cleveland)",
        "Heart Failure Clinical Records",
    ],
    "UCI ID": [45, 519],
    "Observations": [len(df1), len(df2)],
    "Variables": [len(df1.columns), len(df2.columns)],
    "Continuous Variables": [
        "age, resting_bp, cholesterol, max_heart_rate, st_depression",
        "age, creatinine_phosphokinase, ejection_fraction, platelets, serum_creatinine, serum_sodium, time",
    ],
    "Target Variable": [
        "target (0=no disease, 1-4=disease)",
        "death_event (0=survived, 1=died)",
    ]
})

# ── 5. Write all sheets to Excel ──────────────────────────────────────────────
output_file = "heart_datasets_all.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    summary.to_excel(writer,  sheet_name="Summary",              index=False)
    df1.to_excel(writer,      sheet_name="1_HeartDisease_Raw",   index=False)
    info1.to_excel(writer,    sheet_name="1_HeartDisease_Info",  index=False)
    df2.to_excel(writer,      sheet_name="2_HeartFailure_Raw",   index=False)
    info2.to_excel(writer,    sheet_name="2_HeartFailure_Info",  index=False)

# ── 6. Style all sheets ───────────────────────────────────────────────────────

COLORS = {
    "Summary":             "1F4E79",
    "1_HeartDisease_Raw":  "C00000",
    "1_HeartDisease_Info": "C00000",
    "2_HeartFailure_Raw":  "375623",
    "2_HeartFailure_Info": "375623",
}

wb = load_workbook(output_file)

for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]
    color = COLORS.get(sheet_name, "1F4E79")

    for cell in ws[1]:
        if cell.value:
            cell.font      = Font(bold=True, color="FFFFFF", name="Arial", size=11)
            cell.fill      = PatternFill("solid", start_color=color)
            cell.alignment = Alignment(horizontal="center", wrap_text=True)

    # Zebra striping for data rows
    light_color = "F2F2F2"
    for i, row in enumerate(ws.iter_rows(min_row=2), start=2):
        if i % 2 == 0:
            for cell in row:
                if not cell.fill or cell.fill.fgColor.rgb == "00000000":
                    cell.fill = PatternFill("solid", start_color=light_color)

    # Auto column width
    for col in ws.columns:
        max_len = max((len(str(c.value)) for c in col if c.value), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 55)

    ws.freeze_panes = "A2"

wb.save(output_file)

print(f"\nSaved: {output_file}")
print(f"   Dataset 1 — Heart Disease (Cleveland) : {len(df1)} rows, {len(df1.columns)} cols")
print(f"   Dataset 2 — Heart Failure Records     : {len(df2)} rows, {len(df2.columns)} cols")
print(f"\n   Sheets: Summary | 2x Raw Data | 2x Variable Info")
