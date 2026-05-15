# ─────────────────────────────────────────────
#  generate_dummy_data.py
#  Run: python generate_dummy_data.py
#  Creates: dataset/data.csv  (1000 rows)
# ─────────────────────────────────────────────

import os
import numpy as np
import pandas as pd

np.random.seed(42)
N = 1000

# Helper
def rand_int(lo, hi, size):   return np.random.randint(lo, hi + 1, size)
def rand_float(lo, hi, size): return np.round(np.random.uniform(lo, hi, size), 2)

# Academic performance — graduates tend to do better
target_raw  = np.random.choice(["Graduate", "Dropout", "Enrolled"],
                                size=N, p=[0.50, 0.32, 0.18])
is_graduate = (target_raw == "Graduate").astype(int)

approved_1  = np.where(is_graduate, rand_int(4, 8, N),  rand_int(0, 4, N))
enrolled_1  = approved_1 + rand_int(0, 2, N)
grade_1     = np.where(is_graduate, rand_float(11, 18, N), rand_float(6, 13, N))
evals_1     = enrolled_1 + rand_int(0, 2, N)

approved_2  = np.where(is_graduate, rand_int(4, 8, N),  rand_int(0, 4, N))
enrolled_2  = approved_2 + rand_int(0, 2, N)
grade_2     = np.where(is_graduate, rand_float(11, 18, N), rand_float(6, 13, N))
evals_2     = enrolled_2 + rand_int(0, 2, N)

df = pd.DataFrame({
    "Marital status"                              : rand_int(1, 6, N),
    "Application mode"                            : rand_int(1, 17, N),
    "Application order"                           : rand_int(0, 9, N),
    "Course"                                      : rand_int(33, 9991, N),
    "Daytime/evening attendance"                  : rand_int(0, 1, N),
    "Previous qualification"                      : rand_int(1, 17, N),
    "Previous qualification (grade)"              : rand_float(95, 190, N),
    "Nacionality"                                 : rand_int(1, 21, N),
    "Mother's qualification"                      : rand_int(1, 34, N),
    "Father's qualification"                      : rand_int(1, 34, N),
    "Mother's occupation"                         : rand_int(0, 9, N),
    "Father's occupation"                         : rand_int(0, 9, N),
    "Admission grade"                             : rand_float(95, 190, N),
    "Displaced"                                   : rand_int(0, 1, N),
    "Educational special needs"                   : rand_int(0, 1, N),
    "Debtor"                                      : np.where(is_graduate,
                                                       rand_int(0, 0, N),
                                                       rand_int(0, 1, N)),
    "Tuition fees up to date"                     : np.where(is_graduate,
                                                       rand_int(1, 1, N),
                                                       rand_int(0, 1, N)),
    "Gender"                                      : rand_int(0, 1, N),
    "Scholarship holder"                          : rand_int(0, 1, N),
    "Age at enrollment"                           : rand_int(17, 50, N),
    "International"                               : rand_int(0, 1, N),
    "Curricular units 1st sem (credited)"         : rand_int(0, 6, N),
    "Curricular units 1st sem (enrolled)"         : enrolled_1,
    "Curricular units 1st sem (evaluations)"      : evals_1,
    "Curricular units 1st sem (approved)"         : approved_1,
    "Curricular units 1st sem (grade)"            : grade_1,
    "Curricular units 1st sem (without evaluations)": rand_int(0, 2, N),
    "Curricular units 2nd sem (credited)"         : rand_int(0, 6, N),
    "Curricular units 2nd sem (enrolled)"         : enrolled_2,
    "Curricular units 2nd sem (evaluations)"      : evals_2,
    "Curricular units 2nd sem (approved)"         : approved_2,
    "Curricular units 2nd sem (grade)"            : grade_2,
    "Curricular units 2nd sem (without evaluations)": rand_int(0, 2, N),
    "Unemployment rate"                           : rand_float(7, 16, N),
    "Inflation rate"                              : rand_float(-1, 4, N),
    "GDP"                                         : rand_float(-4, 4, N),
    "Target"                                      : target_raw,
})

os.makedirs("dataset", exist_ok=True)
df.to_csv("dataset/data.csv", sep=";", index=False)
print(f"✅  Dummy data saved to dataset/data.csv  ({N} rows, {df.shape[1]} columns)")
print(df["Target"].value_counts().to_string())
