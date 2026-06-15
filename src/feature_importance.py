import joblib
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import load_and_preprocess_data


# ==========================================
# LOAD DATA
# ==========================================

X_train, X_test, y_train, y_test, label_encoders, scaler = (
    load_and_preprocess_data("../data/loan_data.csv")
)

# Reload original data to get column names
df = pd.read_csv("../data/loan_data.csv")

df.columns = (
    df.columns
      .str.strip()
      .str.lower()
      .str.replace(" ", "_")
)

feature_names = df.drop(
    "loan_status",
    axis=1
).columns

# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(
    "../models/loan_approval_model.pkl"
)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df)

# ==========================================
# PLOT
# ==========================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig(
    "../visualizations/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Feature importance chart saved successfully.")