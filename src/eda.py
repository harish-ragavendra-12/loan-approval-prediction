import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("../data/loan_data.csv")

df.columns = (
    df.columns
      .str.strip()
      .str.lower()
      .str.replace(" ", "_")
)

# ==========================================
# LOAN STATUS DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="loan_status")
plt.title("Loan Status Distribution")

plt.savefig(
    "../visualizations/loan_status_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# CREDIT SCORE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))
sns.histplot(df["credit_score"], bins=30)

plt.title("Credit Score Distribution")

plt.savefig(
    "../visualizations/credit_score_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# LOAN AMOUNT DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))
sns.histplot(df["loan_amount"], bins=30)

plt.title("Loan Amount Distribution")

plt.savefig(
    "../visualizations/loan_amount_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# CORRELATION HEATMAP
# ==========================================

encoded_df = df.copy()

for col in encoded_df.select_dtypes(
    include=["object", "string", "category"]
).columns:

    encoded_df[col] = encoded_df[col].astype("category").cat.codes

plt.figure(figsize=(12, 8))

sns.heatmap(
    encoded_df.corr(),
    cmap="Blues"
)

plt.title("Correlation Heatmap")

plt.savefig(
    "../visualizations/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("EDA charts saved successfully.")