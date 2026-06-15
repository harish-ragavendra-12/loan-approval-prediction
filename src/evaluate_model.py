import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocessing import load_and_preprocess_data

# ==================================================
# LOAD DATA
# ==================================================

X_train, X_test, y_train, y_test, label_encoders, scaler = (
    load_and_preprocess_data("../data/loan_data.csv")
)

# ==================================================
# LOAD MODEL
# ==================================================

model = joblib.load(
    "../models/loan_approval_model.pkl"
)

# ==================================================
# PREDICTIONS
# ==================================================

y_pred = model.predict(X_test)

# ==================================================
# ACCURACY
# ==================================================

print("=" * 60)
print("MODEL ACCURACY")
print("=" * 60)

print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

# ==================================================
# CLASSIFICATION REPORT
# ==================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(y_test, y_pred))

# ==================================================
# CONFUSION MATRIX
# ==================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(confusion_matrix(y_test, y_pred))

# ==================================================
# SAVE CONFUSION MATRIX CHART
# ==================================================

disp = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred
)

disp.figure_.savefig(
    "../visualizations/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved successfully.")