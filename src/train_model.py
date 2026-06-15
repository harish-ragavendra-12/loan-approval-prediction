import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocessing import load_and_preprocess_data


# ==================================================
# LOAD DATA
# ==================================================

X_train, X_test, y_train, y_test, label_encoders, scaler = (
    load_and_preprocess_data("../data/loan_data.csv")
)

# ==================================================
# MODELS
# ==================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=5000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# ==================================================
# TRAIN MODELS
# ==================================================

results = {}

best_model = None
best_accuracy = 0

for model_name, model in models.items():

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    results[model_name] = accuracy

    print(f"{model_name:<20} : {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# ==================================================
# SAVE BEST MODEL
# ==================================================

joblib.dump(
    best_model,
    "../models/loan_approval_model.pkl"
)

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

print("\nBest Model Saved Successfully")

print(f"Best Accuracy : {best_accuracy:.4f}")