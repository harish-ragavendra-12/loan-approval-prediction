import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(file_path):
    """
    Load, preprocess and split the loan dataset.

    """

    # ==========================================
    # LOAD DATASET
    # ==========================================

    df = pd.read_csv(file_path)

    # ==========================================
    # STANDARDIZE COLUMN NAMES
    # ==========================================

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    # ==========================================
    # ENCODE CATEGORICAL COLUMNS
    # ==========================================

    categorical_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    label_encoders = {}

    for col in categorical_cols:

        if col != "loan_status":

            encoder = LabelEncoder()

            df[col] = encoder.fit_transform(df[col])

            label_encoders[col] = dict(
                zip(
                    encoder.classes_,
                    encoder.transform(encoder.classes_)
                )
            )

    # ==========================================
    # FEATURES AND TARGET
    # ==========================================

    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    # ==========================================
    # TRAIN TEST SPLIT
    # ==========================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, label_encoders, scaler