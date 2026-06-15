from preprocessing import load_and_preprocess_data

X_train, X_test, y_train, y_test, label_encoders, scaler = (
    load_and_preprocess_data("../data/loan_data.csv")
)

print("\nENCODER MAPPINGS")
print("=" * 50)

for col, mapping in label_encoders.items():
    print(f"\n{col}")
    print(mapping)