
import pandas as pd
import numpy as np
from pathlib import Path

# Project folder location
BASE_DIR = Path(__file__).resolve().parent

# Dataset location
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"

# Load dataset
print("=" * 55)
print("CREDIT CARD FRAUD DETECTION PROJECT")
print("=" * 55)

df = pd.read_csv(DATA_PATH)

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. First five records
print("\n2. FIRST FIVE RECORDS")
print(df.head())

# 3. Column information
print("\n3. COLUMN INFORMATION")
print(df.info())

# 4. Missing values
print("\n4. MISSING VALUES")
print(df.isnull().sum().sum())

# 5. Duplicate records
print("\n5. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 6. Fraud and genuine transactions
print("\n6. TRANSACTION CLASS DISTRIBUTION")
print(df["Class"].value_counts())

# 7. Fraud percentages
print("\n7. CLASS PERCENTAGES")
print((df["Class"].value_counts(normalize=True) * 100).round(4))

# 8. Transaction amount summary
print("\n8. TRANSACTION AMOUNT SUMMARY")
print(df["Amount"].describe())

# 9. Fraud vs genuine amount
print("\n9. AVERAGE TRANSACTION AMOUNT")
print(df.groupby("Class")["Amount"].mean())

print("\nDATASET INSPECTION COMPLETED!")

# 10. DUPLICATE RECORD ANALYSIS

print("\n10. DUPLICATE RECORD ANALYSIS")

duplicate_rows = df[df.duplicated(keep=False)]

print("Rows involved in duplicates:", len(duplicate_rows))

print("\nDuplicate records by transaction class:")
print(duplicate_rows["Class"].value_counts())

print("\nDuplicate groups by class:")
print(
    duplicate_rows.groupby("Class").size()
)

print("\nUnique records:", len(df.drop_duplicates()))

print("\nDuplicate analysis completed!")

# 11. DATA CLEANING - REMOVE EXACT DUPLICATES

print("\n11. DATA CLEANING")

# Count duplicate records before removal
duplicates_before = df.duplicated().sum()

# Remove exact duplicate records
df_clean = df.drop_duplicates().copy()

# Compare dataset sizes
print("Original dataset shape:", df.shape)
print("Cleaned dataset shape:", df_clean.shape)
print("Duplicate records removed:", duplicates_before)

# Check class distribution after cleaning
print("\nClass distribution after cleaning:")
print(df_clean["Class"].value_counts())

print("\nClass percentages after cleaning:")
print(
    (df_clean["Class"].value_counts(normalize=True) * 100).round(4)
)

# Create processed data folder if needed
processed_path = BASE_DIR / "data" / "processed"
processed_path.mkdir(parents=True, exist_ok=True)

# Save cleaned dataset
cleaned_file = processed_path / "creditcard_cleaned.csv"
df_clean.to_csv(cleaned_file, index=False)

print("\nCleaned dataset saved successfully!")
print("File location:", cleaned_file)

import matplotlib.pyplot as plt
import seaborn as sns

# 12. EXPLORATORY DATA ANALYSIS

print("\n12. EXPLORATORY DATA ANALYSIS")

# Create output directory
output_path = BASE_DIR / "outputs"
output_path.mkdir(parents=True, exist_ok=True)

# 1. Genuine vs Fraud transactions
plt.figure(figsize=(8, 5))
sns.countplot(data=df_clean, x="Class")
plt.title("Genuine vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig(output_path / "transaction_distribution.png")
plt.close()

# 2. Transaction amount distribution
plt.figure(figsize=(9, 5))
sns.boxplot(data=df_clean, x="Class", y="Amount")
plt.title("Transaction Amount: Genuine vs Fraud")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")
plt.ylim(0, df_clean["Amount"].quantile(0.99))
plt.tight_layout()
plt.savefig(output_path / "transaction_amount_boxplot.png")
plt.close()

# 3. Fraud percentage
fraud_percent = df_clean["Class"].value_counts(normalize=True) * 100

plt.figure(figsize=(7, 5))
plt.bar(
    ["Genuine", "Fraud"],
    [fraud_percent.get(0, 0), fraud_percent.get(1, 0)]
)
plt.title("Transaction Class Percentage")
plt.ylabel("Percentage (%)")
plt.tight_layout()
plt.savefig(output_path / "fraud_percentage.png")
plt.close()

print("EDA visualisations saved successfully!")
print("Output folder:", output_path)

# ==========================================
# 13. MACHINE LEARNING MODEL TRAINING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

print("\n13. MACHINE LEARNING MODEL TRAINING")

# Separate features and target
X = df_clean.drop("Class", axis=1)
y = df_clean["Class"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Scale only Time and Amount
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

print("\nData preprocessing completed!")

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

results = []

# Train and evaluate each model
for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("MODEL:", model_name)
    print("=" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    pr_auc = average_precision_score(y_test, probabilities)
    roc_auc = roc_auc_score(y_test, probabilities)

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc
    })

# Compare models
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Save model comparison
results_df.to_csv(
    output_path / "model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")
print("Location:", output_path / "model_comparison.csv")

# ==========================================
# 14. SAVE FINAL MODEL AND PREDICTIONS
# ==========================================

import joblib

print("\n14. SAVING MODEL AND PREDICTIONS")

# Random Forest was the last model trained
best_model = models["Random Forest"]

# Create prediction results
prediction_results = pd.DataFrame({
    "Transaction_Amount": df_clean.loc[X_test.index, "Amount"],
    "Actual_Class": y_test,
    "Predicted_Class": predictions,
    "Fraud_Probability": probabilities
})

# Add readable transaction labels
prediction_results["Actual_Status"] = prediction_results[
    "Actual_Class"
].map({0: "Genuine", 1: "Fraud"})

prediction_results["Predicted_Status"] = prediction_results[
    "Predicted_Class"
].map({0: "Genuine", 1: "Potential Fraud"})

# Save predictions
prediction_file = output_path / "fraud_predictions.csv"
prediction_results.to_csv(prediction_file, index=False)

# Save trained model and scaler
joblib.dump(best_model, output_path / "random_forest_model.pkl")
joblib.dump(scaler, output_path / "standard_scaler.pkl")

print("Prediction file saved:", prediction_file)
print("Random Forest model saved!")
print("Scaler saved!")

print("\nPrediction summary:")
print(prediction_results["Predicted_Status"].value_counts())

print("\nFinal model export completed!")

# ==========================================
# 15. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

print("\n15. FEATURE IMPORTANCE ANALYSIS")

# Extract feature importance from Random Forest
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": best_model.feature_importances_
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
print("\nTOP 15 IMPORTANT FEATURES")
print(feature_importance.head(15).to_string(index=False))

# Save results
feature_importance.to_csv(
    output_path / "feature_importance.csv",
    index=False
)

# Plot top 15 features
plt.figure(figsize=(10, 7))

sns.barplot(
    data=feature_importance.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features Influencing Fraud Detection")
plt.xlabel("Feature Importance")
plt.ylabel("Dataset Feature")
plt.tight_layout()

plt.savefig(
    output_path / "feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature importance analysis completed!")
print("Results saved in:", output_path)

# ==========================================
# FIND A FRAUD TRANSACTION FOR APP DEMO
# ==========================================

fraud_positions = np.where(y_test.values == 1)[0]

print("\nSAMPLE FRAUD TRANSACTIONS FOR DEMO")

for position in fraud_positions[:10]:
    print(
        f"Select test dataset record (serial number): {position + 1}, "
        f"Dataset index: {y_test.index[position]}"
    )
