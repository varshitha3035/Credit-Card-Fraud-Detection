# Credit Card Fraud Detection & Risk Analytics

An end-to-end machine learning project that analyses credit card transactions, detects potentially fraudulent activity, evaluates classification models, and presents fraud risk insights through an interactive Power BI dashboard and Streamlit application.

## Project Overview

Credit card fraud is a major challenge in digital financial transactions. This project uses machine learning classification techniques to identify potentially fraudulent transactions from historical, anonymized transaction data.

Two machine learning models were implemented and evaluated:

- Logistic Regression
- Random Forest Classifier

The Random Forest model was selected for the interactive demonstration because it achieved a stronger precision, F1-score, and Precision-Recall AUC balance in the evaluation.

## Project Objectives

- Analyse historical credit card transaction data.
- Perform data cleaning and exploratory data analysis.
- Handle class imbalance during model training.
- Train and compare machine learning classification models.
- Evaluate fraud detection using appropriate performance metrics.
- Build an interactive Streamlit application for transaction analysis.
- Create a Power BI dashboard to communicate fraud and risk insights.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and machine learning |
| Pandas and NumPy | Data manipulation |
| Matplotlib and Seaborn | Exploratory data analysis and visualisation |
| Scikit-learn | Model training and evaluation |
| Joblib | Saving trained model and scaler |
| Streamlit | Interactive web application |
| Power BI | Fraud and risk analytics dashboard |

## Dataset Information

The project uses the Credit Card Fraud Detection dataset available on Kaggle.

Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- Original records: 284,807
- Original features: 30 input features and 1 target column
- Fraud cases in original dataset: 492
- Genuine transactions in original dataset: 284,315
- Missing values: None
- Exact duplicate rows removed: 1,081
- Records after duplicate removal: 283,726

The `Class` column represents the transaction label:

- `0` – Genuine transaction
- `1` – Fraudulent transaction

The `Time` and `Amount` features are scaled before model training. Features `V1` to `V28` are anonymized numerical features obtained through PCA transformation.

## Data Preprocessing

The following preprocessing steps were performed:

1. Loaded and inspected the original dataset.
2. Checked for missing values and duplicate records.
3. Removed 1,081 exact duplicate rows.
4. Analysed the distribution of genuine and fraudulent transactions.
5. Performed exploratory data analysis.
6. Split the data into training and testing sets using an 80:20 stratified split.
7. Applied StandardScaler to the `Time` and `Amount` features.
8. Used class balancing techniques during model training.

## Machine Learning Models

### 1. Logistic Regression

A classification model used as a baseline for comparison. Class balancing was applied to help the model learn from the highly imbalanced dataset.

### 2. Random Forest Classifier

An ensemble learning model consisting of multiple decision trees. Class balancing was used during training to improve its ability to identify fraudulent transactions.

## Model Evaluation Results

The models were evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and Precision-Recall AUC.

| Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Accuracy | 99.95% | 97.52% |
| Precision | 97.10% | 5.62% |
| Recall | 70.53% | 87.37% |
| F1-score | 81.71% | 10.57% |
| ROC-AUC | 92.46% | 96.58% |
| PR-AUC | 79.63% | 67.19% |

### Model Comparison

Random Forest achieved higher precision and F1-score, with a stronger balance between identifying fraud and limiting false alerts.

Logistic Regression achieved higher recall, identifying more of the actual fraud cases but also generating substantially more false positives.

For this project, Random Forest was selected for the interactive demonstration.

## Random Forest Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 56,649 | 2 |
| Actual Fraud | 28 | 67 |

The Random Forest model correctly identified 67 out of 95 actual fraud cases in the test dataset and incorrectly flagged 2 genuine transactions.

## Power BI Dashboard

The Power BI dashboard presents the model evaluation and transaction risk analysis through:

- Total transaction count
- Flagged transaction count
- Actual fraud transactions
- Correctly detected fraud
- Fraud detection rate
- Flagged transaction rate
- Predicted transaction classification
- Actual transaction distribution
- Average transaction amount by risk
- Machine learning model performance comparison

The dashboard provides a visual overview of the model's results and fraud detection performance.

## Streamlit Application

The project includes an interactive Streamlit application named **SecurePay Analytics**.

Application features:

- Select a record from the held-out test dataset.
- View transaction details and input features.
- Analyse the selected record using the trained Random Forest model.
- View the estimated fraud probability.
- Compare the prediction with the actual historical dataset label.
- View prediction history during the current app session.
- Download prediction history.

### Run the Application

1. Clone or download this repository.
2. Install the required Python packages.
3. Download the Kaggle dataset and place the cleaned dataset at `data/processed/creditcard_cleaned.csv`.
4. Ensure the trained model and scaler files are available in the `outputs/` folder.
5. Run the following command:

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── fraud_predictions.csv
│   ├── model_comparison.csv
│   ├── random_forest_model.pkl
│   ├── standard_scaler.pkl
│   └── EDA visualisations
│
├── powerbi/
│   ├── Credit_Card_Fraud_Risk_Analytics.pbix
│   └── Credit_Card_Fraud_Risk_Analytics_Final.pdf
│
├── screenshots/
│   └── fraud_dashboard.png
│
├── app.py
├── fraud_detection.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

- This project uses a historical, anonymized dataset.
- The dataset does not contain actual customer identities or bank transaction IDs.
- The Streamlit application analyses records from the held-out test dataset; it is not connected to a live payment system.
- Model performance on this dataset does not guarantee performance on real-world banking transactions.
- The displayed actual labels are used only for evaluation and demonstration.

## Disclaimer

This project is developed for educational and portfolio demonstration purposes. It does not connect to banks, access customer accounts, or process live financial transactions.

## Conclusion

This project demonstrates the use of data preprocessing, exploratory data analysis, machine learning classification, model evaluation, interactive application development, and business intelligence visualisation to study credit card fraud detection and risk analytics.

**Technologies:** Python | Pandas | NumPy | Scikit-learn | Streamlit | Power BI


### Dashboard Preview

![Credit Card Fraud Risk Analytics Dashboard](screenshots/fraud_dashboard.png)

**Dashboard files:**
- [Download Power BI Dashboard (.pbix)](powerbi/Credit_Card_Fraud_Risk_Analytics.pbix)
- [View Dashboard PDF](powerbi/Credit_Card_Fraud_Risk_Analytics_Final.pdf)
