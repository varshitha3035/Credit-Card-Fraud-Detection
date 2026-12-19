
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split


# =========================================================
# 1. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "creditcard_cleaned.csv"
MODEL_PATH = BASE_DIR / "outputs" / "random_forest_model.pkl"
SCALER_PATH = BASE_DIR / "outputs" / "standard_scaler.pkl"


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SecurePay Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 3. CUSTOM DARK THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1424;
    color: #F1F5F9;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stHeader"] {
    background-color: #0B1424;
}

h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
}

p, label, li {
    color: #E2EAF4 !important;
}

[data-testid="stCaptionContainer"] p {
    color: #B8C7D9 !important;
    opacity: 1 !important;
}

[data-testid="stMetric"] {
    background-color: #16243A;
    border: 1px solid #30445F;
    padding: 20px;
    border-radius: 12px;
    min-height: 115px;
}

[data-testid="stMetricLabel"] {
    color: #D2DFED !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

.stNumberInput input {
    background-color: #16243A !important;
    color: #FFFFFF !important;
    border: 1px solid #49617F !important;
    border-radius: 8px !important;
}

.stButton > button {
    width: 100% !important;
    min-height: 46px;
    background-color: #16243A !important;
    color: #FFFFFF !important;
    border: 1px solid #30445F !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #203650 !important;
    color: #FFFFFF !important;
    border-color: #65E6C2 !important;
}

.stButton > button[kind="primary"] {
    background-color: #145447 !important;
    color: #FFFFFF !important;
    border: 1px solid #35B99A !important;
}

.stDownloadButton > button {
    width: 100%;
    background-color: #16243A !important;
    color: #65E6C2 !important;
    border: 1px solid #238D79 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stDownloadButton > button:hover {
    background-color: #203650 !important;
    color: #FFFFFF !important;
}

[data-testid="stExpander"] {
    background-color: #16243A;
    border: 1px solid #30445F;
    border-radius: 9px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #30445F;
    border-radius: 10px;
}

hr {
    border-color: #30445F !important;
}

.footer {
    text-align: center;
    padding: 25px 10px;
    color: #D2DFED;
    font-size: 13px;
    line-height: 2;
}

@media (max-width: 650px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. CUSTOM STATUS CARD
# =========================================================

def status_card(message, background, border, text_color="#FFFFFF"):

    st.html(f"""
    <div style="
        background-color:{background};
        border:1px solid {border};
        border-radius:10px;
        padding:17px 20px;
        color:{text_color};
        font-size:15px;
        font-weight:600;
        margin:8px 0;
        width:100%;
        box-sizing:border-box;
        line-height:1.6;
    ">
        {message}
    </div>
    """)


# =========================================================
# 5. LOAD MODEL AND DATA
# =========================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


@st.cache_data
def load_test_data():

    df = pd.read_csv(DATA_PATH)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return df, X_test, y_test


try:

    model, scaler = load_model()
    df, X_test, y_test = load_test_data()

except Exception as e:

    st.error(f"Unable to load project files: {e}")
    st.stop()


# =========================================================
# 6. SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Analysis"

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =========================================================
# 7. HEADER
# =========================================================

header_col1, header_col2 = st.columns([0.12, 0.88])

with header_col1:
    st.title("💳")

with header_col2:

    st.title("SecurePay Analytics")

    st.caption(
        "AI-Powered Credit Card Fraud Detection & Risk Monitoring"
    )

st.markdown("""
<p style="
    color:#65E6C2;
    font-size:13px;
    font-weight:700;
    margin-top:8px;
">
    ● RANDOM FOREST MODEL &nbsp; | &nbsp;
    MODEL-BASED TRANSACTION ANALYSIS
</p>
""", unsafe_allow_html=True)

st.divider()


# =========================================================
# 8. MODEL STATUS
# =========================================================

status_card(
    "● &nbsp; Model and dataset loaded successfully.",
    "#12352F",
    "#35B99A",
    "#FFFFFF"
)


# =========================================================
# 9. NAVIGATION
# =========================================================

st.write("")

st.markdown("""
<p style="
    color:#B8C7D9;
    font-size:12px;
    font-weight:700;
    margin-bottom:8px;
">
    NAVIGATION
</p>
""", unsafe_allow_html=True)

nav1, nav2, nav3 = st.columns(3, gap="medium")

with nav1:

    if st.button(
        "🔎  ANALYSIS",
        type="primary" if st.session_state.page == "Analysis" else "secondary",
        key="nav_analysis",
        width="stretch"
    ):

        st.session_state.page = "Analysis"
        st.rerun()


with nav2:

    if st.button(
        "📊  PREDICTION HISTORY",
        type="primary" if st.session_state.page == "History" else "secondary",
        key="nav_history",
        width="stretch"
    ):

        st.session_state.page = "History"
        st.rerun()


with nav3:

    if st.button(
        "ℹ️  ABOUT PROJECT",
        type="primary" if st.session_state.page == "About" else "secondary",
        key="nav_about",
        width="stretch"
    ):

        st.session_state.page = "About"
        st.rerun()


st.divider()


# =========================================================
# 10. ANALYSIS PAGE
# =========================================================

if st.session_state.page == "Analysis":

    st.header("🔎 Transaction Analysis")

    st.write(
        "Select a record from the held-out test dataset. "
        "The trained Random Forest model will analyse its "
        "features and estimate the probability of fraudulent activity."
    )

    total_transactions = len(X_test)

    position = st.number_input(
        "Select test dataset record (serial number)",
        min_value=1,
        max_value=total_transactions,
        value=1,
        step=1,
        key="transaction_position"
    )

    st.caption(
        "This is the record's position in the test dataset, "
        "not an actual bank transaction ID."
    )

    transaction_index = X_test.index[int(position) - 1]

    transaction = X_test.loc[[transaction_index]].copy()

    # Transaction details
    st.subheader("Transaction Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Transaction Amount",
            f"{transaction['Amount'].iloc[0]:,.2f}"
        )

    with col2:

        st.metric(
            "Time Elapsed",
            f"{transaction['Time'].iloc[0]:,.0f} seconds"
        )

    with col3:

        st.metric(
            "Dataset Record",
            f"#{int(position)}"
        )

    with st.expander("📋 View Complete Transaction Features"):

        st.dataframe(
            transaction,
            width="stretch"
        )

    st.divider()

    # Fraud detection
    st.header("🛡️ Fraud Detection")

    st.write(
        "Click below to analyse the selected transaction "
        "using the trained Random Forest model."
    )

    if st.button(
        "🔍 ANALYSE TRANSACTION",
        type="primary",
        key="analyse_transaction",
        width="content"
    ):

        transaction_scaled = transaction.copy()

        transaction_scaled[["Time", "Amount"]] = scaler.transform(
            transaction[["Time", "Amount"]]
        )

        prediction = int(
            model.predict(transaction_scaled)[0]
        )

        probability = float(
            model.predict_proba(transaction_scaled)[0][1]
        )

        actual = int(y_test.loc[transaction_index])

        predicted_label = (
            "Fraud" if prediction == 1 else "Genuine"
        )

        actual_label = (
            "Fraud" if actual == 1 else "Genuine"
        )

        correct = prediction == actual

        result = {
            "Dataset Record": int(position),
            "Amount": round(
                float(transaction["Amount"].iloc[0]), 2
            ),
            "Predicted Result": predicted_label,
            "Fraud Probability": f"{probability * 100:.2f}%",
            "Actual Label": actual_label,
            "Correct Prediction": "Yes" if correct else "No"
        }

        st.session_state.last_result = result

        st.session_state.history.append(result)

    # Display prediction
    result = st.session_state.last_result

    if (
        result is not None
        and result["Dataset Record"] == int(position)
    ):

        st.divider()

        st.header("Prediction Result")

        probability_value = float(
            result["Fraud Probability"].replace("%", "")
        )

        result_col, probability_col = st.columns([1.2, 0.9])

        with result_col:

            if result["Predicted Result"] == "Fraud":

                status_card(
                    "⚠️ POTENTIAL FRAUD DETECTED"
                    "<br><br>"
                    "The model has classified this transaction "
                    "as potentially fraudulent.",
                    "#3B2028",
                    "#D95368",
                    "#FFFFFF"
                )

            else:

                status_card(
                    "✅ GENUINE TRANSACTION"
                    "<br><br>"
                    "The model has classified this transaction as genuine.",
                    "#12352F",
                    "#35B99A",
                    "#FFFFFF"
                )

        with probability_col:

            st.metric(
                "Estimated Fraud Probability",
                f"{probability_value:.2f}%"
            )

            st.progress(
                min(max(probability_value / 100, 0.0), 1.0)
            )

            st.caption(
                "Model-estimated probability of fraud."
            )

        # Dataset verification
        st.subheader("Dataset Verification")

        verify_col1, verify_col2 = st.columns(2)

        with verify_col1:

            if result["Actual Label"] == "Fraud":

                status_card(
                    "Actual Dataset Label: FRAUD",
                    "#3B2028",
                    "#D95368"
                )

            else:

                status_card(
                    "Actual Dataset Label: GENUINE",
                    "#12352F",
                    "#35B99A"
                )

        with verify_col2:

            if result["Correct Prediction"] == "Yes":

                status_card(
                    "✓ Prediction Matches Actual Label",
                    "#12352F",
                    "#35B99A"
                )

            else:

                status_card(
                    "✗ Prediction Does Not Match Actual Label",
                    "#3B2028",
                    "#D95368"
                )

        st.caption(
            "Actual labels are displayed only to evaluate the "
            "model against this historical test dataset."
        )


# =========================================================
# 11. PREDICTION HISTORY PAGE
# =========================================================

elif st.session_state.page == "History":

    st.header("📊 Prediction History")

    st.write(
        "View all transactions analysed during the current "
        "application session."
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        total_analyses = len(history_df)

        fraud_flags = int(
            (history_df["Predicted Result"] == "Fraud").sum()
        )

        correct_predictions = int(
            (history_df["Correct Prediction"] == "Yes").sum()
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Analyses",
                total_analyses
            )

        with col2:

            st.metric(
                "Potential Fraud Flags",
                fraud_flags
            )

        with col3:

            st.metric(
                "Correct Predictions",
                correct_predictions
            )

        st.divider()

        st.subheader("Analysed Transactions")

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ DOWNLOAD PREDICTION HISTORY",
            data=csv_data,
            file_name="securepay_prediction_history.csv",
            mime="text/csv",
            width="content"
        )

        st.write("")

        if st.button(
            "🗑️ CLEAR HISTORY",
            key="clear_history",
            width="content"
        ):

            st.session_state.history = []
            st.session_state.last_result = None

            st.rerun()

    else:

        st.info(
            "No transactions have been analysed yet. "
            "Go to the Analysis page and analyse a transaction "
            "to see its history here."
        )


# =========================================================
# 12. ABOUT PROJECT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.header("ℹ️ About SecurePay Analytics")

    st.write(
        "SecurePay Analytics is a machine learning-based "
        "credit card fraud detection and risk analysis project. "
        "It uses a trained Random Forest classifier to identify "
        "potentially fraudulent transactions."
    )

    st.divider()

    st.subheader("Project Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🎯 Project Objective")

        st.write(
            "Analyse credit card transaction data and identify "
            "potentially fraudulent activities using machine "
            "learning classification."
        )

    with col2:

        st.markdown("### 🤖 Machine Learning Model")

        st.write(
            "Random Forest Classifier with class balancing, "
            "feature scaling and probability-based predictions."
        )

    st.divider()

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Cleaned Dataset Records",
            f"{len(df):,}"
        )

    with col2:

        st.metric(
            "Test Dataset Records",
            f"{len(X_test):,}"
        )

    with col3:

        st.metric(
            "Input Features",
            X_test.shape[1]
        )

    st.caption(
        "The test dataset is generated using the same 80/20 "
        "stratified split used during model evaluation."
    )

    st.divider()

    st.subheader("Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:

        st.markdown("### Python")

        st.write(
            "Data processing and machine learning."
        )

    with tech2:

        st.markdown("### Scikit-learn")

        st.write(
            "Random Forest model and evaluation."
        )

    with tech3:

        st.markdown("### Streamlit")

        st.write(
            "Interactive web application."
        )

    st.divider()

    st.subheader("Model Performance")

    st.write(
        "The following metrics were obtained during the "
        "project's earlier Random Forest evaluation."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Precision", "97.10%")

    with col2:
        st.metric("Recall", "70.53%")

    with col3:
        st.metric("F1 Score", "81.71%")

    st.caption(
        "These are previously measured evaluation results, "
        "not a new evaluation performed by this page."
    )

    st.divider()

    st.subheader("Important Disclaimer")

    status_card(
        "IMPORTANT: This is an educational machine learning "
        "prototype using historical, anonymized transaction data. "
        "It does not connect to banks, access customer accounts "
        "or process live financial transactions.",
        "#332D1D",
        "#B88C3D",
        "#FFFFFF"
    )


# =========================================================
# 13. FOOTER
# =========================================================

st.divider()

st.html("""
<div style="
    text-align:center;
    padding:25px 10px;
    color:#D2DFED;
    font-size:13px;
    line-height:2;
">
    <div style="
        color:#FFFFFF;
        font-size:15px;
        font-weight:700;
        margin-bottom:8px;
    ">
        SecurePay Analytics | Credit Card Fraud Detection System
    </div>

    <div>
        Educational machine learning prototype using historical,
        anonymized transaction data.
    </div>

    <div style="color:#A9B9CC;">
        This application does not connect to banks or process live payments.
    </div>
</div>
""")
