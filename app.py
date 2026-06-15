import streamlit as st
import pandas as pd
import joblib

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.stButton > button {
    width: 100%;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    border-radius: 10px;
}

.result-card {
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:28px;
    font-weight:bold;
    margin-top:20px;
}

.approved {
    background-color:#1e4620;
    color:white;
}

.rejected {
    background-color:#5b1e1e;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL
# ==================================================

model = joblib.load("models/loan_approval_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🏦 Loan Approval System")

    st.markdown("---")

    st.markdown("""
    ### Model Information

    - Algorithm: Random Forest
    - Accuracy: 92.7%
    - Classification Problem
    - Real-Time Prediction
    """)

    st.markdown("---")

    st.markdown("""
    Developed using:

    - Python
    - Pandas
    - Scikit-Learn
    - Streamlit
    """)

# ==================================================
# TITLE
# ==================================================

st.title("🏦 Loan Approval Prediction")

st.markdown(
    "Predict whether a loan application is likely to be approved."
)

st.metric(
    label="Model Accuracy",
    value="92.7%"
)

# ==================================================
# FORM
# ==================================================

with st.form("loan_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=25
        )

        gender = st.selectbox(
            "Gender",
            ["female", "male"]
        )

        education = st.selectbox(
            "Education",
            [
                "Associate",
                "Bachelor",
                "Doctorate",
                "High School",
                "Master"
            ]
        )

        income = st.number_input(
            "Annual Income",
            min_value=0.0,
            value=45000.0
        )

        emp_exp = st.number_input(
            "Employment Experience",
            min_value=0,
            value=4
        )

        home_ownership = st.selectbox(
            "Home Ownership",
            [
                "MORTGAGE",
                "OTHER",
                "OWN",
                "RENT"
            ]
        )

    with col2:

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=10000.0
        )

        loan_intent = st.selectbox(
            "Loan Intent",
            [
                "DEBTCONSOLIDATION",
                "EDUCATION",
                "HOMEIMPROVEMENT",
                "MEDICAL",
                "PERSONAL",
                "VENTURE"
            ]
        )

        interest_rate = st.number_input(
            "Interest Rate (%)",
            min_value=0.0,
            value=10.0
        )

        loan_percent_income = st.number_input(
            "Loan Percent Income",
            min_value=0.0,
            value=0.25
        )

        credit_history = st.number_input(
            "Credit History Length",
            min_value=0,
            value=5
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=700
        )

        previous_loan = st.selectbox(
            "Previous Loan Default",
            ["No", "Yes"]
        )

    submit = st.form_submit_button(
        "🔍 Predict Loan Approval"
    )

# ==================================================
# ENCODING MAPS
# ==================================================

gender_map = {
    "female": 0,
    "male": 1
}

education_map = {
    "Associate": 0,
    "Bachelor": 1,
    "Doctorate": 2,
    "High School": 3,
    "Master": 4
}

home_map = {
    "MORTGAGE": 0,
    "OTHER": 1,
    "OWN": 2,
    "RENT": 3
}

intent_map = {
    "DEBTCONSOLIDATION": 0,
    "EDUCATION": 1,
    "HOMEIMPROVEMENT": 2,
    "MEDICAL": 3,
    "PERSONAL": 4,
    "VENTURE": 5
}

previous_map = {
    "No": 0,
    "Yes": 1
}

# ==================================================
# PREDICTION
# ==================================================

if submit:

    input_df = pd.DataFrame([[
        age,
        gender_map[gender],
        education_map[education],
        income,
        emp_exp,
        home_map[home_ownership],
        loan_amount,
        intent_map[loan_intent],
        interest_rate,
        loan_percent_income,
        credit_history,
        credit_score,
        previous_map[previous_loan]
    ]])

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:

        st.markdown("""
        <div class="result-card approved">
        ✅ LOAN APPROVED
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-card rejected">
        ❌ LOAN REJECTED
        </div>
        """, unsafe_allow_html=True)

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

st.markdown("---")

st.subheader("📊 Feature Importance")

try:
    st.image(
        "visualizations/feature_importance.png",
        use_container_width=True
    )
except:
    st.info(
        "Run feature_importance.py to display the chart."
    )