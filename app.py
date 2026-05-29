import streamlit as st
import numpy as np
import joblib

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# =========================
# LOAD FILES
# =========================

model = joblib.load(
    "models/adaboost_classifier.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

encoders = joblib.load(
    "models/label_encoders.pkl"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp{
    background-color:black;
}

.main-title{
    font-size:40px;
    font-weight:bold;
    color:white;
}

.sub-title{
    color:#475569;
    font-size:18px;
    margin-bottom:25px;
}

.metric-card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================

st.markdown("""
<div class="main-title">
📊 Customer Churn Prediction
</div>

<div class="sub-title">
Predict whether a customer is likely to leave the bank
</div>
""", unsafe_allow_html=True)

# =========================
# SIDEBAR INPUTS
# =========================

st.sidebar.header("Customer Details")

credit_score = st.sidebar.slider(
    "Credit Score",
    300,
    900,
    650
)

geography = st.sidebar.selectbox(
    "Geography",
    encoders["Geography"].classes_
)

gender = st.sidebar.selectbox(
    "Gender",
    encoders["Gender"].classes_
)

age = st.sidebar.slider(
    "Age",
    18,
    100,
    35
)

tenure = st.sidebar.slider(
    "Tenure",
    0,
    10,
    5
)

balance = st.sidebar.number_input(
    "Balance",
    min_value=0.0,
    value=50000.0
)

products = st.sidebar.slider(
    "Number Of Products",
    1,
    4,
    2
)

credit_card = st.sidebar.selectbox(
    "Has Credit Card",
    [0,1]
)

active_member = st.sidebar.selectbox(
    "Is Active Member",
    [0,1]
)

salary = st.sidebar.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=50000.0
)

predict_button = st.sidebar.button(
    "Predict Churn",
    use_container_width=True
)



# =========================
# PREDICTION
# =========================

if predict_button:

    geography_encoded = encoders[
        "Geography"
    ].transform([geography])[0]

    gender_encoded = encoders[
        "Gender"
    ].transform([gender])[0]

    sample = np.array([[

        credit_score,
        geography_encoded,
        gender_encoded,
        age,
        tenure,
        balance,
        products,
        credit_card,
        active_member,
        salary

    ]])

    sample_scaled = scaler.transform(
        sample
    )

    prediction = model.predict(
        sample_scaled
    )[0]

    probability = model.predict_proba(
        sample_scaled
    )[0][1] * 100

    # =========================
    # METRICS
    # =========================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Churn Probability",
            f"{probability:.1f}%"
        )

    with col2:

        if prediction == 1:
            risk = "High"
        else:
            risk = "Low"

        st.metric(
            "Risk Level",
            risk
        )

    with col3:

        if active_member == 1:
            status = "Active"
        else:
            status = "Inactive"

        st.metric(
            "Customer Status",
            status
        )

    st.write("")

    # =========================
    # RESULT
    # =========================

    if prediction == 1:

        st.error(
            "⚠️ Customer likely to leave the bank"
        )

    else:

        st.success(
            "✅ Customer likely to stay"
        )

    # =========================
    # INSIGHTS
    # =========================

    st.subheader("Business Insights")

    insights = []

    if balance > 100000:
        insights.append(
            "High balance customers may require retention focus."
        )

    if age > 50:
        insights.append(
            "Older customers may have different banking preferences."
        )

    if active_member == 0:
        insights.append(
            "Inactive customers have higher churn probability."
        )

    if products == 1:
        insights.append(
            "Customers with fewer products are more likely to churn."
        )

    if len(insights) == 0:
        insights.append(
            "Customer profile appears relatively stable."
        )

    for item in insights:

        st.write("✅", item)

    st.progress(
        int(probability)
    )