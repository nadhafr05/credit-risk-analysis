import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

@st.cache_resource
def train_model():
    df = pd.read_csv('C:/Users/fairo/Downloads/cs-training.csv', index_col=0, thousands=',')
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())
    df['NumberOfDependents'] = df['NumberOfDependents'].fillna(df['NumberOfDependents'].median())
    df = df[df['age'] > 0]
    df = df[df['NumberOfTime30-59DaysPastDueNotWorse'] < 90]
    df = df[df['NumberOfTimes90DaysLate'] < 90]
    df = df[df['NumberOfTime60-89DaysPastDueNotWorse'] < 90]
    X = df.drop(columns=['SeriousDlqin2yrs'])
    y = df['SeriousDlqin2yrs']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    return model

st.set_page_config(page_title="Credit Risk Predictor", page_icon="💳")
st.title("💳 Credit Risk Predictor")
st.markdown("Enter a borrower's details to predict their default risk.")

with st.spinner("Loading model..."):
    model = train_model()

st.success("Model ready!")
st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 40, key="age")
    monthly_income = st.number_input("Monthly Income ($)", 0, 100000, 5000, key="income")
    debt_ratio = st.slider("Debt Ratio", 0.0, 1.0, 0.3, key="debt")
    revolving = st.slider("Credit Utilization (0-1)", 0.0, 1.0, 0.3, key="revolving")
    dependents = st.slider("Number of Dependents", 0, 10, 0, key="dependents")

with col2:
    late_30_59 = st.slider("Times 30-59 Days Late", 0, 20, 0, key="late1")
    late_60_89 = st.slider("Times 60-89 Days Late", 0, 20, 0, key="late2")
    late_90 = st.slider("Times 90+ Days Late", 0, 20, 0, key="late3")
    open_loans = st.slider("Open Credit Lines", 0, 30, 5, key="loans")
    real_estate = st.slider("Real Estate Loans", 0, 10, 1, key="realestate")

st.divider()

if st.button("Predict Risk", use_container_width=True):
    input_data = pd.DataFrame([[
        revolving, age, late_30_59, debt_ratio, monthly_income,
        open_loans, late_90, real_estate, late_60_89, dependents
    ]], columns=[
        'RevolvingUtilizationOfUnsecuredLines', 'age',
        'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio',
        'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans',
        'NumberOfTimes90DaysLate', 'NumberRealEstateLoansOrLines',
        'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents'
    ])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error("HIGH RISK - This borrower is likely to default")
    else:
        st.success("LOW RISK - This borrower is unlikely to default")

    st.metric("Default Probability", f"{probability:.1%}")