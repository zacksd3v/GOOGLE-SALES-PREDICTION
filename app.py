import streamlit as st
import joblib
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Page Configuration
st.set_page_config(
    page_title="FUDMA Sales Intelligence",
    page_icon="🎓",
    layout="wide"
)

# 2. Load the Trained Model & Data
@st.cache_resource
def load_assets():
    model = joblib.load('google_sales_model.pkl')
    # Loading the dataset for charts - Ensure you have the CSV in your folder
    df = pd.read_csv('sales_data.csv') 
    return model, df

try:
    model, df = load_assets()
except Exception as e:
    st.error(f"Error loading project assets: {e}")
    st.stop()

# --- SIDEBAR: STUDENT INFORMATION ---
st.sidebar.image("./images/fudma.webp", width=100)
st.sidebar.title("Student Profile")
st.sidebar.markdown("---")
st.sidebar.write("**Name:** YOUR FULL NAME")
st.sidebar.write("**Matric No:** FUDMA/CSC/20/XXXX")
st.sidebar.write("**Supervisor:** DR. SUPERVISOR NAME")
st.sidebar.markdown("---")

# CURRENCY SETTINGS
st.sidebar.subheader("Currency Settings")
exchange_rate = st.sidebar.number_input("USD to NGN Rate (₦/$)", min_value=1.0, value=1500.0, step=10.0)
st.sidebar.markdown("---")
st.sidebar.success("Final Year Project Submission")

# --- MAIN PAGE ---
st.title("📈 Google Sales Price Prediction & Analytics")
st.markdown("A Machine Learning system for predicting product pricing and analyzing market trends.")

# Create Tabs for Prediction and Analysis
tab_pred, tab_analysis = st.tabs(["🎯 Prediction Tool", "📊 Data Insights"])

# --- TAB 1: PREDICTION ---
with tab_pred:
    left_col, right_col = st.columns([1, 1.5], gap="large")

    with left_col:
        st.subheader("🛠️ Input Parameters")
        with st.expander("Market Variables", expanded=True):
            ad_budget = st.number_input("Advertising Budget ($)", min_value=0.0, value=5000.0)
            market_demand = st.slider("Market Demand Score", 0, 100, 50)
            store_quality = st.slider("Store Quality Rating", 1.0, 10.0, 5.0)
            comp_price = st.number_input("Competitor Price ($)", min_value=0.0, value=300.0)

        predict_btn = st.button("Generate Prediction", use_container_width=True)

    with right_col:
        st.subheader("📊 Results")
        if predict_btn:
            with st.spinner('Computing...'):
                time.sleep(1)
                features = np.array([[ad_budget, market_demand, store_quality, comp_price]])
                prediction = model.predict(features)[0]
                naira_val = prediction * exchange_rate
                
                m1, m2 = st.columns(2)
                m1.metric("Price (USD)", f"${prediction:,.2f}")
                m2.metric("Price (NGN)", f"₦{naira_val:,.2f}")
                
                st.info(f"Equivalent to **₦{naira_val:,.2f}** at ₦{exchange_rate}/$")
                
                # Small comparison chart
                chart_data = pd.DataFrame({'Entity': ['Predicted', 'Competitor'], 'Price': [prediction, comp_price]})
                st.bar_chart(data=chart_data, x='Entity', y='Price')
        else:
            st.info("Awaiting input data...")

# --- TAB 2: DATA INSIGHTS (Your Colab Charts) ---
with tab_analysis:
    st.subheader("📈 Exploratory Data Analysis (EDA)")
    st.write("These charts explain the data patterns the model learned from.")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.write("### 1. Correlation Matrix")
        fig1, ax1 = plt.subplots()
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax1)
        st.pyplot(fig1)
        st.caption("This heatmap shows the relationship strength between different features.")

    with col_b:
        st.write("### 2. Budget vs Sales")
        fig2, ax2 = plt.subplots()
        sns.scatterplot(x='Ad_Budget', y='Sales_Price', data=df, ax=ax2)
        st.pyplot(fig2)
        st.caption("Scatter plot showing how Sales Price increases with Advertising Budget.")

# --- FOOTER ---
st.markdown("---")
st.caption("© 2026 Federal University Dutsin-Ma | Department of Computer Science")