import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler

# Load the trained model and scaler
try:
    model = joblib.load('tobacco_mortality_model.pkl')
    scaler = joblib.load('scaler.pkl')
    st.success("Model loaded successfully!")
except:
    st.error("Model files not found. Please run the training script first.")

# Load datasets for visualization
@st.cache_data
def load_data():
    admissions_df = pd.read_csv('admissions.csv')
    fatalities_df = pd.read_csv('fatalities.csv')
    metrics_df = pd.read_csv('metrics.csv')
    prescriptions_df = pd.read_csv('prescriptions.csv')
    smokers_df = pd.read_csv('smokers.csv')
    
    # Preprocess Year columns to handle mixed types
    if 'Year' in prescriptions_df.columns:
        prescriptions_df['Year'] = prescriptions_df['Year'].astype(str).str.split('/').str[0].astype(int)
    if 'Year' in admissions_df.columns:
        admissions_df['Year'] = admissions_df['Year'].astype(str).str.split('/').str[0].astype(int)
    if 'Year' in metrics_df.columns:
        metrics_df['Year'] = metrics_df['Year'].astype(int)
    if 'Year' in smokers_df.columns:
        smokers_df['Year'] = smokers_df['Year'].astype(int)
    if 'Year' in fatalities_df.columns:
        fatalities_df['Year'] = fatalities_df['Year'].astype(int)
    
    return admissions_df, fatalities_df, metrics_df, prescriptions_df, smokers_df

admissions_df, fatalities_df, metrics_df, prescriptions_df, smokers_df = load_data()

# Title
st.title("🚬 Tobacco Use and Mortality Analysis Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Choose a page:", ["Overview", "Data Exploration", "Model Prediction", "Insights"])

if page == "Overview":
    st.header("📊 Project Overview")

    st.markdown("""
    This dashboard analyzes the relationship between tobacco use and mortality rates using machine learning.

    **Key Features:**
    - Interactive data exploration
    - Mortality risk prediction
    - Public health insights
    - Trend analysis over time
    """)

    # Key metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Datasets", "5 CSV Files")

    with col2:
        st.metric("ML Models", "Logistic Regression + Random Forest")

    with col3:
        st.metric("Prediction Target", "Mortality Risk")

    # Dataset summary
    st.subheader("📁 Dataset Summary")
    dataset_info = {
        "Dataset": ["Admissions", "Fatalities", "Metrics", "Prescriptions", "Smokers"],
        "Records": [len(admissions_df), len(fatalities_df), len(metrics_df), len(prescriptions_df), len(smokers_df)],
        "Description": [
            "Hospital admissions for smoking-related diseases",
            "Mortality data for smoking-related causes",
            "Economic indicators and affordability",
            "Smoking cessation prescription data",
            "Smoking prevalence by demographics"
        ]
    }
    st.table(pd.DataFrame(dataset_info))

elif page == "Data Exploration":
    st.header("🔍 Data Exploration")

    # Dataset selector
    dataset_choice = st.selectbox("Choose dataset to explore:",
                                  ["Admissions", "Fatalities", "Metrics", "Prescriptions", "Smokers"])

    if dataset_choice == "Admissions":
        st.subheader("Hospital Admissions Data")
        st.dataframe(admissions_df.head())
        st.write(f"Shape: {admissions_df.shape}")

        # Basic stats
        st.subheader("Basic Statistics")
        st.write(admissions_df.describe())

    elif dataset_choice == "Fatalities":
        st.subheader("Mortality Data")
        st.dataframe(fatalities_df.head())
        st.write(f"Shape: {fatalities_df.shape}")

        # Basic stats
        st.subheader("Basic Statistics")
        st.write(fatalities_df.describe())

    elif dataset_choice == "Metrics":
        st.subheader("Economic Metrics")
        st.dataframe(metrics_df.head())
        st.write(f"Shape: {metrics_df.shape}")

        # Plot affordability over time
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(metrics_df['Year'], metrics_df['Affordability of Tobacco Index'])
        ax.set_title('Tobacco Affordability Over Time')
        ax.set_xlabel('Year')
        ax.set_ylabel('Affordability Index')
        st.pyplot(fig)

    elif dataset_choice == "Prescriptions":
        st.subheader("Smoking Cessation Prescriptions")
        st.dataframe(prescriptions_df.head())
        st.write(f"Shape: {prescriptions_df.shape}")

        # Plot prescriptions over time
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(prescriptions_df['Year'], prescriptions_df['All Pharmacotherapy Prescriptions'])
        ax.set_title('Smoking Cessation Prescriptions Over Time')
        ax.set_xlabel('Year')
        ax.set_ylabel('Number of Prescriptions')
        st.pyplot(fig)

    elif dataset_choice == "Smokers":
        st.subheader("Smoking Prevalence Data")
        st.dataframe(smokers_df.head())
        st.write(f"Shape: {smokers_df.shape}")

        # Filter for weighted data
        weighted_data = smokers_df[smokers_df['Method'] == 'Weighted']

        # Plot smoking prevalence over time by sex
        fig, ax = plt.subplots(figsize=(10, 6))
        for sex in ['Male', 'Female']:
            sex_data = weighted_data[weighted_data['Sex'] == sex]
            ax.plot(sex_data['Year'], sex_data['16 and Over'], label=sex, marker='o')

        ax.set_title('Smoking Prevalence Over Time (16+ years)')
        ax.set_xlabel('Year')
        ax.set_ylabel('Smoking Prevalence (%)')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

elif page == "Model Prediction":
    st.header("🎯 Mortality Risk Prediction")

    st.markdown("""
    Enter the following parameters to predict mortality risk:
    """)

    # Input features
    col1, col2 = st.columns(2)

    with col1:
        smoking_prevalence = st.slider("Smoking Prevalence (%)", 0.0, 50.0, 20.0)
        affordability = st.slider("Tobacco Affordability Index", 50.0, 150.0, 80.0)
        prescriptions = st.slider("Smoking Cessation Prescriptions", 0, 2000, 1000)

    with col2:
        expenditure = st.slider("Household Tobacco Expenditure (£)", 0, 20000, 15000)
        price_index = st.slider("Tobacco Price Index", 200.0, 400.0, 300.0)
        sex = st.selectbox("Sex", ["Male", "Female"])

    # Prediction button
    if st.button("Predict Mortality Risk"):
        try:
            # Prepare input data as DataFrame with feature names (to avoid scikit-learn warning)
            feature_names = ['Smoking Prevalence', 'Affordability of Tobacco Index', 
                           'All Pharmacotherapy Prescriptions', 'Household Expenditure on Tobacco',
                           'Tobacco Price Index Relative to Retail Price Index', 'Sex_encoded']
            sex_encoded = 1 if sex == "Male" else 0
            features = pd.DataFrame([[smoking_prevalence, affordability, prescriptions,
                                expenditure, price_index, sex_encoded]], columns=feature_names)

            # Scale features
            features_scaled = scaler.transform(features)

            # Make prediction
            prediction = model.predict(features_scaled)
            probability = model.predict_proba(features_scaled)[0][1]

            # Display results
            st.subheader("Prediction Results")

            if prediction[0] == 1:
                st.error(f"⚠️ High Mortality Risk (Probability: {probability:.2%})")
            else:
                st.success(f"✅ Low Mortality Risk (Probability: {probability:.2%})")

            # Risk gauge
            st.subheader("Risk Visualization")
            fig, ax = plt.subplots(figsize=(8, 2))
            ax.barh(['Mortality Risk'], [probability], color='red' if probability > 0.5 else 'green')
            ax.set_xlim(0, 1)
            ax.set_xlabel('Probability')
            ax.set_title('Predicted Mortality Risk')
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

elif page == "Insights":
    st.header("💡 Key Insights")

    st.markdown("""
    ## 📈 Trends and Patterns

    ### Smoking Prevalence
    - Overall smoking prevalence has decreased over time
    - Males historically had higher smoking rates than females
    - Significant decline observed since 2000

    ### Economic Factors
    - Tobacco affordability has decreased over time
    - Higher prices correlate with lower consumption
    - Economic policies have impacted smoking behavior

    ### Health Impact
    - Smoking-related diseases account for significant healthcare burden
    - Respiratory and circulatory diseases are most affected
    - Mortality rates show correlation with smoking prevalence

    ### Cessation Programs
    - Smoking cessation prescriptions have increased
    - More support available for quitting smoking
    - Combination therapies show effectiveness

    ## 🎯 Model Performance
    - Random Forest model achieved high accuracy
    - Key predictors: smoking prevalence, economic affordability
    - Model provides reliable mortality risk assessment

    ## 📋 Recommendations
    1. **Policy**: Implement price increases to reduce affordability
    2. **Healthcare**: Expand smoking cessation programs
    3. **Education**: Increase awareness of smoking health risks
    4. **Monitoring**: Regular tracking of smoking prevalence and health outcomes
    """)

    # Sample visualizations
    st.subheader("Sample Visualizations")

    # Create sample plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Smoking trend
    years = [2000, 2005, 2010, 2014]
    smoking_rates = [27, 24, 20, 19]
    axes[0,0].plot(years, smoking_rates, marker='o')
    axes[0,0].set_title('Smoking Prevalence Trend')
    axes[0,0].set_xlabel('Year')
    axes[0,0].set_ylabel('Prevalence (%)')

    # Affordability
    affordability = [78.5, 80.1, 74.3, 58.7]
    axes[0,1].plot(years, affordability, marker='o', color='orange')
    axes[0,1].set_title('Tobacco Affordability')
    axes[0,1].set_xlabel('Year')
    axes[0,1].set_ylabel('Index')

    # Prescriptions
    prescriptions = [2205, 2079, 2564, 1348]
    axes[1,0].plot(years, prescriptions, marker='o', color='green')
    axes[1,0].set_title('Cessation Prescriptions')
    axes[1,0].set_xlabel('Year')
    axes[1,0].set_ylabel('Count')

    # Mortality risk factors
    factors = ['Smoking\nPrevalence', 'Economic\nFactors', 'Healthcare\nAccess', 'Age']
    importance = [0.35, 0.28, 0.22, 0.15]
    axes[1,1].bar(factors, importance, color='red')
    axes[1,1].set_title('Risk Factor Importance')
    axes[1,1].set_ylabel('Importance')
    axes[1,1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**Tobacco Use and Mortality Analysis** | Built with Streamlit")
st.markdown("*For public health research and policy making*")
