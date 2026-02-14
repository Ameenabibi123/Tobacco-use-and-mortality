#!/usr/bin/env python
# Simplified training script - trains model and saves without SHAP analysis

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("Loading datasets...")

# Load datasets
admissions_df = pd.read_csv('admissions.csv')
fatalities_df = pd.read_csv('fatalities.csv')
metrics_df = pd.read_csv('metrics.csv')
prescriptions_df = pd.read_csv('prescriptions.csv')
smokers_df = pd.read_csv('smokers.csv')

print("Processing data...")

# Clean and preprocess data
# For smokers data, melt to long format
smokers_melted = pd.melt(smokers_df, id_vars=['Year', 'Method', 'Sex'],
                        value_vars=['16 and Over', '16-24', '25-34', '35-49', '50-59', '60 and Over'],
                        var_name='Age Group', value_name='Smoking Prevalence')

# Filter for weighted data (more recent)
smokers_weighted = smokers_melted[smokers_melted['Method'] == 'Weighted']

# Aggregate smoking prevalence by year and sex
smoking_agg = smokers_weighted.groupby(['Year', 'Sex'])['Smoking Prevalence'].mean().reset_index()

# For fatalities, focus on attributable deaths
fatalities_attr = fatalities_df[fatalities_df['Metric'] == 'Attributable number'].copy()
fatalities_attr['Value'] = pd.to_numeric(fatalities_attr['Value'], errors='coerce')
fatalities_attr = fatalities_attr.dropna(subset=['Value'])
fatalities_agg = fatalities_attr.groupby(['Year', 'Sex'])['Value'].sum().reset_index()
fatalities_agg.rename(columns={'Value': 'Attributable Deaths'}, inplace=True)

# For admissions, similar aggregation
admissions_attr = admissions_df[admissions_df['Metric'] == 'Attributable number'].copy()
admissions_attr['Value'] = pd.to_numeric(admissions_attr['Value'], errors='coerce')
admissions_attr = admissions_attr.dropna(subset=['Value'])
admissions_agg = admissions_attr.groupby(['Year', 'Sex'])['Value'].sum().reset_index()
admissions_agg.rename(columns={'Value': 'Attributable Admissions'}, inplace=True)

# Clean prescriptions data
prescriptions_df['Year'] = prescriptions_df['Year'].astype(str).str.split('/').str[0].astype(int)

# Clean metrics data
metrics_df['Year'] = metrics_df['Year'].astype(int)

# Clean other dataframes
smoking_agg['Year'] = smoking_agg['Year'].astype(int)
fatalities_agg['Year'] = fatalities_agg['Year'].astype(int)
admissions_agg['Year'] = admissions_agg['Year'].astype(str).str.split('/').str[0].astype(int)

# Merge datasets
merged_df = pd.merge(smoking_agg, fatalities_agg, on=['Year', 'Sex'], how='inner')
merged_df = pd.merge(merged_df, admissions_agg, on=['Year', 'Sex'], how='inner')
merged_df = pd.merge(merged_df, prescriptions_df, on='Year', how='left')
merged_df = pd.merge(merged_df, metrics_df, on='Year', how='left')

# Fill missing values
merged_df.fillna(method='ffill', inplace=True)

print(f"Merged data shape: {merged_df.shape}")

# Create target variable
merged_df['High Mortality'] = (merged_df['Attributable Deaths'] > merged_df['Attributable Deaths'].median()).astype(int)

# Select features
features = ['Smoking Prevalence', 'Affordability of Tobacco Index', 'All Pharmacotherapy Prescriptions', 
           'Household Expenditure on Tobacco', 'Tobacco Price Index Relative to Retail Price Index']

# Encode sex
merged_df['Sex_encoded'] = merged_df['Sex'].map({'Male': 1, 'Female': 0})
features.append('Sex_encoded')

X = merged_df[features]
y = merged_df['High Mortality']

print(f"Features: {features}")
print(f"Target distribution:\n{y.value_counts()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
print("Training Random Forest model...")
model = RandomForestClassifier(random_state=42, n_estimators=100)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\nModel Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")

# Save model and scaler
print("\nSaving model and scaler...")
joblib.dump(model, 'tobacco_mortality_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved successfully!")
print("\nYou can now run the Streamlit app with: streamlit run app.py")
