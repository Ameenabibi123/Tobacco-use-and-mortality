# Test script for Tobacco Mortality Project
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully")

# Load datasets
try:
    admissions_df = pd.read_csv('admissions.csv')
    fatalities_df = pd.read_csv('fatalities.csv')
    metrics_df = pd.read_csv('metrics.csv')
    prescriptions_df = pd.read_csv('prescriptions.csv')
    smokers_df = pd.read_csv('smokers.csv')

    print("Datasets loaded successfully")
    print(f"Admissions shape: {admissions_df.shape}")
    print(f"Fatalities shape: {fatalities_df.shape}")
    print(f"Metrics shape: {metrics_df.shape}")
    print(f"Prescriptions shape: {prescriptions_df.shape}")
    print(f"Smokers shape: {smokers_df.shape}")
except Exception as e:
    print(f"Error loading datasets: {e}")

print("Test script completed successfully")
