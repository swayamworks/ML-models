# Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


# Step 2: Load Dataset
data = pd.read_csv("banking_loan_dataset.csv")

print("First 5 rows of dataset:")
print(data.head())


# Step 3: Understand Dataset Structure
print("\nDataset Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())


# Step 4: Identify Missing Values
print("\nMissing Values:")
print(data.isnull().sum())

# Handling missing values (if any)
data.fillna(method='ffill', inplace=True)


# Step 5: Check Data Imbalance
print("\nLoan Status Distribution:")
print(data['Loan_Status'].value_counts())

sns.countplot(x='Loan_Status', data=data)
plt.title("Loan Approval Distribution")
plt.show()


# Step 6: Statistical Pattern Analysis

# Income Distribution
sns.histplot(data['ApplicantIncome'], bins=10)
plt.title("Applicant Income Distribution")
plt.show()

# Loan Amount vs Loan Status
sns.boxplot(x='Loan_Status', y='LoanAmount', data=data)
plt.title("Loan Amount vs Loan Status")
plt.show()


# Step 7: Convert Categorical Variables to Numeric
data['Gender'] = data['Gender'].map({'Male':1, 'Female':0})
data['Married'] = data['Married'].map({'Yes':1, 'No':0})
data['Loan_Status'] = data['Loan_Status'].map({'Y':1, 'N':0})


# Step 8: Define Features and Target
X = data[['Gender','Married','ApplicantIncome','LoanAmount','Credit_History']]
y = data['Loan_Status']


# Step 9: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


# Step 10: Train Model
model = LogisticRegression()
model.fit(X_train, y_train)


# Step 11: Make Predictions
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)


# Step 12: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# Step 13: Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Evaluation Metrics")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# Step 14: Confusion Matrix Visualization
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()