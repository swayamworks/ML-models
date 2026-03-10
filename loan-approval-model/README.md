# 🏦 Banking Loan Prediction System

A machine learning pipeline designed to predict loan approval status based on applicant profiles. This project utilizes **Logistic Regression** to classify applicants into "Approved" or "Rejected" categories using features like credit history, income, and marital status.

---

## 📊 Project Overview
In the banking industry, automating the loan eligibility process helps in reducing manual errors and improving operational efficiency. This project performs exploratory data analysis (EDA) and builds a classification model to determine whether a loan should be granted.

### Key Features Analyzed:
* **Credit History:** A record of the applicant's past credit behavior (most significant predictor).
* **Applicant Income:** The monthly/annual income of the primary applicant.
* **Loan Amount:** The total amount requested for the loan.
* **Demographics:** Gender and Marital Status.

---

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Libraries:** * `Pandas` & `NumPy` (Data Manipulation)
    * `Matplotlib` & `Seaborn` (Data Visualization)
    * `Scikit-Learn` (Machine Learning & Evaluation)

---

## 📈 Model Workflow

1.  **Data Preprocessing:** Handled missing values using forward-fill methods and encoded categorical variables (e.g., Gender, Marital Status) into numerical formats.
2.  **Exploratory Data Analysis (EDA):** Visualized income distributions and loan status balance using Seaborn.
3.  **Model Training:** Split the data (70/30) and trained a **Logistic Regression** model.
4.  **Evaluation:** Assessed performance using a Confusion Matrix and standard classification metrics.



---

## 🧪 Evaluation Metrics
The model is evaluated based on the following:

| Metric | Definition |
| :--- | :--- |
| **Accuracy** | Percentage of total correct predictions. |
| **Precision** | Accuracy of positive predictions (Low False Positives). |
| **Recall** | Ability to find all positive instances (Low False Negatives). |
| **F1 Score** | The harmonic mean of Precision and Recall. |

---

## 🚀 How to Run

1. **Install Dependencies** Run this command in your terminal to get the required libraries:
   `pip install pandas numpy matplotlib seaborn scikit-learn`

2. **Prepare the Dataset** Ensure your `banking_loan_dataset.csv` file is in the same folder as your script.

3. **Run the Script** Execute the analysis and train the model:
   `python loan_prediction.py`