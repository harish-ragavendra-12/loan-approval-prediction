# 🏦 Loan Approval Prediction System

## 📌 Project Overview

Loan Approval Prediction System is a Machine Learning-based application developed using Python, Scikit-Learn, and Streamlit. The system analyzes applicant information and predicts whether a loan application is likely to be approved or rejected.

The project helps financial institutions automate the initial loan screening process by evaluating applicant details such as income, education, employment status, credit history, loan amount, and other relevant factors.

The application provides an interactive dashboard for data analysis, model evaluation, and real-time loan approval prediction.

---

## 🎯 Project Objectives

- Automate loan approval prediction using Machine Learning.
- Analyze applicant data and identify important approval factors.
- Reduce manual effort in loan screening.
- Improve decision-making through predictive analytics.
- Provide real-time loan approval predictions through a user-friendly interface.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

---

## 📂 Project Structure

```text
loan_approval_prediction/
│
├── data/
│   └── loan_data.csv
│
├── models/
│   ├── loan_approval_model.pkl
│   └── scaler.pkl
│
├── src/
│   ├── check_encoders.py
│   ├── eda.py
│   ├── evaluate_model.py
│   ├── feature_importance.py
│   ├── preprocessing.py
│   └── train_model.py
│
├── visualizations/
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── credit_score_distribution.png
│   ├── feature_importance.png
│   ├── loan_amount_distribution.png
│   └── loan_status_distribution.png
│
├── app.py
├── README.md
└── requirements.txt
```

---

## 📊 Dataset Features

The dataset contains the following applicant details:

- Gender
- Marital Status
- Dependents
- Education
- Self Employed
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area
- Loan Status (Target Variable)

---

## 🔄 Project Workflow

### 1. Data Collection
- Load loan applicant dataset.
- Inspect and understand data structure.

### 2. Data Preprocessing
- Handle missing values.
- Encode categorical variables.
- Scale numerical features if required.
- Split data into training and testing datasets.

### 3. Exploratory Data Analysis (EDA)
- Analyze applicant demographics.
- Study loan approval patterns.
- Visualize feature distributions and relationships.

### 4. Model Building
- Train Machine Learning models.
- Compare model performance.
- Select the best-performing model.

### 5. Model Evaluation
- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve

### 6. Loan Prediction
- Accept applicant details through Streamlit UI.
- Predict loan approval status in real time.

---

## 🤖 Machine Learning Models

The following models can be used and compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The best-performing model is saved and used for deployment.

---

## 📈 Visualizations

The project includes:

- Loan Approval Distribution
- Applicant Income Analysis
- Credit History Analysis
- Correlation Heatmap
- Feature Importance Chart
- Confusion Matrix
- ROC Curve

---

## 🚀 How to Run the Project

### Clone the Repository

```bash
git clone https://github.com/harish-ragavendra-12/loan-approval-prediction.git
cd loan_approval_prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Model Training

```bash
python src/model_training.py
```

### Run Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

---

## 📋 Key Features

✅ Data Cleaning and Preprocessing

✅ Exploratory Data Analysis (EDA)

✅ Machine Learning-Based Loan Prediction

✅ Model Performance Evaluation

✅ Feature Importance Analysis

✅ Interactive Streamlit Dashboard

✅ Real-Time Loan Approval Prediction

---

## 🎯 Future Enhancements

- Hyperparameter Tuning
- Model Explainability using SHAP
- Applicant Risk Scoring
- Loan Default Prediction
- Database Integration
- Cloud Deployment (AWS/Azure)

---

## 👨‍💻 Author

**Harish Ragavendra**

---

## ⭐ Project Outcome

The Loan Approval Prediction System leverages Machine Learning techniques to assist financial institutions in making faster and more consistent loan approval decisions by analyzing applicant information and predicting approval outcomes with high accuracy.