# 📊 Customer Churn Prediction

## 📌 Project Overview

Customer Churn Prediction is an end-to-end machine learning project designed to predict whether a telecom customer is likely to discontinue their services.

The project uses customer demographics, subscription details, payment information, service usage and support history to identify customers at risk of churn.

Eight machine learning classification algorithms were trained and evaluated. The best-performing model was integrated into an interactive Streamlit web application for real-time predictions.

## 🎯 Business Objective

- Identify customers who are likely to discontinue services.
- Understand customer behavior and churn patterns.
- Support data-driven customer retention strategies.
- Help businesses prioritize customers at high risk of churn.

## 🛠️ Technologies Used

| Category | Technologies |
|----------|-------------|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Boosting Algorithms | XGBoost, LightGBM |
| Model Serialization | Pickle |
| Web Application | Streamlit |
| Version Control | Git, GitHub |

## 📂 Dataset Information

The dataset contains telecom customer information and their corresponding churn status.

| Description | Value |
|-------------|-------|
| Total Records | 2,015 |
| Total Columns | 11 |
| Duplicate Records | 14 |
| Records After Cleaning | 2,001 |
| Input Features | 9 |
| Target Variable | Churn |
| Problem Type | Binary Classification |
| Training Records | 1,600 |
| Testing Records | 401 |

### Dataset Features

| Feature | Description |
|---------|-------------|
| CustomerID | Unique customer identifier |
| Age | Customer age |
| Tenure_Months | Duration of customer subscription |
| ContractType | Type of customer contract |
| InternetService | Type of internet service |
| TechSupport | Technical support availability |
| PaymentMethod | Customer payment method |
| MonthlyCharges | Monthly subscription charges |
| TotalCharges | Total accumulated charges |
| NumSupportCalls | Number of customer support calls |
| Churn | Customer churn status (Yes/No) |

## 🔄 Machine Learning Project Life Cycle

### 1. Data Collection

- Loaded the customer churn dataset using Pandas.
- Examined dataset dimensions and data types.
- Identified numerical and categorical features.

### 2. Exploratory Data Analysis (EDA)

- Analyzed customer churn distribution.
- Identified missing values and duplicate records.
- Examined numerical distributions and potential outliers.
- Visualized customer behavior using Matplotlib and Seaborn.
- Analyzed churn patterns across different contract types.

### 3. Data Preprocessing

- Removed duplicate records.
- Removed unnecessary customer identifiers.
- Handled missing numerical values using Median Imputation.
- Handled missing categorical values using Mode Imputation.
- Applied Ordinal Encoding to categorical features.
- Applied Label Encoding to the target variable.
- Applied StandardScaler to selected numerical features.

### 4. Train-Test Split

- Training Data – 80%
- Testing Data – 20%
- Random State – 42

Preprocessing transformations were fitted exclusively on training data to prevent data leakage.

### 5. Model Training

Eight machine learning classification algorithms were implemented.

- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- AdaBoost Classifier
- XGBoost Classifier
- LightGBM Classifier

### 6. Model Evaluation

The models were evaluated using the following classification metrics.

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

## 📈 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Gradient Boosting** | **72.6%** | **70.4%** | **76.8%** | **0.734** | 0.784 |
| Random Forest | 70.6% | 68.9% | 73.7% | 0.712 | 0.772 |
| AdaBoost | 70.6% | 68.3% | 75.3% | 0.716 | **0.799** |
| LightGBM | 69.6% | 67.1% | 75.3% | 0.710 | 0.772 |
| Logistic Regression | 68.8% | 66.7% | 73.7% | 0.700 | 0.756 |
| SVM | 67.8% | 67.7% | 66.7% | 0.672 | 0.762 |
| XGBoost | 67.8% | 65.8% | 72.7% | 0.691 | 0.752 |
| Decision Tree | 59.9% | 59.0% | 61.1% | 0.600 | 0.599 |

## 🏆 Best Performing Model

### Gradient Boosting Classifier

| Evaluation Metric | Score |
|-------------------|-------|
| Training Accuracy | 79.9% |
| Testing Accuracy | 72.6% |
| Precision | 70.4% |
| Recall | 76.8% |
| F1 Score | 73.4% |
| ROC-AUC Score | 78.4% |

Gradient Boosting was selected based on its highest classification accuracy among the eight evaluated models.

The model successfully identified 152 out of 198 customers who churned in the comparison dataset.

The same comparison split was used for model selection. Further validation on independent data would help establish production performance.

## 💡 Key Business Insights

| Contract Type | Total Customers | Churned | Churn Rate |
|---------------|----------------|---------|------------|
| Month-to-month | 1,094 | 712 | 65.1% |
| One year | 523 | 171 | 32.7% |
| Two year | 384 | 133 | 34.6% |

- Month-to-month customers recorded the highest churn rate.
- One-year contract customers recorded the lowest churn rate.
- Month-to-month customers exhibited approximately twice the churn rate of one-year contract customers.
- Businesses could investigate targeted retention strategies for customers with short-term contracts.

## 🚀 Model Deployment

The trained machine learning pipeline was serialized using Pickle and integrated into a Streamlit web application.

The saved model contains the fitted preprocessing transformations, trained classifier, target encoder and evaluation results.

### Application Features

#### 🔮 Customer Churn Prediction

- Interactive customer input form.
- Real-time churn prediction.
- Churn probability calculation.
- Customer retention risk visualization.

#### 📊 Model Performance Dashboard

- Comparison of eight machine learning models.
- Classification evaluation metrics.
- Model accuracy visualization.
- Best-performing model identification.

#### 🗂️ Dataset Explorer

- Dataset preview.
- Customer churn distribution.
- Contract-wise churn analysis.
- Monthly charges distribution.

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[Customer Dataset] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Train-Test Split]
    D --> E[Data Preprocessing and Feature Engineering]
    E --> F[Training 8 ML Models]
    F --> G[Model Evaluation]
    G --> H[Best Model Selection]
    H --> I[Model Serialization]
    I --> J[Streamlit Application]
    J --> K[Customer Churn Prediction]
```

## 📁 Project Structure

| File | Description |
|------|-------------|
| app.py | Streamlit web application |
| customer_churn_dataset.csv | Customer churn dataset |
| end_to_end_customer_churn.py | Machine learning training pipeline |
| churn_model.pkl | Trained model and preprocessing pipeline |
| requirements.txt | Application dependencies |
| requirements-train.txt | Additional training dependencies |
| test_app.py | Automated application tests |
| README.md | Project documentation |

## ⚙️ Installation and Execution

### Step 1. Clone the Repository

```bash
git clone https://github.com/nelavallivinaykumar/customer_churn.git
```

### Step 2. Navigate to the Project Directory

```bash
cd customer_churn
```

### Step 3. Create a Virtual Environment

```bash
python3.12 -m venv .venv
```

### Step 4. Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### Step 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

## 🔮 Future Enhancements

- Hyperparameter tuning using GridSearchCV and Optuna.
- Cross-validation for improved model evaluation.
- Model explainability using SHAP.
- Batch customer churn prediction using CSV uploads.
- Model monitoring and data drift detection.
- Experiment tracking using MLflow.
- REST API development using FastAPI.
- Docker-based containerization.

## 📚 Skills Demonstrated

- Python Programming
- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Feature Engineering
- Statistical Analysis
- Machine Learning
- Classification Algorithms
- Ensemble Learning
- Model Evaluation and Selection
- Machine Learning Pipelines
- Model Serialization
- Data Visualization
- Streamlit Application Development

## 👨‍💻 Author

**Vinay Kumar Nelavalli**

B.Tech – Computer Science and Engineering

Aspiring Data Scientist | Machine Learning Engineer | AI Enthusiast

[GitHub Profile](https://github.com/nelavallivinaykumar)
