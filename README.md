# 📡 TeleChurn Analytics
### Customer Attrition Modeling & Telecom Customer Intelligence

[![Python](https://img.shields.io/badge/Python-3.14-blue)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9.1-orange)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-red)](https://streamlit.io/)

**TeleChurn Analytics investigates the patterns behind telecom customer attrition and translates churn probability into actionable customer intelligence.** Built around customer-level service, contract, billing and demographic data, the project examines attrition behavior, evaluates competing classification models, and deploys a Gradient Boosting pipeline through an interactive dashboard for customer-level risk assessment and portfolio analysis.

Rather than treating churn prediction as a standalone classification exercise, this project connects model evaluation with the business context of customer retention — exploring which customer segments exhibit attrition patterns, how effectively churners can be identified, and how predictive outputs can support retention prioritization.

### ↗ Live Application
**[Explore the TeleChurn Analytics Dashboard](https://telechurn-analytics-tgyw3guak5gfc2ezbsokq5.streamlit.app/)**



---

## 📌 Project Overview

Customer churn is a significant challenge for telecommunications companies. Losing customers impacts recurring revenue, customer acquisition costs, and long-term business growth.

TeleChurn Analytics applies machine learning to customer data to identify churn patterns, evaluate customer behavior, and predict the likelihood of customer attrition.

The project combines data exploration, preprocessing, machine learning model comparison, evaluation, and an interactive Streamlit dashboard into an end-to-end analytics solution.

## 🎯 Objectives

- Analyze customer demographics, subscriptions, services and billing patterns.
- Identify factors associated with customer churn.
- Develop and compare machine learning classification models.
- Evaluate predictive performance using appropriate metrics.
- Provide an interactive dashboard for customer intelligence.
- Support data-driven customer retention decision-making.

## 🧠 Machine Learning Workflow

1. **Data Understanding** – Explore the dataset, feature distributions, customer segments and churn patterns.
2. **Data Preprocessing** – Prepare features for machine learning, including handling categorical and numerical variables.
3. **Exploratory Data Analysis** – Investigate churn behavior through statistical analysis and visualizations.
4. **Model Development** – Train and compare multiple classification algorithms.
5. **Model Evaluation** – Evaluate models using Accuracy, Precision, Recall, F1-score and ROC-AUC.
6. **Model Selection** – Select Gradient Boosting as the final predictive model.
7. **Deployment** – Integrate the trained pipeline into an interactive Streamlit dashboard.

## 🤖 Models Compared

The project explores the following classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

The final selected model is a Gradient Boosting classifier integrated into a preprocessing and prediction pipeline.

## 📊 Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 86.12% |
| Precision | 79.20% |
| Recall | 69.25% |
| F1-Score | 73.89% |
| ROC-AUC | 93.24% |

The classification decision threshold used in the dashboard is **0.45**.

These metrics represent the model's evaluation results on the evaluation data used during model development.

## 📈 Dashboard Features

The interactive Streamlit dashboard is organized into five major sections:

### 1. Executive Overview
- Key business performance indicators.
- Customer churn statistics.
- Overall customer insights.

### 2. Customer Intelligence
- Customer segment analysis.
- Churn distribution.
- Demographic and service-related insights.

### 3. Model Intelligence
- Model performance evaluation.
- Classification metrics.
- Model behavior and predictive insights.

### 4. Prediction Studio
- Individual customer churn prediction.
- Customer risk assessment.
- Prediction probability visualization.

### 5. Batch Prediction
- Batch-level customer churn prediction.
- Risk identification across multiple customers.
- Data-driven retention analysis.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Model serialization |
| Plotly | Interactive visualizations |
| Streamlit | Interactive dashboard and deployment |
| Jupyter Notebook | Exploratory analysis and experimentation |
| Git & GitHub | Version control and project management |

## 📁 Project Structure

TeleChurn-Analytics/
│
├── dashboard/
│   ├── app.py
│   └── styles.py
│
├── data/
│   └── raw/
│       ├── telecom_customer_churn.csv
│       ├── telecom_data_dictionary.csv
│       └── telecom_zipcode_population.csv
│
├── images/
│   ├── Dashboard-overview.png
│   ├── Customer-intelligence.png
│   ├── Model Intelligence.png
│   └── Batch Prediction.png
│
├── models/
│   └── telechurn_gradient_boosting_pipeline.joblib
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 02_preprocessing.ipynb
│
├── requirements.txt
└── .gitignore
```text


## ⚙️ Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Snehase23/TeleChurn-Analytics.git
```

### 2. Navigate to the project directory

```bash
cd TeleChurn-Analytics
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## 📂 Dataset

The project uses telecom customer data containing information related to customer demographics, subscription services, billing, contract details and customer status.

The modeling cohort focuses on customers with the statuses **Churned** and **Stayed**. Customers with the status **Joined** are excluded from the churn classification cohort.

The dataset includes supplementary data files for data dictionary information and geographic population analysis.

## 💡 Business Value

The predictive model can help telecom businesses:

- Identify customers with elevated churn risk.
- Prioritize retention efforts.
- Analyze behavioral patterns associated with attrition.
- Improve customer engagement strategies.
- Support data-driven customer retention decisions.

The model serves as a decision-support tool and should be combined with business context and appropriate retention interventions.

## ⚠️ Limitations

- Predictions are based on the patterns represented in the available dataset.
- Model performance may change when applied to new customer populations.
- Predictive associations do not necessarily imply causal relationships.
- Churn predictions should support, not replace, business judgment.

## 👩‍💻 Author

**Sneha S E**

Computer Science Engineering | Machine Learning | Data Science | Python

---

⭐ If you find this project interesting, feel free to explore the repository and live dashboard.

## Dashboard Preview

### Executive Overview
![Dashboard Overview](images/Dashboard-overview.png)

### Customer Intelligence
![Customer Intelligence](images/Customer-intelligence.png)

### Model Intelligence
![Model Intelligence](images/Model%20Intelligence.png)

### Batch Prediction
![Batch Prediction](images/Batch%20Prediction.png)
