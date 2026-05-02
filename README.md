# 💳 Credit Card Fraud Detection System

## 📌 Project Overview
This project aims to build a **Machine Learning-based Credit Card Fraud Detection System** that can identify fraudulent transactions from normal ones.  
Due to the highly imbalanced nature of fraud data, this project focuses on **robust preprocessing, imbalance handling, and model evaluation techniques** used in real-world banking systems.

---

## 🚨 Problem Statement
Credit card fraud is a major issue in the financial sector, leading to significant monetary losses.  
The challenge is to detect fraudulent transactions accurately while minimizing false positives.

---

## 🎯 Objectives
- Detect fraudulent transactions using Machine Learning
- Handle **highly imbalanced data**
- Compare multiple models
- Evaluate using proper metrics (Precision, Recall, ROC-AUC)
- Build a **real-world inspired fraud detection pipeline**

---

## 📊 Dataset
- Source: Kaggle Credit Card Fraud Detection Dataset  
- Transactions: 284,807  
- Fraud Cases: 492 (Highly Imbalanced)  

> Note: Dataset is not included in this repository due to size constraints. Please download it from Kaggle.

---

## 🛠️ Tech Stack

### 🔹 Programming Language
- Python

### 🔹 Libraries
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Imbalanced-learn (SMOTE)
- Joblib

---

## 🧠 Machine Learning Models
- Logistic Regression
- Random Forest Classifier

---

## ⚙️ Project Workflow
Transaction Data → Data Cleaning → Feature Engineering →Scaling → Imbalance Handling (SMOTE) → Model Training →
Evaluation → Prediction → Alert System


---

## 🏗️ Project Structure
Credit-Card-Fraud-Detection/
│
├── data/
│ ├── raw/
│ └── processed/
│
├── notebooks/
├── src/
├── models/
├── outputs/
├── images/
│
├── README.md
├── requirements.txt
└── main.py

---

## ⚖️ Handling Imbalanced Data
Fraud datasets are highly imbalanced.  
To address this, we used:
- SMOTE (Synthetic Minority Oversampling Technique)

---

## 📈 Evaluation Metrics
Accuracy is not reliable for fraud detection.  
We use:

- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

---

## 📊 Results
- Random Forest outperformed Logistic Regression
- High Recall achieved for fraud detection
- Balanced trade-off between Precision and Recall

---

## 🚀 How to Run the Project

### 1️⃣ Clone Repository
git clone https://github.com/malavikap-596/credit-card-fraud-detection.git
cd credit-card-fraud-detection

### 2️⃣ Install Dependencies
pip install -r requirements.txt

### 3️⃣ Add Dataset
- Download dataset from Kaggle
- Place it inside:
   data/raw/creditcard.csv

### 4️⃣ Run the Project
python main.py

---

## 📸 Outputs (Add Screenshots)

Include the following images in the `images/` folder:
- Class distribution
- Correlation heatmap
- Confusion matrix
- ROC curve

---

## 🌐 Future Improvements
- Deploy using Streamlit / Flask
- Real-time transaction simulation
- Use advanced models (XGBoost, Neural Networks)
- Add API integration

---

## 💼 Use Cases
- Banking fraud detection systems
- FinTech risk analysis
- Real-time transaction monitoring

---

## 🧠 Key Learnings
- Handling imbalanced datasets
- Model evaluation beyond accuracy
- End-to-end ML pipeline design
- Real-world fraud detection concepts

---

## 🙌 Acknowledgement
- Kaggle for dataset  
- Open-source ML community  

---

## 📬 Contact
For queries or collaboration:

- LinkedIn: linkedin.com/in/malavika-p-5977b0316  
- Email: malavikap096@gmail.com

---

## ⭐ If you found this project useful, consider giving it a star!