# 📧 Spam Mail Prediction – Logistic Regression

A machine learning project that classifies emails as spam or not spam (ham) using a Logistic Regression model trained on textual features. The project includes preprocessing steps, TF-IDF feature extraction, model training, evaluation, and a user-friendly interactive interface via Streamlit.

## 🚀 Live Demo

[Spam Mail Prediction App](https://spammailprediction-kuvctyjcggv4jhdthnkwbe.streamlit.app/)

## 📌 Project Overview

Objective: Automatically classify emails as spam or ham using message content.

Model: Logistic Regression – interpretable and well-suited for binary classification.

Workflow Highlights:

Text preprocessing including cleaning, TF-IDF vectorization

Model training and evaluation (accuracy, precision, recall, F1-score)

Streamlit-powered user interface for real-time spam classification

## 📂 Repository Structure

/Spam_Mail_Prediction_Logistic_Regression

│── spam.csv               # Email dataset (spam/ham labels)

│── train_model.ipynb      # Notebook with data workflows and model training

│── app.py                 # Streamlit app for live predictions

│── requirements.txt       # Python dependencies

│── README.md              # Project documentation

## ⚡ Getting Started

### 1. Clone the repository

git clone https://github.com/abhinav744/Spam_Mail_Prediction_Logistic_Regression.git

cd Spam_Mail_Prediction_Logistic_Regression

### 2. (Optional) Create a Virtual Environment

python -m venv venv

source venv/bin/activate  # macOS/Linux

venv\Scripts\activate     # Windows

### 3. Install Dependencies

pip install -r requirements.txt

### 4. Run the Model Training Notebook

jupyter notebook train_model.ipynb

### 5. Run the Streamlit App

streamlit run app.py

## ✅ Model Performance (Typical Results)

Accuracy: ~94%

Precision/Recall/F1-score for 'spam' class: High performance with balanced metrics

Model robustness varies depending on dataset richness and preprocessing

## 🔮 Future Enhancements

Add hyperparameter tuning (e.g., regularization)

Compare with advanced models like Random Forest or SVM

Visualize results, e.g., confusion matrix, ROC-AUC curves
