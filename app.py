# app.py
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Streamlit Page Config (MUST BE FIRST)
# -------------------------------
st.set_page_config(page_title="📧 Spam Mail Classifier", page_icon="📨", layout="centered")

# -------------------------------
# Load Data and Train Model
# -------------------------------
@st.cache_resource
def train_model():
    raw_mail_data = pd.read_csv('mail_data.csv')
    mail_data = raw_mail_data.where((pd.notnull(raw_mail_data)), '')

    # Encode labels
    mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
    mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1

    X = mail_data['Message']
    Y = mail_data['Category'].astype('int')

    # Feature extraction
    vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    X_features = vectorizer.fit_transform(X)

    # Train model
    model = LogisticRegression()
    model.fit(X_features, Y)

    return model, vectorizer

model, feature_extraction = train_model()

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📧 Spam Mail Classifier")
st.write("A simple machine learning app to detect whether a mail is **Spam or Ham**.")

st.markdown("---")

# Input box
input_mail = st.text_area("✍️ Enter the mail content:", height=150)

if st.button("🔍 Check Mail"):
    if input_mail.strip() == "":
        st.warning("⚠️ Please enter a mail text.")
    else:
        input_data_features = feature_extraction.transform([input_mail])
        prediction = model.predict(input_data_features)

        if prediction[0] == 1:
            st.success("✅ This is a **Ham Mail** (Safe).")
        else:
            st.error("🚨 This is a **Spam Mail** (Suspicious).")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Logistic Regression")
