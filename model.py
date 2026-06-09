# ============================================================================
# PROJECT NAME: Phishing Email Detection Model
# AUTHOR      : Harsh Kumar
# LANGUAGE    : Python
# LIBRARIES   : Scikit-learn
# ============================================================================

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. DATASET CREATION (Inbuilt for easy execution)
# 0 = Safe Email, 1 = Phishing Email
emails = [
    "Hey, are we still meeting for lunch today?",
    "URGENT: Your bank account is locked. Click here to verify your identity now!",
    "Get a free $500 Amazon gift card! Click this link immediately.",
    "Can you please send me the project report by tomorrow morning?",
    "Dear customer, secure your account by resetting your password on this link.",
    "Congratulations! You have won a lottery ticket. Claim your cash prize now.",
    "Please review the attached invoice for your recent purchase.",
    "OFFICIAL NOTICE: Verify your login details within 24 hours or account suspended."
]

labels = [0, 1, 1, 0, 1, 1, 0, 1]  # 0: Safe, 1: Phishing

print("==================================================")
# INITIALIZING MACHINE LEARNING WORKFLOW
print("          PHISHING EMAIL DETECTION MODEL          ")
print("==================================================")
print(f"Total emails loaded for training/testing: {len(emails)}")

# 2. SPLITTING DATA (Training and Testing)
X_train, X_test, y_train, y_test = train_test_split(emails, labels, test_size=0.25, random_state=42)

# 3. FEATURE EXTRACTION (Converting Text to Numbers)
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# 4. TRAINING THE MODEL (Using Naive Bayes Classifier)
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)
print("[+] Model training completed successfully.")

# 5. MODEL EVALUATION (Accuracy & Confusion Matrix)
y_pred = model.predict(X_test_vectorized)
accuracy = accuracy_score(y_test, y_pred)

print("\n==================================================")
print("               MODEL PERFORMANCE                  ")
print("==================================================")
print(f"Accuracy Score: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Safe Email", "Phishing Email"]))

# 6. LIVE TESTING FUNCTION
def test_new_email(text):
    vectorized_text = vectorizer.transform([text])
    prediction = model.predict(vectorized_text)
    if prediction[0] == 1:
        return "PHISHING / SPAM (Danger)"
    else:
        return "SAFE EMAIL"

print("\n==================================================")
print("             TESTING ON NEW EMAILS                ")
print("==================================================")

# Testing with an example
test_email_1 = "Click here to claim your reward before it expires!"
print(f"Email: '{test_email_1}'")
print(f"Prediction: {test_new_email(test_email_1)}")

test_email_2 = "Hello Harsh, hope you are doing well."
print(f"\nEmail: '{test_email_2}'")
print(f"Prediction: {test_new_email(test_email_2)}")
print("==================================================")
