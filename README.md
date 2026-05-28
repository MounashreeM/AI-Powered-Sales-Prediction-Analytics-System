
AI-Powered Sales Prediction &amp; Analytics System
# main.py

from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = FastAPI(title="AI Spam Detection API")

# -----------------------------------
# Training Data
# -----------------------------------

messages = [
    "Win money now",
    "Claim your free prize",
    "Limited offer click now",
    "Hello how are you",
    "Let's meet tomorrow",
    "Project meeting at 5 PM",
    "Congratulations you won lottery",
    "Free recharge available",
]

labels = [
    "spam",
    "spam",
    "spam",
    "ham",
    "ham",
    "ham",
    "spam",
    "spam"
]

# -----------------------------------
# Convert Text to Numbers
# -----------------------------------

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(messages)

# -----------------------------------
# Train AI Model
# -----------------------------------

model = MultinomialNB()
model.fit(X, labels)

# -----------------------------------
# Request Schema
# -----------------------------------

class MessageInput(BaseModel):
    message: str

# -----------------------------------
# Home Route
# -----------------------------------

@app.get("/")
def home():
    return {
        "message": "AI Spam Detection API Running"
    }

# -----------------------------------
# Predict Spam or Ham
# -----------------------------------

@app.post("/predict")
def predict_spam(data: MessageInput):

    transformed_message = vectorizer.transform([data.message])

    prediction = model.predict(transformed_message)

    return {
        "message": data.message,
        "prediction": prediction[0]
    }

# -----------------------------------
# Training Data Route
# -----------------------------------

@app.get("/training-data")
def training_data():
    return {
        "messages": messages,
        "labels": labels
    }
