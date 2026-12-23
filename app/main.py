
import joblib
from fastapi import FastAPI
from app.schema import Message
# Load trained model
model = joblib.load("model/spam_model.joblib")

app = FastAPI(
    title="Spam Classification API",
    description="Spam detection using TF-IDF and Machine Learning",
    version="1.0.0"
)

# Input format

# Home endpoint
@app.get("/")
def home():
    return {"message": "Spam Classification API is running"}

# Prediction endpoint
@app.post("/predict")
def predict_spam(message: Message):

    prediction = model.predict([message.text])[0]

    probability = model.predict_proba([message.text])[0][1]

    result = "spam" if prediction == 1 else "ham"

    return {
        "message": message.text,
        "prediction": result,
        "spam_probability": round(float(probability), 4)
    }

# Health endpoint
@app.get("/health")
def health():
    return {"status": "healthy"}
