import os
import logging
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

logging.basicConfig(level=logging.INFO)

def train_model():

    print("Loading dataset...")

    df = pd.read_csv(
        "data/spam.csv",
        sep="\t",
        header=None,
        names=["label", "text"]
    )

    X = df["text"]
    y = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    print("Training model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, predictions))

    print(classification_report(y_test, predictions))

    os.makedirs("model", exist_ok=True)

    joblib.dump(model, "model/spam_model.joblib")

    print("Model saved successfully!")


if __name__ == "__main__":
    train_model()
