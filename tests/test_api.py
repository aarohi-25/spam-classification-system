from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_spam_prediction():
    response = client.post(
        "/predict",
        json={"text": "Congratulations! You have won a free prize. Claim now!"}
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "spam"


def test_ham_prediction():
    response = client.post(
        "/predict",
        json={"text": "Hey, are we meeting for lunch today?"}
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "ham"


def test_invalid_input():
    response = client.post("/predict", json={})

    assert response.status_code == 422
