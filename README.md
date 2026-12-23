# Spam Classification System

A Machine Learning-based Spam Classification System that identifies whether an SMS message is Spam or Ham (Normal Message).

The project uses TF-IDF for text feature extraction, a Machine Learning classifier for prediction, and FastAPI to expose predictions through REST API endpoints.

## Features

- SMS Spam Detection
- Text preprocessing and TF-IDF vectorization
- Machine Learning model training
- REST API using FastAPI
- Spam probability prediction
- Input validation
- Automated testing using Pytest
- Containerization using Podman

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- FastAPI
- Uvicorn
- Joblib
- Pytest
- HTTPX
- Podman

## Model Performance

- Dataset: SMS Spam Collection
- Accuracy: 97.31%

## Project Structure

```text
spam-classifier/
│
├── app/
│   ├── main.py
│   └── schema.py
│
├── data/
│   └── spam.csv
│
├── model/
│   └── spam_model.joblib
│
├── tests/
│   └── test_api.py
│
├── train.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd spam-classifier
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install pytest httpx
```

## Train the Model

```bash
python train.py
```

## Run the API

```bash
uvicorn app.main:app --reload
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Home endpoint |
| GET | /health | Health check |
| POST | /predict | Predict spam or ham |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Example Prediction

Request:

```json
{
  "text": "Congratulations! You have won a free prize. Claim now!"
}
```

Response:

```json
{
  "message": "Congratulations! You have won a free prize. Claim now!",
  "prediction": "spam",
  "spam_probability": 0.9811
}
```

## Run Automated Tests

```bash
python -m pytest -v
```

## Containerization

Build the container image:

```bash
podman build -t spam-classifier .
```

Run the container:

```bash
podman run -d -p 8000:8000 --name spam-api spam-classifier
```

## Author

Developed as a Machine Learning and API development project.
