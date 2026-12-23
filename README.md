# SMS Spam Classification System

A Machine Learning-based SMS Spam Detection System that classifies text messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing and Machine Learning.

## Features

- SMS spam detection using Machine Learning.
- Text processing using TF-IDF Vectorization.
- Classification using Scikit-learn.
- REST API built with FastAPI.
- Input validation using Pydantic.
- Containerized application using Podman/Docker.
- Health-check endpoint.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- FastAPI
- Uvicorn
- Pydantic
- Joblib
- Podman/Docker

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.31% |
| Spam Precision | 88% |
| Spam Recall | 93% |
| Spam F1-score | 90% |

*Results are based on the current test dataset.*

## Project Structure

```text
spam-classifier/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schema.py
├── data/
│   └── spam.csv
├── model/
│   └── spam_model.joblib
├── tests/
│   └── test_api.py
├── train.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/aarohi-25/spam-classification-system.git
cd spam-classification-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
uvicorn app.main:app --reload
```

### 5. Access API documentation

Open:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home endpoint |
| POST | `/predict` | Predict spam or ham |
| GET | `/health` | Health check |

## Example API Request

```json
{
  "text": "Congratulations! You have won a free prize."
}
```

## Example Response

```json
{
  "message": "Congratulations! You have won a free prize.",
  "prediction": "spam",
  "spam_probability": 0.98
}
```

*The probability above is illustrative.*

## Future Improvements

- Add a web-based user interface.
- Deploy the API to a cloud platform.
- Improve model performance.
- Add more comprehensive automated tests.

## Author

**Aarohi Sharma**

B.Tech – Artificial Intelligence and Data Science
