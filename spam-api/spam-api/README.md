# Spam Detector API

A machine learning model served as a **web API**, so that other programs (a phone app, a website, a script) can ask it whether a text message is spam. It is built with **FastAPI**, and has input validation and automated tests.

**Model:** TF-IDF word features + logistic regression (scikit-learn)
**Data:** SMS Spam Collection, 5,171 different messages (12.6% spam)
**Test results (1,035 held-back messages):** 97.9% accuracy; spam precision 0.916 and recall 0.916

| | Precision | Recall |
|---|---|---|
| ham (normal) | 0.988 | 0.988 |
| spam | 0.916 | 0.916 |

Accuracy alone would flatter this model, since 87% of messages are normal. Spam precision and recall are the numbers to watch: about 1 in 12 spam messages is missed, and about 1 in 12 spam flags is a false alarm. Results can differ slightly between library versions.

## Endpoints

| Method and path | What it does |
|---|---|
| `GET /health` | Is the service running and is the model loaded? |
| `POST /predict` | Classify one message |
| `POST /predict/batch` | Classify up to 100 messages at once (results are in the same order) |
| `GET /docs` | Interactive documentation, generated automatically by FastAPI |

Each message must have 1 to 2,000 characters and cannot be only spaces. Anything else gets a `422` response that explains the problem.

## Run it

```bash
pip install -r requirements.txt
uvicorn api:app --reload
```

Then open http://127.0.0.1:8000/docs and try the endpoints. The first start downloads the data and trains the model (a few seconds).

## Try it

**With curl** (real output from the running server):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "WINNER!! You have won a free prize. Call 09061701461 now to claim."}'
# {"label":"spam","spam_probability":0.9913}

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Are we still meeting for lunch today?"}'
# {"label":"ham","spam_probability":0.104}
```

**From Python:** `python example_client.py` sends three messages to the batch endpoint and prints:

```
spam 99%  WINNER!! You have won a free prize. Call 09061701461 no
ham  10%  Are we still meeting for lunch today?
spam 96%  URGENT! Your mobile number has won 2000 pounds. Text CL
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

There are 18 tests, all passing. They check that spam and normal messages are labelled correctly, that probabilities stay between 0 and 1, that the same input always gives the same answer, that non-English text and emoji do not crash it, that batches keep their order, and that bad input is rejected with a `422` (missing, empty, only spaces, too long, wrong type, null, wrong field name, not JSON, batch too big or empty).

Writing the tests found a real bug in my first version: a message made only of spaces was rejected in a batch but accepted by the single endpoint. Both now share one rule.

## Files
- `api.py` is the FastAPI app (endpoints, validation, loading the model at start-up)
- `train.py` trains the model and saves `model.joblib`
- `tests/test_api.py` has the automated tests
- `example_client.py` shows how to call the API from Python
- `requirements.txt` for running, `requirements-dev.txt` for testing

## What I tested, and what I did not
- The 18 tests, and the real server started from scratch (no saved model, it trained itself) and called with curl and the example client.
- I could **not** view the `/docs` page in my test setup, because it loads its styling from a website that my environment blocks. It is generated automatically by FastAPI, and the tests confirm it is served, but I have not seen it rendered.
- The server is not tested under heavy load.

## Limitations
- Trained on English SMS messages from one dataset, so new kinds of spam may be missed.
- There is no login or rate limiting, so it is not ready to be put on the open internet as it is.
- The model is loaded once at start-up. To change it, retrain and restart.

## Ideas to improve
- Add an API key and rate limiting
- Add a Dockerfile and deploy to a free host such as Render or Fly.io
- Log predictions and track how often the model is unsure
- Add a `/explain` endpoint that returns the words that drove the decision
