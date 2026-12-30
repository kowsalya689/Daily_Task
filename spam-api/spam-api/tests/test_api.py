import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api import MAX_BATCH, MAX_TEXT, app  # noqa: E402

SPAM = "WINNER!! You have won a free prize. Call 09061701461 now to claim your reward."
HAM = "Are we still meeting for lunch today? Let me know."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the "with" runs the start-up code that loads the model
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_spam_and_normal_messages(client):
    spam = client.post("/predict", json={"text": SPAM}).json()
    ham = client.post("/predict", json={"text": HAM}).json()
    assert spam["label"] == "spam" and spam["spam_probability"] > 0.5
    assert ham["label"] == "ham" and ham["spam_probability"] < 0.5


def test_probability_is_between_0_and_1(client):
    for text in [SPAM, HAM, "ok", "a" * MAX_TEXT, "12345 !!! ???"]:
        p = client.post("/predict", json={"text": text}).json()["spam_probability"]
        assert 0 <= p <= 1


def test_non_english_and_emoji_text_does_not_crash(client):
    for text in ["नमस्ते, कैसे हो?", "你好，你今天好吗？", "😀😀😀", "Hola, ¿nos vemos mañana?"]:
        assert client.post("/predict", json={"text": text}).status_code == 200


def test_same_input_gives_same_answer(client):
    first = client.post("/predict", json={"text": SPAM}).json()
    assert client.post("/predict", json={"text": SPAM}).json() == first


@pytest.mark.parametrize("body", [
    {},                               # field missing
    {"text": ""},                     # empty
    {"text": "a" * (MAX_TEXT + 1)},   # too long
    {"text": 123},                    # wrong type
    {"text": None},                   # null
    {"text": "     "},              # only spaces
    {"message": "hello"},             # wrong field name
])
def test_bad_single_requests_are_rejected_with_422(client, body):
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert "detail" in response.json()


def test_request_that_is_not_json_is_rejected(client):
    assert client.post("/predict", content="just some text").status_code == 422


def test_batch_keeps_the_order(client):
    results = client.post("/predict/batch", json={"texts": [SPAM, HAM, SPAM]}).json()
    assert [r["label"] for r in results] == ["spam", "ham", "spam"]


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"texts": ["hi"] * MAX_BATCH}).status_code == 200
    assert client.post("/predict/batch", json={"texts": ["hi"] * (MAX_BATCH + 1)}).status_code == 422
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422


def test_batch_rejects_blank_or_too_long_items(client):
    assert client.post("/predict/batch", json={"texts": [HAM, "   "]}).status_code == 422
    assert client.post("/predict/batch", json={"texts": [HAM, "a" * (MAX_TEXT + 1)]}).status_code == 422


def test_unknown_route_and_wrong_method(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/predict").status_code == 405


def test_docs_are_available(client):
    assert client.get("/docs").status_code == 200
    assert "/predict/batch" in client.get("/openapi.json").json()["paths"]
