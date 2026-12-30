"""A web API that tells you whether a text message is spam.

Run:  uvicorn api:app --reload      then open http://127.0.0.1:8000/docs
"""
import os
from contextlib import asynccontextmanager
from typing import Annotated

import joblib
from fastapi import FastAPI
from pydantic import AfterValidator, BaseModel, Field

from train import MODEL_FILE, main as train_model

MAX_TEXT = 2000   # characters per message
MAX_BATCH = 100   # messages per batch request
THRESHOLD = 0.5   # a message is "spam" when its spam probability is at least this


@asynccontextmanager
async def lifespan(app):
    if not os.path.exists(MODEL_FILE):
        train_model()  # first run: download the data, train and save the model
    app.state.model = joblib.load(MODEL_FILE)
    yield


app = FastAPI(
    title="Spam Detector API",
    description="Send a text message, get back whether it looks like spam. A learning project.",
    version="1.0.0",
    lifespan=lifespan,
)


def not_blank(text):
    if not text.strip():
        raise ValueError("text must not be empty or only spaces")
    return text


# one rule for every message, used by both endpoints
Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT), AfterValidator(not_blank)]


class Message(BaseModel):
    text: Text = Field(..., examples=["You won a free prize! Call now to claim."])


class Messages(BaseModel):
    texts: list[Text] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    label: str = Field(..., description='"spam" or "ham" (a normal message)')
    spam_probability: float = Field(..., ge=0, le=1)


def predict(model, texts):
    probabilities = model.predict_proba(texts)[:, 1]
    return [Prediction(label="spam" if p >= THRESHOLD else "ham", spam_probability=round(float(p), 4)) for p in probabilities]


@app.get("/health")
def health():
    """Is the service running and is the model loaded?"""
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict", response_model=Prediction)
def predict_one(message: Message):
    """Classify one message."""
    return predict(app.state.model, [message.text])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_many(messages: Messages):
    """Classify up to 100 messages in one request. The results are in the same order as the input."""
    return predict(app.state.model, messages.texts)
