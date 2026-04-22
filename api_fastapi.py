from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.infer import predict_ticket


app = FastAPI(title="Multilingual Ticket Classifier API", version="1.0.0")


class TicketInput(BaseModel):
    subject: str
    body: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: TicketInput) -> dict:
    return predict_ticket(payload.subject, payload.body)
