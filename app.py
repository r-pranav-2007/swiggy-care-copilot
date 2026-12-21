"""Swiggy Care Copilot API (Part F). Localhost only.

Start: .venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
"""
import math
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
_sessions = {}              # session_id -> Memory (in process memory; lost on restart)
_lock = threading.Lock()    # models and Memory objects are shared between request threads


class OrderInput(BaseModel):
    """The cleaned-order fields predict_one needs (everything except refund_requested)."""

    order_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)
    order_date: str = Field(description="DD-MM-YYYY")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0, allow_inf_nan=False)
    delivery_distance_km: float = Field(gt=0, le=14, allow_inf_nan=False)  # distance bands cover 0 to 14 km
    promised_eta_min: int = Field(ge=1)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: Optional[float] = Field(default=None, ge=2.5, le=5.0)
    customer_age: Optional[float] = Field(default=None, ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0, allow_inf_nan=False)

    @field_validator("order_date")
    @classmethod
    def _valid_date(cls, v):
        if not re.fullmatch(r"\d{2}-\d{2}-\d{4}", v):
            raise ValueError("order_date must be DD-MM-YYYY")
        datetime.strptime(v, "%d-%m-%Y")
        return v


class TriageInput(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return v


class AskInput(BaseModel):
    message: str
    session_id: str = Field(min_length=1)

    @field_validator("session_id")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("session_id must not be blank")
        return v


def clear_session(session_id):
    """Delete one session's memory (key facts, buffer, vectors). Returns False if there is no such session."""
    with _lock:
        session = _sessions.pop(session_id, None)
        if session is None:
            return False
        session.key_facts.clear()
        session.buffer.clear()
        session.vectors.clear()
        return True


@asynccontextmanager
async def lifespan(_app):
    """Load the models before serving, so the first request is not slowed by model loading."""
    from src.predict import _model
    from src.rag import retrieve
    _model(MODEL_VERSION)
    classify_ticket("warm up")
    retrieve("warm up", k=1)
    yield


app = FastAPI(title="Swiggy Care Copilot", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_payload(_request: Request, exc: RequestValidationError):
    errors = [{"loc": [str(p) for p in e["loc"]], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "invalid request", "detail": errors})


@app.exception_handler(Exception)
async def internal_error(_request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "internal server error", "type": type(exc).__name__})


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    row = order.model_dump()
    for k in ("restaurant_rating", "customer_age"):
        if row[k] is None:
            row[k] = math.nan  # filled with the training medians inside predict_one
    with _lock:
        p = predict_one(row, version=MODEL_VERSION)
    return {"order_id": order.order_id, "risk_probability": p, "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD), "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(body: TriageInput):
    with _lock:
        category, confidence = classify_ticket(body.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(body: AskInput):
    with _lock:
        session = _sessions.get(body.session_id)
        if session is None:
            session = _sessions[body.session_id] = Memory()
        result = run_agent(body.message, session)
    return {"answer": result["answer"], "trace": result["trace"], "tools_called": result["tools_called"]}


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    if not clear_session(session_id):
        return JSONResponse(status_code=404, content={"error": "unknown session", "session_id": session_id})
    return {"session_id": session_id, "deleted": True}
