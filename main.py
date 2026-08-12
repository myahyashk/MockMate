"""
main.py

MockMate — AI Interview Coaching Agent
----------------------------------------
A production-ready FastAPI service that evaluates a candidate's interview
answer using Google's Gemini model and returns structured, actionable
coaching feedback.

Run locally:
    export GEMINI_API_KEY="your-key-here"
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import logging
import os
from typing import List

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from google import genai
from google.genai import types
from google.genai import errors as genai_errors

from prompts import MOCKMATE_SYSTEM_PROMPT

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("mockmate")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-1.5-flash"

# The client is only constructed if a key is present. This lets the app boot
# (e.g. for health checks / docs) even before secrets are configured, while
# the actual coaching endpoint fails fast and clearly if the key is missing.
_client: genai.Client | None = None
if GEMINI_API_KEY:
    _client = genai.Client(api_key=GEMINI_API_KEY)
else:
    logger.warning(
        "GEMINI_API_KEY environment variable is not set. "
        "The /api/agent endpoint will return 503 until it is configured."
    )

# --------------------------------------------------------------------------
# FastAPI app
# --------------------------------------------------------------------------

app = FastAPI(
    title="MockMate Agent API",
    description="AI-powered interview coaching backend using Google Gemini.",
    version="1.0.0",
)

# Adjust allow_origins for your deployment (e.g. your frontend's domain).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------
# Request / Response schemas
# --------------------------------------------------------------------------

VALID_INTERVIEW_TYPES = {"Behavioral", "Technical", "System Design"}


class AgentRequest(BaseModel):
    targetRole: str = Field(
        ..., min_length=2, max_length=200, description="Target job position."
    )
    interviewType: str = Field(
        ..., description="Interview category, e.g. Behavioral, Technical, System Design."
    )
    candidateAnswer: str = Field(
        ...,
        min_length=40,
        max_length=8000,
        description="The candidate's raw response to an interview question.",
    )

    @field_validator("targetRole")
    @classmethod
    def strip_target_role(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("targetRole must not be blank.")
        return v

    @field_validator("interviewType")
    @classmethod
    def validate_interview_type(cls, v: str) -> str:
        v = v.strip()
        if v not in VALID_INTERVIEW_TYPES:
            raise ValueError(
                f"interviewType must be one of: {', '.join(sorted(VALID_INTERVIEW_TYPES))}"
            )
        return v

    @field_validator("candidateAnswer")
    @classmethod
    def strip_candidate_answer(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 40:
            raise ValueError("candidateAnswer must be at least 40 characters long.")
        return v


class AgentResponse(BaseModel):
    score: int = Field(..., ge=0, le=100)
    strengths: List[str] = Field(..., min_length=1)
    improvementAreas: List[str] = Field(..., min_length=1)
    idealRevisedAnswer: str
    followUpQuestion: str


# --------------------------------------------------------------------------
# Gemini structured response schema
# --------------------------------------------------------------------------
# Mirrors AgentResponse so Gemini's structured-output mode enforces the
# exact shape we expect before we even parse it on our end.

GEMINI_RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "score": types.Schema(type=types.Type.INTEGER),
        "strengths": types.Schema(
            type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
        ),
        "improvementAreas": types.Schema(
            type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
        ),
        "idealRevisedAnswer": types.Schema(type=types.Type.STRING),
        "followUpQuestion": types.Schema(type=types.Type.STRING),
    },
    required=[
        "score",
        "strengths",
        "improvementAreas",
        "idealRevisedAnswer",
        "followUpQuestion",
    ],
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def build_user_prompt(target_role: str, interview_type: str, candidate_answer: str) -> str:
    """Assemble the user-turn content sent to Gemini for evaluation."""
    return (
        f"Target Role: {target_role}\n"
        f"Interview Type: {interview_type}\n"
        f"Candidate's Answer:\n{candidate_answer}\n\n"
        "Evaluate this answer according to your instructions and return the JSON object."
    )


def call_gemini(target_role: str, interview_type: str, candidate_answer: str) -> dict:
    """
    Call Gemini in structured JSON mode and return the parsed dict.
    Raises HTTPException on any failure so the route stays simple.
    """
    if _client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server is not configured with a GEMINI_API_KEY.",
        )

    user_prompt = build_user_prompt(target_role, interview_type, candidate_answer)

    try:
        response = _client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=MOCKMATE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=GEMINI_RESPONSE_SCHEMA,
                temperature=0.4,
            ),
        )
    except genai_errors.APIError as exc:
        logger.error("Gemini API error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI evaluation service failed to process this request.",
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive catch-all
        logger.exception("Unexpected error calling Gemini.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while generating feedback.",
        ) from exc

    raw_text = getattr(response, "text", None)
    if not raw_text:
        logger.error("Gemini returned an empty response.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI evaluation service returned an empty response.",
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse Gemini JSON output: %s", raw_text[:500])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI evaluation service returned malformed JSON.",
        ) from exc

    return parsed


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------


@app.get("/", tags=["health"])
def root() -> dict:
    return {"service": "MockMate Agent API", "status": "ok"}


@app.get("/health", tags=["health"])
def health() -> dict:
    return {"status": "ok", "gemini_configured": _client is not None}


@app.post(
    "/api/agent",
    response_model=AgentResponse,
    tags=["agent"],
    summary="Evaluate a candidate's interview answer",
)
def evaluate_answer(payload: AgentRequest) -> AgentResponse:
    """
    Accepts a candidate's interview answer alongside role/interview context,
    sends it to Gemini for structured evaluation, and returns validated
    coaching feedback.
    """
    raw_result = call_gemini(
        target_role=payload.targetRole,
        interview_type=payload.interviewType,
        candidate_answer=payload.candidateAnswer,
    )

    try:
        return AgentResponse(**raw_result)
    except Exception as exc:
        logger.error("Gemini output failed schema validation: %s", raw_result)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI evaluation service returned data that did not match the expected schema.",
        ) from exc
