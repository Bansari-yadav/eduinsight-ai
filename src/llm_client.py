"""
Claude API integration for AI-generated insights.

Design choices:
- The API key is passed in by the caller (app.py reads it from Streamlit
  secrets or an environment variable). It is never stored in code.
- Only the feedback text is sent (no names, schools or IDs), and the
  number of comments is capped to control cost.
- Claude is asked for strict JSON so the UI can render the result.
- Any failure (no key, network error, bad JSON) returns None plus a
  readable reason, and the app falls back to the rule-based engine.
"""

from __future__ import annotations

import json
import os
import re

import pandas as pd

DEFAULT_MODEL = "claude-haiku-5-5"  # most affordable current Claude model
MAX_COMMENTS_SENT = 300
MAX_OUTPUT_TOKENS = 1500

SYSTEM_PROMPT = """You are an education research analyst helping school leaders
understand qualitative feedback from educators. Be concise, specific and
constructive. Ground every point in the comments provided. Do not invent
facts, do not identify or judge individual people, do not make mental-health
diagnoses, and do not recommend high-stakes decisions about individual
students or staff. Respond with JSON only."""

USER_TEMPLATE = """Analyze the {n} educator feedback comments below.

Return a JSON object with exactly these keys:
- "executive_summary": 3-4 sentences for a school leader.
- "common_themes": list of up to 5 objects {{"theme": short name, "detail": one sentence}}.
- "positives": list of up to 4 short strings (what is working).
- "concerns": list of up to 4 short strings (areas of concern).
- "frequent_issues": list of up to 5 short strings (issues raised repeatedly).
- "recommendations": list of up to 5 short, actionable suggestions.

Comments (one per line):
{comments}"""

REQUIRED_KEYS = ["executive_summary", "common_themes", "positives", "concerns", "frequent_issues", "recommendations"]


def get_api_key(secrets=None) -> str | None:
    """Look for the key in Streamlit secrets first, then environment variables."""
    try:
        if secrets is not None and "ANTHROPIC_API_KEY" in secrets:
            return str(secrets["ANTHROPIC_API_KEY"]).strip() or None
    except Exception:  # st.secrets raises if no secrets file exists locally
        pass
    return os.environ.get("ANTHROPIC_API_KEY") or None


def build_prompt(df: pd.DataFrame) -> str:
    """Build the user message. Duplicate comments are sent once to save tokens."""
    texts = df["feedback_text"].drop_duplicates().head(MAX_COMMENTS_SENT)
    lines = "\n".join(f"- {t}" for t in texts)
    return USER_TEMPLATE.format(n=len(texts), comments=lines)


def parse_insights(raw_text: str) -> dict:
    """
    Extract and validate the JSON object from Claude's reply.
    Raises ValueError if the reply can't be used.
    """
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)  # tolerate ```json fences
    if not match:
        raise ValueError("No JSON object found in the AI response.")
    data = json.loads(match.group(0))
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"AI response missing keys: {', '.join(missing)}")

    # Normalize types so the UI never crashes on an unexpected shape.
    themes = []
    for item in data.get("common_themes") or []:
        if isinstance(item, dict):
            themes.append({"theme": str(item.get("theme", "")), "detail": str(item.get("detail", ""))})
        else:
            themes.append({"theme": str(item), "detail": ""})
    result = {"engine": "ai", "executive_summary": str(data["executive_summary"]), "common_themes": themes}
    for key in ["positives", "concerns", "frequent_issues", "recommendations"]:
        value = data.get(key) or []
        result[key] = [str(v) for v in value] if isinstance(value, list) else [str(value)]
    return result


def generate_ai_insights(df: pd.DataFrame, api_key: str | None, model: str | None = None) -> tuple[dict | None, str | None]:
    """
    Call Claude. Returns (insights, None) on success or (None, reason) on failure.
    """
    if not api_key:
        return None, "No API key configured."
    try:
        import anthropic  # imported here so tests and demo mode don't need it

        client = anthropic.Anthropic(api_key=api_key, timeout=60)
        response = client.messages.create(
            model=model or DEFAULT_MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(df)}],
        )
        text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
        insights = parse_insights(text)
        insights["model"] = model or DEFAULT_MODEL
        return insights, None
    except Exception as exc:  # broad on purpose: any failure -> fall back to demo mode
        # Show the error type, never the key or the full request.
        return None, f"AI service unavailable ({type(exc).__name__}). Showing rule-based results."
