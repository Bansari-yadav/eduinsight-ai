"""
Rule-based feedback analysis ("demo mode" engine).

This engine needs no API key, is free, and is deterministic (same input
-> same output), which also makes it easy to test. It does two jobs:

1. Classify every comment: sentiment label + list of themes.
   The charts always use these per-comment labels.
2. Build narrative insights (summary, positives, concerns, ...) from
   simple statistics. When an API key is configured, the Claude engine
   in llm_client.py replaces this narrative part.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

# ---------------------------------------------------------------------------
# Lexicons. Small and hand-written on purpose: easy to read and extend.
# ---------------------------------------------------------------------------
POSITIVE_WORDS = {
    "appreciate", "appreciated", "clear", "excellent", "engaged", "engaging", "effective",
    "enjoy", "enjoyed", "friendly", "great", "good", "helpful", "improved", "improvement",
    "love", "loved", "organized", "practical", "quickly", "relevant", "strong", "supportive",
    "transparent", "useful", "valuable", "well", "timely", "listens", "resolved", "supported",
}
NEGATIVE_WORDS = {
    "broken", "burnout", "confusing", "cancelled", "difficult", "disrupts", "fails",
    "inadequate", "irrelevant", "lack", "late", "overwhelming", "repetitive", "slow",
    "stressed", "unreliable", "unrealistic", "unsupported", "uncomfortable", "frustrating",
    "frustrated", "poor", "bad", "problem", "problems", "issue", "issues", "worse",
    "increasing", "insufficient", "rushed", "exhausted", "too", "little",
}
CONTRAST_WORDS = {"but", "however", "though", "although"}
NEGATIONS = {"not", "no", "never", "isn't", "wasn't", "don't", "doesn't", "didn't", "aren't", "nor"}

# Theme -> keyword stems. A comment can belong to several themes.
THEME_KEYWORDS: dict[str, list[str]] = {
    "Professional Development": ["professional development", "pd", "workshop", "training", "coach", "coaching", "mentor", "mentoring", "peer observation"],
    "Workload & Time": ["workload", "time", "meeting", "planning", "late", "overwhelming", "burnout", "coverage", "pacing"],
    "Technology": ["technology", "wi-fi", "wifi", "laptop", "device", "projector", "platform", "software", "dashboard"],
    "Curriculum & Resources": ["curriculum", "textbook", "supplies", "materials", "resources", "lesson"],
    "Communication & Leadership": ["communication", "leadership", "administration", "policy", "agenda", "newsletter", "follow-through", "transparent", "listens"],
    "Student Engagement": ["student engagement", "engaged", "students enjoy", "students seem", "hands-on", "engagement"],
    "Classroom Behavior": ["behavior", "behaviour", "discipline", "classroom management"],
    "Collaboration": ["collaboration", "colleague", "team", "peer"],
    "Assessment & Grading": ["assessment", "grading", "rubric", "testing", "test"],
    "Facilities": ["heating", "building", "facilities", "classroom temperature", "air conditioning"],
    "Staff Wellbeing": ["wellness", "wellbeing", "well-being", "morale", "stress", "burnout"],
}
OTHER_THEME = "Other"

SENTIMENT_ORDER = ["Positive", "Mixed", "Neutral", "Negative"]

_WORD_RE = re.compile(r"[a-z][a-z'\-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens (keeps apostrophes and hyphens)."""
    return _WORD_RE.findall(str(text).lower())


def score_sentiment(text: str) -> tuple[int, int]:
    """
    Count positive and negative hits in a comment.
    A negation word ("not", "no", ...) within the 3 previous tokens flips
    the polarity: "not helpful" counts as negative.
    """
    tokens = tokenize(text)
    pos = neg = 0
    for i, tok in enumerate(tokens):
        polarity = 1 if tok in POSITIVE_WORDS else -1 if tok in NEGATIVE_WORDS else 0
        if polarity == 0:
            continue
        if any(t in NEGATIONS for t in tokens[max(0, i - 3):i]):
            polarity *= -1
        if polarity > 0:
            pos += 1
        else:
            neg += 1
    return pos, neg


def classify_sentiment(text: str) -> str:
    """Return Positive, Negative, Mixed or Neutral."""
    pos, neg = score_sentiment(text)
    # "Useful, however ..." -> praise followed by a reservation reads as Mixed.
    if pos and not neg and CONTRAST_WORDS & set(tokenize(text)):
        return "Mixed"
    if pos and neg and abs(pos - neg) <= 1:
        return "Mixed"
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def detect_themes(text: str) -> list[str]:
    """Return every theme whose keywords appear in the text (word-start match)."""
    lowered = str(text).lower()
    found = []
    for theme, keywords in THEME_KEYWORDS.items():
        for kw in keywords:
            # Whole word, with an optional plural: "meeting" matches "meetings"
            # but "time" does not match "timely".
            if re.search(r"\b" + re.escape(kw) + r"(s|es)?\b", lowered):
                found.append(theme)
                break
    return found or [OTHER_THEME]


def classify_feedback(df: pd.DataFrame) -> pd.DataFrame:
    """Add `sentiment` and `themes` columns to a cleaned feedback DataFrame."""
    out = df.copy()
    out["sentiment"] = out["feedback_text"].apply(classify_sentiment)
    out["themes"] = out["feedback_text"].apply(detect_themes)
    return out


# ---------------------------------------------------------------------------
# Aggregations used by charts, stats and the report
# ---------------------------------------------------------------------------
def sentiment_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    return counts.rename_axis("sentiment").reset_index(name="count")


def theme_counts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (theme), with total mentions and a sentiment breakdown."""
    exploded = df.explode("themes")
    table = (
        exploded.groupby(["themes", "sentiment"]).size().unstack(fill_value=0)
        .reindex(columns=SENTIMENT_ORDER, fill_value=0)
    )
    table["total"] = table.sum(axis=1)
    table = table.sort_values("total", ascending=False)
    return table.rename_axis("theme").reset_index()


def sentiment_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly counts per sentiment. Empty if there's no usable date column."""
    if "date" not in df.columns or df["date"].isna().all():
        return pd.DataFrame(columns=["month", "sentiment", "count"])
    dated = df.dropna(subset=["date"]).copy()
    dated["month"] = dated["date"].dt.to_period("M").dt.to_timestamp()
    return dated.groupby(["month", "sentiment"]).size().reset_index(name="count")


def summary_stats(df: pd.DataFrame) -> dict:
    total = len(df)
    counts = df["sentiment"].value_counts()
    pct = lambda label: round(100 * counts.get(label, 0) / total, 1) if total else 0.0  # noqa: E731
    themes = theme_counts(df)
    top_theme = themes[themes["theme"] != OTHER_THEME]["theme"].head(1).tolist()
    return {
        "total": total,
        "positive_pct": pct("Positive"),
        "negative_pct": pct("Negative"),
        "mixed_pct": pct("Mixed"),
        "neutral_pct": pct("Neutral"),
        # Net sentiment: % positive minus % negative, from -100 to +100.
        "net_sentiment": round(pct("Positive") - pct("Negative"), 1),
        "theme_count": int((themes["theme"] != OTHER_THEME).sum()),
        "top_theme": top_theme[0] if top_theme else "n/a",
        "avg_length": int(df["feedback_text"].str.split().str.len().mean()) if total else 0,
    }


# ---------------------------------------------------------------------------
# Narrative insights (rule-based version)
# ---------------------------------------------------------------------------
def _examples(df: pd.DataFrame, sentiment: str, theme: str, k: int = 1) -> list[str]:
    mask = (df["sentiment"] == sentiment) & df["themes"].apply(lambda t: theme in t)
    return df.loc[mask, "feedback_text"].drop_duplicates().head(k).tolist()


def build_rule_based_insights(df: pd.DataFrame) -> dict:
    """
    Produce the same insight structure the AI engine returns, using only
    counts. Everything here is template text, which is why the UI labels
    it "Demo mode (rule-based)".
    """
    stats = summary_stats(df)
    themes = theme_counts(df)
    themes = themes[themes["theme"] != OTHER_THEME]

    common = [
        {"theme": r.theme, "detail": f"{int(r.total)} mentions ({int(r.Positive)} positive, {int(r.Negative)} negative)."}
        for r in themes.head(5).itertuples()
    ]

    pos_ranked = themes.sort_values("Positive", ascending=False)
    neg_ranked = themes.sort_values("Negative", ascending=False)

    positives = []
    for r in pos_ranked.head(3).itertuples():
        if r.Positive == 0:
            continue
        ex = _examples(df, "Positive", r.theme)
        positives.append(f"{r.theme}: {int(r.Positive)} positive comments" + (f', e.g. "{ex[0]}"' if ex else "."))

    concerns = []
    for r in neg_ranked.head(3).itertuples():
        if r.Negative == 0:
            continue
        ex = _examples(df, "Negative", r.theme)
        concerns.append(f"{r.theme}: {int(r.Negative)} negative comments" + (f', e.g. "{ex[0]}"' if ex else "."))

    # Most repeated non-positive comments = frequently mentioned issues.
    issue_counts = df[df["sentiment"].isin(["Negative", "Mixed"])]["feedback_text"].value_counts().head(5)
    frequent = [f"{text} ({n}x)" for text, n in issue_counts.items()]

    recommendations = [
        f"Prioritize a working group on {r.theme.lower()}, the area with the most negative comments ({int(r.Negative)})."
        for r in neg_ranked.head(3).itertuples() if r.Negative > 0
    ]
    if pos_ranked.head(1).Positive.sum() > 0:
        recommendations.append(f"Keep and share what works in {pos_ranked.iloc[0]['theme'].lower()}, the strongest area.")

    tone = "positive" if stats["net_sentiment"] > 10 else "negative" if stats["net_sentiment"] < -10 else "mixed"
    summary = (
        f"Across {stats['total']} comments, overall sentiment is {tone} "
        f"({stats['positive_pct']}% positive, {stats['negative_pct']}% negative, net {stats['net_sentiment']:+}). "
        f"The most discussed theme is {stats['top_theme']}. "
        + (f"The largest source of concern is {neg_ranked.iloc[0]['theme']}. " if len(neg_ranked) and neg_ranked.iloc[0]["Negative"] > 0 else "")
        + (f"Strongest positive area: {pos_ranked.iloc[0]['theme']}." if len(pos_ranked) and pos_ranked.iloc[0]["Positive"] > 0 else "")
    )

    return {
        "engine": "demo",
        "executive_summary": summary.strip(),
        "common_themes": common,
        "positives": positives,
        "concerns": concerns,
        "frequent_issues": frequent,
        "recommendations": recommendations,
    }
