"""Unit tests for loading, analysis, AI-response parsing and reporting."""

import pandas as pd
import pytest

from src import analyzer, data_loader, llm_client, report


# ---------- data_loader ----------
def test_sample_data_loads():
    df = data_loader.load_sample_data()
    assert len(df) == 150
    assert {"feedback_id", "feedback_text", "date"} <= set(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_csv_accepts_alternate_column_name_and_bom():
    csv = "\ufeffComment,Role\nGreat workshop,Teacher\nWi-Fi is unreliable,Teacher\n".encode("utf-8")
    df = data_loader.load_csv(csv)
    assert list(df["feedback_text"]) == ["Great workshop", "Wi-Fi is unreliable"]
    assert "feedback_id" in df.columns


def test_csv_without_text_column_gives_helpful_error():
    with pytest.raises(data_loader.DataValidationError, match="feedback column"):
        data_loader.load_csv(b"name,score\nA,3\n")


def test_csv_drops_blank_rows_and_handles_bad_dates():
    csv = b"feedback,date\nGood PD,2026-02-01\n,2026-02-02\nToo many meetings,not-a-date\n"
    df = data_loader.load_csv(csv)
    assert len(df) == 2
    assert df["date"].isna().sum() == 1


@pytest.mark.parametrize("payload", [b"", b"feedback\n", b"feedback\n \n  \n"])
def test_empty_inputs_rejected(payload):
    with pytest.raises(data_loader.DataValidationError):
        data_loader.load_csv(payload)


def test_row_limit_enforced():
    big = "feedback\n" + "\n".join(["Great session"] * (data_loader.MAX_ROWS + 1))
    with pytest.raises(data_loader.DataValidationError, match="Too many rows"):
        data_loader.load_csv(big.encode())


def test_pasted_text_splits_lines_and_strips_bullets():
    df = data_loader.load_text("- The PD was helpful\n\n• Too many meetings\n")
    assert list(df["feedback_text"]) == ["The PD was helpful", "Too many meetings"]


def test_pasted_text_empty_rejected():
    with pytest.raises(data_loader.DataValidationError):
        data_loader.load_text("   \n  ")


# ---------- analyzer ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("The workshop was excellent and practical.", "Positive"),
        ("The Wi-Fi is unreliable and slow.", "Negative"),
        ("The training was not helpful.", "Negative"),  # negation flips polarity
        ("Coaching is useful, however it is at a bad time.", "Mixed"),
        ("Please share the agenda in advance.", "Neutral"),
    ],
)
def test_classify_sentiment(text, expected):
    assert analyzer.classify_sentiment(text) == expected


def test_detect_themes_plural_and_word_boundaries():
    assert "Workload & Time" in analyzer.detect_themes("Too many meetings this week")
    # "timely" must not trigger the Time theme
    assert "Workload & Time" not in analyzer.detect_themes("Newsletters are timely")
    assert analyzer.detect_themes("Nothing relevant here") == [analyzer.OTHER_THEME]


def test_summary_stats_and_aggregations():
    df = analyzer.classify_feedback(
        pd.DataFrame({"feedback_text": ["Great helpful coach", "Wi-Fi is unreliable", "Wi-Fi is slow", "Share agenda"]})
    )
    stats = analyzer.summary_stats(df)
    assert stats["total"] == 4
    assert stats["positive_pct"] == 25.0 and stats["negative_pct"] == 50.0
    assert stats["net_sentiment"] == -25.0
    assert stats["top_theme"] == "Technology"
    assert analyzer.sentiment_counts(df)["count"].sum() == 4
    assert analyzer.sentiment_trend(df).empty  # no date column


def test_rule_based_insights_shape():
    df = analyzer.classify_feedback(data_loader.load_sample_data())
    insights = analyzer.build_rule_based_insights(df)
    assert insights["engine"] == "demo"
    for key in llm_client.REQUIRED_KEYS:
        assert key in insights
    assert insights["concerns"] and insights["positives"]


# ---------- llm_client ----------
def test_parse_insights_handles_code_fences_and_normalizes():
    raw = """```json
    {"executive_summary": "Summary.", "common_themes": [{"theme": "Tech", "detail": "Wi-Fi"}, "Workload"],
     "positives": ["PD"], "concerns": "Burnout", "frequent_issues": [], "recommendations": ["Fix Wi-Fi"]}
    ```"""
    out = llm_client.parse_insights(raw)
    assert out["engine"] == "ai"
    assert out["common_themes"][1] == {"theme": "Workload", "detail": ""}
    assert out["concerns"] == ["Burnout"]


def test_parse_insights_rejects_bad_output():
    with pytest.raises(ValueError):
        llm_client.parse_insights("Sorry, I can't help with that.")
    with pytest.raises(ValueError, match="missing keys"):
        llm_client.parse_insights('{"executive_summary": "x"}')


def test_generate_without_key_falls_back():
    insights, reason = llm_client.generate_ai_insights(pd.DataFrame({"feedback_text": ["x"]}), api_key=None)
    assert insights is None and "No API key" in reason


def test_generate_with_failing_client_falls_back(monkeypatch):
    import anthropic

    class Boom:
        def __init__(self, *a, **k):
            raise ConnectionError("network down")

    monkeypatch.setattr(anthropic, "Anthropic", Boom)
    insights, reason = llm_client.generate_ai_insights(pd.DataFrame({"feedback_text": ["x"]}), api_key="fake")
    assert insights is None and "ConnectionError" in reason and "fake" not in reason


def test_get_api_key_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    assert llm_client.get_api_key(None) == "env-key"
    assert llm_client.get_api_key({"ANTHROPIC_API_KEY": "secret-key"}) == "secret-key"


def test_prompt_deduplicates_and_excludes_metadata():
    df = pd.DataFrame({"feedback_text": ["A", "A", "B"], "school": ["Secret School"] * 3})
    prompt = llm_client.build_prompt(df)
    assert prompt.count("- A") == 1 and "Secret School" not in prompt


# ---------- report ----------
def test_markdown_report_and_csv_export():
    df = analyzer.classify_feedback(data_loader.load_sample_data())
    insights = analyzer.build_rule_based_insights(df)
    md = report.build_markdown_report(df, insights, analyzer.summary_stats(df), "Sample")
    assert "# EduInsight AI" in md and "Demo mode" in md and "## Executive summary" in md
    csv = report.build_csv_export(df).decode()
    assert csv.splitlines()[0].startswith("feedback_id,date")
    assert len(csv.strip().splitlines()) == 151
