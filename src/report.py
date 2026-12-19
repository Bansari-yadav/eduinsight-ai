"""Builds the downloadable Markdown report and CSV export."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.analyzer import theme_counts


def _bullets(items) -> str:
    return "\n".join(f"- {i}" for i in items) if items else "- None identified."


def engine_label(insights: dict) -> str:
    if insights.get("engine") == "ai":
        return f"AI analysis (Claude, model: {insights.get('model', 'unknown')})"
    return "Demo mode: rule-based analysis (simulated, no AI service used)"


def build_markdown_report(df: pd.DataFrame, insights: dict, stats: dict, source_name: str) -> str:
    themes = theme_counts(df).head(10)
    theme_rows = "\n".join(
        f"| {r.theme} | {int(r.total)} | {int(r.Positive)} | {int(r.Negative)} |" for r in themes.itertuples()
    )
    common = [f"**{t['theme']}**: {t['detail']}" if t.get("detail") else f"**{t['theme']}**" for t in insights["common_themes"]]

    return f"""# EduInsight AI: Feedback Analysis Report

- **Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M")}
- **Data source:** {source_name}
- **Analysis engine:** {engine_label(insights)}

> Charts and counts use rule-based classification. Use these results to guide
> discussion, not to make decisions about individual students or staff.

## Executive summary
{insights["executive_summary"]}

## Summary statistics
| Metric | Value |
|---|---|
| Comments analyzed | {stats["total"]} |
| Positive | {stats["positive_pct"]}% |
| Negative | {stats["negative_pct"]}% |
| Mixed | {stats["mixed_pct"]}% |
| Neutral | {stats["neutral_pct"]}% |
| Net sentiment (positive minus negative) | {stats["net_sentiment"]:+} |
| Most discussed theme | {stats["top_theme"]} |

## Common themes
{_bullets(common)}

## What's working
{_bullets(insights["positives"])}

## Areas of concern
{_bullets(insights["concerns"])}

## Frequently mentioned issues
{_bullets(insights["frequent_issues"])}

## Suggested areas for improvement
{_bullets(insights["recommendations"])}

## Theme frequency
| Theme | Mentions | Positive | Negative |
|---|---|---|---|
{theme_rows}
"""


def build_csv_export(df: pd.DataFrame) -> bytes:
    """Per-comment results as CSV (themes joined with ';')."""
    out = df.copy()
    out["themes"] = out["themes"].apply(lambda t: "; ".join(t))
    if "date" in out.columns:
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.to_csv(index=False).encode("utf-8")
