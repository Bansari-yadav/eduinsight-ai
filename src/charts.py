"""
Plotly chart builders. Each function takes analyzed data and returns a
figure; app.py only decides where to show it.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analyzer import SENTIMENT_ORDER, sentiment_counts, sentiment_trend, theme_counts

# One color per sentiment, used consistently in every chart.
SENTIMENT_COLORS = {
    "Positive": "#2E9E6B",
    "Mixed": "#E0A43A",
    "Neutral": "#94A3B8",
    "Negative": "#D1495B",
}
FONT = dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1E293B")


def _style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=80, b=10),
        title=dict(y=0.97, yref="container", x=0.01, font=dict(size=16)),
        font=FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title=None),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E2E8F0")
    return fig


def sentiment_donut(df: pd.DataFrame) -> go.Figure:
    data = sentiment_counts(df)
    data = data[data["count"] > 0]
    fig = px.pie(data, names="sentiment", values="count", hole=0.55,
                 color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                 category_orders={"sentiment": SENTIMENT_ORDER})
    fig.update_traces(textinfo="percent+label", sort=False)
    fig = _style(fig)
    fig.update_layout(showlegend=False, title="Sentiment distribution")
    return fig


def theme_bar(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal stacked bar: mentions per theme, split by sentiment."""
    table = theme_counts(df).head(top_n)
    long = table.melt(id_vars="theme", value_vars=SENTIMENT_ORDER, var_name="sentiment", value_name="count")
    fig = px.bar(long, y="theme", x="count", color="sentiment", orientation="h",
                 color_discrete_map=SENTIMENT_COLORS, category_orders={"sentiment": SENTIMENT_ORDER, "theme": table["theme"].tolist()})
    fig = _style(fig, height=max(320, 42 * len(table)))
    fig.update_layout(title="Theme frequency by sentiment", xaxis_title="Mentions", yaxis_title=None)
    return fig


def trend_chart(df: pd.DataFrame) -> go.Figure | None:
    """Monthly sentiment counts. Returns None when the data has no dates."""
    trend = sentiment_trend(df)
    if trend.empty:
        return None
    fig = px.line(trend, x="month", y="count", color="sentiment", markers=True,
                  color_discrete_map=SENTIMENT_COLORS, category_orders={"sentiment": SENTIMENT_ORDER})
    fig = _style(fig)
    fig.update_layout(title="Feedback volume by sentiment over time", xaxis_title=None, yaxis_title="Comments")
    return fig


def breakdown_bar(df: pd.DataFrame, column: str) -> go.Figure | None:
    """Sentiment share per group (e.g. role or school), if that column exists."""
    if column not in df.columns:
        return None
    data = df.groupby([column, "sentiment"]).size().reset_index(name="count")
    fig = px.bar(data, x=column, y="count", color="sentiment", barmode="stack",
                 color_discrete_map=SENTIMENT_COLORS, category_orders={"sentiment": SENTIMENT_ORDER})
    fig = _style(fig)
    # Legend hidden: colors match the trend chart above, and narrow columns have no room for it.
    fig.update_layout(title=f"Sentiment by {column}", xaxis_title=None, yaxis_title="Comments", showlegend=False)
    return fig
