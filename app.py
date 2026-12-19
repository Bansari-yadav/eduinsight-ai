"""
EduInsight AI: Educator Feedback Intelligence Platform
Streamlit entry point. This file handles UI only; all analysis lives in src/.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from src import analyzer, charts, data_loader, llm_client, report

st.set_page_config(page_title="EduInsight AI", page_icon="📊", layout="wide")

AI_CALLS_PER_SESSION = 5  # protects the API budget on a public demo

# ---------------------------------------------------------------------------
# Styling (small CSS layer on top of the theme in .streamlit/config.toml)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1E3A8A 0%, #2563EB 60%, #0EA5E9 100%);
       color: white; padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: white; font-size: 1.9rem; margin: 0 0 .25rem 0; padding: 0;}
.hero p {margin: 0; opacity: .92; font-size: 1rem;}
.kpi {background: white; border: 1px solid #E2E8F0; border-radius: 12px; padding: .9rem 1rem;
      box-shadow: 0 1px 2px rgba(15,23,42,.04); height: 100%;}
.kpi .label {color: #64748B; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {color: #0F172A; font-size: 1.6rem; font-weight: 700; margin-top: .15rem;}
.kpi .value.small {font-size: 1.15rem; line-height: 1.6rem; padding: .2rem 0;}
.kpi .sub {color: #64748B; font-size: .8rem;}
.badge {display: inline-block; padding: .25rem .7rem; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.badge-ai {background: #DCFCE7; color: #166534;}
.badge-demo {background: #FEF3C7; color: #92400E;}
.insight-card {background: white; border: 1px solid #E2E8F0; border-left: 4px solid var(--accent, #2563EB);
               border-radius: 10px; padding: .8rem 1rem; margin-bottom: .8rem;}
.insight-card h4 {margin: 0 0 .4rem 0; font-size: 1rem;}
.insight-card ul {margin: 0; padding-left: 1.1rem;}
.insight-card li {margin-bottom: .25rem; font-size: .92rem;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_sample() -> pd.DataFrame:
    return data_loader.load_sample_data()


@st.cache_data(show_spinner=False, ttl=3600)
def cached_ai_insights(fingerprint: str, _df: pd.DataFrame, _api_key: str, model: str):
    """
    Cache AI results by a hash of the comments, so re-running the page
    (Streamlit reruns on every click) doesn't call the API again.
    Arguments starting with "_" are excluded from the cache key.
    """
    return llm_client.generate_ai_insights(_df, _api_key, model)


def fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(df["feedback_text"]).encode()).hexdigest()


def html_escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def insight_card(title: str, items: list[str], accent: str) -> None:
    body = "".join(f"<li>{html_escape(i)}</li>" for i in items) or "<li>None identified.</li>"
    st.markdown(f'<div class="insight-card" style="--accent:{accent}"><h4>{title}</h4><ul>{body}</ul></div>',
                unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "") -> None:
    size = " small" if len(value) > 12 else ""  # long text (e.g. a theme name) gets a smaller font
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value{size}">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar: data source + engine
# ---------------------------------------------------------------------------
api_key = llm_client.get_api_key(st.secrets if hasattr(st, "secrets") else None)
try:
    model_name = st.secrets.get("ANTHROPIC_MODEL", llm_client.DEFAULT_MODEL)
except Exception:
    model_name = llm_client.DEFAULT_MODEL

with st.sidebar:
    st.markdown("### 📊 EduInsight AI")
    st.caption("Educator Feedback Intelligence")
    source = st.radio("Data source", ["Sample dataset", "Upload CSV", "Paste text"],
                      help="The sample dataset is fully synthetic.")

    df_raw, source_name, error = None, "", None
    try:
        if source == "Sample dataset":
            df_raw, source_name = cached_sample(), "Synthetic sample dataset (150 fictional comments)"
            with open(data_loader.SAMPLE_PATH, "rb") as f:
                st.download_button("Download sample CSV", f.read(), "sample_feedback.csv", "text/csv",
                                   help="Use it as a template for your own upload.")
        elif source == "Upload CSV":
            uploaded = st.file_uploader("CSV file", type=["csv"],
                                        help=f"Needs a column named feedback_text, feedback or comment. Max {data_loader.MAX_UPLOAD_MB} MB. "
                                             "Optional columns: date, role, school.")
            if uploaded is not None:
                df_raw, source_name = data_loader.load_csv(uploaded.getvalue()), f"Uploaded file: {uploaded.name}"
        else:
            pasted = st.text_area("One comment per line", height=200,
                                  placeholder="The PD workshop was very practical.\nToo many meetings leave no planning time.")
            if st.button("Analyze text", type="primary", width="stretch"):
                st.session_state["pasted"] = pasted
            if st.session_state.get("pasted"):
                df_raw, source_name = data_loader.load_text(st.session_state["pasted"]), "Pasted text"
    except data_loader.DataValidationError as exc:
        error = str(exc)

    st.divider()
    st.markdown("**Analysis engine**")
    if api_key:
        use_ai = st.toggle("Use AI insights (Claude)", value=True)
    else:
        use_ai = False
        st.info("Demo mode: no API key is configured, so insights are rule-based and labelled as simulated.")
    st.divider()
    st.caption("⚠️ Demo uses synthetic data only. Results support discussion and are not for "
               "decisions about individual students or staff.")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>EduInsight AI</h1>'
    "<p>Turn qualitative educator feedback into themes, sentiment and actionable insights in seconds.</p></div>",
    unsafe_allow_html=True,
)

if error:
    st.error(f"**We couldn't use that data.** {error}")
if df_raw is None:
    # Informative empty state instead of a blank page.
    st.markdown("#### No feedback loaded yet")
    st.write("Upload a CSV or paste comments in the sidebar, or switch back to **Sample dataset** to explore instantly.")
    st.code("feedback_text,date,role\n\"The coaching sessions were helpful.\",2026-03-02,Teacher", language="csv")
    st.stop()

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
df = analyzer.classify_feedback(df_raw)
stats = analyzer.summary_stats(df)

insights, ai_note = None, None
if use_ai:
    fp = fingerprint(df)
    used = st.session_state.setdefault("ai_fingerprints", set())
    if fp not in used and len(used) >= AI_CALLS_PER_SESSION:
        ai_note = f"AI limit for this session reached ({AI_CALLS_PER_SESSION} analyses). Showing rule-based results."
    else:
        with st.spinner("Claude is reading the feedback..."):
            insights, ai_note = cached_ai_insights(fp, df, api_key, model_name)
        if insights:
            used.add(fp)
if insights is None:
    insights = analyzer.build_rule_based_insights(df)

badge = ('<span class="badge badge-ai">AI analysis · Claude</span>' if insights["engine"] == "ai"
         else '<span class="badge badge-demo">Demo mode · rule-based (simulated)</span>')
st.markdown(f"{badge} &nbsp; <span style='color:#64748B;font-size:.9rem'>{html_escape(source_name)}</span>",
            unsafe_allow_html=True)
if ai_note and use_ai:
    st.warning(ai_note)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_themes, tab_trends, tab_explore, tab_report, tab_about = st.tabs(
    ["Overview", "Themes", "Trends", "Explore data", "Report", "About"]
)

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Comments analyzed", f"{stats['total']:,}", f"avg {stats['avg_length']} words")
    kpi(c2, "Positive", f"{stats['positive_pct']}%", f"{stats['negative_pct']}% negative")
    kpi(c3, "Net sentiment", f"{stats['net_sentiment']:+}", "positive % minus negative %")
    kpi(c4, "Top theme", stats["top_theme"], f"{stats['theme_count']} themes detected")
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Executive summary")
        st.write(insights["executive_summary"])
        st.markdown("#### Common themes")
        for t in insights["common_themes"]:
            st.markdown(f"- **{t['theme']}**" + (f": {t['detail']}" if t.get("detail") else ""))
    with right:
        st.plotly_chart(charts.sentiment_donut(df), width="stretch")

    a, b = st.columns(2)
    with a:
        insight_card("✅ What's working", insights["positives"], "#2E9E6B")
        insight_card("🔁 Frequently mentioned issues", insights["frequent_issues"], "#E0A43A")
    with b:
        insight_card("⚠️ Areas of concern", insights["concerns"], "#D1495B")
        insight_card("💡 Suggested improvements", insights["recommendations"], "#2563EB")

with tab_themes:
    st.plotly_chart(charts.theme_bar(df), width="stretch")
    st.caption("A comment can mention several themes, so totals can exceed the number of comments.")
    st.dataframe(analyzer.theme_counts(df), hide_index=True, width="stretch")

with tab_trends:
    fig = charts.trend_chart(df)
    if fig is None:
        st.info("No dates found. Add a `date` column to your CSV (e.g. 2026-03-15) to see trends over time.")
    else:
        st.plotly_chart(fig, width="stretch")
    cols = [c for c in ("role", "school") if c in df.columns]
    for col_name, slot in zip(cols, st.columns(max(len(cols), 1))):
        with slot:
            st.plotly_chart(charts.breakdown_bar(df, col_name), width="stretch")

with tab_explore:
    f1, f2, f3 = st.columns([1, 1, 2])
    sent_filter = f1.multiselect("Sentiment", analyzer.SENTIMENT_ORDER, default=analyzer.SENTIMENT_ORDER)
    all_themes = sorted({t for ts in df["themes"] for t in ts})
    theme_filter = f2.multiselect("Theme", all_themes)
    query = f3.text_input("Search text", placeholder="e.g. wi-fi")
    view = df[df["sentiment"].isin(sent_filter)]
    if theme_filter:
        view = view[view["themes"].apply(lambda ts: any(t in ts for t in theme_filter))]
    if query:
        view = view[view["feedback_text"].str.contains(query, case=False, regex=False)]
    st.caption(f"Showing {len(view):,} of {len(df):,} comments")
    shown = view.assign(themes=view["themes"].apply(", ".join))
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn("date"),
                                "feedback_text": st.column_config.TextColumn("feedback", width="large")})

with tab_report:
    st.markdown("#### Download your analysis")
    md = report.build_markdown_report(df, insights, stats, source_name)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Report (Markdown)", md.encode("utf-8"), "eduinsight_report.md", "text/markdown",
                       width="stretch", type="primary")
    d2.download_button("⬇️ Per-comment results (CSV)", report.build_csv_export(df), "eduinsight_results.csv",
                       "text/csv", width="stretch")
    with st.expander("Preview report", expanded=True):
        st.markdown(md)

with tab_about:
    st.markdown(
        """
#### How it works
1. **Load**: sample data, a CSV, or pasted text is validated and standardized.
2. **Classify**: each comment gets a sentiment (Positive / Mixed / Neutral / Negative) and one or more themes
   with a transparent, rule-based engine. All charts use these labels.
3. **Summarize**: with an API key on the server, Claude writes the executive summary and insights.
   Without one, the app runs in **demo mode** and builds them from rule-based statistics.

#### Responsible use
- The bundled dataset is fully synthetic.
- Only comment text is sent to the AI service. IDs, roles and schools stay in the app.
- This tool does not diagnose anyone or make decisions about individual students or staff.

Built with Python, Streamlit, Pandas, Plotly and the Anthropic Claude API.
"""
    )
