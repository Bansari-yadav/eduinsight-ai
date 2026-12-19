# EduInsight AI: Educator Feedback Intelligence Platform

**Live demo:** _add your Streamlit URL here after deployment_

EduInsight AI turns large amounts of qualitative educator feedback into themes, sentiment, trends and an
executive summary in seconds. It is built for school administrators and instructional coaches.
It works immediately with a **synthetic sample dataset** and in **demo mode** without an API key.

---

## Problem statement
Schools collect hundreds of open-ended comments from staff surveys, PD evaluations and check-ins. Reading
and coding them by hand takes hours, so patterns are often spotted late or not at all. EduInsight AI
gives leaders a fast, transparent first pass: what people are saying, how they feel about it, and where to act.

## Features
| Area | What it does |
|---|---|
| Data input | Synthetic sample dataset (150 fictional comments), CSV upload, or pasted text |
| Validation | Flexible column detection (`feedback_text`, `feedback`, `comment`…), blank-row removal, 5 MB / 2,000-row limits, clear error messages |
| Classification | Per-comment sentiment (Positive / Mixed / Neutral / Negative) and multi-label themes from a transparent rule-based engine |
| AI insights | Claude writes the executive summary, common themes, positives, concerns, frequent issues and recommendations |
| Demo mode | Without an API key, or if the AI call fails, insights are generated rule-based and labelled **"Demo mode · rule-based (simulated)"** |
| Visualizations | Sentiment donut, theme frequency by sentiment, monthly trend, sentiment by role and school (Plotly, interactive) |
| Explore | Filter comments by sentiment, theme and keyword |
| Report | Download a Markdown report and per-comment CSV results |
| Cost guard | AI results are cached, and each session is limited to 5 AI analyses |

## Technology stack
- **Python 3.13**
- **Streamlit**: UI and hosting framework (pure Python, no separate frontend)
- **Pandas**: data loading, cleaning, aggregation
- **Plotly**: interactive charts
- **Anthropic Claude API** (`claude-haiku-5-5` by default): affordable LLM for narrative insights
- **pytest** + Streamlit **AppTest**: unit and UI tests
- **GitHub** + **Streamlit Community Cloud**: version control and free public hosting

## Architecture
```
              ┌──────────────── app.py (Streamlit UI) ────────────────┐
 user input → │ sidebar: source + engine   tabs: Overview/Themes/...  │ → charts, report downloads
              └───────┬───────────────┬──────────────┬───────────┬───┘
                      ▼               ▼              ▼           ▼
            src/data_loader.py  src/analyzer.py  src/charts.py  src/report.py
            (parse + validate)  (sentiment,      (Plotly        (Markdown +
                                 themes, stats,   figures)       CSV export)
                                 demo insights)
                                      │
                                      ▼ (only if API key is set)
                               src/llm_client.py ──HTTPS──► Claude API
                               (prompt, JSON parse, fallback)
```
**Key design decision:** charts and counts always come from the deterministic rule-based classifier, which
is free, fast and testable. The LLM is used only for the narrative layer, where it adds the most value.
That keeps API cost to **one request per dataset**, and the app works fully without a key.

```
eduinsight-ai/
├── app.py                      # Streamlit UI (layout + wiring only)
├── src/
│   ├── data_loader.py          # CSV/text loading and validation
│   ├── analyzer.py             # rule-based sentiment, themes, stats, demo insights
│   ├── llm_client.py           # Claude API call, JSON parsing, safe fallback
│   ├── charts.py               # Plotly chart builders
│   └── report.py               # Markdown report + CSV export
├── data/sample_feedback.csv    # synthetic dataset (fictional)
├── scripts/generate_sample_data.py  # reproducible generator for the dataset
├── tests/
│   ├── test_core.py            # unit tests (25)
│   └── test_app.py             # headless UI tests with Streamlit AppTest (4)
├── .streamlit/
│   ├── config.toml             # theme + upload limit
│   └── secrets.toml.example    # template; real secrets.toml is git-ignored
├── requirements.txt            # runtime dependencies (pinned)
├── requirements-dev.txt        # + pytest
├── pytest.ini
└── .gitignore
```

## Installation (macOS)
```bash
cd ~/Projects/eduinsight-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Optional: enable AI mode locally**
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# open .streamlit/secrets.toml and paste your Anthropic API key
```

## Usage
```bash
streamlit run app.py
```
Open http://localhost:8501. The sample dataset loads automatically. To use your own data, upload a CSV
with a `feedback_text` (or `feedback` / `comment`) column. The optional columns `date`, `role` and `school` enable the
trend and breakdown charts.

## Testing
```bash
python -m pytest -v
```
Covers data validation (bad columns, empty files, BOMs, bad dates, row limits), sentiment and theme
rules (including negation), AI-response parsing, the AI-failure fallback path, report generation, and four
end-to-end UI flows (sample load, paste text, empty state, AI failure warning).

## Deployment
Deployed on **Streamlit Community Cloud** from this GitHub repository:
1. Push the repo to GitHub (public).
2. At share.streamlit.io choose **Create app**, then select the repo, branch `main` and file `app.py`.
3. Under **Advanced settings**, choose Python **3.13**. Optionally paste `ANTHROPIC_API_KEY = "..."` into **Secrets**.
4. Deploy. Without a secret, the public app runs in demo mode.

## Known limitations
- The rule-based classifier uses keyword lexicons, so it misses sarcasm, unusual phrasing and domain words outside its lists.
- Themes are a fixed list. New topics fall into "Other" in the charts, although the AI summary can still name them.
- The AI engine reads up to 300 unique comments per request. Larger datasets are sampled from the top of the file.
- English only.
- No user accounts or persistence: uploaded data lives only in the browser session.

## Future improvements
- Have Claude classify each comment's sentiment and themes in batches, and compare with the rule-based labels
- Let users define their own themes and keywords
- PDF report export
- Multi-language support
- Topic clustering with embeddings to discover themes automatically

## Responsible use
- The bundled data is entirely synthetic. No real people or students are represented.
- Only comment text is sent to the AI service. IDs, roles and schools are never sent.
- The tool supports discussion. It does not diagnose anyone or make decisions about individual students or staff.
- The API key is stored only in Streamlit Secrets or a local git-ignored file, and never in code.

## AI-assisted development
This project was built with **Claude (Anthropic)** as an AI pair-programmer. My process:
- **I defined** the product: problem, target users, features, constraints (synthetic data, no student-level decisions, demo mode), stack and acceptance criteria.
- **Claude generated** the initial architecture, code, tests and documentation from that specification. It also ran the test suite and UI checks during development.
- **I reviewed, ran, deployed and studied** the code. I can explain every module and have made my own modifications (see the commit history).

_Update this section with your own changes as you make them; an accurate account matters more than a polished one._
