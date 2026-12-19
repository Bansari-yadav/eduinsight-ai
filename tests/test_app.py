"""
End-to-end UI tests with Streamlit's built-in AppTest, which runs app.py
headlessly and lets us click widgets and inspect what was rendered.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

TIMEOUT = 60


def _run(app: AppTest) -> AppTest:
    app.run(timeout=TIMEOUT)
    assert not app.exception, app.exception
    return app


def test_app_loads_with_sample_data_in_demo_mode(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = _run(AppTest.from_file(APP))
    page = " ".join(m.value for m in app.markdown)
    assert "Demo mode" in page
    assert "Executive summary" in page
    assert len(app.tabs) == 6
    assert any("Synthetic sample dataset" in m.value for m in app.markdown)


def test_paste_text_flow():
    app = _run(AppTest.from_file(APP))
    app.sidebar.radio[0].set_value("Paste text")
    _run(app)
    app.sidebar.text_area[0].input("The PD was excellent\nWi-Fi is unreliable\nToo many meetings")
    app.sidebar.button[0].click()
    _run(app)
    page = " ".join(m.value for m in app.markdown)
    assert "Pasted text" in page
    assert ">3<" in page  # KPI card shows 3 comments


def test_upload_mode_shows_empty_state():
    app = _run(AppTest.from_file(APP))
    app.sidebar.radio[0].set_value("Upload CSV")
    _run(app)
    assert any("No feedback loaded yet" in m.value for m in app.markdown)


def test_ai_failure_falls_back_with_warning(monkeypatch):
    # A fake key makes the app try Claude; we force the call to fail.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    import src.llm_client as llm

    monkeypatch.setattr(llm, "generate_ai_insights", lambda *a, **k: (None, "AI service unavailable (Test)."))
    app = _run(AppTest.from_file(APP))
    assert any("AI service unavailable" in w.value for w in app.warning)
    assert any("Demo mode" in m.value for m in app.markdown)
