"""공개 화면 검사. LLM을 부르지 않는다."""
import pytest
from streamlit.testing.v1 import AppTest

import app

FAKE = {"status": "ok", "answer": "답</script>", "answer_by": "llm", "steps": 1, "path_count": 1, "more": False, "triples": [], "picture": None}


@pytest.fixture
def screen(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    calls = []
    monkeypatch.setattr(app, "answer", lambda body: calls.append(body.question) or FAKE)
    return AppTest.from_file("streamlit_app.py", default_timeout=30).run(), calls


def ask(at, text):
    at.text_input(key="question").set_value(text)
    return next(b for b in at.button if b.label == "찾기").click().run()


def test_same_question_is_not_paid_twice_and_limit_stops_calls(screen):
    at, calls = screen
    for i in range(20):
        at = ask(at, f"질문 {i}")
    at = ask(at, "질문 3")
    assert len(calls) == 20 and not at.error and not at.exception
    at = ask(at, "새 질문")
    assert len(calls) == 20 and "한도" in at.error[0].value


def test_example_button_asks_at_once_and_short_question_is_refused(screen):
    at, calls = screen
    at = at.button[0].click().run()
    assert calls == ["송강호와 김민희는 몇 단계로 이어져?"]
    at = ask(at, "가")
    assert len(calls) == 1 and "2자" in at.error[0].value
