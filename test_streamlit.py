"""공개 화면 검사. LLM을 부르지 않는다."""
import sys
import types

import pytest
from streamlit.testing.v1 import AppTest

import agent
import app

FAKE = {"status": "ok", "answer": "답</script>", "answer_by": "llm", "steps": 1, "path_count": 1, "more": False,
        "triples": [{"h": "가", "relation": "ACTED_IN", "t": "〈나〉", "details": [], "quote": "<i>원문</i>", "source": "가"}], "picture": None,
        "cards": [{"name": "〈가*나〉", "kind": "f", "lines": [["장르", "<b>공포</b>"]]}]}


@pytest.fixture
def screen(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    calls = []
    monkeypatch.setattr(app, "answer", lambda body: calls.append(body.question) or FAKE)
    at = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    assert not calls and "used" not in at.session_state and not at.exception   # 첫 화면은 전체 그래프라 묻지 않는다
    return at, calls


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


def test_answers_made_by_old_code_are_thrown_away(screen, monkeypatch):
    at, calls = screen
    at = ask(at, "황정민")
    new = types.ModuleType("app")   # 새 코드를 올리면 app이 새 모듈로 바뀐다
    new.__dict__.update(vars(app))
    monkeypatch.setitem(sys.modules, "app", new)
    at = ask(at, "황정민")
    at = ask(at, "황정민")
    assert calls == ["황정민", "황정민"] and not at.exception


def test_example_button_asks_at_once_and_short_question_is_refused(screen):
    at, calls = screen
    at = next(b for b in at.button if "몇 단계로 이어져" in b.label).click().run()
    assert calls == ["송강호와 김민희는 몇 단계로 이어져?"]
    at = ask(at, "가")
    assert len(calls) == 1 and "2자" in at.error[0].value


def test_missing_key_shows_guide_and_key_added_later_works(screen, monkeypatch):
    at, calls = screen
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    at = ask(at, "질문 하나")
    assert not calls and "Secrets" in at.error[0].value and not at.exception
    agent.client()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "later")
    assert agent.client().api_key == "later"


def test_picking_one_person_is_free_but_two_are_counted(screen):
    at, calls = screen
    for people, used in [(["송강호"], 0), (["송강호", "김민희"], 1)]:
        at.session_state["people"], at.session_state["go"] = people, True
        at.session_state["question"] = "그림에서 고름"
        at = at.run()
        assert not at.exception and not at.error
        assert (at.session_state["used"] if "used" in at.session_state else 0) == used
    assert len(calls) == 2


def test_reload_keeps_last_question_and_bad_address_starts_over(screen):
    at, calls = screen
    at = ask(at, "황정민")
    url = dict(at.query_params)
    calls.clear()
    for params, question in [(url, "황정민"), (url | {"g": ["before"]}, "황정민"), ({"q": "가"}, "")]:   # g는 그래프를 고르던 예전 주소
        new = AppTest.from_file("streamlit_app.py", default_timeout=30)
        for k, v in params.items():
            new.query_params[k] = v
        new.run()
        assert not new.exception and not new.error
        assert new.text_input(key="question").value == question and not new.radio
    assert not calls   # 저장한 답이 있으면 새로고침해도 LLM을 다시 부르지 않는다


def test_trail_remembers_each_question_once(screen):
    at, calls = screen
    at = ask(at, "질문 하나")
    at = ask(at, "질문 둘")
    at = ask(at, "질문 둘")
    assert [t[0] for t in at.session_state["trail"]] == ["", "질문 하나", "질문 둘"]


def test_title_button_goes_home_for_free_and_empty_question_does_not(screen):
    at, calls = screen
    at = ask(at, "")
    assert "2자" in at.error[0].value
    at = ask(at, "질문 하나")
    at = at.button(key="home").click().run()
    assert calls == ["질문 하나"] and not at.error and not at.exception
    assert at.text_input(key="question").value == "" and "q" not in at.query_params
    assert [t[0] for t in at.session_state["trail"]] == ["", "질문 하나", ""]


def test_choosing_name_from_list_is_free(screen):
    at, calls = screen
    at = at.selectbox(key="who").set_value("황정민").run()
    assert calls == ["황정민"] and "used" not in at.session_state and at.selectbox(key="who").value is None and not at.exception


def test_panel_holds_input_and_facts_as_plain_text(screen):
    at = ask(screen[0], "질문 하나")
    assert at.sidebar.text_input(key="question")
    assert any("&lt;b&gt;공포" in h.proto.body for h in at.sidebar.get("html"))
    assert any("&lt;i&gt;원문" in h.proto.body and "출연" in h.proto.body for h in at.sidebar.get("html"))
