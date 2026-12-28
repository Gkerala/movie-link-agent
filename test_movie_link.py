"""LLM을 부르지 않는 부분만 검사한다. 실행: pytest -q"""
import agent
import app
from build_graph import bridges, build, connect, find
from extract import key, reject_reason, split_text


def row(h, t, r="ACTED_IN", year=None, h_type="Person", t_type="Film"):
    return {"h": h, "h_type": h_type, "r": r, "t": t, "t_type": t_type, "props": {"year": year} if year else {}, "source": "문서"}


# 가-갑-나-을-다 로 이어지고, 라는 병에만 나와 떨어져 있다. 가와 라는 같은 상을 받았다
ROWS = [row("가", "갑"), row("나", "갑", "DIRECTED"), row("나", "을"), row("다", "을"), row("라", "병"),
        row("가", "큰상", "WON_AWARD", t_type="Award"), row("라", "큰상", "WON_AWARD", t_type="Award")]


def test_split_text_keeps_every_character():
    text = "가나다라. " * 1000
    chunks = split_text(text, 300, 30)
    assert chunks[0] == text[:len(chunks[0])] and text.endswith(chunks[-1])
    assert all(c in text for c in chunks) and all(len(c) <= 300 for c in chunks)
    assert sum(len(c) for c in chunks) - 30 * (len(chunks) - 1) == len(text)


def test_reject_reason_needs_quote_and_both_names():
    rel = {"person": "송강호", "film": "괴물", "quote": "송강호가 괴물에 출연했다"}
    assert reject_reason(rel, "봉준호", "2006년 송강호가 괴물에 출연했다.") is None
    assert reject_reason(rel, "봉준호", "다른 문장") == "인용문이 원문에 없음"
    assert reject_reason({**rel, "quote": "괴물에 출연했다"}, "봉준호", "괴물에 출연했다") == "인용문에 인물이 없음"
    assert reject_reason({**rel, "quote": "괴물에 출연했다"}, "송강호", "괴물에 출연했다") is None


def test_key_ignores_spacing_and_trailing_parenthesis():
    assert key("괴물 (2006년 영화)") == key(" 괴물 ") == "괴물"


def test_step_counts_shared_films():
    g = build(ROWS, {}, "after")
    assert connect(g, "p:가", "p:나")["steps"] == 1
    assert connect(g, "p:가", "p:다")["steps"] == 2
    assert connect(g, "p:가", "p:다")["paths"] == [["p:가", "f:갑", "p:나", "f:을", "p:다"]]
    assert connect(g, "p:가", "p:가")["steps"] == 0


def test_no_path_when_disconnected_or_avoided():
    g = build(ROWS, {}, "after")
    assert connect(g, "p:가", "p:라")["steps"] is None
    assert connect(g, "p:가", "p:다", ("p:나",))["steps"] is None


def test_same_title_far_years_are_two_films():
    g = build([row("가", "하녀", year=1960), row("나", "하녀", year=2010), row("다", "하녀", year=2010), row("라", "하녀")], {}, "after")
    assert len(find(g, "하녀", "f")) == 2
    assert connect(g, "p:가", "p:나")["steps"] is None
    assert connect(g, "p:다", "p:라")["steps"] == 1   # 연도 없는 행은 많이 나온 쪽으로


def test_bridge_person_and_lost_count():
    assert bridges(build(ROWS, {}, "after")) == [("p:나", 1)]


def test_award_joins_people_only_before_the_change():
    before, after = build(ROWS, {}, "before"), build(ROWS, {}, "after")
    assert connect(before, "p:가", "p:라")["steps"] == 1
    assert connect(after, "p:가", "p:라")["steps"] is None
    assert {n for n in before if n[0] == "f"} == {n for n in after if n[0] == "f"}


def use_graph(monkeypatch):
    monkeypatch.setattr(agent, "movie_graph", lambda schema: build(ROWS, {}, schema))


def test_unknown_name_is_not_replaced(monkeypatch):
    use_graph(monkeypatch)
    s = agent.lookup({"schema": "after", "intent": "connect", "people": ["가", "없는이"], "avoid_people": [], "avoid_films": []})
    assert s["status"] == "missing" and "없는이" in s["answer"]


def test_fact_needs_relation_in_schema(monkeypatch):
    use_graph(monkeypatch)
    q = {"intent": "fact", "subject": "가", "subject_kind": "person", "relation": "WON_AWARD", "ends": ["p:가"]}
    assert agent.facts({**q, "schema": "after"})["status"] == "no_schema"
    assert [t["t"] for t in agent.facts({**q, "schema": "before"})["triples"]] == ["[큰상]"]


def test_answer_check_catches_missing_wrong_and_extra_names():
    rows = [row("송강호", "괴물"), row("봉준호", "괴물", "DIRECTED"), row("김민희", "화차")]
    g = build(rows, {}, "after")
    result = connect(g, "p:송강호", "p:봉준호")
    assert agent.answer_problem(g, result, "1단계입니다. 송강호가 〈괴물〉에 출연했고 봉준호가 연출했습니다.") is None
    assert "빠짐" in agent.answer_problem(g, result, "1단계입니다. 송강호와 봉준호입니다.")
    assert "단계" in agent.answer_problem(g, result, "2단계입니다. 송강호, 괴물, 봉준호")
    assert "김민희" in agent.answer_problem(g, result, "1단계입니다. 송강호, 괴물, 봉준호, 김민희")


def test_picture_puts_each_person_on_own_side():
    g = build(ROWS + [row("가", "정"), row("다", "무")], {}, "after")
    p = app.picture(g, ["p:가", "p:다"], connect(g, "p:가", "p:다")["paths"])
    at = {n["id"]: (n["column"], n["side"]) for n in p["nodes"]}
    assert (at["p:가"], at["p:나"], at["p:다"]) == ((0, None), (2, None), (4, None))
    assert (at["f:정"], at["f:무"]) == ((None, "left"), (None, "right"))
    assert sum(e["path"] for e in p["edges"]) == 4 and p["joined"]
