"""LLM을 부르지 않는 부분만 검사한다. 실행: pytest -q"""
import anthropic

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


def test_year_written_in_quote_beats_more_frequent_year():
    def said(year, quote):
        return {"film": "갑", "year": year, "quote": quote, "source": "문서"}
    # 같은 관계를 두 문서에서 뽑았고, 연도가 적힌 인용문이 뒤 문서의 짐작한 연도에 덮이면 안 된다
    quoted = {("가", "DIRECTED", "갑"): [said(2016, "2016년 영화 《갑》"), said(2015, "영화 《갑》")],
              ("나", "ACTED_IN", "갑"): [said(2015, "《갑》에 출연했다")]}
    g = build([row("가", "갑", "DIRECTED"), row("나", "갑")], quoted, "after")
    assert g.nodes["f:갑"]["year"] == 2016


def test_bridge_person_and_lost_count():
    assert bridges(build(ROWS, {}, "after")) == [("p:나", 1)]


def test_award_joins_people_only_before_the_change():
    before, after = build(ROWS, {}, "before"), build(ROWS, {}, "after")
    assert connect(before, "p:가", "p:라")["steps"] == 1
    assert connect(after, "p:가", "p:라")["steps"] is None
    assert {n for n in before if n[0] == "f"} == {n for n in after if n[0] == "f"}


def use_graph(monkeypatch):
    for module in (agent, app):
        monkeypatch.setattr(module, "movie_graph", lambda schema: build(ROWS, {}, schema))


def test_unknown_name_is_not_replaced(monkeypatch):
    use_graph(monkeypatch)
    s = agent.lookup({"schema": "after", "intent": "connect", "people": ["가", "없는이"], "avoid_people": [], "avoid_films": []})
    assert s["status"] == "missing" and "없는이" in s["answer"]


def test_fact_needs_relation_in_schema(monkeypatch):
    use_graph(monkeypatch)
    q = {"intent": "fact", "subject": "가", "subject_kind": "person", "relation": "WON_AWARD", "ends": ["p:가"]}
    assert agent.facts({**q, "schema": "after"})["status"] == "no_schema"
    assert [t["t"] for t in agent.facts({**q, "schema": "before"})["triples"]] == ["[큰상]"]


def test_demo_uses_only_people_and_films(monkeypatch):
    use_graph(monkeypatch)
    old = app.Ask(question="그림에서 고름", people=["가", "라"], schema_name="before")   # 예전 화면이 보내던 값은 무시한다
    assert app.answer(old)["status"] == "disconnected"
    assert [k for k, _ in app.card("p:가")["lines"]] == ["문서 속 영화", "자주 함께한 사람"]
    assert app.card("f:갑")["lines"] == [["연출", "나"]]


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


def test_home_draws_every_node_once_without_overlap():
    g = agent.movie_graph("after")
    p = app.home()["picture"]
    assert {n["id"] for n in p["nodes"]} == set(g) and len(p["nodes"]) == len(g) and len(p["edges"]) == g.number_of_edges()
    at = sorted((n["x"], n["y"]) for n in p["nodes"])
    near = [(a, b) for i, a in enumerate(at) for b in at[i + 1:i + 60] if (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 < 14 ** 2]
    assert not near


def test_one_person_is_drawn_with_films_and_partners(monkeypatch):
    use_graph(monkeypatch)
    q = {"intent": "person", "people": ["나"], "avoid_people": [], "avoid_films": [], "status": "ok"}
    s = q | {"schema": "after"}
    assert agent.after_lookup(s | agent.lookup(s)) == "around"
    r = agent.around(s | agent.lookup(s))
    assert "영화 2편" in r["answer"] and "2명" in r["answer"] and len(r["triples"]) == 4
    p = app.picture_one(agent.movie_graph("after"), "p:나", r["result"])
    assert {n["id"]: n["ring"] for n in p["nodes"]} == {"p:나": 0, "f:갑": 1, "f:을": 1, "p:가": 2, "p:다": 2}
    s = q | {"schema": "after", "people": ["나"], "avoid_people": ["가"]}
    r = agent.around(s | agent.lookup(s))
    assert "1명" in r["answer"] and r["result"]["alone_count"] == 0   # 빼 달라고 한 사람은 문서에 없는 것이 아니다
    s = q | {"schema": "after", "people": ["라"]}
    r = agent.around(s | agent.lookup(s))["result"]
    assert r["alone_count"] == 1 and app.picture_one(agent.movie_graph("after"), "p:라", r)["alone_count"] == 1
    s = q | {"schema": "before", "people": ["가"]}
    r = agent.around(s | agent.lookup(s))
    assert ("p:가", "a:큰상") in r["result"]["edges"] and "1개" in r["answer"]


def test_nothing_is_left_out_of_the_picture(monkeypatch):
    rows = [row("가", f"영화{i}") for i in range(60)] + [row(f"사람{i}", "영화0") for i in range(150)]
    g = build(rows, {}, "after")
    monkeypatch.setattr(agent, "movie_graph", lambda schema: g)
    s = {"intent": "person", "people": ["가"], "avoid_people": [], "avoid_films": [], "status": "ok", "schema": "after"}
    r = agent.around(s | agent.lookup(s))
    rings = [n["ring"] for n in app.picture_one(g, "p:가", r["result"])["nodes"]]
    assert (rings.count(1), rings.count(2), len(r["triples"])) == (60, 150, 210)
    rows = [row(who, f"영화{i}") for i in range(40) for who in ("가", "나")] + [row("가", f"혼자{i}") for i in range(30)]
    g = build(rows, {}, "after")
    paths = connect(g, "p:가", "p:나")["paths"]
    assert len(paths) == 40 and len(app.picture(g, ["p:가", "p:나"], paths)["nodes"]) == 72


def test_picked_people_skip_question_reading(monkeypatch):
    use_graph(monkeypatch)
    monkeypatch.setattr(agent, "client", lambda: 1 / 0)   # LLM을 부르면 실패한다
    one = app.answer(app.Ask(question="그림에서 고름", people=["나"]))
    assert one["status"] == "ok" and one["picture"]["center"] == "나"
    assert app.answer(app.Ask(question="그림에서 고름", people=["가", "라"]))["status"] == "disconnected"


def test_every_name_in_the_picture_leads_back_to_the_same_person():
    for schema in ("before", "after"):
        g = agent.movie_graph(schema)
        assert all(find(g, agent.label(g, n), "p") == [n] and len(agent.label(g, n)) <= 90 for n in g if n[0] == "p")


def test_missing_key_and_blank_question_get_a_guide_not_a_crash(monkeypatch):
    use_graph(monkeypatch)

    def no_key():
        raise anthropic.AnthropicError("no credentials")
    monkeypatch.setattr(agent, "client", no_key)
    missing = agent.ask("송강호와 봉준호는 이어져?")
    assert missing["status"] == "error" and "ANTHROPIC_API_KEY" in missing["answer"]
    assert agent.ask("   ")["status"] == "other"   # LLM을 부르지 않는다
