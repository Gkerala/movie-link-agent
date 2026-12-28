"""인터넷에 공개하는 데모 화면(Streamlit Community Cloud). 실행: streamlit run streamlit_app.py

질문은 app.py의 answer()가 그대로 처리하고, 그림과 표는 index.html이 그린다.
누가 쓰든 배포한 사람의 API 키로 요금이 나가므로 횟수를 제한한다.
"""
import os
import tempfile
from datetime import date
from html import escape
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from pydantic import ValidationError

st.set_page_config(page_title="영화인 연결 고리", page_icon="🎬", layout="wide", initial_sidebar_state=340)
st.secrets.load_if_toml_exists()  # 배포 설정에 넣은 키를 환경변수로 올린다

import app  # noqa: E402  (키를 올린 뒤에 불러야 한다)

PER_VISIT, PER_DAY, KEEP = 20, 100, 500
PROOF_HEIGHT = 420   # 근거 목록이 길면 이 높이 안에서 넘겨 본다
SCHEMAS = {"plus": "상·장르 포함 (추천)", "after": "바꾼 후", "before": "바꾸기 전"}
SCHEMA_NOTES = ["길은 함께한 영화로만 잇고, 상·장르는 정보로 보여 줌", "인물과 영화만. 상·장르는 답하지 못함", "상·장르·배경도 길로 써서, 같은 상을 받으면 이어진 것으로 셈"]
EXAMPLES = ["송강호와 김민희는 몇 단계로 이어져?", "나홍진과 김민희는 몇 단계로 이어지나?", "송강호를 빼고 봉준호와 박찬욱을 이어 줘",
            "송강호와 고영남은 이어져?", "송강호가 받은 상은 뭐야?", "송강호"]


@st.cache_resource
def shared() -> dict:
    # ponytail: 앱이 다시 켜지면 0부터 센다. 최종 방어선은 Claude Console의 지출 한도다
    return {"day": None, "count": 0, "answers": {}, "code": None}


def answer(body: app.Ask) -> dict | None:
    """같은 질문은 저장한 답을 쓴다. 그림에서 한 사람을 고른 것은 LLM을 부르지 않아 세지 않는다. 그 밖의 새 질문만 횟수를 세고, 한도를 넘으면 LLM을 부르지 않고 None을 돌려준다."""
    total, mine = shared(), st.session_state.get("used", 0)
    if total["code"] is not app:   # 새 코드를 올리면 app을 다시 읽는다. 예전 코드가 만든 답은 버린다
        total.update(code=app, answers={})
    asked = (body.question, body.schema_name, *body.people)
    if asked in total["answers"]:
        return total["answers"][asked]
    if len(body.people) == 1:
        return app.answer(body)
    if total["day"] != date.today():
        total.update(day=date.today(), count=0)
    if mine >= PER_VISIT or total["count"] >= PER_DAY:
        return None
    total["count"] += 1
    st.session_state.used = mine + 1
    result = app.answer(body)
    if result["status"] != "error" and len(total["answers"]) < KEEP:
        total["answers"][asked] = result
    return result


@st.cache_resource
def web_folder(html: str) -> str:
    """컴포넌트는 폴더를 통째로 공개한다. .env가 있는 이 폴더 대신 index.html만 든 임시 폴더를 준다. 내용이 바뀌면 새로 만든다."""
    folder = Path(tempfile.mkdtemp())
    (folder / "index.html").write_text(html, encoding="utf-8")
    return str(folder)


def follow() -> None:
    """그림에서 고른 사람으로 다시 찾는다. 브라우저가 보낸 값이라 형식을 확인하고, 틀리면 버린다."""
    try:
        if st.session_state.graph.get("back"):
            return back()
        people = app.Ask(question="그림에서 고름", people=st.session_state.graph["people"]).people
    except (ValidationError, KeyError, TypeError, AttributeError):
        return
    if people:
        st.session_state.update(question=people[0] if len(people) == 1 else f"{people[0]}, {people[1]} 연결 고리", people=people, go=True)


def back() -> None:
    """바로 앞에 본 질문으로 돌아간다. 저장한 답을 쓰므로 LLM을 다시 부르지 않는다."""
    trail = st.session_state.trail
    if len(trail) > 1:
        question, people, schema = trail[-2]
        st.session_state.update(trail=trail[:-1], question=question, people=people, schema=schema, go=True)


def choose() -> None:
    """목록에서 고른 사람의 그래프를 본다. LLM을 부르지 않는다."""
    if name := st.session_state.who:
        st.session_state.update(question=name, people=[name], go=True, who=None)


@st.cache_data
def names(schema: str) -> dict[str, int]:
    """고를 수 있는 사람과 영화 편수. 영화가 많은 사람부터."""
    g = app.movie_graph(schema)
    films = {g.nodes[n]["name"]: sum(m[0] == "f" for m in g[n]) for n in g if n[0] == "p"}
    return dict(sorted(films.items(), key=lambda x: (-x[1], x[0])))


def pick(text: str) -> None:
    st.session_state.update(question=text, go=True)


def info(cards: list[dict]) -> None:
    """인물과 영화의 기본 정보. 이름은 문서에서 온 글자라 태그로 읽히지 않게 바꾼다."""
    for c in cards:
        lines = "".join(f"<dt style='margin:0;padding:0;opacity:.65'>{escape(k)}</dt><dd style='margin:0 0 7px;padding:0'>{escape(v)}</dd>" for k, v in c["lines"])
        name = f"<h3 style='margin:0 0 6px;padding:10px 0 0;border-top:2px solid;font-size:21px'>{escape(c['name'])}</h3>"
        st.html(f"{name}<dl style='margin:0;padding:0;font-size:14.5px;line-height:1.5'>{lines}</dl>")


def proof(triples: list[dict]) -> None:
    """근거가 된 관계와 원문. 이름과 인용문은 문서에서 온 글자라 태그로 읽히지 않게 바꾼다."""
    if not triples:
        return
    items = "".join(
        f"<li style='margin:0;padding:8px 0;border-bottom:1px solid #d5d8dd'><b style='display:block'>{escape(t['h'])} → {escape(app.gr.ROLE[t['relation']])}"
        f"{escape(' (' + ' / '.join(t['details']) + ')') if t['details'] else ''} → {escape(t['t'])}</b>"
        f"{escape('“' + t['quote'] + '”' if t['quote'] else '인용문 없음')} ({escape(t['source'])} 문서)</li>" for t in triples)
    with st.expander(f"근거가 된 원문 {len(triples)}건", expanded=True), st.container(height=PROOF_HEIGHT if len(triples) > 5 else "content", border=False):
        st.html(f"<ul style='list-style:none;margin:0;padding:0;font-size:14.5px;line-height:1.5'>{items}</ul>")


def again() -> None:
    """그래프를 바꾸면 마지막 질문을 새 그래프에서 다시 찾는다."""
    if "asked" in st.session_state:
        question, people = st.session_state.asked
        st.session_state.update(question=question, people=people, go=True)


def first_ask() -> app.Ask:
    """새로고침하면 접속 정보가 사라지므로 주소에 적어 둔 마지막 질문을 읽는다. 없거나 형식이 틀리면 LLM을 부르지 않는 송강호 그래프로 시작한다."""
    url = st.query_params
    try:
        return app.Ask(question=url["q"], people=url.get_all("p"), schema_name=url["g"])
    except (ValidationError, KeyError):
        return app.Ask(question="송강호", people=["송강호"], schema_name="plus")


if "question" not in st.session_state:
    start = first_ask()
    st.session_state.update(question=start.question, people=start.people, schema=start.schema_name, trail=[], go=True)
# 패널을 접고 펼치는 기본 버튼은 화살표뿐이고 접는 쪽은 숨어 있어서, 늘 보이게 하고 글자를 붙인다
st.html("""<style>
[data-testid=stMainBlockContainer]{padding-top:3.5rem;padding-bottom:1rem}
[data-testid=stSidebarCollapseButton]{visibility:visible!important;display:block!important}
[data-testid=stSidebarCollapseButton] button,[data-testid=stExpandSidebarButton]{width:auto!important;padding:4px 10px!important;border:1px solid #8a9099!important;gap:4px}
[data-testid=stSidebarCollapseButton] button::after{content:"패널 접기";font-size:14.5px}
[data-testid=stExpandSidebarButton]::after{content:"패널 펼치기";font-size:14.5px}
</style>""")
# 휴대폰에서는 옆 패널이 접히거나 결과를 덮으므로 위아래로 놓는다
phone = "Mobi" in (st.context.headers.get("User-Agent") or "")
with st.container() if phone else st.sidebar:
    st.title("영화인 연결 고리", anchor=False)
    st.write("두 영화인이 어떤 영화와 사람을 거쳐 이어지는지 찾습니다. 같은 영화를 함께하면 1단계입니다.")
    with st.form("ask", border=False):
        st.text_input("영화인 한 명이나 두 명", key="question", max_chars=200, placeholder=EXAMPLES[0])
        go = st.form_submit_button("찾기", type="primary", width="stretch")
    films = names(st.session_state.schema)
    st.selectbox("이름을 모르면 목록에서 고르기", films, index=None, key="who", on_change=choose, placeholder=f"{len(films)}명 가운데 찾기",
                 format_func=lambda name: f"{name} · 영화 {films.get(name, 0)}편")
    with st.expander("예시 질문"):
        for text in EXAMPLES:
            st.button(text, on_click=pick, args=(text,), width="stretch")
    schema = st.radio("어느 그래프에서 찾을까요?", SCHEMAS, format_func=SCHEMAS.get, captions=SCHEMA_NOTES, key="schema", on_change=again)
    beside = st.container()
    st.caption(f"위키백과 문서 80건 안에서만 찾습니다. 넣은 질문은 Anthropic으로 전송되니 개인 정보는 넣지 마세요. 한 번 접속하면 새 질문을 {PER_VISIT}번까지 할 수 있습니다.")
if go or st.session_state.pop("go", False):
    question, people = st.session_state.question.strip(), st.session_state.pop("people", [])
    st.session_state.asked = (question, people)
    if len(question) < 2:
        st.error("질문은 2자에서 200자 사이로 적어 주세요.")
        st.stop()
    st.query_params.from_dict({"q": question, "p": people, "g": schema})
    if len(people) != 1 and not os.environ.get("ANTHROPIC_API_KEY"):
        st.error('API 키가 보이지 않습니다. 앱 설정의 Secrets에 ANTHROPIC_API_KEY = "키" 형식으로 넣어 주세요.')
        st.stop()
    with st.spinner("길을 찾는 중입니다."):
        found = answer(app.Ask(question=question, schema_name=schema, people=people))
    if found is None:
        st.error("사용 한도에 도달했습니다. 저장소를 내려받으면 자기 키로 제한 없이 실행할 수 있습니다.")
        st.stop()
    trail = st.session_state.trail
    if not trail or trail[-1] != (question, people, schema):
        trail = st.session_state.trail = [*trail, (question, people, schema)]
    components.declare_component("graph", path=web_folder((app.HERE / "index.html").read_text(encoding="utf-8")))(result=found, before=trail[-2][0] if len(trail) > 1 else None, key="graph", on_change=follow)
    with st.container() if phone else beside:
        proof(found["triples"])
        info(found["cards"])
