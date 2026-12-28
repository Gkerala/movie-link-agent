"""인터넷에 공개하는 데모 화면(Streamlit Community Cloud). 실행: streamlit run streamlit_app.py

질문은 app.py의 answer()가 그대로 처리하고, 그림과 표는 index.html이 그린다.
누가 쓰든 배포한 사람의 API 키로 요금이 나가므로 횟수를 제한한다.
"""
import os
import tempfile
from datetime import date
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from pydantic import ValidationError

st.set_page_config(page_title="영화인 연결 고리", page_icon="🎬", layout="wide")
st.secrets.load_if_toml_exists()  # 배포 설정에 넣은 키를 환경변수로 올린다

import app  # noqa: E402  (키를 올린 뒤에 불러야 한다)

PER_VISIT, PER_DAY, KEEP = 20, 100, 500
SCHEMAS = {"after": "바꾼 후: 인물과 영화만", "before": "바꾸기 전: 상·장르·배경까지"}
EXAMPLES = ["송강호와 김민희는 몇 단계로 이어져?", "나홍진과 김민희는 몇 단계로 이어지나?", "송강호를 빼고 봉준호와 박찬욱을 이어 줘",
            "송강호와 고영남은 이어져?", "송강호가 받은 상은 뭐야?", "송강호"]


@st.cache_resource
def shared() -> dict:
    # ponytail: 앱이 다시 켜지면 0부터 센다. 최종 방어선은 Claude Console의 지출 한도다
    return {"day": None, "count": 0, "answers": {}}


def answer(body: app.Ask) -> dict | None:
    """같은 질문은 저장한 답을 쓴다. 그림에서 한 사람을 고른 것은 LLM을 부르지 않아 세지 않는다. 그 밖의 새 질문만 횟수를 세고, 한도를 넘으면 LLM을 부르지 않고 None을 돌려준다."""
    total, mine = shared(), st.session_state.get("used", 0)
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
        people = app.Ask(question="그림에서 고름", people=st.session_state.graph["people"]).people
    except (ValidationError, KeyError, TypeError):
        return
    if people:
        st.session_state.update(question=people[0] if len(people) == 1 else f"{people[0]}, {people[1]} 연결 고리", people=people, go=True)


def pick(text: str) -> None:
    st.session_state.update(question=text, go=True)


def again() -> None:
    """그래프를 바꾸면 마지막 질문을 새 그래프에서 다시 찾는다."""
    if "asked" in st.session_state:
        question, people = st.session_state.asked
        st.session_state.update(question=question, people=people, go=True)


st.title("영화인 연결 고리")
st.write("두 영화인이 어떤 영화와 사람을 거쳐 이어지는지 찾습니다. 영화를 잘 몰라도 길과 원문 근거를 따라가며 볼 수 있습니다.")
if "question" not in st.session_state:   # 빈 화면 대신 LLM을 부르지 않는 그래프를 먼저 보여 준다
    st.session_state.update(question="송강호", people=["송강호"], go=True)
with st.form("ask", border=False), st.container(horizontal=True, vertical_alignment="bottom"):
    st.text_input("영화인 한 명이나 두 명", key="question", max_chars=200, placeholder=EXAMPLES[0])
    go = st.form_submit_button("찾기", type="primary")
with st.container(horizontal=True, gap="small"):
    for text in EXAMPLES:
        st.button(text, on_click=pick, args=(text,))
schema = st.radio("어느 그래프에서 찾을까요?", SCHEMAS, format_func=SCHEMAS.get, horizontal=True, on_change=again)
st.caption(f"같은 영화를 함께하면 1단계입니다. 위키백과 문서 80건 안에서만 찾습니다. 넣은 질문은 Anthropic으로 전송되니 개인 정보는 넣지 마세요. 한 번 접속하면 새 질문을 {PER_VISIT}번까지 할 수 있습니다.")
if go or st.session_state.pop("go", False):
    question, people = st.session_state.question.strip(), st.session_state.pop("people", [])
    st.session_state.asked = (question, people)
    if len(question) < 2:
        st.error("질문은 2자에서 200자 사이로 적어 주세요.")
        st.stop()
    if len(people) != 1 and not os.environ.get("ANTHROPIC_API_KEY"):
        st.error('API 키가 보이지 않습니다. 앱 설정의 Secrets에 ANTHROPIC_API_KEY = "키" 형식으로 넣어 주세요.')
        st.stop()
    with st.spinner("길을 찾는 중입니다."):
        found = answer(app.Ask(question=question, schema_name=schema, people=people))
    if found is None:
        st.error("사용 한도에 도달했습니다. 저장소를 내려받으면 자기 키로 제한 없이 실행할 수 있습니다.")
        st.stop()
    components.declare_component("graph", path=web_folder((app.HERE / "index.html").read_text(encoding="utf-8")))(result=found, key="graph", on_change=follow)
