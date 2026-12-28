"""인터넷에 공개하는 데모 화면(Streamlit Community Cloud). 실행: streamlit run streamlit_app.py

질문은 app.py의 answer()가 그대로 처리하고, 그림과 표는 index.html이 그린다.
누가 쓰든 배포한 사람의 API 키로 요금이 나가므로 횟수를 제한한다.
"""
import json
import os
from datetime import date

import streamlit as st

st.set_page_config(page_title="영화인 연결 고리", page_icon="🎬", layout="wide")
st.secrets.load_if_toml_exists()  # 배포 설정에 넣은 키를 환경변수로 올린다

import app  # noqa: E402  (키를 올린 뒤에 불러야 한다)

PER_VISIT, PER_DAY, KEEP = 20, 100, 500
SCHEMAS = {"after": "바꾼 후: 인물과 영화만", "before": "바꾸기 전: 상·장르·배경까지"}
EXAMPLES = ["송강호와 김민희는 몇 단계로 이어져?", "나홍진과 김민희는 몇 단계로 이어지나?", "송강호를 빼고 봉준호와 박찬욱을 이어 줘",
            "송강호와 고영남은 이어져?", "송강호가 받은 상은 뭐야?"]


@st.cache_resource
def shared() -> dict:
    # ponytail: 앱이 다시 켜지면 0부터 센다. 최종 방어선은 Claude Console의 지출 한도다
    return {"day": None, "count": 0, "answers": {}}


def answer(question: str, schema: str) -> dict | None:
    """같은 질문은 저장한 답을 쓴다. 새 질문만 횟수를 세고, 한도를 넘으면 LLM을 부르지 않고 None을 돌려준다."""
    total, mine = shared(), st.session_state.get("used", 0)
    if (question, schema) in total["answers"]:
        return total["answers"][question, schema]
    if total["day"] != date.today():
        total.update(day=date.today(), count=0)
    if mine >= PER_VISIT or total["count"] >= PER_DAY:
        return None
    total["count"] += 1
    st.session_state.used = mine + 1
    result = app.answer(app.Ask(question=question, schema_name=schema))
    if result["status"] != "error" and len(total["answers"]) < KEEP:
        total["answers"][question, schema] = result
    return result


def page(result: dict) -> str:
    """index.html에 결과를 넣는다. '<'를 바꿔서 결과 안의 글자가 태그로 읽히지 않게 한다."""
    data = json.dumps(result, ensure_ascii=False).replace("<", "\\u003c")
    return (app.HERE / "index.html").read_text(encoding="utf-8").replace("<script>", f"<script>const RESULT = {data};</script>\n<script>", 1)


def pick(text: str) -> None:
    st.session_state.update(question=text, go=True)


st.title("영화인 연결 고리")
st.write("두 영화인이 어떤 작품과 사람을 거쳐 이어지는지 보여 줍니다. 영화를 잘 몰라도 길과 원문 근거를 따라가며 볼 수 있습니다. 같은 영화를 함께하면 1단계이고, 위키백과 문서 80건 안에서만 찾습니다.")
st.caption(f"넣은 질문은 Anthropic으로 전송됩니다. 개인 정보는 넣지 마세요. 한 번 접속하면 새 질문을 {PER_VISIT}번까지 할 수 있습니다.")
schema = st.radio("어느 그래프에서 찾을까요?", SCHEMAS, format_func=SCHEMAS.get, horizontal=True)
for column, text in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(text, on_click=pick, args=(text,), width="stretch")
with st.form("ask"):
    st.text_input("질문", key="question", max_chars=200, placeholder=EXAMPLES[0])
    go = st.form_submit_button("찾기", type="primary")
if go or st.session_state.pop("go", False):
    question = st.session_state.question.strip()
    if len(question) < 2:
        st.error("질문은 2자에서 200자 사이로 적어 주세요.")
        st.stop()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.error('API 키가 보이지 않습니다. 앱 설정의 Secrets에 ANTHROPIC_API_KEY = "키" 형식으로 넣어 주세요.')
        st.stop()
    with st.spinner("길을 찾는 중입니다."):
        found = answer(question, schema)
    if found is None:
        st.error("사용 한도에 도달했습니다. 저장소를 내려받으면 자기 키로 제한 없이 실행할 수 있습니다.")
        st.stop()
    height = 170 + (640 if found["picture"] else 0) + (110 + 58 * len(found["triples"]) if found["triples"] else 0)
    st.iframe(page(found), height=min(height, 1500))
