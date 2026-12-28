# 영화인 연결 고리

"송강호와 김민희는 몇 단계로 이어져?"라고 물으면, 두 사람의 그래프가 어느 작품과 사람에서 만나는지 찾아 보여 주는 LangGraph 에이전트입니다. 같은 영화를 함께하면 1단계입니다. "송강호"처럼 한 사람의 이름만 넣으면 그 사람을 가운데 두고 영화와 함께한 사람을 그립니다. 그림 속 영화나 사람을 누르면 이어진 것만 남고, 그림 위에 나오는 버튼으로 시작점을 바꾸거나 연결 고리를 찾습니다(사람을 오른쪽 버튼으로 눌러도 됩니다). 이름을 모르면 왼쪽 목록에서 고르고, "←" 버튼으로 앞의 질문에 돌아갑니다.

**영화를 잘 몰라도 볼 수 있습니다.** 이어지는 길을 그림으로 보여 주고, 관계마다 출처 문서와 원문 인용문을 붙입니다. 근거가 없으면 없다고 답합니다.

지하철 노선도에서 환승역을 찾는 일과 비슷합니다. 사람이 역이고 함께한 영화가 노선입니다. 다만 노선도에는 모든 역이 있지만 이 그래프에는 위키백과 문서 80건에 적힌 관계만 있어서, 길이 없다고 나와도 실제로 관계가 없다는 뜻은 아닙니다.

**데모:** https://movie-link-agent.streamlit.app (설치 없이 바로 써 볼 수 있습니다)

![데모 화면](output/demo_plus.png)

## 결과

강의가 제공한 영화 그래프에서 **인물과 영화, 연출·출연 관계만 남겼습니다.** 원래 그래프에서는 같은 상을 받은 두 사람이 "1단계"로 이어졌기 때문입니다.

| | 바꾸기 전 | 바꾼 후 |
|---|---|---|
| 노드 / 엣지 | 1,618 / 2,320 | 1,047 / 1,156 |
| 봉준호 – 박찬욱 | 1단계 (둘 다 대한민국 영화대상 수상) | 2단계 (송강호를 거침) |
| 확인 문항 10건, 2차 판정 (맞음 / 일부 맞음 / 틀림) | 1 / 2 / 7 | 7 / 1 / 2 |
| 같은 문항, 내가 한 3차 판정 | 1 / 2 / 7 | 8 / 0 / 2 |

바꾼 그래프만 쓰면 상과 장르는 답하지 못합니다. 그래서 데모의 기본값("상·장르 포함")은 길은 바꾼 그래프에서, 상·장르 같은 정보는 원래 그래프에서 찾습니다. 같은 문항으로 다시 재면 8 / 2 / 0이지만, 틀린 문항을 보고 고친 뒤의 점수입니다. 설계와 문항별 원인은 [REPORT.md](REPORT.md)에 있습니다.

## 실행

```bash
pip install -r requirements.txt
cp .env.example .env                      # ANTHROPIC_API_KEY를 채운다
python -m uvicorn app:app --port 8010     # http://127.0.0.1:8010
```

질문 하나에 Claude(`claude-opus-5-6`)를 최대 두 번 부르며 요금이 나옵니다. `.env`는 저장소에 올라가지 않습니다. 제공 삼중항은 처음 실행할 때 자동으로 내려받습니다.

```bash
python agent.py "송강호와 김민희는 몇 단계로 이어져?" before   # 터미널에서 묻기 (before / after / plus)
python build_graph.py      # 개수 변화 표
python visualize.py        # 전후 시각화 HTML
streamlit run streamlit_app.py   # 인터넷 배포용 화면
python run_checks.py       # 확인 문항 넣기 (뒤에 plus를 적으면 그것만)
python -m pytest -q        # LLM을 부르지 않는 검사
```

`extract.py`는 다시 돌릴 필요가 없습니다. 결과가 `data/triples.json`에 있습니다. 돌리려면 `OPENAI_API_KEY`와 강의 문서 80건(`data/raw/cinephile_kb_80/docs`)이 필요합니다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `build_graph.py` | 스키마 변경을 적용해 전후 그래프를 만들고 최단 경로를 찾는다 |
| `agent.py` | LangGraph 에이전트 |
| `app.py`, `index.html` | 데모 화면 |
| `streamlit_app.py` | 인터넷 배포용 화면. 같은 그림을 쓰고 사용 횟수를 제한한다 |
| `visualize.py` | 전후 인터랙티브 시각화 (`output/graph_before.html`, `output/graph_after.html`) |
| `run_checks.py`, `data/checks.csv` | 확인 문항과 실행 (`output/checks_result.json`) |
| `extract.py`, `data/triples.json` | 근거 인용문과 함께 다시 뽑은 연출·출연 관계 |

## 출처

문서와 인용문은 한국어 위키백과(CC BY-SA)에서 왔고, 문서 묶음과 제공 삼중항은 강의 저장소 [88chacha/cinephile-agent-data](https://github.com/88chacha/cinephile-agent-data)의 것입니다.
