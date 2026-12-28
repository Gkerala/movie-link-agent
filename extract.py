"""위키백과 문서에서 (인물, 연출·출연, 영화)만 뽑아 data/triples.json에 저장한다.

python extract.py --estimate   # 호출 수와 예상 토큰만 계산 (LLM을 부르지 않음)
python extract.py --limit 3    # 문서 3건만 시험 (저장하지 않음)
python extract.py              # 전체 추출
"""
import argparse
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "data/raw/cinephile_kb_80/docs"
OUT = ROOT / "data/triples.json"
DATA_URL = "https://raw.githubusercontent.com/88chacha/cinephile-agent-data/main/data/cinephile_d42_data.zip"
MODEL = "gpt-6-luna"
CHUNK_CHARS = 2400
OVERLAP = 200
WORKERS = 8

GUIDE = """한국 영화 위키백과 문서의 일부에서 인물과 영화의 관계만 뽑는다.

관계는 두 가지뿐이다.
- DIRECTED: 인물이 그 영화를 연출했다(감독).
- ACTED_IN: 인물이 그 영화에 배우로 출연했다(주연, 조연, 단역, 특별출연, 목소리 출연).

규칙
1. 글에 적힌 사실만 뽑는다. 알고 있는 지식으로 채우지 않는다.
2. person은 실존 인물의 이름이다. 극 중 배역 이름을 쓰지 않는다. '송강호: 기택 역'이면 송강호다.
3. film은 영화 제목이다. TV 드라마, 연극, 뮤지컬, 예능, 뮤직비디오, 책은 뽑지 않는다.
4. 출연이 무산됐거나 거절한 작품, 후보로만 거론된 배역, 각본·제작·음악만 맡은 경우는 뽑지 않는다.
5. 수상 목록에 이름과 영화가 함께 있어도 감독상·신인감독상이면 DIRECTED, 연기상이면 ACTED_IN이다. 작품상·각본상만으로는 뽑지 않는다.
6. '그는', '이 영화에서'처럼 줄여 쓴 말은 [문서 제목]과 앞 문장을 보고 실제 이름으로 바꾼다.
7. year는 글에 적힌 영화 개봉 연도다. 글에 없으면 null이다. 시상식이 열린 해를 쓰지 않는다.
8. quote는 근거가 되는 부분을 글에서 한 글자도 바꾸지 않고 그대로 옮긴 것이다. 100자를 넘기지 않는다.
   인물 이름과 영화 제목이 모두 들어가게 고른다. 둘 중 하나가 [문서 제목]과 같으면 나머지 하나만 있어도 된다.
9. 해당하는 관계가 없으면 빈 목록을 낸다."""


class Relation(BaseModel):
    person: str
    relation: Literal["DIRECTED", "ACTED_IN"]
    film: str
    year: int | None
    quote: str


class Relations(BaseModel):
    relations: list[Relation]


def key(name: str) -> str:
    """비교용 이름: 끝의 괄호, 공백, 기호를 뗀 소문자."""
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name.strip())
    return re.sub(r"[^0-9a-z가-힣一-龥]", "", name.lower())


def squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text)


def reject_reason(rel: dict, title: str, chunk: str) -> str | None:
    """인용문이 원문에 있고 두 이름을 뒷받침하면 None, 아니면 버리는 이유."""
    person, film, quote = key(rel["person"]), key(rel["film"]), rel["quote"]
    if not person or not film:
        return "이름이 비었음"
    if not squeeze(quote) or squeeze(quote) not in squeeze(chunk):
        return "인용문이 원문에 없음"
    has_person = person in key_text(quote) or person == key(title)
    has_film = film in key_text(quote) or film == key(title)
    if not has_person:
        return "인용문에 인물이 없음"
    if not has_film:
        return "인용문에 영화가 없음"
    return None


def key_text(text: str) -> str:
    """문장용 비교 키. 문장 안의 괄호는 남겨야 하므로 기호만 뗀다."""
    return re.sub(r"[^0-9a-z가-힣一-龥]", "", text.lower())


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> list[str]:
    """줄바꿈이나 문장 끝에서 자르고, 앞뒤 조각을 조금 겹친다."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(". ", start + size // 2, end))
            end = cut + 1 if cut > 0 else end
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def load_docs() -> dict[str, str]:
    """문서 80건을 {제목: 본문}으로 읽는다. 없으면 강의 데이터를 내려받는다."""
    if not DOCS_DIR.is_dir():
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(ROOT / "data/raw")
    return {p.stem.replace("_", " "): p.read_text(encoding="utf-8") for p in sorted(DOCS_DIR.glob("*.md"))}


def extract_chunk(client: OpenAI, title: str, chunk: str) -> dict:
    """조각 하나에서 관계를 뽑는다. 실패는 숨기지 않고 error에 남긴다."""
    try:
        r = client.responses.parse(model=MODEL, store=False, instructions=GUIDE,
                                   input=f"[문서 제목] {title}\n\n{chunk}", text_format=Relations)
    except OpenAIError as e:
        return {"error": f"{title}: {type(e).__name__}", "kept": [], "dropped": [], "usage": (0, 0)}
    usage = (r.usage.input_tokens, r.usage.output_tokens)
    if r.output_parsed is None:
        return {"error": f"{title}: 빈 응답", "kept": [], "dropped": [], "usage": usage}
    rows = [{**x.model_dump(), "source": title} for x in r.output_parsed.relations]
    judged = [(row, reject_reason(row, title, chunk)) for row in rows]
    return {"error": None, "usage": usage,
            "kept": [row for row, why in judged if why is None],
            "dropped": [{**row, "why": why} for row, why in judged if why]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    docs = load_docs()
    tasks = [(t, c) for t, text in list(docs.items())[:args.limit] for c in split_text(text)]
    chars = sum(len(c) for _, c in tasks)
    print(f"문서 {len(docs)}건, 호출 {len(tasks)}번, 본문 {chars:,}자, "
          f"예상 입력 약 {int(chars * 0.7) + len(tasks) * 900:,}토큰")
    if args.estimate:
        return

    load_dotenv(ROOT / ".env")
    client = OpenAI(timeout=120, max_retries=3)
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(lambda t: extract_chunk(client, *t), tasks))
    kept = [x for r in results for x in r["kept"]]
    dropped = [x for r in results for x in r["dropped"]]
    errors = [r["error"] for r in results if r["error"]]
    print("토큰 입력/출력:", *(f"{sum(r['usage'][i] for r in results):,}" for i in (0, 1)))
    print(f"통과 {len(kept)}, 버림 {len(dropped)}", dict(Counter(x["why"] for x in dropped)))
    print("실패한 조각:", errors or "없음")
    if args.limit:
        for x in kept[:12] + dropped[:12]:
            print(x)
        return
    if errors:
        raise SystemExit("실패한 조각이 있어 저장하지 않았습니다. 다시 실행하세요.")
    OUT.write_text(json.dumps({"model": MODEL, "kept": kept, "dropped": dropped},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
