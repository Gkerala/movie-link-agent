"""확인 문항을 바꾸기 전과 후의 에이전트에 넣는다. 자동으로 보는 것은 상태와 단계 수뿐이고, 최종 판정은 사람이 읽고 적는다.

python run_checks.py    # output/checks_result.json, 화면에 표
"""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent import ask, describe, movie_graph

HERE = Path(__file__).parent
WORKERS = 5


def run(job: tuple[dict, str]) -> dict:
    check, schema = job
    s = ask(check["question"], schema)
    paths = s.get("result", {}).get("paths", [])
    steps = s.get("result", {}).get("steps")
    want = int(check["expect_steps"]) if check["expect_steps"] else None
    return {"id": check["id"], "schema": schema, "question": check["question"], "expect": check["expect"],
            "status": s["status"], "steps": steps, "auto_match": s["status"] == check["expect_status"] and steps == want,
            "answer": s["answer"], "answer_by": s["answer_by"],
            "path": describe(movie_graph(schema), paths[0]) if paths else None}


if __name__ == "__main__":
    with (HERE / "data/checks.csv").open(encoding="utf-8-sig") as f:
        checks = list(csv.DictReader(f))
    for schema in ("before", "after"):
        movie_graph(schema)   # 스레드가 나뉘기 전에 한 번 읽어 둔다
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, [(c, schema) for c in checks for schema in ("before", "after")]))
    (HERE / "output/checks_result.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        print(r["id"], r["schema"], "일치" if r["auto_match"] else "다름", r["status"], r["steps"], r["answer_by"], "|", r["answer"][:230])
