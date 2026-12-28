"""확인 문항을 바꾸기 전, 후, 보완(plus) 에이전트에 넣는다. 자동으로 보는 것은 상태와 단계 수뿐이고, 최종 판정은 사람이 읽고 적는다.

python run_checks.py         # 셋 모두. output/checks_result.json, 화면에 표
python run_checks.py plus    # 적은 것만 다시 하고 나머지 결과는 그대로 둔다
"""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent import ask, describe, movie_graph

HERE = Path(__file__).parent
OUT = HERE / "output/checks_result.json"
SCHEMAS = ("before", "after", "plus")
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
    schemas = [s for s in SCHEMAS if s in sys.argv[1:]] or list(SCHEMAS)
    kept = [r for r in json.loads(OUT.read_text(encoding="utf-8")) if r["schema"] not in schemas] if OUT.exists() else []
    for schema in schemas:
        movie_graph(schema)   # 스레드가 나뉘기 전에 한 번 읽어 둔다
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, [(c, schema) for c in checks for schema in schemas]))
    merged = sorted(kept + results, key=lambda r: (int(r["id"]), SCHEMAS.index(r["schema"])))
    OUT.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        print(r["id"], r["schema"], "일치" if r["auto_match"] else "다름", r["status"], r["steps"], r["answer_by"], "|", r["answer"][:230])
