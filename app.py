"""데모 서버. 실행: python -m uvicorn app:app --port 8010 뒤 http://127.0.0.1:8010"""
from itertools import pairwise
from pathlib import Path
from typing import Literal

import networkx as nx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import SHOWN_PATHS, ask, label, movie_graph

HERE = Path(__file__).parent
SIDE_NODES = 9   # 양쪽에 보여 줄, 길 밖의 이웃 수
app = FastAPI(title="영화인 연결 고리")


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=200)
    schema_name: Literal["before", "after"] = "after"


def side(g: nx.Graph, end: str, used: set[str]) -> list[str]:
    """그 사람에게 바로 붙은 노드 가운데 길에 없는 것. 연결이 많은 것부터."""
    return sorted((n for n in g[end] if n not in used), key=lambda n: (-g.degree(n), n))[:SIDE_NODES]


def picture(g: nx.Graph, ends: list[str], paths: list[list[str]]) -> dict:
    """왼쪽은 첫 사람의 그래프, 오른쪽은 둘째 사람의 그래프, 가운데 열은 둘을 잇는 길이다. column은 길에서의 순서."""
    column = {n: i for p in paths for i, n in enumerate(p)}
    if not paths:
        column = {ends[0]: 0, ends[1]: 1}
    left = side(g, ends[0], set(column))
    right = side(g, ends[1], set(column) | set(left))
    on_path = {frozenset(e) for p in paths for e in pairwise(p)}
    nodes = [{"id": n, "label": label(g, n), "kind": g.nodes[n]["kind"], "column": column.get(n),
              "side": "left" if n in left else "right" if n in right else None} for n in [*column, *left, *right]]
    edges = [{"a": a, "b": b, "path": frozenset((a, b)) in on_path}
             for a, b in [*(tuple(e) for e in on_path), *((ends[0], n) for n in left), *((ends[1], n) for n in right)]]
    return {"nodes": nodes, "edges": edges, "columns": len(paths[0]) if paths else 2, "joined": bool(paths)}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.post("/api/ask")
def answer(body: Ask) -> dict:
    s = ask(body.question.strip(), body.schema_name)
    g, result = movie_graph(body.schema_name), s.get("result", {})
    show = s.get("intent") == "connect" and len(s.get("ends", [])) == 2 and s["ends"][0] != s["ends"][1]
    return {"status": s["status"], "answer": s["answer"], "answer_by": s["answer_by"], "steps": result.get("steps"),
            "path_count": len(result.get("paths", [])), "more": result.get("more", False), "triples": s.get("triples", []),
            "picture": picture(g, s["ends"], result.get("paths", [])[:SHOWN_PATHS]) if show else None}
