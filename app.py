"""데모 서버. 실행: python -m uvicorn app:app --port 8010 뒤 http://127.0.0.1:8010"""
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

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
    people: list[Annotated[str, Field(min_length=1, max_length=90)]] = Field(default=[], max_length=2)   # 그림에서 고른 사람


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


def picture_one(g: nx.Graph, me: str, result: dict) -> dict:
    """가운데는 물은 사람(ring 0), 안쪽 고리는 그 사람의 영화 등(1), 바깥 고리는 함께한 사람(2)."""
    edges = result["edges"]
    ring = {me: 0} | {b: 1 for a, b in edges if a == me}
    ring |= {a: 2 for a, _ in edges if a != me}
    inner = [n for n in ring if ring[n] == 1]
    people = {n: {a for a, b in edges if b == n and a != me} for n in inner}
    order = inner[:1]   # 함께한 사람이 겹치는 영화를 나란히 놓아 선이 덜 엇갈리게 한다
    while len(order) < len(inner):
        order.append(max((n for n in inner if n not in order), key=lambda n: len(people[n] & people[order[-1]])))
    nodes = [me, *order, *(n for n in ring if ring[n] == 2)]
    return {"center": g.nodes[me]["name"], "film_count": result["film_count"], "people_count": result["people_count"],
            "nodes": [{"id": n, "label": label(g, n), "kind": g.nodes[n]["kind"], "ring": ring[n]} for n in nodes],
            "edges": [{"a": a, "b": b} for a, b in edges]}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.post("/api/ask")
def answer(body: Ask) -> dict:
    s = ask(body.question.strip(), body.schema_name, body.people)
    g, result = movie_graph(body.schema_name), s.get("result", {})
    if s["status"] == "ok" and s["intent"] == "person":
        drawn = picture_one(g, s["ends"][0], result) if result["edges"] else None
    else:
        show = s.get("intent") == "connect" and len(s.get("ends", [])) == 2 and s["ends"][0] != s["ends"][1]
        drawn = picture(g, s["ends"], result.get("paths", [])[:SHOWN_PATHS]) if show else None
    return {"status": s["status"], "answer": s["answer"], "answer_by": s["answer_by"], "steps": result.get("steps"),
            "path_count": len(result.get("paths", [])), "more": result.get("more", False), "triples": s.get("triples", []),
            "picture": drawn}
