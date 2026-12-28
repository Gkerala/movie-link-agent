"""데모 서버. 실행: python -m uvicorn app:app --port 8010 뒤 http://127.0.0.1:8010"""
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

import networkx as nx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import build_graph as gr
from agent import ask, info_graph, label, movie_graph

HERE = Path(__file__).parent
app = FastAPI(title="영화인 연결 고리")


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=200)
    schema_name: Literal["before", "after", "plus"] = "plus"
    people: list[Annotated[str, Field(min_length=1, max_length=90)]] = Field(default=[], max_length=2)   # 그림에서 고른 사람


def side(g: nx.Graph, end: str, used: set[str]) -> list[str]:
    """그 사람에게 바로 붙은 노드 가운데 길에 없는 것. 연결이 많은 것부터."""
    return sorted((n for n in g[end] if n not in used), key=lambda n: (-g.degree(n), n))


def picture(g: nx.Graph, ends: list[str], paths: list[list[str]]) -> dict:
    """왼쪽은 첫 사람의 그래프, 오른쪽은 둘째 사람의 그래프, 가운데 열은 둘을 잇는 길이다. column은 길에서의 순서."""
    column = {n: i for p in paths for i, n in enumerate(p)}
    if not paths:
        column = {ends[0]: 0, ends[1]: 1}
    left = side(g, ends[0], set(column))
    right = side(g, ends[1], set(column) | set(left))
    on_path = {frozenset(e) for p in paths for e in pairwise(p)}
    main = {frozenset(e) for p in paths[:1] for e in pairwise(p)}   # 답에 적은 길
    nodes = [{"id": n, "label": label(g, n), "kind": g.nodes[n]["kind"], "column": column.get(n),
              "side": "left" if n in left else "right" if n in right else None} for n in [*column, *left, *right]]
    edges = [{"a": a, "b": b, "path": frozenset((a, b)) in on_path, "main": frozenset((a, b)) in main}
             for a, b in [*(tuple(e) for e in on_path), *((ends[0], n) for n in left), *((ends[1], n) for n in right)]]
    return {"nodes": nodes, "edges": edges, "columns": len(paths[0]) if paths else 2, "joined": bool(paths)}


def picture_one(g: nx.Graph, me: str, result: dict) -> dict:
    """가운데는 물은 사람(ring 0), 그 옆은 그 사람의 영화 등(1), 바깥은 함께한 사람(2)."""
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


def card(schema: str, n: str) -> dict:
    """왼쪽 칸에 적을 인물이나 영화 하나의 정보. 상, 장르 등은 그 스키마가 담고 있을 때만 적는다."""
    g, info = movie_graph(schema), info_graph(schema)
    lines = []
    if n[0] == "p" and n in g:
        found = gr.around(g, n)
        lines.append(["문서 속 영화", f"{len(found['films'])}편"])
        if found["people"]:
            lines.append(["자주 함께한 사람", ", ".join(f"{label(g, m)}({c}편)" for m, c in found["people"][:3])])
    for relation in info.graph["relations"]:
        if relation == "ACTED_IN" or (relation == "DIRECTED" and n[0] == "p"):
            continue
        near = [m for m in info[n] if relation in info.edges[n, m]["relations"]]
        near.sort(key=lambda m: (-len(info.edges[n, m]["evidence"]), m))   # 근거가 많은 것부터
        if near:
            lines.append([gr.ROLE[relation], ", ".join(info.nodes[m]["name"] for m in near)])
    return {"name": label(info, n), "kind": n[0], "lines": lines}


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
        drawn = picture(g, s["ends"], result.get("paths", [])) if show else None
    first = (result.get("paths") or [[]])[0]
    about = [*s.get("ends", []), *(n for n in first if n[0] == "f")]   # 물은 대상과 첫 길의 영화
    return {"status": s["status"], "answer": s["answer"], "answer_by": s["answer_by"], "steps": result.get("steps"),
            "path_count": len(result.get("paths", [])), "more": result.get("more", False), "triples": s.get("triples", []),
            "picture": drawn, "cards": [card(body.schema_name, n) for n in dict.fromkeys(about)]}
