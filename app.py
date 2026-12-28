"""데모 서버. 실행: python -m uvicorn app:app --port 8010 뒤 http://127.0.0.1:8010"""
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import networkx as nx
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import build_graph as gr
from agent import ask, label, movie_graph

HERE = Path(__file__).parent
app = FastAPI(title="영화인 연결 고리")


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=200)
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
            "alone_count": result["alone_count"],
            "nodes": [{"id": n, "label": label(g, n), "kind": g.nodes[n]["kind"], "ring": ring[n]} for n in nodes],
            "edges": [{"a": a, "b": b} for a, b in edges]}


LEAF, GAP = 26, 30   # 전체 그래프에서 끝 노드의 간격과 무리 사이의 간격


def spread(g: nx.Graph, hubs: dict[str, list[str]]) -> dict[str, tuple[float, float]]:
    """노드의 자리. 이웃이 하나뿐인 노드(값)는 그 이웃(키)을 둥글게 둘러싸고, 무리끼리는 겹치지 않을 때까지 밀어낸다."""
    names = sorted(hubs)
    size = np.array([LEAF * (len(hubs[h]) + 2) ** .5 for h in names])
    parts = sorted(nx.connected_components(g.subgraph(names)), key=lambda c: (-len(c), min(c)))
    body = nx.Graph()   # 노드와 선을 넣는 순서까지 같아야 켤 때마다 같은 그림이 나온다
    body.add_nodes_from(sorted(parts[0]))
    body.add_edges_from(sorted(tuple(sorted(e)) for e in g.subgraph(parts[0]).edges))
    main = nx.spring_layout(body, seed=7, k=.35, iterations=300)
    rim = {n: (1.5 * np.cos(i * 2.4), 1.5 * np.sin(i * 2.4)) for i, part in enumerate(parts[1:]) for n in sorted(part)}   # 떨어진 무리는 바깥에서 시작한다
    at = np.array([main.get(n, rim.get(n)) for n in names], dtype=float) * 900 + np.arange(len(names))[:, None] * .01
    for turn in range(700):
        gap = at[:, None] - at[None]
        far = np.hypot(gap[..., 0], gap[..., 1]) + np.eye(len(names)) * 1e9
        push = np.clip(size[:, None] + size[None] + GAP - far, 0, None) / 2
        at = at + (gap / far[..., None] * push[..., None]).sum(1) * .6
        if turn < 500:
            at = at * (.996, .990)   # 화면이 가로로 넓으므로 세로를 더 당긴다
    spots = dict(zip(names, at))
    for h, leaves in hubs.items():
        for i, n in enumerate(sorted(leaves)):
            r, turn = LEAF * (i + 1.6) ** .5, i * 2.39996   # 해바라기 씨 배열
            spots[n] = spots[h] + (r * np.cos(turn), r * np.sin(turn))
    return {n: (round(float(x), 1), round(float(y), 1)) for n, (x, y) in spots.items()}


@app.get("/api/home")
@lru_cache
def home() -> dict:
    """첫 화면에 놓을 전체 그래프. LLM을 부르지 않는다."""
    g = movie_graph("after")
    ends = {n for n in g if g.degree(n) == 1 and (g.degree(m := next(iter(g[n]))) > 1 or (n[0], n) < (m[0], m))}
    at = spread(g, {n: [m for m in g[n] if m in ends] for n in g if n not in ends})
    people, films = (sorted((n for n in g if n[0] == k), key=lambda n: (-g.degree(n), n)) for k in "pf")
    joined = sum(n[0] == "p" for n in max(nx.connected_components(g), key=len))
    top = [["영화가 많은 사람", people, "편"], ["이어진 사람이 많은 영화", films, "명"]]
    return {"status": "ok", "answer_by": "code", "steps": None, "triples": [],
            "answer": f"문서 80건에서 찾은 영화인 {len(people)}명과 영화 {len(films)}편입니다. 이 가운데 {joined}명은 한 덩어리로 이어져 있어, 이들 사이에는 늘 길이 있습니다.",
            "picture": {"home": True, "nodes": [{"id": n, "label": label(g, n), "kind": n[0], "x": at[n][0], "y": at[n][1], "near": g.degree(n)} for n in [*films, *people]],
                        "edges": [{"a": a, "b": b} for a, b in g.edges]},
            "cards": [{"name": "많이 이어진 순서", "kind": "", "lines": [[k, ", ".join(f"{g.nodes[n]['name']} {g.degree(n)}{unit}" for n in ns[:8])] for k, ns, unit in top]}]}


def card(n: str) -> dict:
    """왼쪽 칸에 적을 인물이나 영화 하나의 정보."""
    g = movie_graph("after")
    lines = []
    if n[0] == "p":
        found = gr.around(g, n)
        lines.append(["문서 속 영화", f"{len(found['films'])}편"])
        if found["people"]:
            lines.append(["자주 함께한 사람", ", ".join(f"{label(g, m)}({c}편)" for m, c in found["people"][:3])])
    if n[0] == "f":
        near = [m for m in g[n] if "DIRECTED" in g.edges[n, m]["relations"]]
        near.sort(key=lambda m: (-len(g.edges[n, m]["evidence"]), m))   # 근거가 많은 것부터
        if near:
            lines.append(["연출", ", ".join(g.nodes[m]["name"] for m in near)])
    return {"name": label(g, n), "kind": n[0], "lines": lines}


@app.get("/")
def page() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.post("/api/ask")
def answer(body: Ask) -> dict:
    s = ask(body.question.strip(), people=body.people)
    g, result = movie_graph("after"), s.get("result", {})
    if s["status"] == "ok" and s["intent"] == "person":
        drawn = picture_one(g, s["ends"][0], result) if result["edges"] else None
    else:
        show = s.get("intent") == "connect" and len(s.get("ends", [])) == 2 and s["ends"][0] != s["ends"][1]
        drawn = picture(g, s["ends"], result.get("paths", [])) if show else None
    first = (result.get("paths") or [[]])[0]
    about = [*s.get("ends", []), *(n for n in first if n[0] == "f")]   # 물은 대상과 첫 길의 영화
    return {"status": s["status"], "answer": s["answer"], "answer_by": s["answer_by"], "steps": result.get("steps"),
            "path_count": len(result.get("paths", [])), "more": result.get("more", False), "triples": s.get("triples", []),
            "picture": drawn, "cards": [card(n) for n in dict.fromkeys(about)]}
