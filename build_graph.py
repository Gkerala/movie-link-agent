"""강의가 제공한 삼중항에서 스키마를 바꾸기 전과 후의 그래프를 만들고, 두 영화인이 이어지는 길을 찾는다. LLM을 부르지 않는다.

before: 제공 스키마 그대로 (노드 7종, 관계 7종)
after : 인물과 영화 노드, DIRECTED와 ACTED_IN만 남긴다

두 그래프는 같은 삼중항, 같은 이름 정리 규칙을 쓴다. 다른 것은 남기는 관계뿐이다.
1단계 = 같은 영화 한 편을 함께한 사이. 그래프에서는 인물 - 영화 - 인물, 두 칸이다.

python build_graph.py    # 개수 변화 표
"""
import json
import re
from collections import Counter, defaultdict
from itertools import islice, pairwise
from pathlib import Path

import httpx
import networkx as nx

from extract import key

HERE = Path(__file__).parent
PREBUILT = HERE / "data/raw/triples_prebuilt.json"
PREBUILT_URL = "https://raw.githubusercontent.com/88chacha/cinephile-agent-data/main/data/prebuilt/triples_gpt-5.6-luna.json"
QUOTED = HERE / "data/triples.json"   # extract.py가 근거 인용문과 함께 다시 뽑은 연출·출연 관계
YEAR_GAP = 2     # 제목이 같아도 개봉 연도가 이보다 크게 벌어지면 다른 영화로 본다
MAX_PATHS = 300  # 최단 경로를 읽어 올 상한. 무작위로 고른 두 사람 700여 쌍에서는 많아야 114개였다
KIND = {"Person": "p", "Film": "f", "Award": "a", "Genre": "g", "Theme": "t", "Location": "l", "Organization": "o"}
ROLE = {"DIRECTED": "연출", "ACTED_IN": "출연", "WON_AWARD": "수상", "HAS_GENRE": "장르", "HAS_THEME": "소재",
        "SET_IN": "배경", "PRODUCED_OR_DISTRIBUTED_BY": "제작·배급"}
SCHEMAS = {"before": tuple(ROLE), "after": ("DIRECTED", "ACTED_IN")}


def year_groups(years: list[int]) -> list[list[int]]:
    """[2003, 2004, 2013] -> [[2003, 2004], [2013]]"""
    groups: list[list[int]] = []
    for y in sorted(set(years)):
        if groups and y - groups[-1][-1] <= YEAR_GAP:
            groups[-1].append(y)
        else:
            groups.append([y])
    return groups


def film_ids(films: list[tuple[str, int | None]]) -> list[str]:
    """(제목, 연도)마다 영화 노드 id를 정한다. 동명 영화는 연도로 나누고, 연도를 모르면 가장 많이 나온 쪽에 붙인다."""
    years = defaultdict(list)
    for title, year in films:
        if year:
            years[key(title)].append(year)
    ids = []
    for title, year in films:
        k = key(title)
        groups = year_groups(years[k])
        if len(groups) < 2:
            ids.append(f"f:{k}")
            continue
        count = Counter(years[k])
        home = next((g for g in groups if year in g), None) or max(groups, key=lambda g: sum(count[y] for y in g))
        ids.append(f"f:{k}:{home[0]}")
    return ids


def film_year(row: dict, quoted: dict) -> int | None:
    """개봉 연도를 제목의 괄호, 다시 뽑은 관계, 제공 속성 순서로 찾는다. 수상 연도는 개봉 연도가 아니라서 쓰지 않는다."""
    title = row["h"] if row["h_type"] == "Film" else row["t"]
    if m := re.search(r"\((\d{4})년", title):
        return int(m[1])
    if row["r"] not in SCHEMAS["after"]:
        return None
    if again := quoted.get((key(row["h"]), row["r"], key(row["t"]))):
        return again[-1]["year"]
    m = re.match(r"\d{4}", str(row["props"].get("year", "")))
    return int(m[0]) if m else None


def build(rows: list[dict], quoted: dict, schema: str) -> nx.Graph:
    """영화 id는 전체 삼중항으로 정한 뒤 스키마에 있는 관계만 넣는다. 그래서 두 그래프에서 같은 영화는 id가 같다."""
    is_film = [r["h_type"] == "Film" or r["t_type"] == "Film" for r in rows]
    years = [film_year(r, quoted) if f else None for r, f in zip(rows, is_film)]
    films = [(r["h"] if r["h_type"] == "Film" else r["t"], y) for r, y, f in zip(rows, years, is_film) if f]
    ids = iter(film_ids(films))
    g = nx.Graph(schema=schema, relations=SCHEMAS[schema])
    names, seen_years = defaultdict(Counter), defaultdict(Counter)
    written_years = defaultdict(Counter)   # 제목마다, 인용문에 숫자로 적힌 연도
    for k in (k for same in quoted.values() for k in same):
        if k["year"] and str(k["year"]) in k["quote"]:
            written_years[key(k["film"])][k["year"]] += 1
    for r, year, has_film in zip(rows, years, is_film):
        film = next(ids) if has_film else None
        if r["r"] not in SCHEMAS[schema]:
            continue
        h, t = (film if r[f"{s}_type"] == "Film" else f"{KIND[r[f'{s}_type']]}:{key(r[s])}" for s in "ht")
        for n, name in ((h, r["h"]), (t, r["t"])):
            g.add_node(n, kind=n[0])
            names[n][re.sub(r"\s*\([^)]*\)\s*$", "", name).strip() or name] += 1
        if not g.has_edge(h, t):
            g.add_edge(h, t, relations=[], evidence=[])
        edge = g.edges[h, t]
        if r["r"] not in edge["relations"]:
            edge["relations"].append(r["r"])
        again = quoted.get((key(r["h"]), r["r"], key(r["t"])))
        if year:
            seen_years[film][year] += 1
        edge["evidence"].append({"relation": r["r"], "source": r["source"], "detail": r["props"],
                                 "quote": again[-1]["quote"] if again else None,
                                 "quote_source": again[-1]["source"] if again else None})
    for n in g:
        g.nodes[n]["name"] = names[n].most_common(1)[0][0]
        # 연도가 엇갈리면 인용문에 더 자주 적힌 연도를, 같으면 많이 나온 연도를, 그것도 같으면 늦은 연도를 쓴다(개봉은 제작보다 늦다). 멀리 떨어진 연도는 동명 영화라 뺀다
        seen, written = seen_years[n], written_years[key(g.nodes[n]["name"])]
        near = {y for y in written if any(abs(y - s) <= YEAR_GAP for s in seen)}
        g.nodes[n]["year"] = max({*seen, *near}, key=lambda y: (written[y], seen[y], y), default=None)
    return g


def load_rows() -> tuple[list[dict], dict]:
    if not PREBUILT.exists():
        PREBUILT.parent.mkdir(parents=True, exist_ok=True)
        PREBUILT.write_bytes(httpx.get(PREBUILT_URL, timeout=60).raise_for_status().content)
    rows = json.loads(PREBUILT.read_text(encoding="utf-8"))
    kept = json.loads(QUOTED.read_text(encoding="utf-8"))["kept"]
    quoted = defaultdict(list)   # 같은 관계가 여러 문서에 나오므로 모두 남긴다
    for k in kept:
        quoted[key(k["person"]), k["relation"], key(k["film"])].append(k)
    return rows, dict(quoted)


def load(schema: str = "after") -> nx.Graph:
    return build(*load_rows(), schema)


def find(g: nx.Graph, name: str, kind: str) -> list[str]:
    """이름이 정확히 같은 노드. 동명 영화가 있으면 여러 개가 나온다."""
    k = f"{kind}:{key(name)}"
    return [n for n in g if n == k or n.startswith(k + ":")] if key(name) else []


def connect(g: nx.Graph, a: str, b: str, avoid: tuple[str, ...] = ()) -> dict:
    """a와 b 사이의 최단 경로. avoid의 노드는 지나가지 않는다. 두 칸을 1단계로 세고 남는 한 칸은 올린다."""
    view = nx.restricted_view(g, [n for n in avoid if n not in (a, b)], [])
    if a == b or not nx.has_path(view, a, b):
        return {"steps": 0 if a == b else None, "paths": [], "more": False}
    paths = list(islice(nx.all_shortest_paths(view, a, b), MAX_PATHS + 1))
    # 근거가 많은 길을 먼저 보여 준다
    paths.sort(key=lambda p: (-sum(len(g.edges[e]["evidence"]) for e in pairwise(p)), p))
    return {"steps": len(paths[0]) // 2, "paths": paths[:MAX_PATHS], "more": len(paths) > MAX_PATHS}


def around(g: nx.Graph, person: str, avoid: tuple[str, ...] = ()) -> dict:
    """한 사람이 연출·출연한 영화와 그 영화를 함께한 사람. 함께한 영화가 많은 사람과 그 영화가 앞에 온다."""
    films = [n for n in g[person] if n[0] == "f" and n not in avoid]
    cast = {f: [n for n in g[f] if n[0] == "p" and n != person and n not in avoid] for f in films}
    shared = Counter(n for people in cast.values() for n in people)
    films.sort(key=lambda f: (-sum(shared[n] - 1 for n in cast[f]), -len(cast[f]), f))
    return {"films": films, "people": sorted(shared.items(), key=lambda x: (-x[1], x[0])),
            "others": sorted((n for n in g[person] if n[0] not in "pf"), key=lambda n: (-g.degree(n), n))}


def bridges(g: nx.Graph) -> list[tuple[str, int]]:
    """빠지면 그래프가 끊기는 인물과, 그때 본체에서 떨어져 나가는 인물 수."""
    out = []
    for n in nx.articulation_points(g):
        if g.nodes[n]["kind"] != "p":
            continue
        part = g.subgraph(nx.node_connected_component(g, n) - {n})
        pieces = sorted((sum(x[0] == "p" for x in c) for c in nx.connected_components(part)), reverse=True)
        if sum(pieces[1:]):
            out.append((n, sum(pieces[1:])))
    return sorted(out, key=lambda x: (-x[1], x[0]))


def counts(g: nx.Graph) -> dict[str, int]:
    kinds = Counter(d["kind"] for _, d in g.nodes(data=True))
    rels = Counter(r for *_, d in g.edges(data=True) for r in d["relations"])
    parts = [len(c) for c in nx.connected_components(g)]
    return {"노드": len(g), **{f"노드 {name}": kinds[k] for name, k in KIND.items()},
            "엣지": g.number_of_edges(), **{f"관계 {r}": rels[r] for r in ROLE},
            "연결된 덩어리": len(parts), "가장 큰 덩어리의 노드": max(parts)}


if __name__ == "__main__":
    old, new = counts(load("before")), counts(load("after"))
    print("| 항목 | 바꾸기 전 | 바꾼 후 | 변화 |\n|---|---:|---:|---:|")
    for name in old:
        print(f"| {name} | {old[name]:,} | {new[name]:,} | {new[name] - old[name]:+,} |")
