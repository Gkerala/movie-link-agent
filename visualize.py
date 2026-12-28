"""바꾸기 전과 후의 그래프를 같은 조건(시작 노드, 반경, 노드 상한, 좌표)으로 그린다.

python visualize.py    # output/graph_before.html, output/graph_after.html
"""
from pathlib import Path

import networkx as nx
from pyvis.network import Network

import build_graph as gr
from agent import label

STARTS = ["p:송강호", "p:김민희"]
RADIUS = 2
MAX_NODES = 120
SCALE = 1100
OUT = Path(__file__).parent / "output"
COLOR = {"p": "#2a78d6", "f": "#8a8984", "a": "#e34948", "g": "#eda100", "t": "#eda100", "l": "#eda100", "o": "#eda100"}
KIND_NAME = {"p": "인물", "f": "영화", "a": "상", "g": "장르", "t": "소재", "l": "배경", "o": "회사"}


def nearby(g: nx.Graph) -> nx.Graph:
    """시작 노드에서 반경 안의 노드. 가까운 순서, 같으면 연결이 많은 순서로 상한까지 고른다."""
    near = nx.multi_source_dijkstra_path_length(g, STARTS, cutoff=RADIUS, weight=None)
    return g.subgraph(sorted(near, key=lambda n: (near[n], -g.degree(n), n))[:MAX_NODES])


def draw(g: nx.Graph, pos: dict, path: Path) -> None:
    net = Network(height="860px", width="100%", cdn_resources="remote", bgcolor="#ffffff")
    for n in g:
        kind = g.nodes[n]["kind"]
        start = n in STARTS
        net.add_node(n, label=label(g, n), title=f"{KIND_NAME[kind]} · 연결 {g.degree(n)}개", color=COLOR[kind],
                     shape="dot" if kind == "p" else "square", size=34 if start else 14,
                     font={"size": 34 if start else 18}, x=float(pos[n][0] * SCALE), y=float(pos[n][1] * SCALE))
    for a, b, d in g.edges(data=True):
        removed = not set(d["relations"]) & set(gr.SCHEMAS["after"])
        net.add_edge(a, b, title="·".join(d["relations"]), color="#f0a3a2" if removed else "#9fb9d8", width=1.5)
    net.toggle_physics(False)
    path.write_text(net.generate_html(notebook=False), encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cut = {schema: nearby(gr.load(schema)) for schema in gr.SCHEMAS}
    # 두 그림에 함께 나오는 노드는 같은 자리에 둔다
    pos = nx.spring_layout(nx.compose(cut["before"], cut["after"]), seed=7, k=0.32, iterations=150)
    for schema, g in cut.items():
        draw(g, pos, OUT / f"graph_{schema}.html")
        kinds = {KIND_NAME[k]: sum(d["kind"] == k for _, d in g.nodes(data=True)) for k in KIND_NAME}
        print(schema, f"노드 {len(g)} 엣지 {g.number_of_edges()}", {k: v for k, v in kinds.items() if v})


if __name__ == "__main__":
    main()
