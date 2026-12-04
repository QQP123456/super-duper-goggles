import csv
from decimal import Decimal
import json
from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "MPS-UDG-Framework"))
from bridge import Coords, MetisGraph, verify_udg


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_edges(path, columns=("u", "v")):
    return [tuple(int(row[key]) - 1 for key in columns) for row in read_csv(path)]


def confirm(points, edges, weights, rb):
    n = len(points)
    adj = [set() for _ in points]
    for u, v in edges:
        assert 0 <= u < v < n and v not in adj[u]
        adj[u].add(v)
        adj[v].add(u)
    graph = MetisGraph(n=n, declared_m=len(edges), fmt=10, weights=weights, adj=adj)
    coords = Coords(index_base=0, x={i: p[0] for i, p in enumerate(points)},
                    y={i: p[1] for i, p in enumerate(points)}, weight=dict(enumerate(weights)))
    return {"n": n, "m": graph.m, **verify_udg(graph, coords, rb)}


def main(folder):
    source = read_csv(folder / "source_vertices.csv")
    mapped = read_csv(folder / "embedded_vertices.csv")
    figure = read_csv(folder / "figure1b_digitized.csv")
    assert [int(row["vertex"]) for row in source] == list(range(1, len(source) + 1))
    assert [int(row["atom"]) for row in mapped] == list(range(1, len(mapped) + 1))
    source_edges = read_edges(folder / "source_edges.csv")
    mapped_edges = read_edges(folder / "blockade_edges.csv")
    drawn_edges = read_edges(folder / "figure1b_drawn_edges.csv", ("figure_u", "figure_v"))
    with (folder / "mapping.toml").open("rb") as handle:
        radius = tomllib.load(handle)["radius"]
    doubled_weights = [2 * Decimal(row["weight"]) for row in mapped]
    assert all(w == int(w) for w in doubled_weights)
    results = {
        "figure1a_coordinate_witness": confirm(
            [(float(row["x"]), float(row["y"])) for row in source],
            source_edges, [1] * len(source), 1.0),
        "unitdiskmapping_king_grid": confirm(
            [(float(row["row"]), float(row["col"])) for row in mapped],
            mapped_edges, list(map(int, doubled_weights)), radius),
        "figure1b_image_strokes_at_fixed_grid_radius": confirm(
            [(float(row["column"]), float(row["row"])) for row in figure],
            drawn_edges, [1] * len(figure), radius),
    }
    assert results["figure1a_coordinate_witness"]["verified"]
    assert results["unitdiskmapping_king_grid"]["verified"]
    assert results["figure1b_image_strokes_at_fixed_grid_radius"]["bad_edges"] == 4
    assert not results["figure1b_image_strokes_at_fixed_grid_radius"]["verified"]
    for name, n, edges in (
        ("figure1a", len(source), source_edges),
        ("unitdiskmapping_king_grid", len(mapped), mapped_edges),
        ("candidate_k16", 7, [(0, i) for i in range(1, 7)]),
    ):
        (folder / f"{name}.edges0.json").write_text(
            json.dumps({"n": n, "edges": edges}) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
