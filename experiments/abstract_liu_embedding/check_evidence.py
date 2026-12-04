import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tomllib
from zipfile import ZipFile

from PIL import Image, ImageDraw


FIGURE_STROKES = (
    ((5,0),(4,1),(5,2),(6,1),(5,0)), ((5,0),(5,2)), ((4,1),(6,1)),
    ((6,1),(7,1),(8,1),(9,2),(9,3),(8,4),(7,5),(6,5)),
    ((5,2),(5,3),(5,4)),
    ((5,4),(4,5),(5,6),(6,5),(5,4)), ((5,4),(5,5),(5,6)), ((4,5),(5,5),(6,5)),
    ((5,6),(5,7),(4,8),(3,9),(2,9)),
    ((4,5),(3,5),(2,5),(1,6),(1,7),(1,8)),
    ((1,8),(0,9),(1,10),(2,9),(1,8)), ((1,8),(1,10)), ((0,9),(2,9)),
)


def read_rows(folder, name):
    with (folder / name).open(newline="") as file:
        return list(csv.DictReader(file))


def adjacency(folder, name, n):
    graph = [set() for _ in range(n)]
    for row in read_rows(folder, name):
        u, v = (int(row[key]) - 1 for key in ("u", "v"))
        graph[u].add(v)
        graph[v].add(u)
    return graph


def pinned_isomorphism(left, right, left_labels, right_labels):
    def search(mapping):
        if len(mapping) == len(left):
            return mapping
        unused = set(range(len(right))).difference(mapping.values())
        options = {
            i: [j for j in unused
                if left_labels[i] == right_labels[j]
                and len(left[i]) == len(right[j])
                and all((u in left[i]) == (v in right[j]) for u, v in mapping.items())]
            for i in range(len(left)) if i not in mapping
        }
        i = min(options, key=lambda vertex: len(options[vertex]))
        for j in options[i]:
            result = search({**mapping, i: j})
            if result is not None:
                return result
        return None

    return search({}) if len(left) == len(right) else None


def draw_embedding(folder, graph, figure, mapping, pins):
    image = Image.new("RGB", (620, 630), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((44, 24), "UnitDiskMapping.jl  |  Figure 1(b) grid reconstruction", fill="#15283f",
              font_size=22)
    positions = [(85 + 49 * int(figure[mapping[i]]["column"]),
                  78 + 49 * int(figure[mapping[i]]["row"])) for i in range(len(graph))]
    for i, neighbors in enumerate(graph):
        for j in sorted(neighbors):
            if i < j:
                draw.line((positions[i], positions[j]), fill="#28374a", width=3)
    for (x, y), pin in zip(positions, pins):
        color = "#b5222c" if pin in (1, 4) else "#a66b14" if pin else "#4675aa"
        draw.ellipse((x-12, y-12, x+12, y+12), fill=color, outline="#192b3e", width=2)
        if pin:
            draw.text((x-29 if pin == 4 else x+15, y-3), str(pin), fill="#15283f", font_size=21)
    draw.text((44, 594), "Blue: auxiliary  |  Red: source MIS vertices 1 and 4",
              fill="#15283f", font_size=18)
    image.save(folder / "gadget_reproduction.png")


def main(folder):
    with (folder / "mapping.toml").open("rb") as file:
        summary = tomllib.load(file)
    vertices = read_rows(folder, "embedded_vertices.csv")
    figure = read_rows(folder, "figure1b_digitized.csv")
    n = len(vertices)
    pins = [int(row["source_vertex"]) for row in vertices]
    figure_pins = [int(row["source_vertex"]) for row in figure]
    mapped = adjacency(folder, "blockade_edges.csv", n)
    fig = adjacency(folder, "figure1b_grid_edges.csv", len(figure))
    for rows, keys, graph in ((vertices, ("row", "col"), mapped),
                              (figure, ("column", "row"), fig)):
        coords = [tuple(int(row[key]) for key in keys) for row in rows]
        expected_edges = {
            (i, j) for i, j in itertools.combinations(range(len(rows)), 2)
            if sum((a - b)**2 for a, b in zip(coords[i], coords[j])) <= 2
        }
        assert expected_edges == {(i, j) for i, row in enumerate(graph) for j in row if i < j}
    iso = pinned_isomorphism(mapped, fig, pins, figure_pins)
    assert iso is not None and summary["figure_pinned_grid_match"]
    assert sorted(iso.values()) == list(range(n))
    assert all({iso[k] for k in mapped[i]} == fig[iso[i]] for i in range(n))
    assert all(pins[i] == figure_pins[iso[i]] for i in range(n))
    figure_at = {(int(row["column"]), int(row["row"])): i for i, row in enumerate(figure)}
    grid_match = {i: figure_at[(int(row["row"]) - 3, 16 - int(row["col"]))]
                  for i, row in enumerate(vertices)}
    assert sorted(grid_match.values()) == list(range(n))
    assert all(pins[i] == figure_pins[grid_match[i]] for i in range(n))
    assert all({grid_match[k] for k in mapped[i]} == fig[grid_match[i]] for i in range(n))
    drawn = {tuple(sorted((figure_at[a], figure_at[b])))
             for chain in FIGURE_STROKES for a, b in itertools.pairwise(chain)}
    grid_edges = {(i, j) for i, neighbors in enumerate(fig) for j in neighbors if i < j}
    assert grid_edges <= drawn and len(drawn) == 38
    extra_strokes = sorted(drawn - grid_edges)
    inverse_grid_match = {j: i for i, j in grid_match.items()}
    chord_masks = [(1 << inverse_grid_match[i]) | (1 << inverse_grid_match[j])
                   for i, j in extra_strokes]
    with (folder / "figure1b_drawn_edges.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["figure_u", "figure_v", "is_king_grid_edge"])
        writer.writerows((i + 1, j + 1, int((i, j) in grid_edges)) for i, j in sorted(drawn))
    with (folder / "figure1b_isomorphism.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mapped_atom", "figure_digitized_index"])
        writer.writerows((i + 1, grid_match[i] + 1) for i in range(n))
    draw_embedding(folder, mapped, figure, grid_match, pins)

    source = adjacency(folder, "source_edges.csv", 4)
    raw = read_rows(folder, "source_vertices.csv")
    coords = [tuple(float(row[key]) for key in ("x", "y")) for row in raw]
    for i, j in itertools.combinations(range(4), 2):
        assert (sum((a - b)**2 for a, b in zip(coords[i], coords[j])) < 1) == (j in source[i])
    source_solutions = [
        bits for bits in itertools.product((0, 1), repeat=4)
        if all(not (bits[i] and bits[j]) for i in range(4) for j in source[i])
    ]
    alpha = max(map(sum, source_solutions))
    assert [bits for bits in source_solutions if sum(bits) == alpha] == [(1, 0, 0, 1)]

    forbids = [sum(1 << j for j in row) for row in mapped]
    masks = set()
    pending = [(0, (1 << n) - 1)]
    while pending:
        selected, available = pending.pop()
        if available == 0:
            masks.add(selected)
            continue
        bit = available & -available
        i = bit.bit_length() - 1
        remaining = available ^ bit
        pending.extend(((selected, remaining), (selected | bit, remaining & ~forbids[i])))
    counts, best = dict(legal=0, target=0, optimum=0), 0
    best_with_chords = 0
    chord_optimal_decodes = set()
    weights = [int(2 * float(row["weight"])) for row in vertices]
    pin_ids = [pins.index(k) for k in range(1, 5)]
    optimum_masks = []
    with (folder / "basis.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            mask = int(row["mask"])
            masks.remove(mask)
            bits = tuple((mask >> i) & 1 for i in range(n))
            decoded = tuple(bits[i] for i in pin_ids)
            legal = decoded in source_solutions
            target = legal and sum(decoded) == alpha
            weight = sum(w for b, w in zip(bits, weights) if b)
            assert row["mapped_bits"] == "".join(map(str, bits))
            assert row["decoded_bits"] == "".join(map(str, decoded))
            assert (legal, target, weight) == (
                bool(int(row["legal_decode"])), bool(int(row["target"])), int(2 * float(row["weight"]))
            )
            counts["legal"] += legal
            counts["target"] += target
            if weight > best:
                best, optimum_masks = weight, []
            if weight == best:
                optimum_masks.append(mask)
            if weight >= best_with_chords and all(mask & chord != chord for chord in chord_masks):
                if weight > best_with_chords:
                    best_with_chords = weight
                    chord_optimal_decodes.clear()
                chord_optimal_decodes.add("".join(map(str, decoded)))
            if int(row["mapped_optimal"]):
                assert target and weight == 2 * summary["mapped_optimum"]
                counts["optimum"] += 1
    assert not masks and best == 2 * summary["mis_overhead"] + alpha
    assert (counts["legal"], counts["target"], counts["optimum"]) == (
        summary["legal_decode_count"], summary["target_count"], len(optimum_masks)
    )
    assert counts["optimum"] == summary["mapped_optimum_count"]
    docx, = Path("D:/desktop").glob("Abstract_Liu_2026*.docx")
    with ZipFile(docx) as archive:
        original_figure = archive.read("word/media/image1.png")
    (folder / "image1.png").write_bytes(original_figure)
    result = dict(counts, source_mis=[1, 4], mapped_optimum=best / 2, optimum_masks=optimum_masks,
                  figure_king_grid_pinned_graph_isomorphic=iso is not None,
                  figure_coordinate_transform="column=row-3; row=16-col",
                  figure_drawn_edges=len(drawn),
                  figure_extra_strokes=[[i+1, j+1] for i, j in extra_strokes],
                  optimum_with_extra_strokes=best_with_chords / 2,
                  optimal_decodes_with_extra_strokes=sorted(chord_optimal_decodes),
                  figure_png_sha256=hashlib.sha256(original_figure).hexdigest(),
                  docx_sha256=hashlib.sha256(docx.read_bytes()).hexdigest())
    (folder / "independent_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
