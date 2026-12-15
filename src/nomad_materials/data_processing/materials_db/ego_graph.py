"""
Ego graph of a material's nearest neighbours, as a Plotly figure (JSON) for
the entry's PlotSection (MaterialsEntry.figures).

Built only from what the entries already hold (no descriptor computation):
the material's nearest_neighbors table (primary descriptor) and, for its
neighbours, their formula, space group, n_entries, elements and own
neighbour lists (2 hops). Neighbours that are built in the same run come
from the archives being written; all others from the stores (material
records, neighbour lists, entry locations; entries.node_lookup). So a
neighbour is drawn the same way no matter which run created it.

  centre     the material itself (grey, no label: it is this entry)
  1 hop      its k neighbours, radial: angle by rank (rank 1 at the top,
             clockwise), distance = 1 - similarity (with a floor so a
             neighbour with similarity ~1 does not hide behind the centre).
             Up to three rings at round similarities give the scale
  2 hops     (optional) a radial tree: the neighbours of each neighbour on
             its angular slot, further out by 1 - their similarity to it
             (at least HOP2_MIN_FRACTION of the first-hop radius); smaller,
             lighter, unlabelled (hover). A material listed by several
             first neighbours sits under the first; its other edges are
             dotted. Positions follow from ranks and similarities only, so
             the figure is identical between reprocessings (no random layout)
  edges      thin and neutral (the distance carries the similarity);
             similarity on hover at the edge midpoint
  colour     same element set as the centre / different / unknown (a
             neighbour without a material record, e.g. an MBTR row written
             before records existed; open grey circle). Colours and greys
             read on the light and the dark GUI theme (colour-blind safe)
  size       n_entries of the material (log scale)
  labels     reduced formula and space group, with sub- and overscripts,
             placed away from the centre
  hover      material_id, formula, space group, similarity, n_entries

Clicking a marker does nothing in either NOMAD GUI (neither passes a click
handler to Plotly). Node labels are therefore links (<a href>, which Plotly
renders in SVG text) to the neighbour's materials entry, when its entry_id
is known.

The figure is a plain dict, rounded, without a template, so it stays small
(the GUI adds its light or dark template, which sets the text colour).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .layout import KNN_K

# The figure is stored in the entry and cannot follow the GUI theme itself.
# Text therefore has NO colour here: the NOMAD GUI applies its Plotly
# template (plotly_white / plotly_dark), whose font colour is near-black on
# the light and near-white on the dark theme. Everything else reads on both:
# two hues validated on both backgrounds (colour-blind safe, >= 3:1), mid
# grey for the centre and the ring labels, translucent greys for lines
GREY = "#808080"
COLOURS = {"centre": GREY, "same": "#3987e5", "different": "#e0603a",
           "unknown": GREY}
LEGEND = {"centre": "This material", "same": "Same element set",
          "different": "Different element set",
          "unknown": "No details available"}
INK = {"ring_label": GREY, "edge": "rgba(128,128,128,0.6)",
       "edge2": "rgba(128,128,128,0.32)", "ring": "rgba(128,128,128,0.32)"}
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
MIN_RADIUS_FRACTION = 0.15      # of the largest 1-hop distance
HOP2_MIN_FRACTION = 0.4        # of the largest 1-hop distance
ARC_FRACTION = 0.8              # of its angular slot a neighbour's own
                                # neighbours are spread over (2 hops)
# The GUI shows the figures in a tile of fixed height (about 430 px for the
# plot): the figure is laid out for that height and uses the width instead.
FIGURE_HEIGHT = 490
GRAPH_X = 0.64                  # paper-x: graph and curve on the left ...
SIDE_X = 0.67                   # ... legend and explanation on the right
CURVE_DOMAIN = (0.0, 0.25)       # paper-y of the similarity-vs-rank panel
LEGEND_ROW_PX = 21              # height of one legend row (marker-size note under it)
SECOND_HOP = 2                  # hop of the neighbours' neighbours
CURVE_MIN_PAD = 0.002           # y padding when all similarities are equal
RING_LEVELS = (0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
MAX_RINGS = 3
DIGITS = 4


@dataclass
class Node:
    material_id: str
    formula: str | None = None
    space_group: str | None = None
    space_group_number: int | None = None
    n_entries: int | None = None
    elements: tuple | None = None
    entry_id: str | None = None          # the materials entry (for links)
    # (neighbour material_id, similarity, same_element_set) by rank
    neighbours: list = field(default_factory=list)


def node_from_entry(m, entry_id: str | None = None, descriptor: str | None = None
                    ) -> Node:
    """MaterialsEntry -> Node; neighbours of the primary descriptor
    (neighbourhood.descriptor, else all rows) in rank order."""
    hood = m.neighbourhood
    desc = descriptor or (hood.descriptor if hood is not None else None)
    table = (hood.nearest_neighbors.rows()
             if hood is not None and hood.nearest_neighbors is not None else [])
    rows = [n for n in table
            if n.get('material_id') and (desc is None
                                         or n.get('descriptor') in (None, desc))]
    rows.sort(key=lambda n: n.get('rank') or 0)
    return Node(
        material_id=m.material_id, formula=m.formula, space_group=m.space_group,
        space_group_number=m.space_group_number,
        n_entries=m.coverage.n_entries if m.coverage is not None else None,
        elements=tuple(sorted(m.elements)) if m.elements is not None else None,
        entry_id=entry_id,
        neighbours=[(n['material_id'], float(n.get('similarity') or 0.0),
                     n.get('same_element_set')) for n in rows])


# --------------------------------------------------------------------------- #
def _size(n_entries, hop: int = 1) -> float:
    """Marker diameter: grows with log n_entries; second neighbours smaller."""
    base = 8.0 if not n_entries else min(
        26.0, 8.0 + 5.0 * math.log10(max(1, int(n_entries))))
    return round(base * (0.7 if hop == SECOND_HOP else 1.0), 1)


def _text_position(a: float) -> str:
    """Plotly textposition pointing away from the centre at angle ``a``."""
    c, s = math.cos(a), math.sin(a)
    v = "top" if s > 0.38 else "bottom" if s < -0.38 else "middle"  # noqa: PLR2004
    h = "right" if c > 0.38 else "left" if c < -0.38 else "center"  # noqa: PLR2004
    return f"{v} {h}"


def _ring_levels(rmax: float) -> list[float]:
    """Up to MAX_RINGS round similarities inside the first-hop radius."""
    inside = [s for s in RING_LEVELS
              if MIN_RADIUS_FRACTION * rmax <= 1 - s <= rmax * 1.02]
    if len(inside) > MAX_RINGS:
        step = (len(inside) - 1) / (MAX_RINGS - 1)
        inside = [inside[round(i * step)] for i in range(MAX_RINGS)]
    return inside


def _category(node: Node, centre: Node, same_flag) -> str:
    if node.material_id == centre.material_id:
        return "centre"
    if node.elements is not None and centre.elements is not None:
        return "same" if set(node.elements) == set(centre.elements) else "different"
    if same_flag is not None:
        return "same" if same_flag else "different"
    return "unknown"


def _hover(node: Node, sim_text: str) -> str:
    sg = (f"{node.space_group} ({node.space_group_number})"
          if node.space_group else "?")
    return "<br>".join([
        f"<b>{node.formula or '?'}</b>", f"material_id: {node.material_id}",
        f"space group: {sg}", sim_text,
        f"n_entries: {node.n_entries if node.n_entries is not None else '?'}"])


def reduced_formula(formula: str | None) -> str | None:
    """Si64 -> Si, Ga4As4 -> GaAs (labels); the hover keeps the cell formula."""
    if not formula:
        return None
    try:
        from ase.formula import Formula
        return Formula(formula).reduce()[0].format("hill")
    except Exception:  # noqa: BLE001
        return formula


def _label(node: Node, url_of) -> str:
    formula = reduced_formula(node.formula)
    text = _formula_html(formula) if formula else node.material_id[:6] + "…"
    if node.space_group:
        text += f" ({_space_group_html(node.space_group)})"
    url = url_of(node.entry_id) if (url_of and node.entry_id) else None
    return f'<a href="{url}" target="_blank">{text}</a>' if url else text


def _formula_html(formula: str) -> str:
    """MgO3Si -> MgO<sub>3</sub>Si."""
    import re

    return re.sub(r"(\d+)", r"<sub>\1</sub>", formula)


def _space_group_html(symbol: str) -> str:
    """P6_3/mmc -> P6<sub>3</sub>/mmc, Fd-3m -> Fd3̄m (overbar)."""
    import re

    out = re.sub(r"_(\d)", r"<sub>\1</sub>", symbol)
    return re.sub(r"-(\d)", "\\1\u0305", out)


def _r(x: float) -> float:
    return round(float(x), DIGITS)


def ego_graph_figure(centre_id: str, nodes: dict, *, k: int = KNN_K,  # noqa: PLR0912, PLR0915 - one step-by-step procedure
                     two_hops: bool = False, url_of=None,
                     title: str | None = None) -> dict:
    """Plotly figure JSON. ``nodes``: material_id -> Node for the centre and
    every neighbour known (neighbours missing here are drawn without
    details, and without their own neighbours for 2 hops). The
    ``k`` most similar neighbours are drawn (per node, also for 2 hops).
    ``url_of(entry_id)`` -> URL of a materials entry, or None for no links."""
    centre = nodes[centre_id]
    pos = {centre_id: (0.0, 0.0)}
    hop = {centre_id: 0}
    info = {centre_id: (centre, None, "similarity: 1 (this material)")}
    edges = []                                     # (a, b, similarity, kind)

    def node(mid):
        return nodes.get(mid) or Node(material_id=mid)

    # 1 hop: radial, distance = 1 - similarity, rank 1 at the top, clockwise
    hop1 = [(m, s, f) for m, s, f in centre.neighbours if m != centre_id][:k]
    rmax = max([1.0 - s for _, s, _ in hop1] + [1e-9])
    floor = MIN_RADIUS_FRACTION * rmax
    slot = 2 * math.pi / max(1, len(hop1))
    angle, rank = {}, {}
    for i, (m, s, f) in enumerate(hop1):
        rank[m] = i + 1
        a = math.pi / 2 - slot * i
        r = max(1.0 - s, floor)
        pos[m], angle[m], hop[m] = (r * math.cos(a), r * math.sin(a)), a, 1
        info[m] = (node(m), f, f"similarity to {centre.formula or centre_id}: {s:.4f}")
        edges.append((centre_id, m, s, "hop1"))
    # ring labels: on the gap between two neighbours closest to the bottom
    gaps = [math.pi / 2 - slot * (i + 0.5) for i in range(max(1, len(hop1)))]
    free = min(gaps, key=lambda g: abs(math.remainder(g + math.pi / 2, 2 * math.pi)))

    # 2 hops: a radial tree. The neighbours of each neighbour sit further
    # out by 1 - their similarity to it (at least HOP2_MIN_FRACTION of the
    # first-hop radius, so near-duplicates do not pile up on their parent),
    # spread over most of its angular slot. A material that is the
    # neighbour of several first neighbours is placed under the first one;
    # its other edges are drawn dotted
    parent_of = {}
    if two_hops:
        for p, _, _ in hop1:
            pn = nodes.get(p)
            if pn is None:
                continue
            kids = [(m, s) for m, s, _ in pn.neighbours if m != p][:k]
            new = [(m, s) for m, s in kids if m not in pos]
            rp = math.hypot(*pos[p])
            width = slot * ARC_FRACTION
            for j, (m, s) in enumerate(new):
                a = angle[p] + (j - (len(new) - 1) / 2) * width / max(1, len(new))
                r = rp + max(1.0 - s, HOP2_MIN_FRACTION * rmax)
                pos[m], hop[m], parent_of[m] = (r * math.cos(a), r * math.sin(a)), 2, p
                info[m] = (node(m), None, f"similarity to {pn.formula or p}: {s:.4f}")
            for m, s in kids:
                if m == centre_id or any({a, b} == {p, m} for a, b, _, _ in edges):
                    continue                     # drawn already
                edges.append((p, m, s, "hop2" if parent_of.get(m) == p else "cross"))

    # edges: one trace each, thin and neutral (distance carries the
    # similarity); a second neighbour's edges to further first neighbours
    # (besides the one it sits under) dotted
    style = {"hop1": {"width": 1.5, "color": INK["edge"]},
             "hop2": {"width": 1.0, "color": INK["edge2"]},
             "cross": {"width": 1.0, "color": INK["edge2"], "dash": "dot"}}
    data = []
    for kind in ("cross", "hop2", "hop1"):          # first-hop edges on top
        for a, b, _, kd in edges:
            if kd != kind:
                continue
            (xa, ya), (xb, yb) = pos[a], pos[b]
            data.append({"type": "scatter", "mode": "lines",
                         "x": [_r(xa), _r(xb)], "y": [_r(ya), _r(yb)],
                         "hoverinfo": "skip", "showlegend": False,
                         "line": style[kind]})
    if edges:                                      # hover targets at midpoints
        data.append({
            "type": "scatter", "mode": "markers", "showlegend": False,
            "x": [_r((pos[a][0] + pos[b][0]) / 2) for a, b, _, _ in edges],
            "y": [_r((pos[a][1] + pos[b][1]) / 2) for a, b, _, _ in edges],
            "marker": {"size": 14, "color": INK["edge"], "opacity": 0.01},
            "hoverinfo": "text",
            "text": [f"{node(a).formula or a} – {node(b).formula or b}<br>"
                     f"similarity: {s:.4f}" for a, b, s, _ in edges]})

    # nodes: one trace per category (legend), centre drawn last (on top);
    # second neighbours smaller and lighter
    for cat in ("unknown", "different", "same", "centre"):
        ids = [m for m, (n, f, _) in info.items() if _category(n, centre, f) == cat]
        if not ids:
            continue
        ids.sort(key=lambda m: -hop[m])
        data.append({
            "type": "scatter", "mode": "markers+text", "name": LEGEND[cat],
            # labels near the edge may reach beyond the axes: do not cut them
            "cliponaxis": False,
            "x": [_r(pos[m][0]) for m in ids], "y": [_r(pos[m][1]) for m in ids],
            "marker": {"size": [_size(info[m][0].n_entries, hop[m])
                                + (6 if hop[m] == 0 else 0) for m in ids],
                       "color": COLOURS[cat],
                       # unknown: an open grey circle, so it is not the centre
                       "symbol": "circle-open" if cat == "unknown" else "circle",
                       "opacity": [0.55 if hop[m] == SECOND_HOP else 1.0
                                   for m in ids],
                       "line": {"width": 2 if cat == "unknown" else 0}},
            # labels on the first neighbours only (the centre is this entry;
            # second neighbours are too many: hover)
            # with the rank, as in the similarity-vs-rank curve below
            "text": [f"{rank[m]} · {_label(info[m][0], url_of)}" if hop[m] == 1
                     else "" for m in ids],
            "textposition": [_text_position(math.atan2(pos[m][1], pos[m][0]))
                             for m in ids],
            "textfont": {"size": 15},
            "hovertext": [_hover(info[m][0], info[m][2]) for m in ids],
            "hoverinfo": "text"})

    # similarity vs rank of the first neighbours, below the graph (its own
    # axes x2/y2; same colours and hover text as the nodes: plotly cannot
    # link hover between the two panels)
    curve = rank_curve(hop1, info, centre)
    if curve["rank"]:
        data.append({
            "type": "scatter", "mode": "lines+markers", "showlegend": False,
            "xaxis": "x2", "yaxis": "y2",
            "x": curve["rank"], "y": [_r(v) for v in curve["similarity"]],
            "line": {"width": 1, "color": INK["edge"]},
            "marker": {"size": 9, "color": curve["colour"]},
            "hovertext": curve["hover"], "hoverinfo": "text"})

    # reference rings at round similarities (first neighbours only)
    rings = _ring_levels(rmax)
    shapes = [{"type": "circle", "xref": "x", "yref": "y", "layer": "below",
               "x0": -_r(1 - s), "y0": -_r(1 - s), "x1": _r(1 - s), "y1": _r(1 - s),
               "line": {"width": 1, "color": INK["ring"]}} for s in rings]
    # ring labels just outside their ring, no background box
    annotations = [{
        "x": _r((1 - s) * math.cos(free)), "y": _r((1 - s) * math.sin(free)),
        "text": f"{s:g}", "showarrow": False, "xref": "x", "yref": "y",
        "xanchor": "left", "yanchor": "top", "xshift": 2, "yshift": -1,
        "font": {"size": 13, "color": INK["ring_label"]}} for s in rings]
    # right-hand column: legend (layout), the marker-size note under it, and
    # a "?" whose hover text explains how to read the graph
    n_legend = sum(1 for t in data if t.get("name"))
    annotations.append({
        "text": "Marker size grows with the number of entries",
        "xref": "paper", "yref": "paper", "x": SIDE_X, "y": 1,
        "yshift": -(LEGEND_ROW_PX * n_legend + 8), "xanchor": "left",
        "yanchor": "top", "showarrow": False, "font": {"size": 12}})
    annotations.append({
        "text": "<b>?</b>", "hovertext": "<br>".join(
            explanation(len(hop1), two_hops, bool(url_of))),
        "xref": "paper", "yref": "paper", "x": 1, "y": 1, "xanchor": "right",
        "yanchor": "top", "showarrow": False, "font": {"size": 14},
        "bordercolor": GREY, "borderwidth": 1, "borderpad": 4,
        "hoverlabel": {"bgcolor": "#ffffff", "bordercolor": GREY,
                       "font": {"family": FONT, "size": 13, "color": "#0b0b0b"}}})
    # heading of the lower panel
    annotations.append({
        "text": "Similarity by rank", "xref": "paper", "yref": "paper",
        "x": 0, "y": CURVE_DOMAIN[1], "yshift": 4, "xanchor": "left",
        "yanchor": "bottom", "showarrow": False, "font": {"size": 13}})

    # room around the outermost nodes for their labels
    extent = max([math.hypot(*p) for p in pos.values()] + [rmax]) * 1.3
    axis = {"visible": False, "showgrid": False, "zeroline": False,
            "range": [-_r(extent), _r(extent)], "domain": [0, GRAPH_X]}
    # no title: the GUI's tile header names the figure
    layout_title = {"title": {"text": title}} if title else {}
    return {
        "data": data,
        "layout": {
            **layout_title,
            "font": {"family": FONT, "size": 14},
            "xaxis": axis,
            "yaxis": dict(axis, scaleanchor="x", scaleratio=1,
                          domain=[CURVE_DOMAIN[1] + 0.1, 1]),
            # the similarity-vs-rank panel: data range, not 0-1, so small
            # differences near 1 stay visible
            "xaxis2": {"visible": True, "anchor": "y2", "domain": [0, GRAPH_X],
                       "range": [0.5, max(1, len(hop1)) + 0.5],
                       "tickmode": "linear", "tick0": 1, "dtick": 1,
                       "showgrid": False, "zeroline": False,
                       "title": {"text": f"rank among the {k} nearest",
                                 "standoff": 2, "font": {"size": 12}}},
            "yaxis2": {"visible": True, "anchor": "x2", "domain": list(CURVE_DOMAIN),
                       "range": curve["range"], "nticks": 3, "zeroline": False,
                       "gridcolor": INK["ring"],
                       "title": {"text": "similarity", "font": {"size": 12}}},
            "shapes": shapes, "annotations": annotations,
            "showlegend": True, "hovermode": "closest",
            "height": FIGURE_HEIGHT,
            "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
            "hoverlabel": {"bgcolor": "#ffffff", "bordercolor": GREY,
                           "font": {"family": FONT, "size": 14, "color": "#0b0b0b"}},
            # legend at the top of the right-hand column
            "legend": {"orientation": "v", "x": SIDE_X, "xanchor": "left", "y": 1,
                       "yanchor": "top", "itemsizing": "constant",
                       "font": {"size": 13}},
            "margin": {"l": 50, "r": 10, "t": 10, "b": 40},
        },
    }


def explanation(n: int, two_hops: bool, links: bool) -> list[str]:
    """Lines of the "?" hover text next to the graph."""
    lines = [f"The {n} most similar materials (MBTR)"
             + (", and their own." if two_hops else "."),
             "Distance from the centre = 1 − similarity;",
             "rings mark similarity."]
    if two_hops:
        lines += ["Small markers: the neighbours' own neighbours",
                  "(hover for details); dotted: shared neighbours."]
    if links:
        lines.append("Click a formula to open its entry.")
    return lines


def rank_curve(hop1, info, centre: Node) -> dict:
    """Data of the similarity-vs-rank panel from the first neighbours
    (``hop1``: (material_id, similarity, same_element_set flag) in rank
    order, as Node.neighbours = the nearest_neighbors rows): rank,
    similarity, the node's colour and hover text, and the y range (data
    range with padding, so differences near 1 are visible)."""
    ranks, sims, colours, hover = [], [], [], []
    for r, (m, s, f) in enumerate(hop1, start=1):
        node, _, sim_text = info.get(m) or (Node(material_id=m), f, "")
        ranks.append(r)
        sims.append(float(s))
        colours.append(COLOURS[_category(node, centre, f)])
        hover.append(f"rank {r}<br>" + _hover(node, sim_text))
    if sims:
        lo, hi = min(sims), max(sims)
        pad = max(0.1 * (hi - lo), CURVE_MIN_PAD)
        y_range = [_r(lo - pad), _r(hi + pad)]
    else:
        y_range = [0.0, 1.0]
    return {"rank": ranks, "similarity": sims, "colour": colours, "hover": hover,
            "range": y_range}


def add_ego_graphs(children: dict, *, k: int = KNN_K, two_hops: bool = False,
                   url_of=None, entry_ids: dict | None = None,
                   lookup=None) -> int:
    """Append one PlotlyFigure to the data section of every child archive
    (material_id -> EntryArchive with a MaterialsEntry); existing ego graphs
    are replaced. Neighbours that are not among ``children`` are looked up
    with ``lookup(ids) -> {material_id: Node}`` (entries.node_lookup), if
    given. Returns the number of figures added."""
    from nomad.datamodel.metainfo.plot import PlotlyFigure

    entry_ids = entry_ids or {}
    nodes = {mid: node_from_entry(c.data, entry_ids.get(mid))
             for mid, c in children.items() if c.data is not None}
    if lookup is not None:
        def fill(ids):
            missing = sorted(set(ids) - set(nodes))
            if missing:
                nodes.update(lookup(missing))

        # +1: a list may contain the material itself, which the figure skips
        own = list(nodes.values())
        hop1 = {m for n in own for m, _, _ in n.neighbours[:k + 1]}
        fill(hop1)
        if two_hops:
            fill({m for p in hop1 if p in nodes
                  for m, _, _ in nodes[p].neighbours[:k + 1]})
    n = 0
    for mid, child in children.items():
        if child.data is None or mid not in nodes or not nodes[mid].neighbours:
            continue
        fig = ego_graph_figure(mid, nodes, k=k, two_hops=two_hops, url_of=url_of)
        child.data.figures = [f for f in (child.data.figures or [])
                              if f.label != FIGURE_LABEL]
        child.data.figures.append(PlotlyFigure(label=FIGURE_LABEL, index=0,
                                               open=True, figure=fig))
        n += 1
    return n


FIGURE_LABEL = "Graph"
