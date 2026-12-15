"""
"Position in the database": a second Plotly figure on each materials entry
(next to the ego graph, ego_graph.py), from the full run's graph statistics
(graph_stats.py):

  histogram   neighbourhood.mean_similarity of all materials
              (graph_stats.json, the same SIMILARITY_BINS equal bins over
              min..max as the app's overview widget without filters),
              compact, with a vertical
              line at this material's value
  heading     "Its neighbourhood is more similar than X % of materials."
              (neighbourhood_graph.mean_similarity_percentile, rounded);
              this material's bin highlighted
  tiles       three key figures, each label / large value / note: mean
              similarity (and percentile), "Listed as a neighbour by N
              materials", uniqueness

Only shown when the statistics are current: the entry's neighbour list and
the statistics come from the same build
(neighbourhood.built == neighbourhood_graph.list_built).
Otherwise the figure holds only STALE_TEXT.

Like the ego graph: a plain dict, no text colours (the GUI's light/dark
template sets them), colours that read on both themes.
"""
from __future__ import annotations

from .ego_graph import FONT, GREY, INK
from .graph_stats import UNIQUENESS_LABELS
from .layout import KNN_K

FIGURE_LABEL = "Position in the Database"
STALE_TEXT = "Statistics pending next full run."
MARKER_COLOUR = "#3987e5"           # the ego graph's "same element set" blue
BAR_COLOUR = "rgba(128,128,128,0.55)"


def is_current(data) -> bool:
    """Graph statistics of this entry exist and belong to the build of its
    neighbour list."""
    hood, graph = data.neighbourhood, data.neighbourhood_graph
    return (hood is not None and graph is not None and bool(graph.list_built)
            and hood.built == graph.list_built and hood.mean_similarity is not None)


def position_sentence(percentile) -> str | None:
    if percentile is None:
        return None
    return (f"Its neighbourhood is more similar than {round(float(percentile))} % "
            "of materials.")


def tiles(data, k: int = KNN_K) -> list[tuple[str, str, str]]:
    """(label, value, note) of the three key-figure tiles."""
    out = []
    graph = data.neighbourhood_graph
    pct = graph.mean_similarity_percentile
    out.append((f"Mean Similarity to the {k} Nearest",
                f"{float(data.neighbourhood.mean_similarity):.3f}",
                f"More similar than {round(float(pct))} %" if pct is not None else ""))
    n = graph.in_degree
    out.append(("Listed as a Neighbour by",
                str(int(n)) if n is not None else "–",
                "Material" if n == 1 else "Materials"))
    u = graph.uniqueness
    note = UNIQUENESS_LABELS.get(u, "")
    out.append(("Uniqueness", (u or "–").capitalize(),
                note.replace(": ", ":<br>", 1)))
    return out


# layout of the figure (paper coordinates): histogram left, tiles right
HIST_X = (0.0, 0.56)
HIST_Y = (0.0, 0.80)
TILE_X = (0.62, 1.0)             # one column of three tiles
N_TILES = 3
LONG_TILE_VALUE = 8              # characters; longer values get a smaller font
TILE_ROWS = tuple((1 - (i + 1) / N_TILES + 0.015, 1 - i / N_TILES - 0.015)
                  for i in range(N_TILES))
TILE_FILL = "rgba(128,128,128,0.12)"
FIGURE_HEIGHT = 490                 # as the graph (ego_graph.FIGURE_HEIGHT)


def _hidden_axes() -> dict:
    """Every axis key either figure uses, switched off: the GUI keeps layout
    keys of the previously shown figure when the plot selection changes."""
    off = {"visible": False}
    return {"xaxis": dict(off), "yaxis": dict(off), "xaxis2": dict(off),
            "yaxis2": dict(off)}


def _text_only(text: str) -> dict:
    return {"data": [], "layout": {
        **_hidden_axes(), "height": 90, "showlegend": False, "shapes": [],
        "font": {"family": FONT, "size": 14},
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
        "annotations": [{"text": text, "xref": "paper", "yref": "paper",
                         "x": 0, "y": 0.5, "xanchor": "left", "showarrow": False}]}}


def position_figure(data, histogram: dict | None, k: int = KNN_K) -> dict:
    """Plotly figure JSON for one MaterialsEntry ``data``; ``histogram``:
    {"edges", "counts"} of the full run (graph_stats.json)."""
    if not is_current(data) or not histogram or not histogram.get("counts"):
        return _text_only(STALE_TEXT)
    edges, counts = histogram["edges"], histogram["counts"]
    centres = [round((a + b) / 2, 6) for a, b in zip(edges[:-1], edges[1:])]
    width = edges[1] - edges[0]
    value = float(data.neighbourhood.mean_similarity)
    # this material's bin in the marker colour
    own = min(range(len(counts)), key=lambda i: abs(centres[i] - value))
    colours = [MARKER_COLOUR if i == own else BAR_COLOUR for i in range(len(counts))]
    top = max(counts) * 1.2 or 1

    shapes = [{"type": "line", "xref": "x", "yref": "y", "x0": value, "x1": value,
               "y0": 0, "y1": top, "line": {"color": MARKER_COLOUR, "width": 2}}]
    annotations = []
    heading = position_sentence(data.neighbourhood_graph.mean_similarity_percentile)
    if heading:
        annotations.append({"text": f"<b>{heading}</b>", "xref": "paper",
                            "yref": "paper", "x": HIST_X[0], "y": 1,
                            "xanchor": "left", "yanchor": "top", "showarrow": False,
                            "font": {"size": 16}})
    annotations.append({"text": f"This Material: {value:.3f}", "x": value, "y": top,
                        "xref": "x", "yref": "y", "yanchor": "bottom",
                        "xanchor": "right" if value > (edges[0] + edges[-1]) / 2
                        else "left", "showarrow": False,
                        "font": {"size": 14, "color": MARKER_COLOUR}})
    x0, x1 = TILE_X
    for (label, val, note), (y0, y1) in zip(tiles(data, k), TILE_ROWS):
        # label at the top, large value bottom left, note bottom right
        shapes.append({"type": "rect", "xref": "paper", "yref": "paper",
                       "x0": x0, "x1": x1, "y0": y0, "y1": y1, "layer": "below",
                       "fillcolor": TILE_FILL, "line": {"width": 0}})
        annotations += [
            {"text": label, "x": x0 + 0.015, "y": y1, "yshift": -6,
             "font": {"size": 15}},
            {"text": f"<b>{val}</b>", "x": x0 + 0.015, "y": y0, "yshift": 4,
             # long values (Representative) smaller, beside their note
             "yanchor": "bottom",
             "font": {"size": 26 if len(val) <= LONG_TILE_VALUE else 21}},
            {"text": note, "x": x1 - 0.015, "y": y0, "yshift": 7, "xanchor": "right",
             "yanchor": "bottom", "align": "right", "font": {"size": 14}}]
    for a in annotations:                   # defaults for the tile texts
        a.setdefault("xref", "paper")
        a.setdefault("yref", "paper")
        a.setdefault("xanchor", "left")
        a.setdefault("yanchor", "top")
        a.setdefault("align", "left")
        a.setdefault("showarrow", False)

    return {
        "data": [
            {"type": "bar", "x": centres, "y": counts, "width": width,
             "marker": {"color": colours}, "showlegend": False,
             "hovertemplate": "%{y} Materials<extra></extra>"},
        ],
        "layout": {
            **_hidden_axes(),
            "font": {"family": FONT, "size": 14},
            "height": FIGURE_HEIGHT, "showlegend": False, "bargap": 0.05,
            "xaxis": {"visible": True, "domain": list(HIST_X),
                      "range": [edges[0], edges[-1]], "zeroline": False,
                      "showgrid": False, "nticks": 6,
                      "title": {"text": f"Mean Similarity to the {k} Nearest",
                                "standoff": 4, "font": {"size": 14}}},
            "yaxis": {"visible": True, "domain": list(HIST_Y), "range": [0, top],
                      "nticks": 4, "zeroline": False, "gridcolor": INK["ring"],
                      "title": {"text": "Materials", "font": {"size": 14}}},
            "shapes": shapes, "annotations": annotations,
            "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
            "hoverlabel": {"bgcolor": "#ffffff", "bordercolor": GREY,
                           "font": {"family": FONT, "size": 13, "color": "#0b0b0b"}},
            "margin": {"l": 50, "r": 10, "t": 10, "b": 45},
        },
    }


def add_position_figures(children: dict, histogram: dict | None,
                         k: int = KNN_K) -> int:
    """Add (or replace) the figure on every child archive with a
    MaterialsEntry; returns the number added."""
    from nomad.datamodel.metainfo.plot import PlotlyFigure

    n = 0
    for child in children.values():
        data = child.data
        if data is None:
            continue
        data.figures = [f for f in (data.figures or []) if f.label != FIGURE_LABEL]
        data.figures.append(PlotlyFigure(label=FIGURE_LABEL, index=1, open=True,
                                         figure=position_figure(data, histogram, k)))
        n += 1
    return n
