"""
Neighbourhood statistics of the kNN graph: in-degree, mutual neighbours and a
uniqueness category per material. Step 2b of the pipeline (layout.py),
between neighbours.compute_neighbours and entries.build_entries (entry
fields under data.neighbourhood_graph):

  in_degree         how many other materials list this one among their k
                    nearest neighbours
  has_mutual        at least one of its neighbours lists it back
  uniqueness        'unique'          in-degree 0
                    'representative'  in-degree >= the 95th-percentile value
                                      of all in-degrees (ties included)
                    'typical'         everything in between
  mean_similarity_percentile
                    share (0-100) of the other materials whose mean
                    similarity to their k nearest is strictly lower
                    (similarity_percentiles); plus, once for all, the
                    histogram of the mean similarities (graph_stats.json)

These are properties of the WHOLE graph: adding one material changes the
in-degree of its neighbours and can move the percentile. They are therefore
only computed from the full run over all materials (the Action: one
compute_neighbours over every material, or merge_blocks after all blocks),
never during per-upload processing. compute_graph_stats checks this: every
neighbour list must come from one and the same build (knn.json "built")
with the configured k, else it refuses (GraphStatsError).

Results go to the graph-stats store next to the neighbour lists (key
material_id; {"material_id", "in_degree", "has_mutual", "uniqueness",
"built"}) and the run's summary to graph_stats.json. "built" is the build
of the neighbour lists the statistics were computed from: build_entries
copies it into neighbourhood_graph.list_built, so an entry whose
neighbourhood.built differs (its
lists were rebuilt later, e.g. by a per-upload run) has stale statistics.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable

import numpy as np

from .jsonstore import new_generation, new_tag
from .layout import MaterialsRoot, MaterialsSettings
from .timing import PipelineTimer

# "representative": in-degree >= this percentile of all in-degrees
REPRESENTATIVE_PERCENTILE = 95.0
# bins of the mean-similarity histograms: the stored global one (the
# entries' "Position in the database" figure) and the app's overview widget
SIMILARITY_BINS = 30
UNIQUE, TYPICAL, REPRESENTATIVE = "unique", "typical", "representative"
# what the categories mean, for people (app filter, entry figure)
UNIQUENESS_LABELS = {
    UNIQUE: "Never listed: no close analogue here",
    TYPICAL: "Sometimes listed: ordinary neighbourhood",
    REPRESENTATIVE: "Very often listed: hub, top "
                    f"{100 - REPRESENTATIVE_PERCENTILE:g} %",
}


class GraphStatsError(RuntimeError):
    pass


def uniqueness(in_degree: int, threshold: float) -> str:
    """Category of one material ('unique' wins when the threshold is 0)."""
    if in_degree == 0:
        return UNIQUE
    return REPRESENTATIVE if in_degree >= threshold else TYPICAL


def graph_stats(lists: dict[str, list[str]],
                percentile: float = REPRESENTATIVE_PERCENTILE) -> tuple[dict, dict]:
    """``lists``: material_id -> neighbour material_ids (rank order). Returns
    ({material_id: {in_degree, has_mutual, uniqueness}}, summary). One pass
    over the lists, O(N k)."""
    in_degree = Counter(n for m, nbs in lists.items() for n in set(nbs) if n != m)
    listed = {m: set(nbs) for m, nbs in lists.items()}
    degrees = np.array([in_degree.get(m, 0) for m in lists], dtype=float)
    threshold = float(np.percentile(degrees, percentile)) if len(degrees) else 0.0
    out = {}
    for m, nbs in lists.items():
        d = int(in_degree.get(m, 0))
        out[m] = {"in_degree": d,
                  "has_mutual": any(m in listed.get(n, ()) for n in nbs if n != m),
                  "uniqueness": uniqueness(d, threshold)}
    cats = Counter(s["uniqueness"] for s in out.values())
    summary = {"n_materials": len(out), "percentile": percentile,
               "representative_threshold": threshold,
               "max_in_degree": int(degrees.max()) if len(degrees) else 0,
               "n_unique": cats[UNIQUE], "n_typical": cats[TYPICAL],
               "n_representative": cats[REPRESENTATIVE],
               "n_with_mutual": sum(s["has_mutual"] for s in out.values())}
    return out, summary


def similarity_percentiles(means: dict[str, float]) -> dict[str, float | None]:
    """Percentile of each material's mean similarity: the share (0-100) of
    the OTHER materials with a strictly lower value, so ties share one
    percentile, the highest value gets 100 and the lowest 0. None with a
    single material (nothing to compare with)."""
    import bisect

    n = len(means)
    if n < 2:  # noqa: PLR2004
        return dict.fromkeys(means)
    ordered = sorted(means.values())
    return {m: 100.0 * bisect.bisect_left(ordered, v) / (n - 1)
            for m, v in means.items()}


def similarity_histogram(values, bins: int = SIMILARITY_BINS) -> dict:
    """{"edges", "counts"}: ``bins`` equal bins over min..max of ``values``
    (as the app's histogram widget bins without filters)."""
    v = np.asarray(list(values), dtype=float)
    if not len(v):
        return {"edges": [], "counts": []}
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:                          # one value: a narrow bin around it
        lo, hi = lo - 0.005, hi + 0.005
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    return {"edges": [round(float(e), 6) for e in edges],
            "counts": [int(c) for c in counts]}


def mean_similarity_position(sims: dict[str, list[float]],
                             bins: int = SIMILARITY_BINS) -> tuple[dict, dict]:
    """``sims``: material_id -> similarities of its neighbours. Returns
    ({material_id: {mean_similarity, mean_similarity_percentile}}, global
    histogram). Materials without neighbours are left out."""
    means = {m: float(np.mean(v)) for m, v in sims.items() if len(v)}
    pct = similarity_percentiles(means)
    return ({m: {"mean_similarity": means[m], "mean_similarity_percentile": pct[m]}
             for m in means}, similarity_histogram(means.values(), bins))


def compute_graph_stats(root, settings: MaterialsSettings | None = None, *,
                        make_calc: Callable | None = None,
                        percentile: float = REPRESENTATIVE_PERCENTILE, log=print,
                        timer: PipelineTimer | None = None) -> dict:
    """Statistics of the full neighbour graph (module docstring), written to
    the graph-stats store. Refuses with GraphStatsError unless every
    material with an MBTR row has a neighbour list from the same full build
    with k = settings.k. Returns the summary."""
    from .neighbours import _calc

    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    timer = timer or PipelineTimer()
    calc = _calc(make_calc, settings)
    meta = root.knn_meta(calc.hash)
    built = meta.get("built")
    with timer.stage("graph_stats_read") as t:
        live = set(root.features(calc).live())
        rows = root.neighbours(calc.hash).latest()
        t.update(n_live=len(live), n_lists=len(rows))
    if not built or meta.get("k") != settings.k:
        raise GraphStatsError(
            f"knn.json says k={meta.get('k')}, built={built}; need a full "
            f"neighbour run with k={settings.k} first")
    missing = sorted(live - set(rows))
    stale = sorted(m for m in live & set(rows)
                   if rows[m].get("built") != built or rows[m].get("k") != settings.k)
    if missing or stale:
        raise GraphStatsError(
            f"not a full run: {len(missing)} materials without a neighbour list and "
            f"{len(stale)} with a list from another build or k (e.g. "
            f"{', '.join((missing + stale)[:3])}); run compute_neighbours over all "
            "materials first")
    lists = {m: [n for n, _, _ in rows[m].get("neighbours") or []]
             for m in sorted(live)}
    sims = {m: [float(c) for _, _, c in rows[m].get("neighbours") or []]
            for m in sorted(live)}
    with timer.stage("graph_stats", n=len(lists)):
        stats, summary = graph_stats(lists, percentile)
        position, histogram = mean_similarity_position(sims)
        for m, p in position.items():
            stats[m].update(p)
        summary["mean_similarity_histogram"] = histogram
    summary.update(built=built, k=settings.k, descriptor_hash=calc.hash,
                   computed=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with timer.stage("graph_stats_write", n=len(stats)):
        root.graph_stats(calc.hash).put_many(
            ({"material_id": m, **s, "built": built,
              "list_changed": rows[m].get("changed") or built}
             for m, s in stats.items()),
            generation=new_generation(), tag=new_tag(), records_per_shard=100_000)
        path = root.graph_stats_meta_path(calc.hash)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(summary, indent=1))
        os.replace(tmp, path)
    log(f"graph stats: {summary['n_materials']} materials, "
        f"{summary['n_unique']} unique, {summary['n_representative']} representative "
        f"(in-degree >= {summary['representative_threshold']:g}), "
        f"{summary['n_with_mutual']} with a mutual neighbour")
    return summary


def full_run(root, settings: MaterialsSettings | None = None, *,
             make_calc: Callable | None = None, log=print) -> dict:
    """The full-run part of the Action, for one store root (e.g. the
    parser's cache_dir): the neighbour lists of EVERY material, then their
    graph statistics. Entries pick both up on their next build_entries
    (reprocessing an upload keeps these lists, see the parser)."""
    from .neighbours import compute_neighbours

    settings = settings or MaterialsSettings()
    nb = compute_neighbours(root, settings, make_calc=make_calc, log=log)
    stats = compute_graph_stats(root, settings, make_calc=make_calc, log=log)
    return {"neighbours": nb, "graph_stats": stats}


def main(argv=None):
    import argparse

    from .layout import KNN_K

    ap = argparse.ArgumentParser(
        description="Full run over a materials store: neighbour lists of all "
                    "materials, then in-degree / mutual / uniqueness.")
    ap.add_argument("root", help="store root (the parser's cache_dir)")
    ap.add_argument("--k", type=int, default=KNN_K)
    ap.add_argument("--species", default="all",
                    help="as the parser entry point option (default: all)")
    ap.add_argument("--block-rows", type=int, default=None)
    args = ap.parse_args(argv)
    settings = MaterialsSettings(k=args.k, species=args.species,
                                 knn_block_rows=args.block_rows)
    print(json.dumps(full_run(args.root, settings)["graph_stats"], indent=1))


if __name__ == "__main__":
    main()
