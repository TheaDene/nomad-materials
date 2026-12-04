"""
Representative selection: port of analyze_material_similarity.py
(analyze_material + dbscan_labels + choose_eps), minus plots, CSV/JSON and
--restrict. Same maths and defaults; tests/test_pipeline.py checks it picks
the same entry as a verbatim copy of the original.

Only change in where the inputs come from: the conventional-cell parameters
are those of each entry's structure (nomad_data.resolve_structure: NOMAD's
conventional cell from results.material.topology, or MatID on the original),
so nothing is recomputed here.

The selection METHOD is expected to change (deduplication, weighting by
independent sources); it is isolated in ``select_from_cellpars`` so that is
a local change.

Materials too small for DBSCAN (fewer than min_samples + 1 entries) or where
DBSCAN finds no cluster use ``select_medoid`` (fixed-scale cell parameters,
documented tie-break); a single entry is taken as is. ``stats["selection"]``
records the path: dbscan / medoid / single.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

REPRESENTATIVE_MODE = "dbscan-medoid"
LABEL_NOISE = -1
LABEL_NOT_CLUSTERED = -2


@dataclass
class Representative:
    material_id: str
    entry_id: str
    n_entries: int
    source_entry_ids: list[str]
    entry: dict                      # the representative's source record
    mode: str = REPRESENTATIVE_MODE
    stats: dict = field(default_factory=dict)


def choose_eps(pairwise_distances, min_samples):
    """k-distance elbow (unchanged)."""
    kth = np.sort(np.sort(pairwise_distances, axis=1)[:, min_samples])
    normalized_rank = np.linspace(0, 1, kth.size)
    normalized_distance = (kth - kth[0]) / (kth[-1] - kth[0] + 1e-12)
    return float(kth[int(np.argmax(np.abs(normalized_rank - normalized_distance)))])


def dbscan_labels(pairwise_distances, n_entries, min_samples):
    """(labels, eps, scope); scope 'all' = clustering skipped or degenerate."""
    from sklearn.cluster import DBSCAN

    if n_entries < min_samples + 1:
        return np.full(n_entries, LABEL_NOT_CLUSTERED), None, "all"
    eps = choose_eps(pairwise_distances, min_samples)
    if eps <= 0:
        return np.full(n_entries, LABEL_NOT_CLUSTERED), eps, "all"
    labels = DBSCAN(eps=eps, min_samples=min_samples,
                    metric="precomputed").fit_predict(pairwise_distances)
    if not (labels >= 0).any():
        return np.full(n_entries, LABEL_NOT_CLUSTERED), eps, "all"
    return labels, eps, "cluster"


def _medoid_index(d: np.ndarray, members: np.ndarray, keys: list, rtol: float = 1e-9):
    """(position in ``members`` of the medoid, smallest distance sum, number
    tied). Medoid = member with the smallest sum of distances ``d`` to the
    other members; sums within ``rtol`` of the smallest are a tie, broken by
    ``keys`` (smallest wins, see _prefer)."""
    sums = d[np.ix_(members, members)].sum(axis=1)
    best = float(sums.min())
    tied = np.flatnonzero(sums <= best + rtol * max(best, 1e-300))
    return int(min(tied, key=lambda i: keys[members[i]])), best, int(len(tied))


def select_from_cellpars(entry_ids: list[str], cell_params: np.ndarray, *,
                         min_samples: int = 10, max_entries: int = 5000, seed: int = 0,
                         prefer: list = None):
    """(representative entry_id, stats) from sorted conventional-cell parameters.

    DBSCAN on the RobustScaler-scaled parameters; the representative is the
    medoid of the largest cluster: the member with the smallest sum of
    distances (same scaled space) to the OTHER MEMBERS, so noise points and
    other clusters do not influence the pick. Ties: ``prefer`` (one sort key
    per entry, see _prefer), else the lowest entry_id. If DBSCAN finds no
    cluster (scope "all") the same rule is applied to all entries;
    select_representative uses the fixed-scale medoid path instead then."""
    from scipy.spatial.distance import pdist, squareform
    from sklearn.preprocessing import RobustScaler

    keys = list(prefer) if prefer is not None else [(False, e) for e in entry_ids]
    n_total = len(entry_ids)
    if n_total > max_entries:
        keep = np.sort(np.random.default_rng(seed).choice(n_total, size=max_entries,
                                                          replace=False))
        entry_ids = [entry_ids[i] for i in keep]
        cell_params = cell_params[keep]
        keys = [keys[i] for i in keep]
    n = len(entry_ids)

    # RobustScaler maps zero-IQR columns to scale 1.0 itself; the manual guard
    # in standardize() never changed the result (see tests)
    d = squareform(pdist(RobustScaler().fit_transform(cell_params)))
    nonzero = d[d > 0]
    scale = float(np.median(nonzero)) if nonzero.size else 1.0

    labels, eps, scope = dbscan_labels(d, n, min_samples)
    if scope == "cluster":
        sizes = {int(lab): int((labels == lab).sum())
                 for lab in set(labels) if lab >= 0}
        largest = max(sizes, key=sizes.get)
        members = np.where(labels == largest)[0]
        n_largest, n_clusters = sizes[largest], len(sizes)
    else:
        members, n_largest, n_clusters = np.arange(n), n, 0

    i, best, n_tied = _medoid_index(d, members, keys)
    rep = int(members[i])
    # similarity to the other cluster members (schema: rep_mean_similarity)
    to_rep = np.exp(-d[rep, members[members != rep]] / scale)
    return entry_ids[rep], {
        "n_analyzed": n,
        "subsampled": bool(n_total > max_entries),
        "similarity_scale": scale,
        "dbscan_eps": float(eps) if eps is not None else -1.0,   # -1 = not run
        "dbscan_scope": scope,
        "n_entries_clustered": int(n_largest),
        "n_clusters": n_clusters,
        "noise_fraction": float((labels == LABEL_NOISE).mean()),
        "rep_mean_similarity": float(to_rep.mean()) if to_rep.size else 1.0,
        "rep_min_similarity": float(to_rep.min()) if to_rep.size else 1.0,
        "medoid_sum_distance": best, "n_tied": n_tied,
    }


# --------------------------------------------------------------------------- #
# selection paths
# --------------------------------------------------------------------------- #
SELECTION_DBSCAN, SELECTION_MEDOID, SELECTION_SINGLE = "dbscan", "medoid", "single"
MODE_OF = {SELECTION_DBSCAN: REPRESENTATIVE_MODE,
           SELECTION_MEDOID: "cellpar-medoid",
           SELECTION_SINGLE: "single-entry"}


def medoid_features(cell_params: np.ndarray) -> np.ndarray:
    """Fixed, set-independent scaling of the six (sorted) conventional-cell
    parameters for the medoid path: ln of the lengths (relative change, 1 %
    -> 0.01) and the angles in radians (1 deg -> 0.0175). Unlike the
    per-material RobustScaler of the DBSCAN path it is not fitted to the
    entries, so it is stable for any number of entries (see
    select_medoid)."""
    cp = np.asarray(cell_params, dtype=float)
    return np.c_[np.log(cp[:, :3]), np.radians(cp[:, 3:])]


def _prefer(e: dict) -> tuple:
    """Tie-break among equally central entries: an entry with a NOMAD
    conventional cell before a MatID-computed one, then the lowest entry_id."""
    return (e.get("conventional_source") == "matid", e["entry_id"])


def select_medoid(entries: list[dict], *, rtol: float = 1e-9):
    """(index of the medoid, stats). Medoid = the entry with the smallest sum
    of Euclidean distances (medoid_features) to all other entries. Sums within
    ``rtol`` of the smallest count as a tie, broken by _prefer: with two
    entries both sums are equal, so the tie-break decides; with one entry
    that entry is taken."""
    from scipy.spatial.distance import pdist, squareform

    n = len(entries)
    if n == 1:
        d = np.zeros((1, 1))
    else:
        d = squareform(pdist(medoid_features([e["cellpar"] for e in entries])))
    rep, best, n_tied = _medoid_index(d, np.arange(n),
                                      [_prefer(e) for e in entries], rtol)
    # similarity as in the DBSCAN path (exp kernel, scale = median non-zero
    # distance), in this feature space, for rep_mean/min_similarity
    nonzero = d[d > 0]
    scale = float(np.median(nonzero)) if nonzero.size else 1.0
    to_rep = np.exp(-np.delete(d[rep], rep) / scale)
    return rep, {
        "n_analyzed": n, "subsampled": False, "similarity_scale": scale,
        "dbscan_eps": -1.0, "dbscan_scope": "all", "n_entries_clustered": n,
        "n_clusters": 0, "noise_fraction": 0.0,
        "rep_mean_similarity": float(to_rep.mean()) if to_rep.size else 1.0,
        "rep_min_similarity": float(to_rep.min()) if to_rep.size else 1.0,
        "medoid_sum_distance": best, "n_tied": n_tied,
    }


def select_representative(material_id: str, entries: list[dict], *,
                          min_samples: int = 10, **kw) -> Representative:
    """entries: source records from nomad_data.parse_hit (all of one material).

    Paths (``stats["selection"]``):
      single   one entry: taken
      medoid   fewer than min_samples + 1 entries (DBSCAN cannot run), or
               DBSCAN found no cluster: select_medoid
      dbscan   select_from_cellpars: DBSCAN on RobustScaler-scaled parameters,
               medoid of the largest cluster (noise does not count)

    Both medoid paths use the same rule and tie-break (_prefer) but different
    scaling: RobustScaler is fitted to the material's own entries, which is
    what DBSCAN's eps is chosen in, but with few entries each column is
    divided by an interquartile range set by one or two values, so noise of
    1e-4 deg can weigh as much as a 0.5 A difference. The fallback therefore
    uses the fixed medoid_features scaling (ln lengths, angles in radians).
    """
    entries = sorted(entries, key=lambda e: e["entry_id"])
    ids = [e["entry_id"] for e in entries]
    dbscan_stats = None
    if len(entries) >= min_samples + 1:
        rep_id, dbscan_stats = select_from_cellpars(
            ids, np.asarray([e["cellpar"] for e in entries]),
            min_samples=min_samples, prefer=[_prefer(e) for e in entries], **kw)
    if dbscan_stats is not None and dbscan_stats["dbscan_scope"] == "cluster":
        path, stats = SELECTION_DBSCAN, dbscan_stats
        rep = next(e for e in entries if e["entry_id"] == rep_id)
    else:
        i, stats = select_medoid(entries)
        rep = entries[i]
        path = SELECTION_SINGLE if len(entries) == 1 else SELECTION_MEDOID
        if dbscan_stats is not None:        # DBSCAN ran but found no cluster
            stats["dbscan_eps"] = dbscan_stats["dbscan_eps"]
            stats["dbscan_degenerate"] = True
    stats["selection"] = path
    return Representative(material_id, rep["entry_id"], len(ids), ids, rep,
                          mode=MODE_OF[path], stats=stats)
