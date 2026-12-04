"""
Material records: everything about one material that does not depend on
other materials, written by pipeline.process_materials into the records
store (layout.MaterialsRoot.records), read by entries.build_entries.

A record holds the representative (its conventional cell as fetched), the
selection statistics, the sampled entries, and the symmetry analysis of the
representative (MatID or spglib, as _builder.symmetry_and_topology) with the
conventional-cell JSON for the schema. The symmetry is computed once here,
so an entry can be rebuilt (whenever its neighbour list changes) without
analysing the structure again.

``fingerprint`` identifies the input a record was computed from: the sampled
entry ids and the settings that change the result. process_materials skips
a material whose stored record has the same fingerprint.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .representative import Representative

# bumped when a record gains content: older records are rebuilt on the next
# run (MBTRs are keyed by the structure and stay reused).
#   2: free Wyckoff parameters (x, y, z) in topology.symmetry.wyckoff_sets
#   3: multiplicity, site_symmetry, coordinates, position in the Wyckoff sets
#   4: symmetry at NOMAD's 0.1 A (was MatID's default 0.4 A), plus parent_*
#      symmetry at 0.4 A (_builder.SYMMETRY_TOL, PARENT_SYMMETRY_TOL)
#   5: structure per entry from results.material.topology: the conventional
#      cell (cell, symmetry, Wyckoff sets) or all from MatID on the original;
#      the representative's
#      structure_source, symmetry and Wyckoff sets in record["structure"]
RECORD_VERSION = 5


def fingerprint(sampled_entry_ids, settings) -> str:
    payload = json.dumps({
        "v": RECORD_VERSION, "entries": sorted(set(sampled_entry_ids)),
        "max_per_material": settings.max_per_material, "query": settings.query,
        "min_samples": settings.min_samples,
        "symmetry_engine": settings.symmetry_engine}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class _WarnLogger:
    """structlog-like logger for _builder, forwarding to a warn callback."""

    def __init__(self, warn):
        self._warn = warn

    def warning(self, msg, **kw):
        if self._warn is not None:
            self._warn(str(msg))

    warn = warning

    def info(self, *a, **kw):
        pass

    debug = info


def structure_arrays(record: dict) -> dict:
    """numbers / positions (Angstrom) / cell of the representative, as
    _builder expects them."""
    from nomad_materials.parsers import _builder as Builder

    s = record["structure"]
    cell = np.asarray(s["cell"], float)
    return {"numbers": np.array([Builder._sym_to_z(x) for x in s["symbols"]], int),
            "positions": np.asarray(s["frac"], float) @ cell, "cell": cell,
            "pbc": [True, True, True], "natoms": len(s["symbols"])}


def make_record(rep: Representative, n_entries_total: int, fp: str, *,
                engine: str = "auto", source: str = "", built_at: str = "",
                warn=None) -> dict:
    """The record of one material from its Representative."""
    from nomad_materials.parsers import _builder as Builder

    e, st = rep.entry, rep.stats
    total = max(int(n_entries_total or 0), rep.n_entries)
    record = {
        "material_id": rep.material_id, "record_version": RECORD_VERSION,
        "fingerprint": fp, "built_at": built_at, "source": source,
        "representative_entry_id": rep.entry_id,
        "representative_mode": rep.mode,
        "n_entries": total,
        "source_n_entries_at_augment": total,
        "n_entries_sampled": rep.n_entries,
        "n_entries_clustered": int(st["n_entries_clustered"]),
        "rep_mean_similarity": float(st["rep_mean_similarity"]),
        "dbscan_eps": float(st["dbscan_eps"]),
        "dbscan_scope": str(st["dbscan_scope"]),
        "selection": st.get("selection"),
        "source_entry_ids": list(rep.source_entry_ids),
        # as the archive lists them; compared for same_element_set
        "elements": list(e.get("elements") or sorted(set(e["symbols"]))),
        # the representative entry's structure as its source gives it:
        # structure_source 'archive' (cell, symmetry and Wyckoff sets from the
        # archive) or 'matid' (all three from MatID). record["symmetry"] below
        # is still recomputed with symmetry_engine (ACTION_PLAN.md decision 7)
        "structure": {"symbols": e["symbols"], "cell": e["cell"], "frac": e["frac"],
                      "conventional_source": e.get("conventional_source"),
                      "structure_source": e.get("structure_source"),
                      "symmetry": e.get("symmetry"),
                      "wyckoff_sets": e.get("wyckoff_sets")},
    }
    arrays = structure_arrays(record)
    counts = Builder.counts_of(arrays["numbers"])
    logger = _WarnLogger(warn)
    sym_block, topology0, structure_name = Builder.symmetry_and_topology(
        arrays["numbers"], arrays["positions"], arrays["cell"], engine=engine,
        logger=logger)
    record.update(
        formula=Builder.formula_hill(counts),
        symbols_elements=sorted(counts),
        symmetry=sym_block, topology=topology0, structure_name=structure_name,
        representative_structure=Builder.representative_structure(
            arrays, engine=engine, logger=logger))
    # JSON round trip: numpy scalars -> plain values, as stored
    from .jsonstore import dumps
    return json.loads(dumps(record))


def representative_from_record(record: dict) -> Representative:
    """Enough of a Representative for the MBTR step (describe_all)."""
    s = record["structure"]
    entry = {"entry_id": record["representative_entry_id"], "symbols": s["symbols"],
             "cell": s["cell"], "frac": s["frac"], "elements": record["elements"],
             "conventional_source": s.get("conventional_source"),
             "structure_source": s.get("structure_source")}
    return Representative(record["material_id"], record["representative_entry_id"],
                          record["n_entries_sampled"], record["source_entry_ids"],
                          entry, record["representative_mode"],
                          {"selection": record.get("selection")})
