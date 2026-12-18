"""
Step 3 of 3 (see layout.py): the MaterialsEntry of a material, from its
record (records.py) and its neighbour list (neighbours.py). Pure data
mapping, no structure analysis: an entry can be rebuilt cheaply whenever its
neighbour list changes.

``build_entries`` fills given archives (the action passes fresh EntryArchives
and writes them out with ``write_archives``). It also records the entry_id of
every built entry in the entries store, and draws the nearest-neighbour
figure from the stores, so neighbours from any run are drawn with their
details.

``EntryBuilder`` holds the mapping itself.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from nomad_materials.data_processing.materials_db import (
    structure_builder as Builder,
)

from .layout import MaterialsRoot, MaterialsSettings, check_material_id

GUI_BASE = 'https://nomad-lab.eu/prod/v1/gui/materials/'
# path of the Materials app (apps/__init__.py); GUI v2 shows an entry of the
# app at apps/<path>/<entry_id>. neighbourhood.nearest_url is relative to the app page
# (apps/materials), so it works under any GUI base path.
APP_PATH = 'materials'


# --------------------------------------------------------------------------- #
# Wyckoff sets
# --------------------------------------------------------------------------- #
WYCKOFF_FIELDS = ('wyckoff_letter', 'element', 'indices', 'multiplicity',
                  'site_symmetry', 'coordinates', 'x', 'y', 'z', 'position')
# decimals of the free parameters x, y, z on the entry: shown as they are in
# the Wyckoff table (the GUI cannot round), ``position`` keeps full precision
FREE_PARAMETER_DECIMALS = 3


def wyckoff_positions(wyckoff_sets) -> list[dict]:
    """The fields of one MaterialsWyckoffSite row for each set of
    topology.symmetry.wyckoff_sets (``structure_builder._via_matid`` fills them; the
    spglib fallback only letter, element and indices). ``label`` is
    multiplicity + letter, e.g. 8a; the free parameters are rounded to
    FREE_PARAMETER_DECIMALS."""
    out = []
    for ws in wyckoff_sets:
        site = {k: ws[k] for k in WYCKOFF_FIELDS if ws.get(k) is not None}
        for k in ('x', 'y', 'z'):
            if k in site:
                site[k] = round(site[k], FREE_PARAMETER_DECIMALS)
        n = ws.get('multiplicity') or len(ws.get('indices') or []) or ''
        site['label'] = f"{n}{ws.get('wyckoff_letter') or '?'}"
        out.append(site)
    return out


NAN = float('nan')
# what a row without the value gets in the aligned lists
ROW_FILL = {'wyckoff_letter': '', 'element': '', 'x': NAN, 'y': NAN, 'z': NAN,
            'indices': [], 'rank': 0, 'descriptor': '',
            'entry_id': '', 'material_id': '', 'similarity': NAN,
            'same_element_set': False}


def wyckoff_positions_section(sites: list[dict]) -> list:
    """One MaterialsWyckoffSite per wyckoff_positions(...) row."""
    from nomad_materials.schema_packages.materials_schema import MaterialsWyckoffSite

    return [MaterialsWyckoffSite(**site) for site in sites]


# record (augment) key -> RepresentativeSelection quantity
SELECTION_FIELDS = (
    ('representative_mode', 'mode', str), ('dbscan_scope', 'dbscan_scope', str),
    ('dbscan_eps', 'dbscan_eps', float),
    ('n_entries_clustered', 'n_entries_clustered', int),
    ('rep_mean_similarity', 'mean_similarity', float),
    ('augmented_at', 'selected_at', str),
    ('source_n_entries_at_augment', 'n_entries_at_selection', int))

RESOLVED_SYMMETRY_FIELDS = (
    'space_group_number', 'space_group_symbol', 'crystal_system', 'bravais_lattice',
    'point_group', 'prototype_name', 'prototype_label_aflow')


def resolved_structure(record: dict):
    """The record's resolved structure (record["structure"], step 4) as a
    ResolvedStructure section, checked (check_problems), or None for records
    without one (before RECORD_VERSION 5). Cell from Angstrom to metres."""
    from nomad.units import ureg

    from nomad_materials.schema_packages.materials_schema import (
        ResolvedStructure,
        ResolvedWyckoffSets,
        table_columns,
    )

    from .structure_check import check_structure

    s = record.get('structure') or {}
    if not s.get('structure_source') or not s.get('symmetry'):
        return None
    sym = s['symmetry']
    cell = np.asarray(s['cell'], dtype=float)
    frac = np.asarray(s['frac'], dtype=float)
    rs = ResolvedStructure(
        structure_source=s['structure_source'],
        lattice_vectors=cell * ureg.angstrom,
        labels=list(s['symbols']),
        scaled_positions=frac)
    # what NOMAD's topology node needs, computed here so that normalize only
    # copies (invariants: schema_packages/materials_schema.py)
    for key, value in topology_node_values(s['symbols'], cell, frac).items():
        setattr(rs, key, value)
    for key in RESOLVED_SYMMETRY_FIELDS:
        if sym.get(key) is not None:
            setattr(rs, key, sym[key])
    sets = [{'wyckoff_letter': ws.get('wyckoff_letter'), 'element': ws.get('element'),
             'indices': [int(i) for i in ws.get('indices') or []],
             **{k: float(ws[k]) for k in ('x', 'y', 'z') if ws.get(k) is not None}}
            for ws in s.get('wyckoff_sets') or []]
    if sets:
        rs.wyckoff_sets = ResolvedWyckoffSets(**table_columns(
            sets, ('wyckoff_letter', 'element', 'indices', 'x', 'y', 'z'), ROW_FILL))
    formula = record.get('formula')
    rs.check_problems = check_structure(
        s['symbols'], s['cell'], sym.get('space_group_number'),
        s.get('wyckoff_sets') or [], formula) or None
    return rs


def topology_node_values(symbols, cell_angstrom, frac) -> dict:
    """Cartesian positions, atomic numbers, cell parameters, formulas and
    n_atoms of a cell (Angstrom in, SI units out as pint quantities), for the
    topology node of NOMAD's Material card."""
    from ase.data import atomic_numbers
    from nomad.atomutils import Formula
    from nomad.units import ureg

    cell = np.asarray(cell_angstrom, dtype=float)
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    lengths = np.linalg.norm(cell, axis=1)

    def angle(i, j):
        cos = np.dot(cell[i], cell[j]) / (lengths[i] * lengths[j])
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    out = dict(
        positions=(frac @ cell) * ureg.angstrom,
        species=[atomic_numbers.get(x, 0) for x in symbols],
        n_atoms=len(symbols),
        a=lengths[0] * ureg.angstrom, b=lengths[1] * ureg.angstrom,
        c=lengths[2] * ureg.angstrom,
        alpha=angle(1, 2) * ureg.degree, beta=angle(0, 2) * ureg.degree,
        gamma=angle(0, 1) * ureg.degree,
        volume=abs(float(np.linalg.det(cell))) * ureg.angstrom ** 3)
    if len(symbols):
        formula = Formula(''.join(symbols))
        out.update(chemical_formula_hill=formula.format('hill'),
                   chemical_formula_iupac=formula.format('iupac'))
    return out


def reduced_formula(formula: str) -> str:
    """Reduced formula in IUPAC order (Si8 -> Si, C4Si4 -> SiC), as NOMAD's
    chemical_formula_iupac and the closest-material label."""
    from nomad.atomutils import Formula

    return Formula(formula).format('iupac')


def closest_material_label(record: dict | None, similarity) -> str | None:
    """'SiC (F-43m) · 0.971' for the record of the closest neighbour: the
    reduced IUPAC formula, as data.reduced_formula (the app's formula
    column)."""
    if not record or similarity is None:
        return None
    formula = reduced_formula(record['formula'])
    space_group = (record.get('symmetry') or {}).get('space_group_symbol')
    name = f'{formula} ({space_group})' if space_group else formula
    return f'{name} · {similarity:.3f}'


class EntryBuilder:
    """Material record + its row (rows.py) -> MaterialsEntry."""

    def __init__(self, knn_descriptor='auto', max_neighbors=0, store_knn_config=True):
        self.knn_descriptor = knn_descriptor
        self.max_neighbors = int(max_neighbors)
        self.store_knn_config = bool(store_knn_config)

    @classmethod
    def from_settings(cls, settings: MaterialsSettings) -> EntryBuilder:
        return cls(settings.knn_descriptor, settings.max_neighbors,
                   settings.store_knn_config)

    def build_entry(self, archive, record, struct, knn_meta=None):
        """Populate one archive with the MaterialsEntry of one material.

        ``record``: the material record (records.py), with the symmetry,
        topology and representative_structure computed when it was made;
        ``struct``: its row in the format of ``_struct``."""
        # Imported lazily so the schema package is only required at parse time
        # (avoids import-order issues when the plugins are loaded).
        from nomad_materials.schema_packages.materials_schema import (
            Coverage,
            MaterialsEntry,
            ParentSymmetry,
            RepresentativeSelection,
        )

        mid = record['material_id']
        rep_id = record['representative_entry_id']
        counts = Builder.counts_of(struct['numbers'])
        sym_block = record.get('symmetry')
        topology0 = record.get('topology')
        structure_name = record.get('structure_name')
        augment = struct['augment']

        # --- build the Materials data section ------------------------------- #
        materials = MaterialsEntry()
        materials.material_id = mid
        materials.name = mid
        materials.formula = Builder.formula_hill(counts)
        materials.reduced_formula = reduced_formula(materials.formula)
        materials.elements = sorted(counts)
        materials.n_elements = len(counts)

        # coverage: n_entries is the material's population in NOMAD, not the
        # number of entries sampled
        materials.coverage = Coverage(
            n_entries=int(augment['n_entries']), representative_entry_id=rep_id)
        if augment.get('source_entry_ids'):
            materials.coverage.source_entry_ids = [
                str(e) for e in augment['source_entry_ids']]

        # representative-selection statistics (record key -> quantity); the
        # dbscan_eps sentinels are intentional: 0.0 = all entries identical,
        # -1.0 = too few entries for clustering
        selection = {}
        for key, name, cast in SELECTION_FIELDS:
            if augment.get(key) not in (None, ''):
                selection[name] = cast(augment[key])
        if selection:
            materials.representative_selection = RepresentativeSelection(**selection)

        # kNN -> summary scalars + the neighbour table
        self._add_knn(materials, augment, knn_meta or {})

        materials.representative_structure = record['representative_structure']
        # the representative's structure as resolved from one source (archive
        # topology or MatID): normalize copies it into results.material,
        # nothing is recomputed there (records before RECORD_VERSION 5 have none)
        resolved = resolved_structure(record)
        if resolved is not None:
            materials.resolved_structure = resolved

        # symmetry summary (None-safe)
        if sym_block:
            materials.space_group = sym_block['space_group_symbol']
            materials.space_group_number = sym_block['space_group_number']
            materials.crystal_system = sym_block['crystal_system']
            materials.bravais_lattice = sym_block['bravais_lattice']
            parent = {name: sym_block[key] for key, name in (
                ('parent_space_group_symbol', 'space_group'),
                ('parent_space_group_number', 'space_group_number'),
                ('parent_crystal_system', 'crystal_system'))
                if sym_block.get(key) is not None}
            if parent:
                materials.parent_symmetry = ParentSymmetry(**parent)
            # matched on the parent (0.4 A) symmetry, see structure_builder._via_matid
            materials.prototype_label = (structure_name
                                         or sym_block.get('prototype_aflow_id'))
            if topology0 and topology0.get('pearson_symbol'):
                materials.pearson_symbol = topology0['pearson_symbol']

        # --- Wyckoff sets of the conventional cell -------------------------- #
        sets = ((topology0 or {}).get('symmetry') or {}).get('wyckoff_sets') or []
        materials.wyckoff_positions = wyckoff_positions_section(
            wyckoff_positions(sets))

        materials.nomad_gui_url = GUI_BASE + mid
        materials.description = self._describe(
            mid, materials.coverage.n_entries, rep_id, sym_block)

        # Everything goes into this data section only; the schema's normalize
        # checks resolved_structure again and writes nothing into
        # archive.results (the entries stay out of NOMAD's own searches).
        archive.data = materials

    # --------------------------------------------------------------------- #
    # helpers
    # --------------------------------------------------------------------- #
    def _add_knn(self, materials, augment, knn_meta):  # noqa: PLR0912, PLR0915 - one step-by-step procedure
        """Populate data.neighbourhood: the summary and the nearest_neighbors table
        from the row's ``knn`` blob (the neighbour lists, rows.knn_blob) and
        the run's provenance ``knn_meta`` (entries._knn_meta)."""
        from nomad_materials.schema_packages.materials_schema import (
            NearestNeighbors,
            Neighbourhood,
            table_columns,
        )

        knn = augment.get('knn') or {}
        primary = self._primary_descriptor(knn, knn_meta)
        if primary is None:
            return
        nb = materials.neighbourhood = Neighbourhood(descriptor=primary)

        # --- file-level provenance ------------------------------------------ #
        if knn_meta.get('metric'):
            nb.metric = str(knn_meta['metric'])
        if knn_meta.get('built'):
            nb.built = str(knn_meta['built'])
        if knn_meta.get('k') is not None:
            nb.k = int(knn_meta['k'])
        if self.store_knn_config:
            config = {k: v for k, v in knn_meta.items()
                      if k in ('mbtr_config', 'species', 'metric')}
            if config:
                nb.config = config

        # --- the neighbour table -------------------------------------------- #
        # Primary descriptor first so the top of the table is the one the
        # scalars describe; any further descriptors follow in a stable order.
        ordered = [primary] + sorted(d for d in knn if d != primary)
        table: list[dict] = []
        for descriptor in ordered:
            blob = knn.get(descriptor) or {}
            entry_ids = list(blob.get('entry_ids') or [])
            if not entry_ids:
                continue
            similarity = list(blob.get('similarity') or [])
            material_ids = list(blob.get('material_ids') or [])
            same_set = list(blob.get('same_element_set') or [])

            n = len(entry_ids)
            if self.max_neighbors > 0:
                n = min(n, self.max_neighbors)
            for rank in range(n):
                row = {'rank': rank + 1, 'descriptor': descriptor,
                       'entry_id': str(entry_ids[rank])}
                if rank < len(material_ids) and material_ids[rank]:
                    row['material_id'] = str(material_ids[rank])
                if rank < len(similarity):
                    row['similarity'] = float(similarity[rank])
                if rank < len(same_set):
                    row['same_element_set'] = bool(same_set[rank])
                table.append(row)

            if descriptor == primary:
                nb.neighbor_ids = [str(m) for m in material_ids if m]
                if material_ids and material_ids[0]:
                    nb.nearest_material_id = str(material_ids[0])
                if same_set:
                    nb.same_elements = (
                        f'{sum(bool(s) for s in same_set)}/{len(same_set)}')

            # summary scalars of the primary descriptor's list
            if descriptor == primary:
                nb.n_neighbors = len(entry_ids)
                if similarity:
                    nb.nearest_similarity = float(similarity[0])
                    nb.mean_similarity = float(
                        sum(similarity) / len(similarity))
                    nb.nearest_entry_id = str(entry_ids[0])
                if same_set:
                    nb.chem_fraction = float(
                        sum(bool(s) for s in same_set) / len(same_set))
        if table:
            nb.nearest_neighbors = NearestNeighbors(**table_columns(
                table, ('rank', 'descriptor', 'entry_id', 'material_id',
                        'similarity', 'same_element_set'), ROW_FILL))

    def _primary_descriptor(self, knn, knn_meta):
        """Which descriptor the summary scalars describe.

        Configured value if it exists in the data, else 'elem' (the one the
        pipeline computes, rows.DESCRIPTOR), else the first available in a
        stable order.
        """
        available = sorted(knn)
        if not available:
            available = sorted(knn_meta.get('descriptors') or [])
        if not available:
            return None
        if self.knn_descriptor not in (None, '', 'auto'):
            if self.knn_descriptor in available:
                return self.knn_descriptor
            return available[0]
        return 'elem' if 'elem' in available else available[0]


    @staticmethod
    def _describe(mid, n_entries, rep_id, sym_block):
        bits = [f'Material {mid}: representative of {n_entries} source '
                f'structure(s) (entry {rep_id}).']
        if sym_block:
            bits.append(
                f"Space group {sym_block.get('space_group_symbol')} "
                f"({sym_block.get('space_group_number')}), "
                f"{sym_block.get('crystal_system')}.")
        return ' '.join(bits)


# --------------------------------------------------------------------------- #
# records + neighbour lists -> entries
# --------------------------------------------------------------------------- #
def _struct(record: dict, row: dict) -> dict:
    """The struct format EntryBuilder.build_entry reads: the structure
    arrays plus the row's kvp and data as ``augment``."""
    from .records import structure_arrays

    kvp = row["kvp"]
    augment = {k: v for k, v in kvp.items()
               if k not in ("material_id", "representative_entry_id")}
    augment.update(row["data"])
    return {**structure_arrays(record), "material_id": record["material_id"],
            "augment": augment}


def _knn_meta(root: MaterialsRoot, calc, settings: MaterialsSettings) -> dict:
    from .rows import DESCRIPTOR

    meta = {"k": settings.k, "metric": "cosine", "ranking": "euclidean",
            "descriptors": [DESCRIPTOR], "species": list(calc.species),
            "mbtr_config": calc.mbtr_config}
    meta.update(root.knn_meta(calc.hash))
    return meta


def _neighbour_info(root: MaterialsRoot, store_records: Callable, ids) -> dict:
    """material_id -> (representative entry_id, elements) of neighbours: from
    their records, else from the feature store (rows written before records
    existed)."""
    recs = root.records.get_many(ids)
    info = {m: (r["representative_entry_id"], r["elements"]) for m, r in recs.items()}
    missing = set(ids) - set(info)
    if missing:
        info.update(store_records(missing))
    return info


def node_lookup(root: MaterialsRoot, descriptor_hash: str,
                entry_ids: dict | None = None) -> Callable:
    """ids -> {material_id: ego_graph.Node} from the stores: the details of
    neighbours that are not built here. ``entry_ids``: the entries of this
    run, before those of earlier runs."""
    from .ego_graph import Node

    entry_ids = entry_ids or {}

    def lookup(ids):
        ids = set(ids)
        recs = root.records.get_many(ids)
        nbs = root.neighbours(descriptor_hash).get_many(recs)
        locs = root.entries.get_many(recs)
        out = {}
        for m, r in recs.items():
            sym = r.get("symmetry") or {}
            out[m] = Node(
                material_id=m, formula=r.get("formula"),
                space_group=sym.get("space_group_symbol"),
                space_group_number=sym.get("space_group_number"),
                n_entries=r.get("n_entries"),
                elements=tuple(r.get("symbols_elements") or ()),
                entry_id=entry_ids.get(m) or (locs.get(m) or {}).get("entry_id"),
                neighbours=[(n, round(float(c), 6), None)
                            for n, _, c in (nbs.get(m) or {}).get("neighbours") or []])
        return out
    return lookup


def add_graph_stats(data, stats: dict | None):
    """data.neighbourhood_graph: in-degree, mutual neighbour and uniqueness of
    the last full run (graph_stats.py), with the list they came from
    (list_built: stale when it differs from neighbourhood.built). Left unset
    without a full run."""
    from nomad_materials.schema_packages.materials_schema import NeighbourhoodGraph

    if not stats:
        return
    graph = NeighbourhoodGraph(
        in_degree=int(stats["in_degree"]), has_mutual=bool(stats["has_mutual"]),
        uniqueness=stats["uniqueness"],
        # the list the statistics were computed from (its "changed" stamp):
        # equal to neighbourhood.built while that list is unchanged
        list_built=stats.get("list_changed") or stats.get("built"))
    if stats.get("mean_similarity_percentile") is not None:
        graph.mean_similarity_percentile = float(stats["mean_similarity_percentile"])
    data.neighbourhood_graph = graph


def build_entries(root, settings: MaterialsSettings | None, archives: dict, *,  # noqa: PLR0915 - one step-by-step procedure
                  entry_ids: dict | None = None, make_calc: Callable | None = None,
                  url_of: Callable | None = None, logger=None, timer=None,
                  record_locations: bool = True) -> dict:
    """Fill ``archives`` (material_id -> EntryArchive) with the
    MaterialsEntry of each material that has a record, plus its
    nearest-neighbour figure. ``entry_ids``: material_id -> entry_id of the
    entry in NOMAD, for the links; also of materials of the same run that are
    not in ``archives``. With ``record_locations`` those of the built entries
    are recorded, for the links of later runs. Returns a report;
    ``report["built"]`` lists the materials that got an entry."""
    from .neighbours import _calc
    from .rows import record_row
    from .timing import PipelineTimer

    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    timer = timer or PipelineTimer()
    entry_ids = entry_ids or {}
    calc = _calc(make_calc, settings)
    builder = EntryBuilder.from_settings(settings)
    with timer.stage("read_records", n_entries=len(archives)) as t:
        records = root.records.get_many(archives)
        nbs = root.neighbours(calc.hash).get_many(records)
        others = {m for n in nbs.values() for m, _, _ in n.get("neighbours") or []}

        def store_records(ids):
            live = root.features(calc).live()
            return {m: (live[m].entry_id, live[m].elements) for m in ids if m in live}

        info = _neighbour_info(root, store_records, others | set(records))
        knn_meta = _knn_meta(root, calc, settings)
        # graph statistics of the last full run, if any (graph_stats.py)
        stats = root.graph_stats(calc.hash).get_many(records)
        t.update(n_records=len(records), n_neighbour_lists=len(nbs),
                 n_graph_stats=len(stats))
    built = {}
    with timer.stage("write_entries", n_entries=len(archives)):
        for mid, archive in archives.items():
            record = records.get(mid)
            if record is None:
                continue
            with timer.item("write_entries", material_id=mid,
                            warmup=not built,
                            n_entries_sampled=record.get("n_entries_sampled")):
                row = record_row(record, nbs.get(mid), info)
                meta = dict(knn_meta)
                # when this list last changed (neighbours.py): an unchanged
                # list leaves the entry unchanged
                stamp = nbs.get(mid, {}).get("changed") or nbs.get(mid, {}).get("built")
                if stamp:
                    meta["built"] = stamp
                builder.build_entry(archive, record, _struct(record, row), meta)
                add_graph_stats(archive.data, stats.get(mid))
            built[mid] = archive
        hoods = {m: a.data.neighbourhood for m, a in built.items()
                 if a.data.neighbourhood is not None}
        nearest = {m: h.nearest_material_id for m, h in hoods.items()
                   if h.nearest_material_id}
        # the neighbour's current record (rebuilt above when it is in this
        # run), so the label matches the neighbour's own row
        nearest_records = root.records.get_many(set(nearest.values()))
        nearest_locs = root.entries.get_many(set(nearest.values()))
        for mid, other in nearest.items():
            hood = hoods[mid]
            hood.nearest_label = closest_material_label(
                nearest_records.get(other), hood.nearest_similarity)
            entry_id = entry_ids.get(other) or (nearest_locs.get(other) or {}).get(
                "entry_id")
            if entry_id:
                hood.nearest_url = f"{APP_PATH}/{entry_id}"
    with timer.stage("entry_locations") as t:
        locs = [{"material_id": m, "entry_id": entry_ids[m]} for m in sorted(built)
                if record_locations and entry_ids.get(m)]
        t["n_written"] = root.entries.put_many(locs) if locs else 0
    with timer.stage("ego_graphs") as t:
        try:
            from .ego_graph import add_ego_graphs
            t["n_figures"] = add_ego_graphs(
                built, k=settings.k, two_hops=settings.ego_graph_two_hops,
                url_of=url_of, entry_ids=entry_ids,
                lookup=node_lookup(root, calc.hash, entry_ids))
            if logger is not None:
                logger.info("nearest-neighbour figures attached",
                            n_figures=t["n_figures"], n_materials=len(built),
                            two_hops=settings.ego_graph_two_hops)
        except Exception as exc:  # noqa: BLE001  (a figure must not fail the entries)
            timer.count_warning("ego graph failed")
            if logger is not None:
                logger.warning("could not build the nearest-neighbour ego graphs",
                               error=str(exc))
    with timer.stage("position_figures") as t:
        try:
            from .position_figure import add_position_figures
            histogram = root.graph_stats_meta(calc.hash).get(
                "mean_similarity_histogram")
            t["n_figures"] = add_position_figures(built, histogram, k=settings.k)
        except Exception as exc:  # noqa: BLE001  (a figure must not fail the entries)
            timer.count_warning("position figure failed")
            if logger is not None:
                logger.warning("could not build the position figures", error=str(exc))
    return {"built": sorted(built), "no_record": sorted(set(archives) - set(built)),
            "descriptor_hash": calc.hash}


def write_archives(archives: dict, out_dir: os.PathLike, *,
                   own_folder: bool = False) -> list[Path]:
    """``<material_id>.archive.json`` per built archive, for an upload: NOMAD
    processes each one as an entry with this data section. ``own_folder``:
    each in ``<material_id>/``, so that NOMAD counts no other file as part of
    the entry (all files next to a mainfile are its aux files: listed in its
    metadata and part of the hash its RFC 3161 timestamp is taken of).
    ValueError, and nothing written, if an id is not a material id."""
    for mid in archives:
        check_material_id(mid)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for mid, archive in sorted(archives.items()):
        if archive.data is None:
            continue
        folder = out / mid if own_folder else out
        folder.mkdir(exist_ok=True)
        path = folder / f"{mid}.archive.json"
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(
            {"data": archive.data.m_to_dict(with_root_def=True)}, indent=1))
        os.replace(tmp, path)
        paths.append(path)
    return paths

