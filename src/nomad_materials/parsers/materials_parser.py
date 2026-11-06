# nomad-materials/src/nomad_materials/parsers/materials_parser.py
"""
MaterialsParser
-----------------
A NOMAD ``MatchingParser`` that runs on a dropped ASE-SQLite ``.db`` file and
produces one ``MaterialsEntry`` archive **per material_id** as child entries.
``is_mainfile`` returns the list of material_id keys (the nomad-lab 1.4.2
child-entry mechanism); the mainfile/parent archive is left empty. If the db
carries no material_id keys at all, a single entry with one synthetic
material ('all-entries') is produced instead.

Pipeline (the population-based logic of the original ``build_archives.py``,
minus the DBSCAN-label step which is not available from a bare ``.db``):

  1. read every structure from the ``.db`` (``_builder.read_structures``);
  2. group entries by ``material_id``; every material_id becomes one child
     entry (optionally restricted by the ``material_id`` / ``max_materials``
     config). If the ``.db`` carries no ``material_id`` at all, all rows are
     treated as a single synthetic material ('all-entries') on the mainfile
     entry itself;
  3. per material, pick one representative entry
     (``struct-medoid`` by default — the medoid of cheap structural
     fingerprints; a no-op for pre-augmented dbs, which carry exactly one
     row per material);
  4. populate the ``Materials`` data section: identity, coverage, the
     ``representative_structure`` JSON, offline augmentation metadata when
     present, the k-nearest-neighbour table and its facetable summary scalars
     when the db was processed by ``add_knn_to_db.py``, and symmetry-summary
     fields derived from the representative
     (space group / crystal system / Bravais / Pearson / prototype).
     For raw dbs a per-member space-group histogram optionally gives the
     consensus / ambiguity fields;
  5. attach it as ``archive.data`` (a ``MaterialsEntry``) with one ``Entry`` per
     source structure (capped by ``max_listed_entries``; 0 = list all).

The schema's own ``normalize`` then turns ``representative_structure`` into the
conventional-cell topology and ``results.material`` (symmetry via MatID).
"""
from __future__ import annotations

from collections import Counter

from nomad.parsing import MatchingParser

from . import _builder as Builder

# Matching kwargs understood by nomad.parsing.MatchingParser. We forward only
# these to the base class so that any extra config fields defined on the entry
# point (compute_consensus, ...) never reach a constructor that does not expect
# them, regardless of the installed NOMAD version.
_MATCHING_KEYS = (
    'mainfile_contents_re', 'mainfile_binary_header', 'mainfile_binary_header_re',
    'mainfile_mime_re', 'mainfile_name_re', 'mainfile_alternative',
    'mainfile_contents_dict', 'supported_compressions', 'domain',
)

GUI_BASE = 'https://nomad-lab.eu/prod/v1/gui/materials/'


class MaterialsParser(MatchingParser):
    def __init__(self, **kwargs):
        # parser-specific configuration (with sensible defaults)
        self.material_id = kwargs.pop('material_id', None)
        self.representative_pick = kwargs.pop('representative_pick', 'auto')
        self.symmetry_engine = kwargs.pop('symmetry_engine', 'auto')
        # self.compute_consensus = kwargs.pop('compute_consensus', True)
        # self.consensus_max_members = int(kwargs.pop('consensus_max_members', 300))
        self.max_listed_entries = int(kwargs.pop('max_listed_entries', 0))
        self.max_materials = int(kwargs.pop('max_materials', 0))
        self.knn_descriptor = kwargs.pop('knn_descriptor', 'auto')
        self.max_neighbors = int(kwargs.pop('max_neighbors', 0))
        self.store_knn_config = bool(kwargs.pop('store_knn_config', True))
        # everything else that the base MatchingParser understands (the matching
        # regexes, etc.) is forwarded; unknown keys from the entry-point dict are
        # dropped so construction never fails.
        super().__init__(**{k: v for k, v in kwargs.items() if k in _MATCHING_KEYS})

    # --------------------------------------------------------------------- #
    # multi-entry mechanism (nomad-lab 1.4.2): is_mainfile returning a list
    # of string keys -- NOT a bare bool -- makes NOMAD create one child entry
    # per key and hand them to parse() as the child_archives dict.
    # (get_mainfile_keys is never called by MatchingParser in this version.)
    # --------------------------------------------------------------------- #
    creates_children = True

    def is_mainfile(self, filename, mime, buffer, decoded_buffer,
                    compression=None):
        from pathlib import Path

        is_match = super().is_mainfile(
            filename, mime, buffer, decoded_buffer, compression)
        if not is_match:
            return False

        try:
            counts = Builder.read_material_ids(Path(filename))
        except Exception:
            return False
        if counts is None:
            # SQLite, but not an ASE database (or unreadable): not ours.
            return False
        if not counts:
            # ASE db, but no material_id keys: match as a plain single entry
            # (parse() then groups all rows as one synthetic material).
            return True

        if self.material_id:
            if self.material_id in counts:
                return [self.material_id]
            # configured id absent: fall back to the largest material,
            # mirroring _select_material (no logger available here).
            return [max(counts, key=counts.get)]

        keys = sorted(counts)
        if self.max_materials and len(keys) > self.max_materials:
            keys = sorted(sorted(counts, key=counts.get, reverse=True)
                          [:self.max_materials])
        return keys

    # --------------------------------------------------------------------- #
    def parse(self, mainfile, archive, logger=None, child_archives=None):
        from pathlib import Path

        if logger is not None:
            logger.info(
                'MaterialsParser called',
                data=dict(mainfile=mainfile, engine=self.symmetry_engine,
                          n_children=len(child_archives or {})),
            )

        structs, mid_to_entries = Builder.read_structures(
            Path(mainfile), logger=logger)
        if not structs:
            if logger is not None:
                logger.warning('no structures found in .db; nothing to parse')
            return

        # File-level provenance: add_knn_to_db.py writes the kNN metric,
        # species list and MBTR config once into db.metadata rather than on
        # every row, so it is read once here and shared by all children.
        knn_meta = (Builder.read_db_metadata(
            Path(mainfile), logger=logger).get('knn') or {})

        # --- multi-entry path: one child archive per material_id ----------- #
        # The mainfile/parent archive is deliberately left empty (it is
        # excluded from the Materials app by its filters_locked).
        if child_archives:
            for key, child in child_archives.items():
                member_ids = list(mid_to_entries.get(key, []))
                if not member_ids:
                    if logger is not None:
                        logger.warning('child key not found in .db; skipping',
                                       data=dict(material_id=key))
                    continue
                self._build_entry(child, key, member_ids, structs, logger,
                                  knn_meta)
            return

        # --- single-entry fallback (no material_id keys in the db, or the
        # parser was invoked without children) ------------------------------ #
        mid, member_ids = self._select_material(structs, mid_to_entries, logger)
        if logger is not None:
            logger.info('selected material', data=dict(
                material_id=mid, n_entries=len(member_ids)))
        self._build_entry(archive, mid, member_ids, structs, logger, knn_meta)

    # --------------------------------------------------------------------- #
    def _build_entry(self, archive, mid, member_ids, structs, logger,
                     knn_meta=None):
        """Populate one archive with the MaterialsEntry for one material."""
        # Imported lazily so the schema package is only required at parse time
        # (avoids import-order issues when the plugins are loaded).
        from nomad.datamodel.results import WyckoffSet
        from nomad_materials.schema_packages.materials_schema import (
            MaterialsEntry,
        )

        rep_id = Builder.pick_representative(
            member_ids, structs, method=self.representative_pick, logger=logger)
        st = structs[rep_id]
        numbers = st['numbers']
        counts = Builder.counts_of(numbers)

        # --- symmetry summary on the representative (degrades to None) ------ #
        sym_block, topology0, structure_name = Builder.symmetry_and_topology(
            numbers, st['positions'], st['cell'],
            engine=self.symmetry_engine, logger=logger)

        # offline augmentation metadata (empty for raw, per-entry dbs).
        # Presence of ANY augment key is the truthful "is this a pre-augmented
        # db" test; the earlier pop_size > len(member_ids) heuristic mislabeled
        # population-1 materials as raw.
        augment = st.get('augment') or {}
        pop_size = augment.get('n_entries')
        is_augmented = bool(augment)

        # --- consensus / ambiguity from a per-member space-group histogram -- #
        # Skipped for pre-augmented dbs: only the representative row is
        # available there, so a per-member histogram would report
        # population-level consensus (dominant_fraction=1, n_prototypes=1)
        # derived from a single structure.
        # dominant_fraction = n_prototypes = sg_counts = None
        # if self.compute_consensus and not is_augmented:
        #     sg_counts, dominant_fraction, n_prototypes = self._consensus(
        #         member_ids, structs, logger)
        # elif is_augmented and logger is not None:
        #     logger.info('augmented db: skipping consensus histogram',
        #                 data=dict(material_id=mid,
        #                           population=(int(pop_size)
        #                                       if pop_size is not None else None)))

        # --- build the Materials data section ------------------------------- #
        materials = MaterialsEntry()
        materials.material_id = mid
        materials.name = mid
        materials.formula = Builder.formula_hill(counts)
        materials.elements = sorted(counts)
        materials.n_elements = len(counts)

        # coverage / provenance (a bare .db carries no author/upload/code info)
        # For augmented dbs the true population size comes from the db's
        # n_entries key, not from the member count (always 1 there).
        materials.n_entries = (
            int(pop_size) if pop_size is not None else len(member_ids))
        materials.representative_entry_id = rep_id

        # source_entry_ids: only set when the sources are actually known --
        # every member in a raw db, or the JSON blob in an augmented one.
        # Listing just the representative would misrepresent the population.
        if not is_augmented:
            materials.source_entry_ids = list(member_ids)
        elif augment.get('source_entry_ids'):
            # Arrives from the row's data blob as a real list. Older files that
            # stored it as a JSON string are still accepted.
            value = augment['source_entry_ids']
            if isinstance(value, str):
                try:
                    import json
                    value = json.loads(value)
                except (ValueError, TypeError):
                    value = None
                    if logger is not None:
                        logger.warning('could not decode source_entry_ids JSON',
                                       data=dict(material_id=mid))
            if value is not None:
                materials.source_entry_ids = [str(e) for e in value]

        # offline representative-selection metadata -> schema quantities
        if augment.get('representative_mode'):
            materials.representative_mode = augment['representative_mode']
        if augment.get('dbscan_scope'):
            materials.dbscan_scope = augment['dbscan_scope']
        if augment.get('augmented_at'):
            materials.augmented_at = augment['augmented_at']
        if augment.get('n_entries_clustered') is not None:
            materials.n_entries_clustered = int(augment['n_entries_clustered'])
        if augment.get('rep_mean_similarity') is not None:
            materials.rep_mean_similarity = float(augment['rep_mean_similarity'])
        if augment.get('dbscan_eps') is not None:
            # sentinel values are intentional: 0.0 = all entries identical,
            # -1.0 = too few entries for clustering
            materials.dbscan_eps = float(augment['dbscan_eps'])
        if augment.get('source_n_entries_at_augment') is not None:
            materials.source_n_entries_at_augment = int(
                augment['source_n_entries_at_augment'])

        # offline kNN -> summary scalars + the neighbour table
        self._add_knn(materials, augment, knn_meta or {}, mid, logger)

        # the JSON the schema's normalize turns into the conventional cell
        materials.representative_structure = Builder.representative_structure(
            st, engine=self.symmetry_engine, logger=logger)

        # symmetry summary (None-safe)
        if sym_block:
            materials.space_group = sym_block['space_group_symbol']
            materials.space_group_number = sym_block['space_group_number']
            materials.crystal_system = sym_block['crystal_system']
            materials.bravais_lattice = sym_block['bravais_lattice']
            materials.prototype_label = structure_name
            if topology0 and topology0.get('pearson_symbol'):
                materials.pearson_symbol = topology0['pearson_symbol']

        # --- Wyckoff positions of the conventional cell --------------------- #
        # Same shape as results.material.topology[].symmetry.wyckoff_sets,
        for ws in ((topology0 or {}).get('symmetry') or {}).get('wyckoff_sets') or []:
            wyckoff = WyckoffSet()
            wyckoff.wyckoff_letter = ws.get('wyckoff_letter')
            wyckoff.element = ws.get('element')
            indices = ws.get('indices')
            # `indices` is shape ['1..*']: leave it unset rather than empty
            if indices:
                wyckoff.indices = [int(i) for i in indices]
            for free_param in ('x', 'y', 'z'):
                value = ws.get(free_param)
                if value is not None:
                    setattr(wyckoff, free_param, float(value))
            materials.wyckoff_positions.append(wyckoff)

        materials.nomad_gui_url = GUI_BASE + mid
        materials.description = self._describe(
            mid, materials.n_entries, rep_id, sym_block)

        # # --- assemble the entry --------------------------------------------- #
        # entry = MaterialsEntry()
        # entry.materials = materials
        # # 0 = list all (as documented on the entry point); >0 caps the list.
        # # For augmented dbs member_ids holds only the representative row --
        # # the full population lives in materials.source_entry_ids.
        # listed = (member_ids[:self.max_listed_entries]
        #           if self.max_listed_entries > 0 else member_ids)
        # entry.entries = [Entry(entry_id=e) for e in listed]

        # # Attach the data section. The schema's own normalize() then creates
        # # archive.results.material (from materials.formula) and builds the
        # # conventional-cell topology from representative_structure -- it runs
        # # later in the lifecycle, where archive.results actually exists, so the
        # # parser deliberately does not touch archive.results here.
        archive.data = materials

    # --------------------------------------------------------------------- #
    # helpers
    # --------------------------------------------------------------------- #
    def _add_knn(self, materials, augment, knn_meta, mid, logger):
        """Populate the kNN scalars and the nearest_neighbors sub-section.

        Reads three sources, all optional: the per-row ``knn`` blob (the
        neighbour lists), the flat ``knn_<desc>_*`` scalars, and the file-level
        ``db.metadata['knn']`` provenance. A db without any of them leaves
        every quantity unset.
        """
        from nomad_materials.schema_packages.materials_schema import (
            NearestNeighbor,
        )

        knn = augment.get('knn') or {}
        if not isinstance(knn, dict):
            if logger is not None:
                logger.warning('unexpected knn blob type; skipping',
                               data=dict(material_id=mid, type=type(knn).__name__))
            return

        primary = self._primary_descriptor(knn, augment, knn_meta)
        if primary is None:
            return
        materials.knn_descriptor = primary

        # --- file-level provenance ------------------------------------------ #
        if knn_meta.get('metric'):
            materials.knn_metric = str(knn_meta['metric'])
        if knn_meta.get('built'):
            materials.knn_built = str(knn_meta['built'])
        if knn_meta.get('k') is not None:
            materials.knn_k = int(knn_meta['k'])
        if self.store_knn_config:
            config = {k: v for k, v in knn_meta.items()
                      if k in ('mbtr_config', 'species', 'metric')}
            if config:
                materials.knn_config = config

        # --- per-row scalars (win over metadata: they are what was written
        #     for THIS row, metadata describes the run as a whole) ------------ #
        if augment.get('knn_k') is not None:
            materials.knn_k = int(augment['knn_k'])
        if augment.get('knn_built'):
            materials.knn_built = str(augment['knn_built'])
        for key, target in (
            (f'knn_{primary}_1', 'knn_nearest_entry_id'),
            (f'knn_{primary}_1_sim', 'knn_nearest_similarity'),
            (f'knn_{primary}_mean_sim', 'knn_mean_similarity'),
            (f'knn_{primary}_chem_frac', 'knn_chem_fraction'),
            (f'knn_{primary}_n', 'knn_n_neighbors'),
        ):
            value = augment.get(key)
            if value is None:
                continue
            if target == 'knn_nearest_entry_id':
                setattr(materials, target, str(value))
            elif target == 'knn_n_neighbors':
                setattr(materials, target, int(value))
            else:
                setattr(materials, target, float(value))

        # --- the neighbour table -------------------------------------------- #
        # Primary descriptor first so the top of the table is the one the
        # scalars describe; any further descriptors follow in a stable order.
        ordered = [primary] + sorted(d for d in knn if d != primary)
        for descriptor in ordered:
            blob = knn.get(descriptor) or {}
            entry_ids = list(blob.get('entry_ids') or [])
            if not entry_ids:
                continue
            similarity = list(blob.get('similarity') or [])
            material_ids = list(blob.get('material_ids') or [])
            same_set = list(blob.get('same_element_set') or [])
            # 'row_ids' is deliberately dropped: those are ase row numbers in
            # the source .db and mean nothing once the data is in NOMAD.

            n = len(entry_ids)
            if self.max_neighbors > 0:
                n = min(n, self.max_neighbors)
            for rank in range(n):
                neighbor = NearestNeighbor()
                neighbor.rank = rank + 1
                neighbor.descriptor = descriptor
                neighbor.entry_id = str(entry_ids[rank])
                if rank < len(material_ids) and material_ids[rank]:
                    neighbor.material_id = str(material_ids[rank])
                if rank < len(similarity):
                    neighbor.similarity = float(similarity[rank])
                if rank < len(same_set):
                    neighbor.same_element_set = bool(same_set[rank])
                materials.nearest_neighbors.append(neighbor)

            # Fall back to deriving the scalars when the flat keys are absent
            # (a db carrying only the data blob still gets facetable values).
            if descriptor == primary and materials.knn_n_neighbors is None:
                materials.knn_n_neighbors = len(entry_ids)
                if similarity:
                    materials.knn_nearest_similarity = float(similarity[0])
                    materials.knn_mean_similarity = float(
                        sum(similarity) / len(similarity))
                    materials.knn_nearest_entry_id = str(entry_ids[0])
                if same_set:
                    materials.knn_chem_fraction = float(
                        sum(bool(s) for s in same_set) / len(same_set))

    def _primary_descriptor(self, knn, augment, knn_meta):
        """Which descriptor the summary scalars describe.

        Configured value if it exists in the data, else 'elem' (the default the
        offline script writes), else the first available in a stable order.
        """
        available = sorted(knn)
        if not available:
            available = sorted(
                d for d in str(augment.get('knn_descriptors', '')).split(',') if d)
        if not available:
            available = sorted(knn_meta.get('descriptors') or [])
        if not available:
            return None
        if self.knn_descriptor not in (None, '', 'auto'):
            if self.knn_descriptor in available:
                return self.knn_descriptor
            return available[0]
        return 'elem' if 'elem' in available else available[0]

    def _select_material(self, structs, mid_to_entries, logger):
        """Pick one (material_id, [entry_ids]) to emit."""
        if self.material_id:
            if self.material_id in mid_to_entries:
                return self.material_id, list(mid_to_entries[self.material_id])
            if logger is not None:
                logger.warning(
                    'configured material_id not in .db; falling back to the largest',
                    data=dict(material_id=self.material_id))
        if mid_to_entries:
            mid = max(mid_to_entries, key=lambda m: len(mid_to_entries[m]))
            return mid, list(mid_to_entries[mid])
        # no material_id in the db -> treat everything as one synthetic material
        if logger is not None:
            logger.info('no material_id in .db; grouping all entries as one material')
        return 'all-entries', list(structs.keys())

    # def _consensus(self, member_ids, structs, logger):
    #     """Per-member space-group histogram -> (counts, dominant_fraction, n_proto).

    #     A pragmatic stand-in for prototype clustering when no DBSCAN labels are
    #     available: structures sharing a space group are treated as the same
    #     "prototype". Capped at ``consensus_max_members`` and fully guarded.
    #     """
    #     ids = list(member_ids)
    #     if len(ids) > self.consensus_max_members:
    #         if logger is not None:
    #             logger.info('consensus: sampling members', data=dict(
    #                 n=len(ids), cap=self.consensus_max_members))
    #         step = max(1, len(ids) // self.consensus_max_members)
    #         ids = ids[::step][:self.consensus_max_members]
    #     sgs = []
    #     for e in ids:
    #         st = structs.get(e)
    #         if st is None:
    #             continue
    #         sg = Builder.space_group_number(st['numbers'], st['positions'], st['cell'])
    #         if sg is not None:
    #             sgs.append(sg)
    #     if not sgs:
    #         return None, None, None
    #     c = Counter(sgs)
    #     total = sum(c.values())
    #     counts = {f'SG{sg}': n for sg, n in
    #               sorted(c.items(), key=lambda kv: kv[1], reverse=True)}
    #     dominant_fraction = round(max(c.values()) / total, 4)
    #     return counts, dominant_fraction, len(c)

    @staticmethod
    def _describe(mid, n_entries, rep_id, sym_block):
        bits = [f'Material {mid}: representative of {n_entries} source '
                f'structure(s) (entry {rep_id}).']
        if sym_block:
            bits.append(
                f"Space group {sym_block.get('space_group_symbol')} "
                f"({sym_block.get('space_group_number')}), "
                f"{sym_block.get('crystal_system')}.")
        # if n_prototypes:
        #     bits.append(f'{n_prototypes} space-group mode(s) observed across the '
        #                 f'population.')
        return ' '.join(bits)
