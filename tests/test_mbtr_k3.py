"""Empty k3 term (fix A), descriptor versioning and the k3 coverage check."""
import copy

import numpy as np
import pytest

pytest.importorskip("dscribe")
from ase.build import bulk  # noqa: E402

from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402
from nomad_materials.data_processing.materials_db.k3_coverage import (  # noqa: E402
    has_k3_triplet,
    k3_perimeter_cutoff,
    min_triangle_perimeter,
)

BCC_K = bulk("K", "bcc", a=5.286, cubic=True)        # the KCpP8xsKCzJ_... case
OLD_CONFIG = copy.deepcopy(M.MBTR_CONFIG)            # descriptor version <= 2
OLD_CONFIG["weighting"]["k3"]["threshold"] = 1e-3


def test_bcc_k_has_a_k3_term_with_threshold_1e4():
    res = M.MBTRCalculator(["K"]).compute(BCC_K)
    assert res.reason is None and np.isfinite(res.row.data).all()


def test_empty_k3_is_rejected_with_its_own_reason():
    res = M.MBTRCalculator(["K"], mbtr_config=OLD_CONFIG).compute(BCC_K)
    assert res.row is None and res.reason == M.EMPTY_K3
    # beyond the new cutoff: a = 7.0 -> smallest perimeter 19.1 A > 18.42 A
    res = M.MBTRCalculator(["K"]).compute(bulk("K", "bcc", a=7.0, cubic=True))
    assert res.row is None and res.reason == M.EMPTY_K3


@pytest.mark.parametrize("atoms,species", [
    (bulk("Si", "diamond", a=5.43, cubic=True), ["Si"]),
    (bulk("NaCl", "rocksalt", a=5.64, cubic=True), ["Cl", "Na", "O"]),
    (bulk("Cu", "fcc", a=3.6).repeat((2, 1, 1)), ["Cu", "Si"]),
    # subset in the middle of a larger, unsorted global species list
    (bulk("NaCl", "rocksalt", a=5.64, cubic=True), ["Xe", "Cl", "H", "Na", "Fe"]),
])
@pytest.mark.parametrize("config", [M.MBTR_CONFIG, OLD_CONFIG])
def test_rows_equal_dscribe_l2(atoms, species, config):
    """compute() works on the species of the structure and normalises itself
    (norm over the non-zero values, DESCRIPTOR_VERSION 4); the row must equal
    dscribe's own l2 output over the full species list up to float32
    rounding, with the same non-zero columns."""
    from dscribe.descriptors import MBTR

    calc = M.MBTRCalculator(species, mbtr_config=config)
    row = calc.compute(atoms).row
    parts = []
    for term in ("k2", "k3"):
        ref = MBTR(geometry=config["geometry"][term], grid=config["grid"][term],
                   weighting=config["weighting"][term], species=species,
                   periodic=True, normalization="l2", sparse=True, dtype="float32")
        parts.append(M.as_csr_row(ref.create(atoms, n_jobs=1)))
    for got, want in ((row[:, :calc.k2_dim].tocsr(), parts[0]),
                      (row[:, calc.k2_dim:].tocsr(), parts[1])):
        assert np.array_equal(got.indices, want.indices)
        np.testing.assert_allclose(got.data, want.data, rtol=1e-6, atol=0)


def test_config_hash_covers_descriptor_and_dscribe_version(monkeypatch):
    h = M.config_hash(["Si"])
    monkeypatch.setattr(M, "DESCRIPTOR_VERSION", M.DESCRIPTOR_VERSION + 1)
    assert M.config_hash(["Si"]) != h
    monkeypatch.undo()
    monkeypatch.setattr(M, "dscribe_version", lambda: "0.0.0")
    assert M.config_hash(["Si"]) != h


def test_config_hash_ignores_the_package_version(monkeypatch):
    """Only the hand-bumped DESCRIPTOR_VERSION (and dscribe) invalidate the
    feature store, not a new nomad-materials release."""
    import importlib.metadata as md

    h = M.config_hash(["Si"])
    real = md.version
    monkeypatch.setattr(md, "version", lambda name: "999.0" if name.replace(
        "_", "-") == "nomad-materials" else real(name))
    assert M.config_hash(["Si"]) == h


def test_perimeter_check_matches_the_mbtr():
    cut = k3_perimeter_cutoff()
    assert cut == pytest.approx(18.4207, abs=1e-4)
    assert k3_perimeter_cutoff(OLD_CONFIG) == pytest.approx(13.8155, abs=1e-4)
    assert min_triangle_perimeter(BCC_K, 99) == pytest.approx(5.286 * (np.sqrt(3) + 1))
    for config, lattice in ((M.MBTR_CONFIG, (7.0, 6.76, 6.72, 6.16)),
                            (OLD_CONFIG, (5.30, 5.07, 5.05, 4.8))):
        calc = M.MBTRCalculator(["K"], mbtr_config=config)
        c = k3_perimeter_cutoff(config)
        for a in lattice:
            atoms = bulk("K", "bcc", a=a, cubic=True)
            empty = calc.compute(atoms).reason == M.EMPTY_K3
            assert has_k3_triplet(atoms, c) == (not empty)
    # one-atom cells: triangles made of periodic images only
    assert has_k3_triplet(bulk("Cu", "fcc", a=3.6))
