"""results.material.topology[0] of a MaterialsEntry: atoms (structure viewer)
with correct SI units, the cell, n_elements, for a representative with a
NOMAD conventional cell and one with a MatID cell. Runs the query parser on
a fake NOMAD client (tests/nomad_fakes.py), then the schema's normalize."""
import numpy as np
import pytest

pytest.importorskip("nomad")
pytest.importorskip("matid")
from nomad.datamodel import EntryArchive  # noqa: E402
from nomad.datamodel.results import System  # noqa: E402
from nomad_fakes import A_SI, CONFIG, MATERIALS, FakeClient  # noqa: E402

requires_run_schema = pytest.mark.skipif(
    "atoms" not in System.m_def.all_properties,
    reason="results.System has no atoms: nomad-schema-plugin-run / "
           "-simulation-workflow not installed")


class Logger:
    def __init__(self):
        self.events = []

    def _log(self, level):
        return lambda event, **kw: self.events.append((level, event, kw))

    def __getattr__(self, level):
        return self._log(level)


@pytest.fixture(scope="module")
def entries(tmp_path_factory):
    from nomad_materials.parsers import MaterialsParserEntryPoint

    path = tmp_path_factory.mktemp("cfg") / "si.materials.json"
    path.write_text(CONFIG)
    parser = MaterialsParserEntryPoint(name="MaterialsParser").load()
    parser.client = lambda cfg: FakeClient()
    log = Logger()
    children = {m: EntryArchive() for m in MATERIALS}
    parser.parse(str(path), EntryArchive(), logger=log, child_archives=children)
    for child in children.values():
        child.data.normalize(child, log)
    return children, log


def summary(log):
    return next(kw for _, e, kw in log.events if e == "pipeline timing summary")


def test_one_representative_per_cell_source(entries):
    _, log = entries
    rep = summary(log)["representative"]
    assert rep["n_with_nomad_cell"] == 1 and rep["n_with_matid_cell"] == 1


@requires_run_schema
@pytest.mark.parametrize("mid", sorted(MATERIALS))     # Q: NOMAD cell, R: MatID
def test_topology_atoms_in_metres(entries, mid):
    children, _ = entries
    d = children[mid].m_to_dict()                         # as stored (SI)
    top = d["results"]["material"]["topology"][0]
    atoms = top["atoms"]
    lv = np.asarray(atoms["lattice_vectors"])
    np.testing.assert_allclose(lv, np.eye(3) * A_SI * 1e-10, rtol=1e-6, atol=1e-16)
    pos = np.asarray(atoms["positions"])
    assert pos.shape == (8, 3) and pos.max() < A_SI * 1e-10      # inside the cell, m
    assert atoms["labels"] == ["Si"] * 8
    assert atoms["periodic"] == [True, True, True]
    # the cell agrees with the atoms; diamond Si: a ~ 5.47 A
    assert top["cell"]["a"] == pytest.approx(5.47e-10, rel=1e-3)
    assert top["cell"]["a"] == top["cell"]["b"] == top["cell"]["c"]
    assert top["cell"]["volume"] == pytest.approx((A_SI * 1e-10) ** 3, rel=1e-6)
    assert top["n_atoms"] == 8
    assert top["symmetry"]["space_group_number"] == 227


@pytest.mark.parametrize("mid", sorted(MATERIALS))
def test_cell_and_n_elements_without_run_schema_too(entries, mid):
    """n_elements is derived from elements in nomad 2.x (not stored in the
    archive JSON, but in the search index)."""
    children, _ = entries
    top = children[mid].results.material.topology[0]
    assert top.cell.a.to("angstrom").magnitude == pytest.approx(A_SI, rel=1e-6)
    assert top.n_elements == 1 and children[mid].results.material.n_elements == 1


def test_figures_logged_and_counted(entries):
    children, log = entries
    info = [kw for _, e, kw in log.events
            if e == "nearest-neighbour figures attached"]
    assert info == [{"n_figures": 2, "n_materials": 2, "two_hops": False}]
    s = summary(log)
    assert s["between_stages"]["ego_graphs"]["n_figures"] == 2
    assert s["between_stages"]["write_entries"]["n_entries"] == 2
    for child in children.values():
        assert [f.label for f in child.data.figures] == [
            "Graph", "Position in the Database"]
