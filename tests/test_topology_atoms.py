"""The resolved structure of a MaterialsEntry (data section, SI units) for a
representative with a NOMAD conventional cell and one with a MatID cell, and
nothing in results. Runs the query parser on a fake NOMAD client
(tests/nomad_fakes.py), then the schema's normalize."""
import numpy as np
import pytest

pytest.importorskip("nomad")
pytest.importorskip("matid")
from nomad.datamodel import EntryArchive  # noqa: E402
from nomad_fakes import A_SI, CONFIG, MATERIALS, FakeClient  # noqa: E402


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


@pytest.mark.parametrize("mid", sorted(MATERIALS))     # Q: NOMAD cell, R: MatID
def test_stored_cell_in_metres(entries, mid):
    """The resolved conventional cell is stored in the data section in SI
    units (metres), fractional positions inside the cell."""
    children, _ = entries
    rs = children[mid].m_to_dict()["data"]["resolved_structure"]   # as stored (SI)
    np.testing.assert_allclose(np.asarray(rs["lattice_vectors"]),
                               np.eye(3) * A_SI * 1e-10, rtol=1e-6, atol=1e-16)
    frac = np.asarray(rs["scaled_positions"])
    assert frac.shape == (8, 3) and frac.min() >= 0 and frac.max() < 1
    assert rs["labels"] == ["Si"] * 8
    assert rs["space_group_number"] == 227
    assert rs["structure_source"] == ("archive" if mid == "Q" else "matid")
    assert "check_problems" not in rs                    # passed the checks
    section = children[mid].data.resolved_structure
    assert section.lattice_vectors.to("angstrom").magnitude[0, 0] == pytest.approx(
        A_SI, rel=1e-6)


@pytest.mark.parametrize("mid", sorted(MATERIALS))
def test_only_elements_and_one_topology_node_in_results(entries, mid):
    """A MaterialsEntry writes only results.material.elements (periodic-table
    filter) and one topology node (NOMAD's Material card), copied from the
    resolved structure: same cell (metres) and symmetry."""
    children, _ = entries
    results = children[mid].results.m_to_dict()
    assert set(results) == {'material'}
    assert set(results['material']) == {'elements', 'topology'}
    (node,) = results['material']['topology']
    rs = children[mid].m_to_dict()['data']['resolved_structure']
    np.testing.assert_allclose(node['atoms']['lattice_vectors'],
                               rs['lattice_vectors'], rtol=1e-12)
    np.testing.assert_allclose(node['atoms']['positions'], rs['positions'],
                               rtol=1e-12, atol=1e-22)
    assert node['symmetry']['space_group_number'] == rs['space_group_number'] == 227
    assert node['n_atoms'] == 8 and node['chemical_formula_hill'] == 'Si8'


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
