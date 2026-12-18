"""The three pipeline functions (process_materials, compute_neighbours,
build_entries) and the stores between them: JSON shard store, blocked kNN
through the feature store, distributed blocks + merge, compaction, the norm
check, the cost estimate. No network, no dscribe (fake MBTR)."""
import json

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402
from nomad.datamodel import EntryArchive, EntryMetadata  # noqa: E402
from nomad_fakes import FakeCalc, si_diamond_results  # noqa: E402

from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402
from nomad_materials.data_processing.materials_db import pipeline as P  # noqa: E402
from nomad_materials.data_processing.materials_db.entries import (  # noqa: E402
    build_entries,
    write_archives,
)
from nomad_materials.data_processing.materials_db.jsonstore import (  # noqa: E402
    JsonShardStore,
)
from nomad_materials.data_processing.materials_db.knn_cost import (  # noqa: E402
    column_counts,
    estimate,
    measure_rate,
)
from nomad_materials.data_processing.materials_db.layout import (  # noqa: E402
    MaterialsRoot,
    MaterialsSettings,
)
from nomad_materials.data_processing.materials_db.maintenance import (  # noqa: E402
    compact_for_knn,
    compact_stores,
    orphaned_materials,
    prune_materials,
)
from nomad_materials.data_processing.materials_db.neighbours import (  # noqa: E402
    compute_neighbours,
    merge_blocks,
)


@pytest.fixture(autouse=True)
def _no_dscribe(monkeypatch):
    monkeypatch.setattr(M, "dscribe_version", lambda: "test")


# --------------------------------------------------------------------------- #
# JSON shard store
# --------------------------------------------------------------------------- #
def test_json_store_newest_wins_tombstones_and_compaction(tmp_path):
    store = JsonShardStore(tmp_path / "s")
    store.put_many([{"material_id": f"m{i:02d}", "v": 1} for i in range(30)],
                   generation=1, records_per_shard=7)
    with store.writer(generation=2) as w:
        w.add({"material_id": "m03", "v": 2})
        w.delete("m04")
    store.put_many([{"material_id": "m03", "v": 3}], generation=3, tag="other")
    assert store.get_many(["m03", "m04", "m05", "zz"]) == {
        "m03": {"material_id": "m03", "v": 3}, "m05": {"material_id": "m05", "v": 1}}
    assert len(store.shards()) == 5 + 1 + 1
    before = store.latest()
    store.compact(records_per_shard=10)
    assert store.latest() == before and "m04" not in before
    metas = [m for _, m in store.shards()]
    assert len(metas) == 3 and metas[0]["min_key"] == "m00"
    # sorted shards: a lookup reads only the shard whose range holds the key
    assert all(a["max_key"] < b["min_key"] for a, b in zip(metas, metas[1:]))


def test_json_store_ignores_unfinished_shards(tmp_path):
    store = JsonShardStore(tmp_path / "s")
    with pytest.raises(RuntimeError):
        with store.writer() as w:
            w.add({"material_id": "a"})
            raise RuntimeError("worker died")
    (store.shard_dir / "00000000000000000009_x-0000.jsonl").write_text(
        '{"material_id": "b"}\n')                  # data without meta
    assert store.latest() == {}


# --------------------------------------------------------------------------- #
# feature store helpers
# --------------------------------------------------------------------------- #
def _random_store(root, n=60, width=4000, seed=0, flush_every=7):
    """Feature store under ``root`` with n random rows of |x|^2 = 1, written
    by several 'workers' (one shard each per flush)."""
    rng = np.random.default_rng(seed)
    store = MaterialsRoot(root).features(FakeCalc(["Si"]))
    ids = [f"m{i:03d}" for i in range(n)]
    for w in range(3):
        with store.writer(10 + w, f"w{w}", flush_every=flush_every) as wr:
            for m in ids[w::3]:
                cols = np.unique(rng.choice(width, 40, replace=False))
                v = rng.random(len(cols))
                row = sp.csr_matrix((v / np.linalg.norm(v), (np.zeros(len(cols), int),
                                                             cols)), shape=(1, width))
                # FakeCalc has n_features 64: pad to the store width
                wr.add_row(m, row, entry_id=f"e-{m}", elements=["Si"])
    return store, ids


@pytest.fixture
def fake_width(monkeypatch):
    monkeypatch.setattr(FakeCalc, "n_features", 4000)


def _nb(root, settings):
    return MaterialsRoot(root).neighbours(FakeCalc.hash).latest()


@pytest.mark.usefixtures("fake_width")
def test_compute_neighbours_is_the_same_for_every_blocking(tmp_path):
    _random_store(tmp_path / "r")
    runs = []
    for settings in (MaterialsSettings(k=4, knn_threads=1),
                     MaterialsSettings(k=4, knn_block_rows=9, knn_threads=1),
                     MaterialsSettings(k=4, knn_block_rows=1, knn_query_batch=5,
                                       knn_threads=1)):
        rep = compute_neighbours(tmp_path / "r", settings, make_calc=FakeCalc,
                                 log=lambda m: None)
        lists = {m: r["neighbours"] for m, r in _nb(tmp_path / "r", settings).items()}
        runs.append((lists, rep["n_blocks"]))
    assert [n for _, n in runs] == [1, 7, 60]
    assert runs[0][0] == runs[1][0] == runs[2][0]
    assert all(len(v) == 4 for v in runs[0][0].values())


@pytest.mark.usefixtures("fake_width")
def test_memory_budget_sizes_the_blocks(tmp_path):
    store, _ = _random_store(tmp_path / "r")
    rep = compute_neighbours(tmp_path / "r",
                             MaterialsSettings(k=3, knn_max_memory_gb=0.00003,
                                               knn_query_batch=10),
                             make_calc=FakeCalc, log=lambda m: None)
    assert rep["n_blocks"] > 1
    with pytest.raises(ValueError, match="too small"):
        compute_neighbours(tmp_path / "r", MaterialsSettings(knn_max_memory_gb=1e-9),
                           make_calc=FakeCalc, log=lambda m: None)


@pytest.mark.usefixtures("fake_width")
def test_distributed_blocks_and_merge_equal_one_run(tmp_path):
    _random_store(tmp_path / "r")
    one = MaterialsSettings(k=5)
    compute_neighbours(tmp_path / "r", one, make_calc=FakeCalc, log=lambda m: None)
    want = {m: r["neighbours"] for m, r in _nb(tmp_path / "r", one).items()}
    split = MaterialsSettings(k=5, knn_block_rows=25)
    rep = compute_neighbours(tmp_path / "r", split, make_calc=FakeCalc, block=0,
                             partial_dir=tmp_path / "parts", log=lambda m: None)
    for i in range(1, rep["n_blocks"]):          # e.g. separate jobs
        compute_neighbours(tmp_path / "r", split, make_calc=FakeCalc, block=i,
                           partial_dir=tmp_path / "parts", log=lambda m: None)
    merge_blocks(tmp_path / "r", split, tmp_path / "parts", make_calc=FakeCalc)
    got = {m: r["neighbours"] for m, r in _nb(tmp_path / "r", split).items()}
    assert rep["n_blocks"] == 3 and got == want


@pytest.mark.usefixtures("fake_width")
def test_compaction_gives_one_shard_per_block_and_keeps_the_result(tmp_path):
    store, _ = _random_store(tmp_path / "r")
    settings = MaterialsSettings(k=4, knn_block_rows=16)
    compute_neighbours(tmp_path / "r", settings, make_calc=FakeCalc, log=lambda m: None)
    before = {m: r["neighbours"] for m, r in _nb(tmp_path / "r", settings).items()}
    assert len(store._shards()) > 4
    out = compact_for_knn(tmp_path / "r", settings, make_calc=FakeCalc)
    assert out["n_blocks"] == 4 and len(out["shards"]) == 4
    blocks = store.plan_blocks(block_rows=16)
    assert all(len({r.shard for r in b}) == 1 for b in blocks)    # one file per block
    compute_neighbours(tmp_path / "r", settings, make_calc=FakeCalc, log=lambda m: None)
    after = {m: r["neighbours"] for m, r in _nb(tmp_path / "r", settings).items()}
    assert after == before
    shards = compact_stores(tmp_path / "r", settings, make_calc=FakeCalc)
    assert shards["neighbours"] == 1


@pytest.mark.usefixtures("fake_width")
def test_cost_estimate_counts_the_work_exactly(tmp_path):
    store, ids = _random_store(tmp_path / "r", n=30)
    X = store.load_matrix()[0]
    B = (X != 0).astype(np.int64)
    want = int((B @ B.T).sum())                 # sum over pairs of shared columns
    cols, df = column_counts(store)
    assert int((df ** 2).sum()) == want
    est = estimate(store, MaterialsSettings(knn_block_rows=10), labels=False)
    assert est["work_multiply_adds"] == want and est["n_rows"] == 30
    assert est["blocking"]["block_rows"] == [10, 10, 10]
    assert est["top_columns"][0]["df"] == df.max()
    rate = measure_rate(store, MaterialsSettings(k=3), sample=20)
    assert rate["n_sample"] == 20 and rate["rate_per_s"] > 0


# --------------------------------------------------------------------------- #
# the norm check (exactness of the kNN rests on equal norms)
# --------------------------------------------------------------------------- #
def test_rows_with_the_wrong_norm_are_not_stored(tmp_path):
    class Calc(FakeCalc):
        row_sq_norm = 1.0

        def describe(self, entry):
            res = super().describe(entry)
            if entry["entry_id"] == "bad":
                res.row = res.row * 1.1
            return res

    from nomad_materials.data_processing.materials_db.representative import (
        Representative,
    )

    def rep(mid, eid):
        at = bulk("Si", "diamond", a=5.43, cubic=True)
        e = {"entry_id": eid, "symbols": at.get_chemical_symbols(),
             "cell": at.cell.tolist(), "frac": at.get_scaled_positions().tolist(),
             "elements": ["Si"]}
        return Representative(mid, eid, 1, [eid], e)

    store = MaterialsRoot(tmp_path).features(Calc(["Si"]))
    warnings = []
    ok, rejected, _ = P.describe_all({"a": rep("a", "good"), "b": rep("b", "bad")},
                                     Calc(["Si"]), store, log=lambda m: None,
                                     warn=warnings.append)
    assert ok == ["a"] and "|x|^2" in rejected["b"]
    assert set(store.live()) == {"a"}
    assert "b" not in store.state()                 # not cached: retried next run


# --------------------------------------------------------------------------- #
# process_materials -> compute_neighbours -> build_entries
# --------------------------------------------------------------------------- #
LATTICE = {"A": 5.40, "B": 5.42, "C": 5.80}


def _hit(eid, mid):
    at = bulk("Si", "diamond", a=LATTICE[mid], cubic=True)
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid},
                                         "results": si_diamond_results(at, mid)}}


class Client:
    n_requests = 0

    def __init__(self, n_per_material=2):
        self.n = n_per_material
        self.fetched = []

    def iter_index(self, query):
        for mid in query["results.material.material_id"]["any"]:
            for i in range(self.n):
                yield f"{mid}-e{i}", mid

    def fetch_archives(self, ids):
        self.fetched.extend(ids)
        return [_hit(e, e.split("-")[0]) for e in ids]


def test_unchanged_materials_are_not_fetched_again(tmp_path):
    root = MaterialsRoot(tmp_path / "root")
    s = MaterialsSettings(k=2)
    c = Client()
    rep = P.process_materials(c, ["A", "B"], root, s, make_calc=FakeCalc,
                              log=lambda m: None)
    assert rep["n_records_written"] == 2 and len(c.fetched) == 4
    rec = root.records.get("A")
    assert rec["formula"] == "Si8" and rec["symmetry"]["space_group_number"] == 227
    assert rec["representative_structure"]["lattice_vectors"]
    c = Client()
    rep = P.process_materials(c, ["A", "B"], root, s, make_calc=FakeCalc,
                              log=lambda m: None)
    assert c.fetched == [] and rep["n_unchanged"] == 2 and rep["n_mbtr_computed"] == 0
    # one more entry in NOMAD: a different sample -> fetched again
    c = Client(n_per_material=3)
    rep = P.process_materials(c, ["A"], root, s, make_calc=FakeCalc, log=lambda m: None)
    assert sorted(c.fetched) == ["A-e0", "A-e1", "A-e2"] and rep["n_unchanged"] == 0
    # same sample, more entries in NOMAD (max_per_material 2): only n_entries
    c = Client(n_per_material=5)
    s2 = MaterialsSettings(k=2, max_per_material=3)
    P.process_materials(c, ["A"], root, s2, make_calc=FakeCalc, log=lambda m: None)
    c = Client(n_per_material=6)
    P.process_materials(c, ["A"], root, s2, make_calc=FakeCalc, log=lambda m: None)
    assert c.fetched == [] and root.records.get("A")["n_entries"] == 6


def test_three_steps_and_archive_files(tmp_path):
    root = MaterialsRoot(tmp_path / "root")
    s = MaterialsSettings(k=1)
    P.process_materials(Client(), ["A", "B", "C"], root, s, make_calc=FakeCalc,
                        log=lambda m: None)
    nb = compute_neighbours(root, s, make_calc=FakeCalc, log=lambda m: None)
    assert nb["n_pool"] == 3 and nb["n_with_neighbours"] == 3
    archives = {m: EntryArchive(metadata=EntryMetadata(entry_id=f"ME-{m}"))
                for m in ("A", "B", "C", "D")}
    out = build_entries(root, s, archives, entry_ids={m: f"ME-{m}" for m in archives},
                        make_calc=FakeCalc)
    assert out["built"] == ["A", "B", "C"] and out["no_record"] == ["D"]
    a = archives["A"].data
    assert [n["material_id"] for n in a.neighbourhood.nearest_neighbors.rows()] == ["B"]
    assert a.space_group_number == 227 and a.coverage.n_entries == 2
    assert root.entries.get("A")["entry_id"] == "ME-A"
    # rebuilding (e.g. after a new kNN) gives the same entry
    again = {"A": EntryArchive(metadata=EntryMetadata(entry_id="ME-A"))}
    build_entries(root, s, again, entry_ids={"A": "ME-A"}, make_calc=FakeCalc)
    assert again["A"].data.m_to_dict() == a.m_to_dict()
    # *.archive.json for an upload: the data section round-trips
    paths = write_archives({m: archives[m] for m in out["built"]}, tmp_path / "out")
    assert sorted(p.name for p in paths) == [f"{m}.archive.json" for m in "ABC"]
    d = json.loads(paths[0].read_text())["data"]
    assert d["m_def"].endswith("MaterialsEntry") and d["material_id"] == "A"
    back = EntryArchive.m_from_dict({"data": d})
    assert back.data.m_to_dict() == {k: v for k, v in d.items()}
    # for the Action: each file alone in a folder named after the material
    own = write_archives({m: archives[m] for m in out["built"]}, tmp_path / "own",
                         own_folder=True)
    assert [str(p.relative_to(tmp_path / "own")) for p in own] == [
        f"{m}/{m}.archive.json" for m in "ABC"]


# --------------------------------------------------------------------------- #
# pruning materials whose entry is gone
# --------------------------------------------------------------------------- #
@pytest.mark.usefixtures("fake_width")
def test_orphaned_materials_are_pruned_and_lists_naming_them_recomputed(tmp_path):
    root = MaterialsRoot(tmp_path / "r")
    _, ids = _random_store(root.root, n=12)
    settings = MaterialsSettings(k=3, knn_threads=1)
    compute_neighbours(root, settings, make_calc=FakeCalc, log=lambda m: None)
    root.records.put_many({"material_id": m} for m in ids)
    # m000 and m001 lost their entries; m002 has no location yet (kept)
    root.entries.put_many({"material_id": m, "entry_id": f"e-{m}"} for m in ids
                          if m != "m002")
    exists = {f"e-{m}" for m in ids[2:]}

    orphans = orphaned_materials(root, entry_exists=lambda es: exists & set(es))
    assert orphans == {"m000", "m001"}
    named = {m for m, r in _nb(root.root, settings).items()
             if m not in orphans and any(n[0] in orphans for n in r["neighbours"])}
    stale = prune_materials(root, settings, orphans, make_calc=FakeCalc)
    assert stale == named and stale

    for store in (root.records, root.entries, root.neighbours(FakeCalc.hash)):
        assert not orphans & set(store.latest())
    assert not orphans & set(root.features(FakeCalc(["Si"])).live())
    compute_neighbours(root, settings, query_ids=stale, make_calc=FakeCalc,
                       log=lambda m: None)
    for r in _nb(root.root, settings).values():
        assert not orphans & {n[0] for n in r["neighbours"]}


def test_nothing_is_pruned_when_every_entry_exists(tmp_path):
    root = MaterialsRoot(tmp_path / "r")
    root.entries.put_many([{"material_id": "a", "entry_id": "e-a"}])
    assert orphaned_materials(root, entry_exists=set) == set()


@pytest.fixture
def pruned_store(tmp_path, monkeypatch):
    """The stores of an installation and NOMAD's entries: two accounts; m000
    and m001 have no entry left, m002 one of one account, m003 none recorded.
    Returns (root, run): run(*args) calls the command, as configured there."""
    from types import SimpleNamespace

    from nomad_materials.actions.materials import activities as A
    from nomad_materials.data_processing.materials_db import maintenance, neighbours

    root = MaterialsRoot(tmp_path / "stores")
    _, ids = _random_store(root.root, n=12)
    settings = MaterialsSettings(k=3)
    compute_neighbours(root, settings, make_calc=FakeCalc, log=lambda m: None)
    root.records.put_many({"material_id": m} for m in ids)
    for account in ("a", "b"):
        MaterialsRoot(root.root, account).entries.put_many(
            {"material_id": m, "entry_id": f"{account}-{m}"} for m in ids
            if m != "m003")
    there = {f"{a}-{m}" for a in "ab" for m in ids[3:]} | {"b-m002"}
    monkeypatch.setattr(maintenance, "_entries_in_nomad",
                        lambda entry_ids: there & set(entry_ids))
    real = neighbours._calc
    monkeypatch.setattr(neighbours, "_calc", lambda mc, st: real(mc or FakeCalc, st))
    options = SimpleNamespace(cache_dir=str(root.root),
                              model_dump=lambda: {"k": 3, "species": "all"})
    monkeypatch.setattr(A, "load_options", lambda: options)
    return root, lambda *args: maintenance.main(list(args))


def _files(root):
    return {str(p): p.read_bytes() for p in root.root.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("fake_width")
def test_the_prune_command_shows_first_and_removes_when_told(pruned_store, capsys):
    root, run = pruned_store
    before = _files(root)
    run("--prune")                       # the stores of the installation
    out = capsys.readouterr().out
    assert "2 of 11" in out and "m000, m001" in out and "--apply" in out
    assert str(root.root) in out
    assert _files(root) == before

    run(str(root.root), "--prune", "--apply")
    assert "removed" in capsys.readouterr().out
    gone, everything = {"m000", "m001"}, {f"m{i:03d}" for i in range(12)}
    lists = root.neighbours(FakeCalc.hash).latest()
    assert set(root.records.latest()) == set(lists) == everything - gone
    for store in root.all_entries():
        assert not gone & set(store.latest())
    # the lists are those of a complete new build
    found = {m: r["neighbours"] for m, r in lists.items()}
    compute_neighbours(root, MaterialsSettings(k=3), make_calc=FakeCalc,
                       log=lambda m: None)
    assert found == {m: r["neighbours"] for m, r in
                     root.neighbours(FakeCalc.hash).latest().items()}
    run("--prune")
    assert "nothing to remove" in capsys.readouterr().out


def test_the_maintenance_command_refuses_a_folder_without_stores(tmp_path, capsys):
    """NOMAD's default paths are relative: started elsewhere, the command
    would look into an empty folder and report that all is well."""
    from nomad_materials.data_processing.materials_db import maintenance

    for args in ([], ["--prune"]):
        with pytest.raises(SystemExit):
            maintenance.main([str(tmp_path / "elsewhere"), *args])
        assert "no stores" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(SystemExit):
        maintenance.main([str(tmp_path), "--apply"])      # only with --prune


@pytest.mark.slow
def test_the_maintenance_command_finds_the_stores_of_the_installation(tmp_path):
    """In a process of its own, configured by nomad.yaml only: without
    cache_dir the stores are in NOMAD's folder for action artifacts."""
    import os
    import subprocess
    import sys

    (tmp_path / "nomad.yaml").write_text("services: {mode: development}\n")
    (tmp_path / ".volumes/fs/actions/artifacts/materials/stores/records").mkdir(
        parents=True)
    out = subprocess.run(
        [sys.executable, "-m",
         "nomad_materials.data_processing.materials_db.maintenance"],
        cwd=tmp_path, env={**os.environ, "NOMAD_CONFIG": "nomad.yaml"},
        capture_output=True, text=True, timeout=300, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    stores = tmp_path / ".volumes/fs/actions/artifacts/materials/stores"
    assert f"stores: {stores}" in out.stdout and "MBTR store:" in out.stdout


@pytest.mark.parametrize("bad", ["../x", "/abs", "..", "a/b", "m1\n"])
def test_archives_are_only_written_below_their_folder(tmp_path, bad):
    from types import SimpleNamespace

    from nomad_materials.data_processing.materials_db.entries import write_archives

    archive = SimpleNamespace(data=SimpleNamespace(m_to_dict=lambda **kw: {}))
    for own_folder in (True, False):
        with pytest.raises(ValueError, match="not a material id"):
            write_archives({"m1": archive, bad: archive}, tmp_path / "out",
                           own_folder=own_folder)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
