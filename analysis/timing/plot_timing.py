# ruff: noqa: E501, PLR2004, PLR0913, PLR0917, PLW3301
"""
Timing plots for one run of the materials action (read-only).

Sources (nothing is written there):
  RUN/timing/<activity>[-<chunk>].json  per activity call: "seconds" (wall time
        of the call) and "summary" (PipelineTimer.summary_fields: stage times,
        per-material/per-structure statistics count/median/min/max + 3 slowest)
  RUN/fetch/<chunk>/fetch.json   "calls": [entry_ids, seconds, n_requests, kind]
        per archive read; "sample": entry ids used per material;
        "totals": all entries NOMAD has for the material
  RUN/result.json, RUN/processing.json, RUN/config.json
  DOWNLOAD_LOG  the download of the local copy from the central NOMAD API
        (the only network fetch measured: the run itself read local files)

Per-material times are only recorded for the fetch (apportioned: each read's
time split by the material's share of its entry ids). Representative and MBTR
only have per-chunk statistics; build_entries and compute only chunk totals.

    venv_nomad_mat/bin/python analysis/timing/plot_timing.py [RUN_DIR]
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else (
        REPO.parent / 'nomad-FAIR/.volumes/fs/actions/artifacts/materials/runs/'
        'ad72b841-3ab1-4535-a067-538b07054bbc'
    )
)
# the Action run on the local Oasis's own entries (source oasis, all entries,
# per-material items): its per-unit costs replace the reference run's in the
# Action extrapolation (fig 07) wherever it measured them (apply_oasis_costs)
OASIS_RUN = RUN.parent / '08fd2c3a-a2f3-48d1-a80b-9d64f082f592'
DOWNLOAD_LOG = REPO / 'local_data/si1k_topology.download.log'
OUT = HERE

# extrapolation target and assumption (see extrapolate())
N_TARGET = 4_000_000
PARALLEL_WORKERS = 64

# Action-only extrapolation to central NOMAD (see action_costs(), fig 07)
#   entry    = one NOMAD calculation entry (one archive)
#   material = one material_id -> exactly one MaterialsEntry
NOMAD_ENTRIES = 20_000_000  # fig 06 only; fig 07 uses nomad_population()
NOMAD_MATERIALS = 4_000_000
CAP = 20  # fig 06 (the Si run used <= 20 per material); the Action uses ALL entries
# representative selection (pdist + DBSCAN over the entries of one material,
# O(n^2), subsampled above 5000) timed against n: bench_representative.py
REP_BENCH = HERE / 'representative_bench.json'
LARGE = 600  # entries: "large" materials, reported separately
# entries per material on NOMAD (bulk): the metadata scan of
# dev_phd/Nomad_MID_analysis/plot_material_id_stats.py stopped part-way
# ("done": false). It paged in entry_id order, so it saw every entry whose
# id sorts before SCAN_PAGE_AFTER: a random ~45 % of the entries, whatever
# their material. Observed counts per material are therefore binomially
# thinned true counts; nomad_population() undoes the thinning (EM).
SCAN_CHECKPOINT = REPO / 'dev_phd/Nomad_MID_analysis/material_id_stats_checkpoint.json'
SCAN_PAGE_AFTER = 'S8gMJtCBLMSBqb1gfxJN836FVGfI'
SCAN_HIST = (
    HERE / 'entries_per_material_partial_scan.csv'
)  # n_entries_seen, n_materials
POP_FIT = HERE / 'entries_per_material_fit.csv'  # n_entries, expected n_materials
WORKERS = (1, 4, 32)  # linear speed-up assumed for every step but fetch
# kNN calibration: the earlier benchmark on 715k NOMAD materials (real MBTR
# rows, f32, 1 thread, 'reference' queries: per-query time against overlap)
# and the element-overlap histogram of all bulk systems on NOMAD
NN_SEARCH = REPO / 'dev_phd/NN_search'
KNN_BENCH = (
    NN_SEARCH / '715k_runs/runs/overlap_d0-10-n200-s0p08_a0-180-n90-s2_sc0p7-0p5_nsp118'
    '/benchmark/knn_sampled/results.jsonl'
)
KNN_OVERLAP_HIST = NN_SEARCH / 'bulk_overlap_cap1.csv'

# reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = (
    '#257de0',
    '#f47230',
    '#00b894',
    '#f2a600',
    '#ee7fac',
)
TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'
plt.rcParams.update(
    {
        'figure.dpi': 130,
        'savefig.dpi': 150,
        'font.size': 9.5,
        'text.color': TEXT,
        'axes.labelcolor': TEXT,
        'axes.edgecolor': '#bbbbbb',
        'xtick.color': TEXT2,
        'ytick.color': TEXT2,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'legend.frameon': False,
    }
)


def rj(p):
    return json.loads(Path(p).read_text())


def fmt_s(s):
    if s is None:
        return 'n/a'
    if s < 1:
        return f'{s * 1000:.0f} ms'
    if s < 120:
        return f'{s:.1f} s'
    if s < 7200:
        return f'{s / 60:.1f} min'
    if s < 2 * 86400:
        return f'{s / 3600:.1f} h'
    return f'{s / 86400:.1f} d'


def footnote(fig, text, y=0.01):
    fig.text(
        0.01, y, text, fontsize=7.8, color=TEXT2, ha='left', va='bottom', wrap=True
    )


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load_run():
    cfg, res, proc = (
        rj(RUN / 'config.json'),
        rj(RUN / 'result.json'),
        rj(RUN / 'processing.json'),
    )
    n_chunks = cfg['n_chunks']
    acts = []  # (name, chunk, seconds, end_epoch, summary)
    for p in sorted((RUN / 'timing').glob('*.json')):
        m = re.match(r'(.+?)(?:-(\d+))?$', p.stem)
        d = rj(p)
        acts.append(
            (
                m.group(1),
                None if m.group(2) is None else int(m.group(2)),
                d['seconds'],
                p.stat().st_mtime,
                d['summary'],
            )
        )
    fetch = [rj(RUN / f'fetch/{i}/fetch.json') for i in range(n_chunks)]
    return cfg, res, proc, acts, fetch


def fetch_per_material(fetch):
    """Apportioned fetch seconds per material, as pipeline._record_query_timings
    does: index time by share of index hits, each read by share of its ids."""
    rows = {}
    for chunk, d in enumerate(fetch):
        mid_of = {e: m for m, es in d['sample'].items() for e in es}
        t = defaultdict(float)
        for ids, sec, _n, _kind in d['calls']:
            if not ids:
                continue
            for e in ids:
                if e in mid_of:
                    t[mid_of[e]] += sec / len(ids)
        n_tot = sum(d['totals'].values()) or 1
        for m in d['material_ids']:
            t[m] += d['index_s'] * d['totals'].get(m, 0) / n_tot
            n_read = sum(e not in d['not_fetched'] for e in d['sample'].get(m, []))
            rows[m] = dict(
                chunk=chunk,
                seconds=t[m],
                n_sampled=n_read,
                n_total=d['totals'].get(m, 0),
            )
    return rows


def parse_download_log():
    txt = DOWNLOAD_LOG.read_text()
    idx = re.search(
        r'index: (\d+) entries for (\d+)/\d+ material_ids.*\(([\d.]+) s\)', txt
    )
    prog = [
        (int(a), float(t))
        for a, t in re.findall(
            r'^\s+(\d+)/\d+ fetched, [\d.]+ MB \(([\d.]+) s\)', txt, re.M
        )
    ]
    waits_min = [int(w) for w in re.findall(r'waiting (\d+) min', txt)]
    mb = float(re.findall(r'fetched, ([\d.]+) MB', txt)[-1])
    return dict(
        index_entries=int(idx.group(1)),
        index_materials=int(idx.group(2)),
        index_s=float(idx.group(3)),
        progress=prog,
        n_archives=prog[-1][0],
        fetch_s=prog[-1][1],
        wait_s=60.0 * sum(waits_min),
        n_waits=len(waits_min),
        mb=mb,
    )


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_step_totals(res, proc, dl, n_mat):
    a = res['activity_seconds']
    proc_s = _iso(proc['finished']) - _iso(proc['started'])
    rows = [
        ('Download from central NOMAD API (2026-12-04)', None),
        ('index query (entry ids of 1000 materials)', dl['index_s']),
        (f'archive download ({dl["n_archives"]:,} archives)', dl['fetch_s']),
        ('  of which waiting on rate limits (HTTP 429)', dl['wait_s']),
        (f'Materials action run (2026-12-08, {n_mat} materials, 4 workers)', None),
        ('prepare_run', a['prepare_run']),
        ('fetch_chunk (read local copy)', a['fetch_chunk']),
        ('compute_chunk (MatID, representative, symmetry, MBTR)', a['compute_chunk']),
        ('compute_neighbors (kNN)', a['compute_neighbors']),
        ('build_entries_chunk (write MaterialsEntry files)', a['build_entries_chunk']),
        ('NOMAD upload processing (1000 entries)', proc_s),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        if v is None:
            continue
        color = BLUE if 'of which' not in lab else '#a9c9ef'
        ax.barh(yi, v, height=0.62, color=color)
        ax.text(v * 1.12, yi, fmt_s(v), va='center', fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _ in rows])
    for tick, (_, v) in zip(ax.get_yticklabels(), rows):
        if v is None:
            tick.set_fontweight('bold')
            tick.set_color(TEXT)
    ax.set_xscale('log')
    ax.set_xlim(0.05, 2e5)
    ax.set_xlabel('wall time (s, log scale)')
    ax.grid(axis='y', visible=False)
    ax.set_title('Total wall time per step')
    footnote(
        fig,
        'Activity totals are the sum of all chunk calls; fetch and compute chunks overlapped '
        "(see timeline), so the run's own wall time is shorter than their sum. "
        'The action run read a local copy; the network cost is the separate download above.',
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / '01_step_totals.png')
    plt.close(fig)


def _iso(s):
    from datetime import datetime, timezone

    return (
        datetime.strptime(s, '%Y-%m-%dT%H:%M:%SZ')
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def fig_timeline(acts, proc):
    order = [
        'prepare_run',
        'fetch_chunk',
        'compute_chunk',
        'compute_neighbors',
        'build_entries_chunk',
        'NOMAD processing',
    ]
    colors = dict(zip(order, [TEXT2, BLUE, ORANGE, AQUA, MAGENTA, YELLOW]))
    t0 = min(end - s for _, _, s, end, _ in acts)
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    for name, chunk, s, end, _ in acts:
        yi = len(order) - 1 - order.index(name)
        ax.barh(
            yi,
            s / 60,
            left=(end - s - t0) / 60,
            height=0.6,
            color=colors[name],
            edgecolor='white',
            linewidth=1,
        )
    ps, pf = _iso(proc['started']), _iso(proc['finished'])  # epoch, like mtimes
    ax.barh(
        0,
        (pf - ps) / 60,
        left=(ps - t0) / 60,
        height=0.6,
        color=colors['NOMAD processing'],
    )
    for name, chunk, s, end, _ in acts:
        if name in ('prepare_run', 'compute_neighbors'):
            yi = len(order) - 1 - order.index(name)
            ax.plot((end - t0) / 60, yi, 'o', ms=6, color=colors[name], mec='white')
            ax.text(
                (end - t0) / 60 + 0.08,
                yi,
                fmt_s(s),
                va='center',
                fontsize=8,
                color=TEXT,
            )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1])
    ax.set_xlabel('minutes since the run started')
    ax.grid(axis='y', visible=False)
    end_all = max((pf - t0) / 60, max((e - t0) / 60 for *_, e, _ in acts))
    ax.set_title(f'Run timeline: {end_all:.1f} min from start to processed upload')
    footnote(
        fig,
        'Each bar is one activity call (one chunk of 100 materials). End = write time of its '
        'timing file, start = end − recorded seconds. Fetching chunk i+1 overlaps computing chunk i.',
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / '02_run_timeline.png')
    plt.close(fig)


def fig_distributions(acts, fetch_rows):
    comp = sorted([a for a in acts if a[0] == 'compute_chunk'], key=lambda a: a[1])
    build = sorted(
        [a for a in acts if a[0] == 'build_entries_chunk'], key=lambda a: a[1]
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    # 0: fetch, full per-material distribution
    f = np.array([r['seconds'] for r in fetch_rows.values()])
    ax.boxplot(
        [f],
        positions=[0],
        widths=0.5,
        showfliers=False,
        medianprops=dict(color=TEXT, linewidth=1.5),
        boxprops=dict(color=BLUE),
        whiskerprops=dict(color=BLUE),
        capprops=dict(color=BLUE),
    )
    rng = np.random.default_rng(0)
    ax.scatter(rng.uniform(-0.2, 0.2, f.size), f, s=4, color=BLUE, alpha=0.35, lw=0)
    # 1, 2: per-chunk min / median / max (the only per-item data recorded)
    for pos, key, sub, color in (
        (1, 'representative', 'per_material', ORANGE),
        (2, 'mbtr', 'per_structure', AQUA),
    ):
        for i, (*_, summ) in enumerate(comp):
            st = summ[key][sub]
            x = pos - 0.27 + 0.06 * i
            ax.vlines(x, st['min_s'], st['max_s'], color=color, lw=2)
            ax.plot(x, st['median_s'], 'o', ms=5, color=TEXT, mec='white', mew=1)
    # 3, 4: chunk wall time / 100 = mean per material
    for pos, rows, color in ((3, comp, YELLOW), (4, build, MAGENTA)):
        v = [s / 100 for _, _, s, _, _ in rows]
        ax.scatter(
            pos + rng.uniform(-0.15, 0.15, len(v)),
            v,
            s=36,
            color=color,
            edgecolor='white',
            linewidth=1,
            zorder=3,
        )
    ax.set_yscale('log')
    ax.set_xticks(range(5))
    ax.set_xticklabels(
        [
            'fetch (local read)\nper material,\napportioned, n=1000',
            'representative\nper material:\nmin–max, ● median\n(one line per chunk)',
            'MBTR\nper structure:\nmin–max, ● median\n(one line per chunk)',
            'compute_chunk\nwall / 100\n(one dot per chunk)',
            'build_entries\nwall / 100\n(one dot per chunk)',
        ],
        fontsize=8.3,
    )
    ax.set_ylabel('time per material (s, log scale)')
    ax.grid(axis='x', visible=False)
    ax.set_title('Time per material by step')
    footnote(
        fig,
        'The run kept per-material times only for fetch. Representative and MBTR stored only '
        'min/median/max per chunk of 100; compute and build only chunk totals. MBTR times are '
        'per worker process (4 in parallel).',
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / '03_time_per_material.png')
    plt.close(fig)


def fig_scaling(acts, fetch_rows, fetch):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    n = np.array([r['n_sampled'] for r in fetch_rows.values()])
    t = np.array([r['seconds'] for r in fetch_rows.values()])
    a1.scatter(n, t, s=10, color=BLUE, alpha=0.5, lw=0)
    a1.set_yscale('log')
    a1.set_xlabel('entries read for the material (local copy holds ≤ 20)')
    a1.set_ylabel('fetch time per material (s, apportioned, log)')
    a1.set_title('Fetch vs. entries per material')
    comp = {a[1]: a for a in acts if a[0] == 'compute_chunk'}
    xs, ys = [], []
    for i, d in enumerate(fetch):
        xs.append(sum(r['n_sampled'] for r in fetch_rows.values() if r['chunk'] == i))
        ys.append(comp[i][2])
    a2.scatter(xs, ys, s=40, color=ORANGE, edgecolor='white', lw=1, zorder=3)
    r = np.corrcoef(xs, ys)[0, 1]
    a2.text(
        0.02,
        0.96,
        f'Pearson r = {r:.2f}',
        transform=a2.transAxes,
        color=TEXT2,
        fontsize=8.5,
        va='top',
    )
    a2.set_xlabel('entries read in the chunk (100 materials)')
    a2.set_ylabel('compute_chunk wall time (s)')
    a2.set_title('Compute vs. entries per chunk (n=10)')
    footnote(
        fig,
        'Left: one dot per material; times are shares of batched reads (apportioned), so '
        'they partly track the entry count by construction. Right: per-material compute '
        'times were not recorded, only chunk totals; the entry spread between chunks is small.',
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / '04_scaling_with_entries.png')
    plt.close(fig)


def fig_download(dl):
    x = np.array([0] + [s for _, s in dl['progress']]) / 3600
    y = np.array([0] + [n for n, _ in dl['progress']])
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.plot(x, y, color=BLUE, lw=2)
    eff = dl['n_archives'] / dl['fetch_s']
    net = dl['n_archives'] / (dl['fetch_s'] - dl['wait_s'])
    ax.set_xlabel('hours since the download started')
    ax.set_ylabel('archives downloaded')
    ax.set_title(
        f'Archive download from the NOMAD API: {eff:.2f} archives/s overall, '
        f'{net:.2f}/s excluding rate-limit waits'
    )
    footnote(
        fig,
        f'From {DOWNLOAD_LOG.name}: {dl["n_waits"]} HTTP-429 waits totalling '
        f'{dl["wait_s"] / 3600:.1f} h (flat stretches). Batches of 50 archives, one '
        f'client, {dl["mb"]:.0f} MB in total. Index query: {dl["index_s"]:.0f} s for '
        f'{dl["index_entries"]:,} entry ids.',
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / '05_api_download.png')
    plt.close(fig)


# --------------------------------------------------------------------------- #
# extrapolation (rough)
# --------------------------------------------------------------------------- #
def extrapolate(res, proc, dl, acts, fetch, n_mat, cfg):
    a = res['activity_seconds']
    procs = cfg['options']['compute_processes']
    entries_per_mat = dl['n_archives'] / dl['index_materials']
    eff_rate = dl['n_archives'] / dl['fetch_s']
    net_rate = dl['n_archives'] / (dl['fetch_s'] - dl['wait_s'])
    proc_s = _iso(proc['finished']) - _iso(proc['started'])
    kb = knn_benchmark()
    N = N_TARGET
    f = N / n_mat
    # (step, serial/as measured, parallel, note)
    steps = [
        (
            'index query (API)',
            dl['index_s'] / dl['index_materials'] * N,
            None,
            'serial; linear in materials',
        ),
        (
            'archive download (API)',
            N * entries_per_mat / eff_rate,
            N * entries_per_mat / net_rate,
            f'serial; {entries_per_mat:.1f} entries/material (cap 20, this Si set); '
            f'left {eff_rate:.2f}/s with 429 waits, right {net_rate:.2f}/s without',
        ),
        (
            'compute (MatID, rep., symmetry, MBTR)',
            a['compute_chunk'] * f,
            a['compute_chunk'] * f * procs / PARALLEL_WORKERS,
            f'measured with {procs} processes; linear in materials',
        ),
        (
            'build MaterialsEntry',
            a['build_entries_chunk'] * f,
            a['build_entries_chunk'] * f / PARALLEL_WORKERS,
            'linear',
        ),
        (
            'NOMAD processing',
            proc_s * f,
            proc_s * f / PARALLEL_WORKERS * 1,
            'laptop Oasis; linear; parallel = 64 workers',
        ),
        (
            'kNN (calibrated, 715k benchmark)',
            kb['total_s'],
            kb['total_s'] / PARALLEL_WORKERS,
            f'1 thread; sum of query time at own element overlap over {kb["n_systems"]:,} systems',
        ),
    ]
    return steps, dict(
        entries_per_mat=entries_per_mat, eff_rate=eff_rate, net_rate=net_rate
    )


def fig_extrapolation(steps, info):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(steps))[::-1]
    h = 0.36
    for yi, (lab, ser, par, _note) in zip(y, steps):
        ax.barh(yi + h / 2, ser / 86400, height=h, color=BLUE)
        ax.text(ser / 86400 * 1.15, yi + h / 2, fmt_s(ser), va='center', fontsize=8)
        if par is not None:
            ax.barh(yi - h / 2, par / 86400, height=h, color=ORANGE)
            ax.text(par / 86400 * 1.15, yi - h / 2, fmt_s(par), va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in steps])
    ax.set_xscale('log')
    ax.set_xlim(1e-3, 3e4)
    ax.set_xlabel(
        f'estimated wall time for {N_TARGET / 1e6:.0f} M materials (days, log scale)'
    )
    ax.grid(axis='y', visible=False)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(
                color=BLUE,
                label='as measured (download: with rate-limit waits; compute: 4 processes); kNN: 1 thread',
            ),
            Patch(
                color=ORANGE,
                label=f'download without rate-limit waits; others on {PARALLEL_WORKERS} workers',
            ),
        ],
        loc='lower left',
        bbox_to_anchor=(0, 1.0),
        ncol=1,
        fontsize=8,
    )
    ax.set_title(
        pad=40,
        label=f'ROUGH ESTIMATE incl. API download (dev workaround): {N_TARGET / 1e6:.0f} M materials',
    )
    footnote(
        fig,
        'Linear scaling from 1000 Si-containing materials (kNN: from the 715k benchmark). Fetch stays serial on one '
        f'client. Entries per material = {info["entries_per_mat"]:.1f} (≤20 sampled, this set); '
        'NOMAD-wide the mean is likely lower, and fetch time scales linearly with it. kNN is '
        'calibrated on the earlier 715k benchmark (see 07).',
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / '06_extrapolation_incl_api_download.png')
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Action-only extrapolation to central NOMAD
# --------------------------------------------------------------------------- #
def knn_work(cfg):
    """W = sum_c df_c^2 of the run's MBTR pool (knn_cost.py, read-only): the
    multiply-adds of the sparse all-vs-all kNN; df_c = materials with a value
    in column c."""
    from nomad_materials.data_processing.materials_db import knn_cost

    h = rj(RUN / 'compute/0.json')['descriptor_hash']
    store = knn_cost.open_store(RUN.parents[1] / f'stores/mbtr-{h}')
    _, df = knn_cost.column_counts(store)
    return float((df.astype(np.float64) ** 2).sum()), len(store.live())


def action_costs(res, proc, acts, fetch, fetch_rows, cfg):
    """Per-unit costs of the Action steps from the 1000-material run, in
    1-worker seconds, and what each one scales with."""
    a = res['activity_seconds']
    n_mat = cfg['n_material_ids']
    procs = cfg['options']['compute_processes']
    n_entries = sum(r['n_sampled'] for r in fetch_rows.values())  # entries read
    n_matid = sum(
        len((RUN / f'fetch/{i}/matid_structures.jsonl').read_text().splitlines())
        for i in range(len(fetch))
    )
    comp = [x for x in acts if x[0] == 'compute_chunk']
    knn_summary = [x for x in acts if x[0] == 'compute_neighbors'][0][4]

    def worker_total(key, sub):
        return sum(
            c[4][key][sub]['total_s'] + c[4][key][sub].get('warmup_s', 0) for c in comp
        )

    mbtr = worker_total('mbtr', 'per_structure')
    rep = worker_total('representative', 'per_material')
    sym = sum(c[4]['between_stages']['records']['symmetry_cpu_s'] for c in comp)
    n_mbtr = sum(c[4]['mbtr']['n_computed'] for c in comp)
    # compute ran on `procs` processes: process-seconds = procs x chunk wall
    # (assumes the processes were busy the whole chunk, so 4 workers gives
    # back the measured wall time); what MBTR, representative and symmetry do
    # not account for is MatID + worker start-up + tail imbalance
    compute_1w = procs * a['compute_chunk']
    rest = compute_1w - mbtr - rep - sym
    proc_s = _iso(proc['finished']) - _iso(proc['started'])
    W, n_pool = knn_work(cfg)
    kq = knn_summary['knn']
    knn_rate = W / (kq['knn_s'] * kq['n_threads_effective'])  # multiply-adds/s/thread

    # (step, unit, seconds per unit at 1 worker, parallel, basis, evidence)
    steps = [
        (
            'fetch entries',
            'entry',
            a['fetch_chunk'] / n_entries,
            False,
            f'chunk totals: {a["fetch_chunk"]:.1f} s / {n_entries:,} entries read',
            'reads one archive per entry (fetch.json "calls" list entry ids); '
            'per-material index lookup is ~0.002 s per chunk',
        ),
        (
            'MatID + worker overhead',
            'entry',
            rest / n_entries,
            True,
            f'{procs} x compute wall - (MBTR + representative + symmetry) = {rest:.0f} '
            f'process-s / {n_entries:,} entries',
            f'MatID runs per ENTRY without a NOMAD conventional cell ({n_matid:,} of '
            f'{n_entries:,} = {n_matid / n_entries:.0%}); not timed separately, mixed '
            'with worker start-up and tail imbalance (those scale per chunk = per material)',
        ),
        (
            'representative',
            'material',
            rep / n_mat,
            True,
            'per-material timer, chunk sums (no per-material list kept)',
            'one DBSCAN/medoid per material over <= 20 entries (pdist of cell '
            'parameters: tiny); timer item per material',
        ),
        (
            'symmetry',
            'material',
            sym / n_mat,
            True,
            'chunk sums of symmetry_cpu_s',
            'make_record() on the representative only',
        ),
        (
            'MBTR',
            'material',
            mbtr / n_mat,
            True,
            f'per-structure timer, chunk sums ({n_mbtr} computed)',
            'ONLY the representative: compute_material() calls calc.describe(r.entry) '
            f'once per material; {n_mbtr} rows computed for {n_mat} materials',
        ),
        (
            'build MaterialsEntry',
            'material',
            a['build_entries_chunk'] / n_mat,
            True,
            'chunk totals; ran in 1 process (chunks one after another)',
            'one MaterialsEntry per material (n_entries=100 per chunk)',
        ),
        (
            'NOMAD processing',
            'material',
            proc_s / n_mat,
            True,
            f'processing.json start/finish: {proc_s:.0f} s / {n_mat} MaterialsEntries',
            'one entry processed per material; Oasis started with "appworker --dev" '
            '= one internal worker',
        ),
    ]
    info = dict(
        n_entries=n_entries,
        n_mat=n_mat,
        si_mean=n_entries / n_mat,
        n_matid=n_matid,
        # upper bound per MatID call: all of the lump (incl. overhead) on MatID
        matid_call_max_s=rest / n_matid,
        W=W,
        n_pool=n_pool,
        knn_rate=knn_rate,
        knn_s=kq['knn_s'],
        knn_threads=kq['n_threads_effective'],
        procs=procs,
    )
    return steps, info


def load_oasis_run(run):
    """config, result, processing and the per-item timings of a run whose
    timing files carry "items" (per material)."""
    cfg, res, proc = (
        rj(run / f) for f in ('config.json', 'result.json', 'processing.json')
    )
    items = {}
    for p in sorted((run / 'timing').glob('*.json')):
        for stage, recs in (rj(p).get('items') or {}).items():
            items.setdefault(stage, []).extend(recs)
    if 'mbtr' not in items:
        sys.exit(f'{run}: no per-item timings (run older than the items change)')
    return cfg, res, proc, items


def oasis_costs(cfg, res, proc, items):
    """Per-unit costs (1-worker seconds) measured in an Oasis run, keyed by
    the step names of action_costs where they mean the same."""
    a = res['activity_seconds']
    n_mat = cfg['n_material_ids']
    s = items['structures']
    n_entries = sum(r['n_entries_used'] for r in s)
    n_matid = sum(r['n_matid'] for r in s)
    matid_s = sum(r['duration_s'] for r in items.get('matid', []))
    procs = cfg['options']['compute_processes']
    tot = {
        k: sum(r['duration_s'] for r in items[k])
        for k in ('structures', 'representative', 'symmetry', 'mbtr')
    }
    overhead = procs * a['compute_chunk'] - sum(tot.values())
    proc_s = _iso(proc['finished']) - _iso(proc['started'])
    return dict(
        n_mat=n_mat,
        n_entries=n_entries,
        n_matid=n_matid,
        procs=procs,
        overhead_s=overhead,
        proc_s=proc_s,
        tot=tot,
        costs={
            'fetch entries': a['fetch_chunk'] / n_entries,
            'MatID': matid_s / n_matid if n_matid else None,
            'structures (no MatID)': (tot['structures'] - matid_s) / n_entries,
            'representative': tot['representative'] / n_mat,
            'symmetry': tot['symmetry'] / n_mat,
            'MBTR': tot['mbtr'] / n_mat,
            'worker overhead': overhead / n_mat,
            'build MaterialsEntry': a['build_entries_chunk'] / n_mat,
            'NOMAD processing': proc_s / n_mat,
        },
    )


# steps of the extrapolation that take the Oasis run's cost; 'MatID + worker
# overhead' keeps the reference value: no entry of the Oasis run needed MatID,
# and its overhead is already inside the reference lump (taking both would
# count it twice)
OASIS_STEPS = (
    'fetch entries',
    'representative',
    'symmetry',
    'MBTR',
    'build MaterialsEntry',
    'NOMAD processing',
)


def apply_oasis_costs(steps, run=OASIS_RUN):
    """The reference steps with the Oasis run's per-unit costs swapped in
    (OASIS_STEPS); returns (steps, oasis info incl. the reference costs)."""
    oc = oasis_costs(*load_oasis_run(run))
    oc['run'] = run.name
    oc['ref_costs'] = {name: c for name, _u, c, *_ in steps}
    out = []
    for name, unit, ref_c, parallel, ref_basis, evidence in steps:
        if name in OASIS_STEPS:
            c = oc['costs'][name]
            basis = (
                f'Oasis run {run.name[:8]} ({oc["n_mat"]} materials, '
                f'{oc["n_entries"]:,} entries, source oasis); reference '
                f'{fmt_s(ref_c)}'
            )
        else:
            c = ref_c
            basis = f'reference run (Oasis run needed no MatID); {ref_basis}'
        out.append((name, unit, c, parallel, basis, evidence))
    return out, oc


def knn_benchmark():
    """kNN time on NOMAD from the 715k benchmark, by the method of
    dev_phd/NN_search/knn_reference_extrapolation.py (reference_extrapolation.png
    next to KNN_BENCH): per-search cost from the 'reference' records (f32,
    1 thread) with sparse_dot_topn's fixed per-call cost removed,
    c = batch - (single - batch) / (B - 1), as inside a real run (many queries
    per call); log-log interpolation inside the measured overlaps, beyond them
    a power law with the slope fitted on the last 3 points, and a band with
    slope 1.0 .. 1.5. Total = sum over the bulk systems of c(own element
    overlap), from the overlap histogram (bin centres, empty bins dropped)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'knn_reference_extrapolation', NN_SEARCH / 'knn_reference_extrapolation.py'
    )
    kre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kre)

    recs = [
        json.loads(line) for line in KNN_BENCH.read_text().splitlines() if line.strip()
    ]
    by_n = {}
    for r in recs:
        if r['kind'] == 'reference' and r['precision'] == 'f32' and r['threads'] == 1:
            by_n[r['N']] = r  # later lines win, as in the script
    pts = [by_n[n] for n in sorted(by_n)]
    x = np.array([r['overlap']['mean'] for r in pts], float)
    B = np.array([r.get('batch_copies', 1) for r in pts], float)
    batch = np.array([r['per_query_s'] for r in pts])
    single = np.array([r['single']['median'] for r in pts])
    cost = np.where(B > 1, batch - (single - batch) / np.maximum(B - 1, 1), batch)
    slope = float(np.polyfit(np.log(x[-3:]), np.log(cost[-3:]), 1)[0])

    h = np.genfromtxt(KNN_OVERLAP_HIST, delimiter=',', names=True)
    hx = (h['bin_left'] + h['bin_right']) / 2
    hw = h['n_systems'].astype(float)
    hx, hw = hx[hw > 0], hw[hw > 0]
    totals = {
        name: float((kre.model(x, cost, sl)(hx) * hw).sum())
        for name, sl in (('mid', slope), ('lo', 1.0), ('hi', 1.5))
    }
    beyond = hx > x.max()
    t_mid = kre.model(x, cost, slope)(hx) * hw
    scaling = [r for r in recs if r['kind'] == 'thread_scaling']
    # all 1000 queries against a 1000-material pool: same size as the Action run
    small = {
        r['threads']: r['measured_s']
        for r in recs
        if r['kind'] == 'full_check' and r['N'] == 1000 and r['precision'] == 'f32'
    }
    ref_rate = {
        int(r['N']): r['work_per_query'] / r['per_query_s']
        for r in recs
        if r['kind'] == 'reference' and r['threads'] == 1
    }
    return dict(
        small_pool_s=small,
        ref_rate=ref_rate,
        total_s=totals['mid'],
        band_s=(totals['lo'], totals['hi']),
        n_systems=int(hw.sum()),
        max_overlap=float(hx.max()),
        largest_calibrated=float(x.max()),
        end_slope=slope,
        share_beyond=(hw[beyond].sum() / hw.sum(), t_mid[beyond].sum() / t_mid.sum()),
        mean_search_s=totals['mid'] / hw.sum(),
        thread_scaling={r['threads']: r['per_query_s'] for r in scaling},
        rate_1t=statistics.median(
            r['work_per_query_mean'] / r['per_query_s']
            for r in recs
            if r['kind'] == 'by_overlap' and r['threads'] == 1
        ),
    )


def mbtr_settings_check(info):
    """MBTR settings of the Action store vs. the 715k benchmark rows, and the
    non-zeros per row of materials present in both (read-only)."""
    from nomad_materials.data_processing.materials_db import knn_cost

    bench = KNN_BENCH.parents[2]
    meta = np.load(bench / 'mbtr_metadata.npz', allow_pickle=True)
    b_cfg = json.loads(str(meta['mbtr_config']))
    nnz_b = np.diff(np.load(bench / 'mbtr_features/indptr.npy'))
    h = rj(RUN / 'compute/0.json')['descriptor_hash']
    store_dir = RUN.parents[1] / f'stores/mbtr-{h}'
    a_cfg = rj(store_dir / 'store.json')['mbtr_config']
    st = knn_cost.open_store(store_dir)
    live = st.live()
    ids = list(live)
    nnz_a = dict(zip(ids, st.row_nnz([live[i] for i in ids])))
    pos = defaultdict(list)
    for i, m in enumerate(meta['material_ids']):
        pos[m].append(i)
    r = [nnz_a[m] / np.median(nnz_b[pos[m]]) for m in ids if m in pos]
    return dict(
        bench_k3_threshold=b_cfg['weighting']['k3']['threshold'],
        action_k3_threshold=a_cfg['weighting']['k3']['threshold'],
        same_grid=b_cfg['grid'] == a_cfg['grid'],
        n_common=len(r),
        ratio_median=float(np.median(r)),
        ratio_p10=float(np.percentile(r, 10)),
        ratio_p90=float(np.percentile(r, 90)),
    )


def _id_fraction(page_after):
    """Share of the entry_id space that sorts before page_after (ids are
    random URL-safe base64; Elasticsearch sorts them by byte value)."""
    alpha = sorted('-_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
    f, w = 0.0, 1.0
    for ch in page_after:
        w /= len(alpha)
        f += alpha.index(ch) * w
    return f


def nomad_population():
    """Bulk materials on NOMAD and their entries, from the partial scan:
    true entries per material n with observed k ~ Binomial(n, p), p = share
    of entry ids scanned; the distribution of n (and the number of materials
    never seen, k = 0) by EM. The fit is cached in POP_FIT."""
    from collections import Counter

    p = _id_fraction(SCAN_PAGE_AFTER)
    if not SCAN_HIST.exists():
        seen = rj(SCAN_CHECKPOINT)['entries_per_mid']
        hist = Counter(seen.values())
        SCAN_HIST.write_text(
            'n_entries_seen,n_materials\n'
            + ''.join(f'{k},{hist[k]}\n' for k in sorted(hist))
        )
    k, h = np.loadtxt(SCAN_HIST, delimiter=',', skiprows=1, unpack=True)
    if not POP_FIT.exists():
        from scipy.stats import binom

        n = np.arange(1, int(k.max() / p * 1.3) + 1)
        lik = binom.pmf(np.concatenate([[0], k])[None, :], n[:, None], p)
        pi = np.full(n.size, 1.0 / n.size)
        for _ in range(3000):
            pk = pi @ lik
            m0 = h.sum() * pk[0] / (1 - pk[0])  # materials not seen at all
            new = (pi[:, None] * lik / pk * np.concatenate([[m0], h])).sum(1)
            new /= new.sum()
            done = np.abs(new - pi).max() < 1e-12
            pi = new
            if done:
                break
        n_mat = h.sum() + m0
        POP_FIT.write_text(
            'n_entries,n_materials\n'
            + ''.join(
                f'{a},{b:.4f}\n' for a, b in zip(n, pi * n_mat, strict=True) if b > 1e-4
            )
        )
    n, m = np.loadtxt(POP_FIT, delimiter=',', skiprows=1, unpack=True)
    c = np.cumsum(m) / m.sum()
    return dict(
        p=p,
        scan_materials=h.sum(),
        scan_entries=(k * h).sum(),
        scan_single=h[k == 1].sum() / h.sum(),
        materials=m.sum(),
        entries_all=(n * m).sum(),
        entries_cap=(np.minimum(n, CAP) * m).sum(),
        e_all=(n * m).sum() / m.sum(),
        e_cap=(np.minimum(n, CAP) * m).sum() / m.sum(),
        single=m[n == 1].sum() / m.sum(),
        quantiles={q: int(n[np.searchsorted(c, q)]) for q in (0.5, 0.9, 0.99)},
        tail=_tail(k, h, p),
    )


def _tail(k, h, p):
    """Large materials from the scan itself: a material with n >= 100
    entries is seen (P(k=0) = (1-p)^n ~ 0) and k/p estimates n to a few %;
    the EM fit smears this far tail. Plus the representative selection time
    of every material with n > 100 from REP_BENCH (log-log interpolation; n
    above 5000 is subsampled to 5000)."""
    bench = {int(a): b for a, b in rj(REP_BENCH).items()}
    bn = np.array(sorted(bench))
    bt = np.array([bench[x] for x in bn])
    n = k / p
    big = n > 100

    def t_rep(x):
        return np.exp(np.interp(np.log(np.minimum(x, 5000)), np.log(bn), np.log(bt)))

    return dict(
        rows={
            t: (h[n > t].sum(), (n[n > t] * h[n > t]).sum())
            for t in (100, 300, LARGE, 1000, 2000, 5000)
        },
        largest=float(n.max()),
        rep_s=float((t_rep(n[big]) * h[big]).sum()),
        rep_largest_s=float(t_rep(n.max())),
        n_big=float(h[big].sum()),
    )


def scenarios(info):
    """(lo, marker, hi) entries per material: every entry is used (no cap),
    so all three are the NOMAD mean."""
    e = info['pop']['e_all']
    return e, e, e


def action_extrapolation(steps, info):
    """Seconds per (step, entries per material, workers) at NOMAD scale."""
    out = {}
    for name, unit, c, parallel, *_ in steps:
        for e in scenarios(info):
            n_mat = info['pop']['materials']
            n = n_mat * e if unit == 'entry' else n_mat
            extra = info['pop']['tail']['rep_s'] if name == 'representative' else 0.0
            for w in WORKERS:
                out[name, e, w] = (c * n + extra) / (w if parallel else 1)
    # kNN: calibrated on 715k NOMAD materials (1 thread); w workers = w
    # single-thread processes on disjoint query sets (threads within one
    # process scale poorly, see thread_scaling)
    kb = info['knn']
    for e in scenarios(info):
        for w in WORKERS:
            out['kNN (calibrated)', e, w] = kb['total_s'] / w
    return out


STACK = [  # (label, steps summed, colour) for the totals
    ('fetch (serial)', ('fetch entries',), TEXT2),
    (
        'compute',
        ('MatID + worker overhead', 'representative', 'symmetry', 'MBTR'),
        ORANGE,
    ),
    ('build MaterialsEntry', ('build MaterialsEntry',), AQUA),
    ('NOMAD processing', ('NOMAD processing',), YELLOW),
    ('kNN (calibrated)', ('kNN (calibrated)',), MAGENTA),
]


def action_total(ex, e, w):
    return sum(ex[s, e, w] for _, group, _ in STACK for s in group)


def fig_action_extrapolation(steps, info, ex):
    from matplotlib.patches import Patch

    shades = {1: '#9cc3f0', 4: BLUE, 32: '#0f4c94'}
    rows = [s[0] for s in steps] + ['kNN (calibrated)']
    serial = {s[0] for s in steps if not s[3]}
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(11, 11), gridspec_kw=dict(height_ratios=[2.6, 1])
    )
    lo, si, hi = scenarios(info)
    pop = info['pop']
    h = 0.26
    for r, name in enumerate(rows):
        y0 = len(rows) - 1 - r
        ws = (1,) if name in serial else WORKERS
        for j, w in enumerate(ws):
            y = y0 + (0 if len(ws) == 1 else (1 - j) * h)
            col = TEXT2 if name in serial else shades[w]
            a_, b_ = ex[name, lo, w] / 86400, ex[name, hi, w] / 86400
            ax.barh(y, a_ - 3e-3, height=h * 0.9, color=col, left=3e-3)
            if b_ > a_ * 1.001:
                ax.barh(
                    y,
                    b_ - a_,
                    left=a_,
                    height=h * 0.9,
                    color='white',
                    edgecolor=col,
                    hatch='////',
                    linewidth=0.8,
                )
            ax.text(
                b_ * 1.15,
                y,
                fmt_s(b_ * 86400)
                if b_ <= a_ * 1.001
                else f'{fmt_s(a_ * 86400)} – {fmt_s(b_ * 86400)}',
                va='center',
                fontsize=7.6,
            )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(
        [
            (f'{n} (serial)' if n in serial else n)
            + (
                '\n∝ entries'
                if n in {s[0] for s in steps if s[1] == 'entry'}
                else '\n∝ materials'
                if n in {s[0] for s in steps}
                else '\n∝ Σ own overlap'
            )
            for n in rows
        ][::-1],
        fontsize=8.5,
    )
    ax.set_xscale('log')
    ax.set_xlim(3e-3, 1.5e2)
    ax.set_xlabel('estimated wall time on central NOMAD (days, log scale)')
    ax.grid(axis='y', visible=False)
    ax.legend(
        handles=[Patch(color=TEXT2, label='1 process (fetch stays serial)')]
        + [
            Patch(
                color=shades[w],
                label=f'{w} worker{"s" if w > 1 else ""}'
                + (' (as measured for compute)' if w == 4 else ''),
            )
            for w in WORKERS
        ],
        loc='lower left',
        bbox_to_anchor=(0, 1.0),
        ncol=3,
        fontsize=8,
    )
    ax.set_title(
        f'ROUGH ESTIMATE: materials Action on central NOMAD '
        f'\n({pop["materials"] / 1e6:.2f} M bulk materials, all {pop["entries_all"] / 1e6:.1f} M entries, '
        f'no cap), per step',
        pad=48,
    )

    # totals: stacked, fetch serial + the rest on w workers
    bars = [(w, lo) for w in WORKERS]
    for i, (w, e) in enumerate(bars):
        y = len(bars) - 1 - i
        left = 0.0
        for lab, group, col in STACK:
            v = sum(ex[s, e, w] for s in group) / 86400
            ax2.barh(
                y, v, left=left, height=0.62, color=col, edgecolor='white', linewidth=1
            )
            left += v
        ax2.text(
            left + 0.4,
            y,
            fmt_s(left * 86400),
            va='center',
            fontsize=8,
        )
    ax2.set_yticks(range(len(bars)))
    ax2.set_yticklabels(
        [f'{w} worker{"s" if w > 1 else ""}' for w, e in bars][::-1],
        fontsize=8.5,
    )
    ax2.set_xlabel('estimated wall time of the whole Action (days)')
    ax2.set_xlim(0, max(action_total(ex, e, w) for w, e in bars) / 86400 * 1.25)
    ax2.grid(axis='y', visible=False)
    ax2.legend(
        handles=[Patch(color=c, label=lab) for lab, _, c in STACK],
        loc='lower right',
        fontsize=8,
        ncol=1,
    )
    ax2.set_title('Whole Action: serial fetch + the other steps on 1, 4 or 32 workers')
    footnote(
        fig,
        f'Per-unit costs from the Action run on the local Oasis ({info["oasis"]["run"][:8]}: {info["oasis"]["n_mat"]} materials, '
        f"{info['oasis']['n_entries']:,} entries read from the Oasis's own index and files, as the Action reads on NOMAD), "
        f'except MatID + worker overhead (none needed there): from the 1000-material Si run. '
        f'Linear speed-up with workers assumed for every step except fetch. Entry-scaled steps: '
        f'all entries of every material (no cap). Entries per material: '
        f'the partial metadata scan of NOMAD bulk entries ({pop["scan_entries"] / 1e6:.2f} M entries = '
        f'{pop["p"]:.1%} of entry ids, {pop["scan_materials"] / 1e6:.2f} M materials seen) unthinned by EM: '
        f'{pop["materials"] / 1e6:.2f} M materials (kNN overlap file: {info["knn"]["n_systems"] / 1e6:.2f} M), '
        f'median {pop["quantiles"][0.5]}, p90 {pop["quantiles"][0.9]}, p99 {pop["quantiles"][0.99]} entries per material; '
        f'{pop["tail"]["rows"][LARGE][0]:.0f} materials have > {LARGE} entries ({pop["tail"]["rows"][LARGE][1] / 1e6:.2f} M entries), '
        f'the largest ~{pop["tail"]["largest"]:,.0f}; their representative selection (O(n²)) is added from a benchmark. '
        f'kNN: exact sparse dot products, only materials sharing MBTR columns (elements) are compared; '
        f'calibrated as in knn_reference_extrapolation.py (715k benchmark, f32, 1 thread, per-call cost removed): sum over '
        f'{info["knn"]["n_systems"] / 1e6:.2f} M bulk systems of the search time at their own element overlap = '
        f'{fmt_s(info["knn"]["total_s"])} (band {info["knn"]["band_s"][0] / 3600:.0f}–{info["knn"]["band_s"][1] / 3600:.0f} h, end slope 1.0–1.5); '
        f'w workers = w single-thread processes; benchmark k3 threshold 1e-3 vs 1e-4 in the Action: kNN likely ~30 % low. '
        f'Totals add the steps (fetch and compute can overlap). Fetch and NOMAD processing measured on a laptop '
        f'Oasis (no other load, one internal worker). Not included: the API download used to '
        f'build the local copy (dev workaround, see 05 and 06).',
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / '07_extrapolation_action.png')
    plt.close(fig)


def action_summary(steps, info, ex):
    lines = []
    p = lines.append
    lo, si, hi = scenarios(info)
    pop = info['pop']
    p('')
    p('=' * 100)
    p(
        f'ACTION ONLY, ROUGH ESTIMATE for central NOMAD: {pop["materials"]:,.0f} bulk materials, '
        f'{pop["entries_all"]:,.0f} entries, all used (no cap) (07_extrapolation_action.png)'
    )
    p('=' * 100)
    p(
        'Terms: entry = one NOMAD calculation entry (archive); material = one material_id = one '
        'MaterialsEntry; every entry of a material is used (no cap).'
    )
    p(
        f'Entries per material on NOMAD: metadata scan of bulk entries '
        f'(dev_phd/Nomad_MID_analysis, stopped at {pop["p"]:.1%} of the entry ids: '
        f'{pop["scan_entries"]:,.0f} entries, {pop["scan_materials"]:,.0f} materials seen, '
        f'{pop["scan_single"]:.0%} of them once). Each entry was seen with probability '
        f'{pop["p"]:.3f} whatever its material, so the seen counts are binomially thinned; EM '
        f'gives {pop["materials"]:,.0f} materials (kNN overlap file: {info["knn"]["n_systems"]:,}), '
        f'{pop["e_all"]:.2f} entries per material (median {pop["quantiles"][0.5]}, p90 '
        f'{pop["quantiles"][0.9]}, p99 {pop["quantiles"][0.99]}; {pop["single"]:.0%} with one).'
    )
    tl = pop['tail']
    p(
        'Large materials (from the scan, n = seen / p: a material with >= 100 entries is always '
        'seen; the EM fit smears this tail):'
    )
    for t, (nm, ne) in tl['rows'].items():
        p(
            f'  > {t:>5,} entries: {nm:>6,.0f} materials, {ne / 1e6:.3f} M entries '
            f'({ne / pop["entries_all"]:.1%} of all)'
        )
    p(
        f'  largest ~{tl["largest"]:,.0f} entries. Representative selection is O(n^2) per material '
        f'(bench_representative.py): {fmt_s(tl["rep_largest_s"])} for the largest, '
        f'{fmt_s(tl["rep_s"])} in total for the {tl["n_big"]:,.0f} materials with > 100 entries '
        '(added to the representative step). Everything else scales linearly with entries.'
    )
    p(
        f'Si run: {info["n_mat"]} materials, {info["n_entries"]:,} entries read '
        f'({info["si_mean"]:.2f} per material), {info["n_matid"]:,} MatID calls.'
    )
    oc = info['oasis']
    p(
        f'Per-unit costs: Oasis run {oc["run"]} ({oc["n_mat"]} materials, {oc["n_entries"]:,} entries, '
        f'source oasis, {oc["n_matid"]} MatID) for {", ".join(OASIS_STEPS)}; '
        'MatID + worker overhead from the Si run.'
    )
    p('')
    p('Per-unit cost (1 worker) and what it scales with:')
    for name, unit, c, parallel, basis, evidence in steps:
        p(
            f'  {name:<26}{c * 1000:>7.2f} ms per {unit:<9}{"parallel" if parallel else "SERIAL":<9} {basis}'
        )
        p(f'  {"":<26}{"":>10}     why: {evidence}')
    kb = info['knn']
    ts = kb['thread_scaling']
    p(
        f'  {"kNN":<26}{fmt_s(kb["total_s"])} = {kb["total_s"] / 3600:.0f} h at 1 thread for '
        f'{kb["n_systems"]:,} bulk systems (band {kb["band_s"][0] / 3600:.0f}–{kb["band_s"][1] / 3600:.0f} h; '
        f'mean {fmt_s(kb["mean_search_s"])} per search; largest overlap {kb["max_overlap"]:,.0f}, '
        f'measured up to {kb["largest_calibrated"]:,.0f}, fitted end slope {kb["end_slope"]:.2f}; '
        f'{kb["share_beyond"][0]:.0%} of systems lie beyond, {kb["share_beyond"][1]:.0%} of the time)'
    )
    p(
        f'  {"":<26}method of dev_phd/NN_search/knn_reference_extrapolation.py: per-search cost '
        'inside a run = batch time minus the fixed per-call cost of sparse_dot_topn; the earlier '
        'estimate (runtime_estimate.png, 274.9 h) used the batch time with the call cost and a '
        'two-point end slope.'
    )
    p(
        f'  {"":<26}why: exact, brute-force sparse top-n dot products (sparse_dot_topn), no tree/ANN; '
        'only materials sharing a non-zero MBTR column (= elements) are candidates, so a query costs '
        "~its own element overlap. Calibration: 715k-benchmark 'reference' queries (real NOMAD MBTR, "
        f'f32, 1 thread; {kb["rate_1t"]:.3g} multiply-adds/s); overlap histogram {KNN_OVERLAP_HIST.name}.'
    )
    p(
        f'  {"":<26}threads in ONE process scale poorly: per query '
        + ', '.join(f'{t} thr {fmt_s(v)}' for t, v in sorted(ts.items()))
        + '; so workers = single-thread processes.'
    )
    sp, rr = kb['small_pool_s'], kb['ref_rate']
    p(
        f'  {"":<26}cross-check with this Action run: kNN of {info["n_pool"]} materials took '
        f'{info["knn_s"]:.3f} s on {info["knn_threads"]} threads; the benchmark, same pool size '
        '(1000 queries vs 1000), took '
        + ', '.join(f'{v:.3f} s on {t} thr' for t, v in sorted(sp.items()))
        + ': consistent.'
    )
    p(
        f'  {"":<26}why the run alone cannot be extrapolated: at 1000 materials the time is fixed '
        f'cost, not work (the Si queries do {info["W"] / info["n_pool"] / 35700:.0f}x the work per '
        'query of the benchmark sample and take as long). Single-thread rate grows with the pool: '
        + ', '.join(
            f'{n:,}: {v:.2g}'
            for n, v in sorted(rr.items())
            if n in (1000, 10000, 100000, 714524)
        )
        + ' multiply-adds/s. The earlier estimate took 0.327 s x 14 threads at 1000 materials '
        f'({info["knn_rate"]:.3g}/s per thread, the small-pool rate) and scaled it as N^2: ~10x too slow.'
    )
    p('')
    hdr = f'  {"step":<28}' + ''.join(f'{f"{w} worker(s)":>30}' for w in WORKERS)
    p(f'Extrapolated wall time, all entries ({lo:.2f} per material on average):')
    p(hdr)
    for name in [s[0] for s in steps] + ['kNN (calibrated)']:
        cells = []
        for w in WORKERS:
            a_, b_ = ex[name, lo, w], ex[name, hi, w]
            cells.append(
                fmt_s(a_)
                if abs(b_ - a_) < 1e-9 * max(b_, 1)
                else f'{fmt_s(a_)}–{fmt_s(b_)}'
            )
        p(f'  {name:<28}' + ''.join(f'{c:>30}' for c in cells))
    p('')
    p(
        'Whole Action (serial fetch + other steps on w workers, kNN calibrated; steps added):'
    )
    for w in WORKERS:
        t_hi = action_total(ex, hi, w)
        big = max(
            ((n, ex[n, hi, w]) for n in [s[0] for s in steps] + ['kNN (calibrated)']),
            key=lambda x: x[1],
        )
        p(
            f'  {w:>2} worker(s): {fmt_s(t_hi)}   largest step: {big[0]} '
            f'({fmt_s(big[1])})'
        )
    p('')
    p('Caveats:')
    for c in (
        f'Fetch ({fmt_s(oc["costs"]["fetch entries"])}/entry) was measured on a laptop Oasis '
        f'reading its own index and upload files ({oc["n_entries"]:,} entries, no other load); '
        'NOMAD storage under user load may be slower. The Si run read a local copy: '
        f'{fmt_s(oc["ref_costs"]["fetch entries"])}/entry.',
        'NOMAD processing was measured on a laptop Oasis with one internal worker; central NOMAD '
        'runs on different hardware with many workers.',
        f'The Oasis run is small ({oc["n_mat"]} materials, one chunk); its symmetry mean is driven '
        'by a few slow materials (1.2–1.7 s each, median ~9 ms).',
        'Linear speed-up is assumed; compute process-seconds = 4 x wall assumes the 4 processes '
        'were always busy.',
        'MatID + overhead is one lump, scaled per entry: MatID scales with entries, start-up and '
        f'tail imbalance with chunks (Si run: 18.3 entries per material, NOMAD: {pop["e_all"]:.1f}).',
        f'The largest material (~{pop["tail"]["largest"]:,.0f} entries) runs in ONE compute process with a '
        f'per-material timeout of 600 s (material_timeout_s): at the mean MatID + overhead cost '
        f'({fmt_s(dict((s[0], s[2]) for s in steps)["MatID + worker overhead"])}/entry) that is '
        f'{fmt_s(pop["tail"]["largest"] * dict((s[0], s[2]) for s in steps)["MatID + worker overhead"])}; '
        f'if all its entries need MatID (<= {fmt_s(info["matid_call_max_s"])} per call in the Si run) up to '
        f'{fmt_s(pop["tail"]["largest"] * info["matid_call_max_s"])}: it may hit the timeout, and it '
        'keeps its chunk open meanwhile. Fetching it reads '
        f'{pop["tail"]["largest"]:,.0f} archives ({fmt_s(pop["tail"]["largest"] * dict((s[0], s[2]) for s in steps)["fetch entries"])}).',
        'Entries per material: the scan stopped at a random share of the entry ids; the EM '
        'fit assumes nothing else about the distribution; the far tail is taken from the scan '
        'directly (n = seen / p).',
        'The MatID share (17 % of entries here) and atoms per structure (MBTR cost grows with them) '
        'may differ NOMAD-wide; the Si set is not a random sample.',
        'kNN: calibrated on the 715k benchmark; overlaps above the largest measured one '
        '(715k, up to 1.5M) are extrapolated with the fitted end slope (band: slope 1.0–1.5). '
        'The index build per subset (up to ~1 min at 1.5M) is not included. Running w single-thread '
        'processes needs the index in memory per process (or blocks); linear speed-up is '
        'not measured.',
        f'kNN: the benchmark rows used a k3 threshold of {info["mbtr_cmp"]["bench_k3_threshold"]:g}, '
        f'the Action uses {info["mbtr_cmp"]["action_k3_threshold"]:g} (longer k3 cutoff): on the '
        f'{info["mbtr_cmp"]["n_common"]} materials in both sets the Action rows have '
        f'{info["mbtr_cmp"]["ratio_median"]:.2f}x the non-zeros (median; p10 '
        f'{info["mbtr_cmp"]["ratio_p10"]:.2f}, p90 {info["mbtr_cmp"]["ratio_p90"]:.2f}). The kNN work '
        f'grows roughly with its square, so the calibrated kNN is likely ~'
        f'{(info["mbtr_cmp"]["ratio_median"] ** 2 - 1) * 100:.0f} % low (not corrected).',
        'Not included: the API download that built the local copy (dev workaround; 05, 06).',
    ):
        p(f'  - {c}')
    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# summary table
# --------------------------------------------------------------------------- #
def summary(res, proc, acts, fetch_rows, steps, info, cfg):
    lines = []
    p = lines.append
    a = res['activity_seconds']
    p(
        f'Run {RUN.name}: {cfg["n_material_ids"]} material_ids, {cfg["n_chunks"]} chunks, '
        f'{cfg["options"]["compute_processes"]} compute processes, source={cfg["options"]["source"]}'
    )
    p('')
    hdr = f'{"step":<28}{"total":>10}{"median":>11}{"p95":>11}{"max":>11}  basis / slowest material_ids'
    p(hdr)
    p('-' * len(hdr))
    f = sorted(fetch_rows.items(), key=lambda kv: -kv[1]['seconds'])
    fv = np.array([r['seconds'] for _, r in f])
    p(
        f'{"fetch_chunk (local read)":<28}{fmt_s(a["fetch_chunk"]):>10}{fmt_s(np.median(fv)):>11}'
        f'{fmt_s(np.percentile(fv, 95)):>11}{fmt_s(fv.max()):>11}  per material (apportioned); '
        + ', '.join(
            f'{m} ({fmt_s(r["seconds"])}, {r["n_sampled"]} entries)' for m, r in f[:3]
        )
    )
    comp = [x for x in acts if x[0] == 'compute_chunk']
    for key, sub, lab in (
        ('representative', 'per_material', 'representative'),
        ('mbtr', 'per_structure', 'MBTR (worker time)'),
    ):
        sts = [c[4][key][sub] for c in comp]
        tot = sum(s['total_s'] + s.get('warmup_s', 0) for s in sts)
        slow = sorted(
            (x for s in sts for x in s.get('slowest', [])),
            key=lambda x: -x['duration_s'],
        )[:3]
        p(
            f'{lab:<28}{fmt_s(tot):>10}{fmt_s(statistics.median(s["median_s"] for s in sts)):>11}'
            f'{"n/a":>11}{fmt_s(max(s["max_s"] for s in sts)):>11}  median of chunk medians; '
            + (
                ', '.join(
                    f'{x["material_id"]} ({fmt_s(x["duration_s"])})' for x in slow
                )
                or 'slowest ids not recorded'
            )
        )
    sym = sum(c[4]['between_stages']['records']['symmetry_cpu_s'] for c in comp)
    p(
        f'{"symmetry (CPU time)":<28}{fmt_s(sym):>10}{"n/a":>11}{"n/a":>11}{"n/a":>11}  chunk sums only'
    )
    for name, lab in (
        ('compute_chunk', 'compute_chunk (wall)'),
        ('build_entries_chunk', 'build_entries (wall)'),
    ):
        v = [x[2] / 100 for x in acts if x[0] == name]
        p(
            f'{lab:<28}{fmt_s(a[name]):>10}{fmt_s(statistics.median(v)):>11}{"n/a":>11}'
            f'{fmt_s(max(v)):>11}  chunk wall / 100 (mean per material); per-material not recorded'
        )
    p(
        f'{"compute_neighbors (kNN)":<28}{fmt_s(a["compute_neighbors"]):>10}{"":>33}  one call, all 1000'
    )
    proc_s = _iso(proc['finished']) - _iso(proc['started'])
    p(
        f'{"NOMAD upload processing":<28}{fmt_s(proc_s):>10}{fmt_s(proc_s / 1000):>11}{"n/a":>11}'
        f'{"n/a":>11}  start/finish only; mean per entry'
    )
    p('')
    p(
        f'ROUGH ESTIMATE for {N_TARGET:,} materials (assumptions in 06_extrapolation_incl_api_download.png):'
    )
    for lab, ser, par, note in steps:
        p(
            f'  {lab:<38}{fmt_s(ser):>10}'
            + (f'  / {fmt_s(par):>9}' if par else ' ' * 13)
            + f'   {note}'
        )
    return '\n'.join(lines)


def main():
    cfg, res, proc, acts, fetch = load_run()
    dl = parse_download_log()
    n_mat = cfg['n_material_ids']
    fetch_rows = fetch_per_material(fetch)
    fig_step_totals(res, proc, dl, n_mat)
    fig_timeline(acts, proc)
    fig_distributions(acts, fetch_rows)
    fig_scaling(acts, fetch_rows, fetch)
    fig_download(dl)
    steps, info = extrapolate(res, proc, dl, acts, fetch, n_mat, cfg)
    fig_extrapolation(steps, info)
    txt = summary(res, proc, acts, fetch_rows, steps, info, cfg)
    a_steps, a_info = action_costs(res, proc, acts, fetch, fetch_rows, cfg)
    a_steps, a_info['oasis'] = apply_oasis_costs(a_steps)
    a_info['pop'] = nomad_population()
    a_info['knn'] = knn_benchmark()
    a_info['mbtr_cmp'] = mbtr_settings_check(a_info)
    ex = action_extrapolation(a_steps, a_info)
    fig_action_extrapolation(a_steps, a_info, ex)
    txt += '\n' + action_summary(a_steps, a_info, ex)
    print(txt)
    (OUT / 'summary.txt').write_text(txt + '\n')


if __name__ == '__main__':
    main()
