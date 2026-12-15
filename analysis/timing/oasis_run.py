# ruff: noqa: E501, PLR0913, PLR0917, PLR2004
"""
Timings of the materials Action run on the local Oasis's own entries
(source: oasis, every entry per material), compared with the reference run
of plot_timing.py (ad72b841: 1000 Si materials, local copy, <= 20 per
material). Read-only on both run directories.

This run's timing files carry per-material "items" (added for this run):
  timing/compute_chunk-<i>.json   items.query / structures / representative /
                                  symmetry / mbtr (+ matid when MatID ran)
  timing/build_entries_chunk-<i>.json  items.write_entries
so per-material distributions are measured, not inferred from chunk stats.

Writes 08_oasis_run_per_material.png, 09_oasis_vs_reference_costs.png and
summary_oasis_run.txt next to this file.

    venv_nomad_mat/bin/python analysis/timing/oasis_run.py [OASIS_RUN_DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plot_timing as pt  # same folder: palette, helpers, reference run
from matplotlib.patches import Patch
from plot_timing import (
    AQUA,
    BLUE,
    MAGENTA,
    ORANGE,
    OUT,
    TEXT,
    TEXT2,
    YELLOW,
    fmt_s,
    footnote,
    plt,
)

RUNS = pt.REPO.parent / 'nomad-FAIR/.volumes/fs/actions/artifacts/materials/runs'
OASIS_RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else pt.OASIS_RUN
REF_RUN = RUNS / 'ad72b841-3ab1-4535-a067-538b07054bbc'


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def by_material(recs, key='duration_s'):
    out = {}
    for r in recs:
        out[r['material_id']] = out.get(r['material_id'], 0.0) + r[key]
    return out


def reference_costs():
    pt.RUN = REF_RUN
    cfg, res, proc, acts, fetch = pt.load_run()
    steps, info = pt.action_costs(
        res, proc, acts, fetch, pt.fetch_per_material(fetch), cfg
    )
    return {name: per for name, _unit, per, *_ in steps}, info


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_per_material(items, cfg):
    n_mat = cfg['n_material_ids']
    fetch = by_material(items['query'])
    n_used = {r['material_id']: r['n_entries_used'] for r in items['structures']}
    cols = [
        ('fetch\n(apportioned)', fetch, BLUE),
        ('representative', by_material(items['representative']), ORANGE),
        ('symmetry', by_material(items['symmetry']), AQUA),
        ('MBTR\n(representative)', by_material(items['mbtr']), YELLOW),
        ('write\nMaterialsEntry', by_material(items['write_entries']), MAGENTA),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.9), width_ratios=(1.5, 1))
    rng = np.random.default_rng(0)
    for i, (_label, d, color) in enumerate(cols):
        v = np.array(list(d.values()))
        ax.boxplot(
            [v],
            positions=[i],
            widths=0.5,
            showfliers=False,
            medianprops=dict(color=TEXT, linewidth=1.5),
            boxprops=dict(color=color),
            whiskerprops=dict(color=color),
            capprops=dict(color=color),
        )
        ax.scatter(
            i + rng.uniform(-0.2, 0.2, v.size),
            v,
            s=9,
            color=color,
            alpha=0.6,
            lw=0,
            zorder=3,
        )
        ax.text(
            i,
            v.max() * 1.6,
            f'median {fmt_s(float(np.median(v)))}\nmax {fmt_s(float(v.max()))}',
            ha='center',
            va='bottom',
            fontsize=7.8,
            color=TEXT2,
        )
    ax.set_yscale('log')
    ax.set_ylim(top=ax.get_ylim()[1] * 6)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=8.5)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('time per material (s, log scale)')
    ax.set_title(f'Time per material by step ({n_mat} materials, measured per item)')

    # time vs entries used per material
    mids = sorted(n_used)
    x = np.array([n_used[m] for m in mids])
    for label, d, color, marker in (
        ('fetch', fetch, BLUE, 'o'),
        ('representative', cols[1][1], ORANGE, 's'),
    ):
        y = np.array([d[m] for m in mids])
        r = np.corrcoef(x, y)[0, 1]
        bx.scatter(
            x,
            y,
            s=16,
            color=color,
            marker=marker,
            edgecolor='white',
            linewidth=0.6,
            label=f'{label}  (Pearson r = {r:.2f})',
            zorder=3,
        )
    bx.set_xscale('log')
    bx.set_yscale('log')
    bx.set_xlabel('entries used per material (log scale)')
    bx.set_ylabel('time per material (s, log scale)')
    bx.set_title('Scaling with entries per material')
    bx.legend(loc='upper left', fontsize=8)
    footnote(
        fig,
        (
            f'Run {OASIS_RUN.name[:8]}: source oasis (Elasticsearch + upload files of the local Oasis), '
            f'max_per_material {cfg["run"]["max_per_material"]} (every entry), compute on '
            f'{cfg["options"]["compute_processes"]} processes; times are per process. Fetch is one batched '
            'read per chunk, apportioned to materials by their share of entries. No entry needed MatID '
            '(all had a NOMAD conventional cell).'
        ),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / '08_oasis_run_per_material.png')
    plt.close(fig)


ROWS = [  # (label, oasis key, reference key, unit)
    ('fetch', 'fetch entries', 'fetch entries', 'entry'),
    ('MatID (+ worker overhead in ref.)', 'MatID', 'MatID + worker overhead', 'entry'),
    ('representative', 'representative', 'representative', 'material'),
    ('symmetry', 'symmetry', 'symmetry', 'material'),
    ('MBTR', 'MBTR', 'MBTR', 'material'),
    ('worker overhead', 'worker overhead', None, 'material'),
    (
        'build MaterialsEntry',
        'build MaterialsEntry',
        'build MaterialsEntry',
        'material',
    ),
    ('NOMAD processing', 'NOMAD processing', 'NOMAD processing', 'material'),
]


def fig_costs(oc, ref, ref_info):
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    y = np.arange(len(ROWS))[::-1]
    h = 0.36
    handles = []
    for off, src, color, label in (
        (
            h / 2,
            ref,
            BLUE,
            f'reference run {REF_RUN.name[:8]}: {ref_info["n_mat"]} Si materials, '
            f'local copy, <= 20 entries/material',
        ),
        (
            -h / 2,
            oc['costs'],
            ORANGE,
            f'Oasis run {OASIS_RUN.name[:8]}: {oc["n_mat"]} materials, '
            f'source oasis, all entries',
        ),
    ):
        for yi, (_lab, ko, kr, _u) in zip(y, ROWS, strict=True):
            v = (
                src.get(kr if src is ref else ko)
                if (kr if src is ref else ko)
                else None
            )
            if not v:
                ax.text(
                    1.2e-4,
                    yi + off,
                    'n/a' if src is ref else 'none needed',
                    va='center',
                    fontsize=7.5,
                    color=TEXT2,
                )
                continue
            ax.barh(yi + off, v, height=h - 0.04, color=color, edgecolor='white', lw=1)
            ax.text(v * 1.12, yi + off, fmt_s(v), va='center', fontsize=7.8, color=TEXT)
        handles.append(Patch(color=color, label=label))
    ax.set_yticks(y)
    ax.set_yticklabels([f'{lab}\nper {u}' for lab, _, _, u in ROWS], fontsize=8.3)
    ax.set_xscale('log')
    ax.set_xlim(1e-4, 10)
    ax.set_xlabel('seconds per unit, one worker (log scale)')
    ax.grid(axis='y', visible=False)
    ax.set_title('Per-unit costs: Oasis run vs. reference run', pad=34)
    ax.legend(
        handles=handles, loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=8, ncols=1
    )
    footnote(
        fig,
        (
            'Reference: MatID was not timed on its own there; "MatID + worker overhead" is compute '
            'process-seconds minus the timed steps, per entry. Oasis run: worker overhead (start-up, '
            'tail imbalance) measured the same way, per material; it is mostly fixed per chunk, so it '
            'shrinks per material in larger chunks. NOMAD processing: processing.json start/finish '
            '(1 s resolution).'
        ),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / '09_oasis_vs_reference_costs.png')
    plt.close(fig)


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def summary(cfg, res, items, oc, ref, ref_info):
    a = res['activity_seconds']
    L = [
        f'Materials Action on the local Oasis: run {OASIS_RUN.name}',
        '=' * 78,
        f'source {cfg["options"]["source"]}, max_per_material {cfg["run"]["max_per_material"]}, '
        f'chunk_size {cfg["options"]["chunk_size"]}, compute_processes {oc["procs"]}',
        f'{oc["n_mat"]} materials, {oc["n_entries"]:,} entries used '
        f'({oc["n_entries"] / oc["n_mat"]:.1f} per material), {oc["n_matid"]} needed MatID; '
        f'{res["output"]["n_failures"]} failures',
        '',
        'Wall time per activity:',
    ]
    for k, v in a.items():
        L.append(f'  {k:22s} {fmt_s(v):>9s}')
    L.append(f'  {"NOMAD processing":22s} {fmt_s(oc["proc_s"]):>9s}')
    L.append(f'  {"sum":22s} {fmt_s(sum(a.values()) + oc["proc_s"]):>9s}')
    L += ['', 'Per material (s): total / median / p95 / max / slowest material_ids']
    for label, recs in (
        ('fetch (apportioned)', items['query']),
        ('representative', items['representative']),
        ('symmetry', items['symmetry']),
        ('MBTR', items['mbtr']),
        ('write MaterialsEntry', items['write_entries']),
    ):
        d = by_material(recs)
        v = np.array(list(d.values()))
        slow = ', '.join(m for m, _ in sorted(d.items(), key=lambda kv: -kv[1])[:3])
        L.append(
            f'  {label:21s} {v.sum():7.2f} / {np.median(v):.4f} / '
            f'{np.percentile(v, 95):.4f} / {v.max():.3f} / {slow}'
        )
    L += ['', 'Per-unit cost, one worker: Oasis run vs. reference run (ad72b841)']
    for lab, ko, kr, u in ROWS:
        o = oc['costs'].get(ko)
        r = ref.get(kr) if kr else None
        ratio = f'{o / r:5.2f}x' if o and r else '     '
        L.append(
            f'  {lab:34s} per {u:8s} {fmt_s(o) if o else "-":>8s}  vs {fmt_s(r) if r else "-":>8s}  {ratio}'
        )
    L += [
        '',
        'Notes',
        f'  fetch: {fmt_s(oc["costs"]["fetch entries"])}/entry here reads Elasticsearch + upload '
        f'files of the Oasis (RequiredReader, as admin user); the reference read the local copy.',
        '  MatID: not needed by any entry here, so its per-entry cost is not measured in this run;',
        f'    the reference figure ({fmt_s(ref["MatID + worker overhead"])}/entry) also contains worker',
        f'    overhead, which here is {oc["overhead_s"]:.1f} process-seconds in total '
        f'({fmt_s(oc["costs"]["worker overhead"])} per material).',
        '  89 materials is a small sample: per-chunk fixed costs (worker start-up, MBTR setup)',
        '  weigh more than in the 100-per-chunk reference run.',
    ]
    return '\n'.join(L)


def main():
    cfg, res, proc, items = pt.load_oasis_run(OASIS_RUN)
    oc = pt.oasis_costs(cfg, res, proc, items)
    ref, ref_info = reference_costs()
    fig_per_material(items, cfg)
    fig_costs(oc, ref, ref_info)
    txt = summary(cfg, res, items, oc, ref, ref_info)
    print(txt)
    (OUT / 'summary_oasis_run.txt').write_text(txt + '\n')


if __name__ == '__main__':
    main()
