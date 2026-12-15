# ruff: noqa: E501, PLR2004
"""
Timing report of one materials Action run (upload-group layout: one NOMAD
upload per group, processing/<g>.json per group), saved in a folder of its
own so later runs can be compared with it:

    analysis/timing/runs/<run_id[:8]>/
      01_timeline.png          activity calls and the NOMAD processing of
                               every upload group, on one time axis
      02_step_totals.png       wall time per step
      03_nomad_per_entry.png   what NOMAD spent per entry (its own logged
                               steps + the rest after the RFC 3161 timestamp)
      summary.json / .txt      the numbers behind the figures

Read-only: the run directory, MongoDB (entry and upload records) and the
stored archives (processing logs, sizes). Run from nomad-FAIR (its
nomad.yaml) with the plugin venv, isolated:

    cd nomad-FAIR && ../nomad-materials/venv_nomad_mat/bin/python -I \\
        ../nomad-materials/analysis/timing/run_report.py <RUN_DIR>
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))       # -I leaves the script's folder out

import numpy as np  # noqa: E402
import plot_timing as pt  # noqa: E402  palette, helpers
from plot_timing import (  # noqa: E402
    AQUA,
    BLUE,
    MAGENTA,
    ORANGE,
    TEXT,
    TEXT2,
    YELLOW,
    fmt_s,
    footnote,
    plt,
)

ORDER = ['prepare_run', 'fetch_chunk', 'compute_chunk', 'compute_neighbors',
         'compute_graph_stats', 'build_entries_chunk']
COLORS = dict(zip(ORDER, [TEXT2, BLUE, ORANGE, AQUA, AQUA, MAGENTA]))
NOMAD = YELLOW


def rj(p):
    return json.loads(Path(p).read_text())


def iso(s: str) -> float:
    """'2026-12-15T20:42:21Z' or with fraction '...21.421000Z' -> epoch."""
    from datetime import datetime, timezone

    fmt = '%Y-%m-%dT%H:%M:%S.%fZ' if '.' in s else '%Y-%m-%dT%H:%M:%SZ'
    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load(run: Path) -> dict:
    cfg, res = rj(run / 'config.json'), rj(run / 'result.json')
    proc = rj(run / 'processing.json')
    acts = []                       # (name, chunk, seconds, end_epoch, items)
    for p in sorted((run / 'timing').glob('*.json')):
        name, _, chunk = p.stem.rpartition('-')
        if not chunk.isdigit():
            name, chunk = p.stem, None
        d = rj(p)
        acts.append((name, None if chunk is None else int(chunk), d['seconds'],
                     p.stat().st_mtime, d.get('items') or {}))
    groups = {}
    for g, info in rj(run / 'groups.json').items():
        st_ = rj(run / 'processing' / f'{g}.json')
        groups[int(g)] = {**info, **{k: v for k, v in st_.items()
                                     if k not in ('files', 'deleted')}}
    return dict(cfg=cfg, res=res, proc=proc, acts=acts, groups=groups)


def nomad_entries(upload_ids: list[str]) -> dict:
    """Per entry: NOMAD's logged step times (from the stored archive's
    processing logs), time from the timestamp to done (MongoDB), archive
    size and number of search quantities. Read-only."""
    import warnings

    warnings.filterwarnings('ignore')
    from datetime import timezone

    import pymongo
    from nomad import config
    from nomad.archive import read_archive, to_json

    db = pymongo.MongoClient(config.mongo.host, config.mongo.port)[config.mongo.db_name]
    staging = Path(config.fs.staging)
    rows = []
    for uid in upload_ids:
        for e in db.entry.find({'upload_id': uid}):
            (path,) = (staging / uid[:2] / uid / 'archive').glob(f"{e['_id']}*.msg")
            with read_archive(str(path)) as a:
                d = to_json(a[e['_id']])
            steps = {}
            for log in d.get('processing_logs') or []:
                if 'exec_time' in log:
                    key = log.get('normalizer') or log['event']
                    steps[key] = steps.get(key, 0.0) + float(log['exec_time'])
            meta = d.get('metadata') or {}
            rows.append(dict(
                upload_id=uid, mainfile=e['mainfile'],
                complete_epoch=e['complete_time'].replace(
                    tzinfo=timezone.utc).timestamp(),
                start_epoch=e['last_processing_time'].replace(
                    tzinfo=timezone.utc).timestamp(),
                after_timestamp_s=(e['complete_time'] - e['last_processing_time']).total_seconds(),
                steps=steps, archive_bytes=len(json.dumps(d)),
                n_search_quantities=len(meta.get('search_quantities') or []),
                search_quantities_bytes=len(json.dumps(meta.get('search_quantities') or [])),
                n_files=len(meta.get('files') or []),
                n_warnings=len(e.get('warnings') or [])))
    return rows


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_timeline(r, out: Path, tag: str):
    acts, groups, proc = r['acts'], r['groups'], r['proc']
    t0 = min(end - s for _, _, s, end, _ in acts)
    labels = [n for n in ORDER if any(a[0] == n for a in acts)]
    glabels = [f'NOMAD group {g} ({v["n_files"]} sent)' for g, v in sorted(groups.items())]
    rows = labels + glabels
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.8))
    y = {lab: len(rows) - 1 - i for i, lab in enumerate(rows)}
    short = []
    for name, _chunk, s, end, _ in acts:
        left, width = (end - s - t0), s
        ax.barh(y[name], width, left=left, height=0.6, color=COLORS[name],
                edgecolor='white', linewidth=1)
        short.append((name, s, end))
    for name in labels:          # one label per row: its total
        tot = sum(s for n, s, _ in short if n == name)
        end = max(e for n, _, e in short if n == name)
        ax.text(end - t0 + 0.3, y[name], fmt_s(tot), va='center', fontsize=8, color=TEXT)
    for (g, v), lab in zip(sorted(groups.items()), glabels):
        start = iso(v['requested'])
        end = iso(v['nomad_complete_time']) if v.get('nomad_complete_time') else iso(v['finished'])
        ax.barh(y[lab], end - start, left=start - t0, height=0.6, color=NOMAD)
        ax.text(end - t0 + 0.3, y[lab], fmt_s(end - start), va='center', fontsize=8, color=TEXT)
    end_all = max(iso(proc['nomad_complete_time'] or proc['finished']),
                  max(e for _, _, _, e, _ in acts)) - t0
    ax.set_yticks([y[lab] for lab in rows])
    ax.set_yticklabels(rows)
    ax.set_xlim(0, end_all * 1.12)
    ax.set_xlabel('seconds since the run started')
    ax.grid(axis='y', visible=False)
    ax.set_title(f'Run {tag}: {end_all:.0f} s from start to the last processed upload group')
    footnote(fig, 'Activity bars: end = write time of the timing file, start = end − recorded seconds. '
                  'NOMAD bars: requested by the Action → NOMAD\'s end of processing (MongoDB complete_time).')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / '01_timeline.png')
    plt.close(fig)


def nomad_wall_s(r) -> float:
    """From the first request to NOMAD's last complete_time; 0 when no
    group was sent to NOMAD."""
    g = r['groups'].values()
    starts = [iso(v['requested']) for v in g if v.get('requested')]
    ends = [iso(v['nomad_complete_time']) for v in g if v.get('nomad_complete_time')]
    return max(ends) - min(starts) if starts and ends else 0.0


def fig_step_totals(r, out: Path, tag: str):
    a = r['res']['activity_seconds']
    rows = [(n, a[n], COLORS[n]) for n in ORDER if n in a]
    rows.append((f'NOMAD processing ({len(r["groups"])} upload groups, wall time)',
                 nomad_wall_s(r), NOMAD))
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, c) in zip(y, rows):
        ax.barh(yi, v, height=0.6, color=c)
        ax.text(v * 1.15, yi, fmt_s(v), va='center', fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, *_ in rows])
    ax.set_xscale('log')
    ax.set_xlim(min(v for _, v, _ in rows) / 3, max(v for _, v, _ in rows) * 8)
    ax.set_xlabel('wall time (s, log scale)')
    ax.grid(axis='y', visible=False)
    ax.set_title(f'Run {tag}: wall time per step')
    computed = sum(rj_compute(r))
    footnote(fig, f'{r["cfg"]["n_material_ids"]} materials; {computed} computed anew '
                  '(the others were unchanged in the shared stores and reused).')
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / '02_step_totals.png')
    plt.close(fig)


def rj_compute(r):
    run = Path(r['cfg_path']).parent
    return [rj(p).get('n_records_written', 0) for p in sorted((run / 'compute').glob('*.json'))]


STEP_ORDER = [('parser executed', 'parse archive.json', BLUE),
              ('MetainfoNormalizer', 'normalizers\n(incl. MaterialsEntry)', AQUA),
              ('entry metadata saved', 'save metadata\n(MongoDB)', ORANGE),
              ('entry metadata indexed', 'index\n(Elasticsearch)', MAGENTA)]


def fig_nomad_per_entry(entries, out: Path, tag: str):
    cols = []
    for key, label, color in STEP_ORDER:
        v = [e['steps'].get(key, 0.0) + (e['steps'].get('ResultsNormalizer', 0.0)
                                         if key == 'MetainfoNormalizer' else 0.0)
             for e in entries]
        cols.append((label, np.array(v), color))
    logged = np.array([sum(e['steps'].values()) for e in entries])
    after = np.array([e['after_timestamp_s'] for e in entries])
    cols.append(('rest after\ntimestamp¹', np.clip(after - logged, 0, None), TEXT2))
    cols.append(('timestamp →\nentry done', after, YELLOW))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    rng = np.random.default_rng(0)
    for i, (_label, v, color) in enumerate(cols):
        v = v * 1e3
        ax.boxplot([v], positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color=TEXT, linewidth=1.5), boxprops=dict(color=color),
                   whiskerprops=dict(color=color), capprops=dict(color=color))
        ax.scatter(i + rng.uniform(-0.2, 0.2, v.size), v, s=9, color=color, alpha=0.6,
                   lw=0, zorder=3)
        ax.text(i, v.max() * 1.5, f'median {np.median(v):.1f} ms', ha='center',
                fontsize=8, color=TEXT2)
    ax.set_yscale('log')
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=8.5)
    ax.set_ylabel('time per entry (ms, log scale)')
    ax.grid(axis='x', visible=False)
    ax.set_title(f'Run {tag}: NOMAD processing per entry ({len(entries)} entries)')
    footnote(fig, '¹ writing the archive file and the status saves to MongoDB: not logged by NOMAD, '
                  'the rest of "timestamp → entry done". The RFC 3161 timestamp request itself '
                  'comes before and is not included.')
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / '03_nomad_per_entry.png')
    plt.close(fig)


def fig_nomad_entries_over_time(r, entries, out: Path, tag: str):
    """When NOMAD processed each entry, per upload group: shows whether the
    groups ran in parallel or one after another."""
    groups = r['groups']
    gid = {v['upload_id']: g for g, v in groups.items()}
    t0 = min(iso(v['requested']) for v in groups.values() if v.get('requested'))
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.75 * len(groups)))
    for g, v in sorted(groups.items()):
        spans = [(e['start_epoch'] - t0, e['complete_epoch'] - e['start_epoch'])
                 for e in entries if gid.get(e['upload_id']) == g]
        if not spans:
            continue
        ax.broken_barh(spans, (g - 0.3, 0.6), facecolors=NOMAD, edgecolor='none')
        ax.plot(iso(v['requested']) - t0, g, marker='|', ms=16, mew=2, color=TEXT2)
        if v.get('nomad_complete_time'):
            done = iso(v['nomad_complete_time']) - t0
            last = max(a + w for a, w in spans)
            ax.plot([last, done], [g, g], color=TEXT2, lw=1, ls=':')
            ax.plot(done, g, marker='|', ms=16, mew=2, color=TEXT)
            ax.text(done + 2, g, f'upload complete ({done - last:.0f} s after its '
                    'last entry)', va='center', fontsize=8, color=TEXT2)
    ax.set_yticks(sorted(groups))
    ax.set_yticklabels([f'group {g} ({groups[g].get("n_files", 0)} sent)'
                        for g in sorted(groups)])
    ax.invert_yaxis()
    ax.set_xlabel('seconds since the first group was sent to NOMAD')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.3)
    ax.set_title(f'Run {tag}: when NOMAD processed each entry')
    footnote(fig, 'Yellow: one entry, from its processing start to done (MongoDB '
                  'last_processing_time → complete_time). Grey tick: sent; black '
                  'tick: upload complete.')
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / '04_nomad_entries_over_time.png')
    plt.close(fig)


# --------------------------------------------------------------------------- #
PER_ENTRY_KEYS = ('per_entry_median_ms', 'archive_bytes_median',
                  'search_quantities_median', 'search_quantities_bytes_median',
                  'files_per_entry_max', 'entries_with_warnings')


def processed_by(r, e, slack_s: float = 5.0) -> bool:
    """Whether entry ``e`` was last processed within this run's NOMAD
    processing (from the first request to NOMAD's last complete_time)."""
    g = r['groups'].values()
    start = min((iso(v['requested']) for v in g if v.get('requested')), default=None)
    end = max((iso(v['nomad_complete_time']) for v in g
               if v.get('nomad_complete_time')), default=None)
    return (start is not None and end is not None
            and start - slack_s <= e['complete_epoch'] <= end + slack_s)


def summarise(r, entries) -> dict:
    def med(v):
        return round(1e3 * st.median(v), 1) if v else None

    steps = sorted({k for e in entries for k in e['steps']})
    return {
        'run_id': r['cfg']['run_id'],
        'n_materials': r['cfg']['n_material_ids'],
        'n_computed': sum(rj_compute(r)),
        'options': {k: r['cfg']['options'].get(k) for k in (
            'chunk_size', 'compute_processes', 'max_parallel', 'upload_groups',
            'upload_collection', 'max_parallel_uploads', 'cache_dir')},
        'activity_seconds': r['res']['activity_seconds'],
        'nomad_wall_s': round(nomad_wall_s(r), 2),
        'groups': {g: {'n_sent': v['n_files'], 'n_unchanged': v.get('n_unchanged', 0),
                       'n_deleted': v.get('n_deleted', 0),
                       'seconds': round(iso(v['nomad_complete_time']) - iso(v['requested']), 2)
                       if v.get('nomad_complete_time') else 0.0}
                   for g, v in sorted(r['groups'].items())},
        'per_entry_median_ms': {**{k: med([e['steps'][k] for e in entries if k in e['steps']])
                                   for k in steps},
                                'timestamp_to_done': med([e['after_timestamp_s'] for e in entries])},
        'archive_bytes_median': int(st.median(e['archive_bytes'] for e in entries)) if entries else None,
        'search_quantities_median': int(st.median(e['n_search_quantities'] for e in entries)) if entries else None,
        'search_quantities_bytes_median': int(st.median(e['search_quantities_bytes'] for e in entries)) if entries else None,
        'files_per_entry_max': max((e['n_files'] for e in entries), default=None),
        'entries_with_warnings': sum(1 for e in entries if e['n_warnings']),
    }


def main():
    run = Path(sys.argv[1]).resolve()
    out = HERE / 'runs' / run.name[:8]
    out.mkdir(parents=True, exist_ok=True)
    pt.plt.rcParams.update({'savefig.dpi': 150})
    r = load(run)
    r['cfg_path'] = str(run / 'config.json')
    tag = run.name[:8]
    entries = nomad_entries([v['upload_id'] for v in r['groups'].values()
                             if v.get('n_files')])
    # NOMAD keeps only the latest processing of an entry: per-entry values
    # belong to this run only if the entry finished within its processing
    n_found = len(entries)
    entries = [e for e in entries if processed_by(r, e)]
    fig_timeline(r, out, tag)
    fig_step_totals(r, out, tag)
    if entries:
        fig_nomad_per_entry(entries, out, tag)
        fig_nomad_entries_over_time(r, entries, out, tag)
    s = summarise(r, entries)
    s['n_entries_of_this_run'] = len(entries)
    s['n_entries_reprocessed_later'] = n_found - len(entries)
    previous = out / 'summary.json'
    if not entries and previous.exists():
        # entries processed again since: keep the per-entry values (and
        # 03_nomad_per_entry.png) of an earlier report of this run
        old = rj(previous)
        for key in PER_ENTRY_KEYS:
            if old.get(key) not in (None, {}):
                s[key] = old[key]
        if old.get('n_entries_of_this_run', n_found):
            s['per_entry_from_earlier_report'] = True
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    lines = [f'Run {s["run_id"]}: {s["n_materials"]} materials, {s["n_computed"]} computed anew',
             f'options: {s["options"]}',
             'activity seconds: ' + ', '.join(f'{k} {v:g}' for k, v in s['activity_seconds'].items()),
             f'NOMAD processing, wall time over all groups: {s["nomad_wall_s"]} s',
             *(f'  group {g}: {v["n_sent"]} sent, {v["n_unchanged"]} unchanged, '
               f'{v["n_deleted"]} deleted, {v["seconds"]} s' for g, v in s['groups'].items()),
             f'entries still as processed by this run: {s["n_entries_of_this_run"]} '
             f'(processed again later: {s["n_entries_reprocessed_later"]}; '
             'per-entry values only from the former)',
             'NOMAD per entry, median ms: ' + ', '.join(f'{k} {v}' for k, v in s['per_entry_median_ms'].items()),
             f'archive {s["archive_bytes_median"]} bytes, {s["search_quantities_median"]} search quantities '
             f'({s["search_quantities_bytes_median"]} bytes), files per entry <= {s["files_per_entry_max"]}, '
             f'entries with warnings {s["entries_with_warnings"]}']
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
