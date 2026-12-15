"""Time select_from_cellpars (representative selection) against entries per
material, on synthetic cell parameters (one cluster + 20 % spread). CPU only,
one thread. Writes representative_bench.json next to this file.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        venv_nomad_mat/bin/python analysis/timing/bench_representative.py
"""

import json
import time
from pathlib import Path

import numpy as np

from nomad_materials.data_processing.materials_db.representative import (
    select_from_cellpars,
)

SIZES = (20, 50, 100, 200, 400, 600, 1000, 2000, 3000, 5000, 6200)
REPEAT_UP_TO = 2000  # best of 3 up to this size, one run above


def main():
    rng = np.random.default_rng(0)
    out = {}
    for n in SIZES:
        base = np.array([5.4, 5.4, 5.4, 90, 90, 90])
        cp = base + rng.normal(0, 0.05, (n, 6)) * np.array([1, 1, 1, 10, 10, 10])
        cp[: n // 5] += rng.normal(0, 0.5, (n // 5, 6))
        ids = [f'e{i:06d}' for i in range(n)]
        ts = []
        for _ in range(3 if n <= REPEAT_UP_TO else 1):
            t = time.perf_counter()
            select_from_cellpars(ids, cp, min_samples=10)
            ts.append(time.perf_counter() - t)
        out[n] = min(ts)
        print(n, f'{min(ts):.4f} s', flush=True)
    path = Path(__file__).resolve().parent / 'representative_bench.json'
    path.write_text(json.dumps(out))


if __name__ == '__main__':
    main()
