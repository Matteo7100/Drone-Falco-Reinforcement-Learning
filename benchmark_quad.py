"""Compare physics throughput under the same seeded zero-action workload."""
import argparse
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import statistics
import time
import numpy as np
from quad_env import QuadConfig
from quad_vec_env import make_vec_env


def benchmark(backend, n_envs, steps, repeats):
    rates, startups = [], []
    for repeat in range(repeats):
        start = time.perf_counter()
        env = make_vec_env(n_envs, backend, replace(QuadConfig(), randomize=False, curriculum=0.), 42)
        try:
            env.reset()
            startups.append(time.perf_counter() - start)
            actions = np.zeros((n_envs, 4), dtype=np.float32)
            for _ in range(20):
                env.step(actions)
            start = time.perf_counter()
            for _ in range(steps):
                env.step(actions)
            rates.append(steps * n_envs / (time.perf_counter() - start))
        finally:
            env.close()
    return {'backend': backend, 'n_envs': n_envs, 'transitions_per_s_median': statistics.median(rates),
            'transitions_per_s_runs': rates, 'startup_s_runs': startups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-envs', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--backends', nargs='+', choices=['dummy', 'multibody', 'subproc'], default=['dummy', 'multibody', 'subproc'])
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', default='benchmark_results.json')
    args = parser.parse_args()
    if min(args.n_envs + [args.steps, args.repeats]) < 1:
        raise ValueError('all counts must be positive')
    results = []
    for backend in args.backends:
        for n_envs in args.n_envs:
            row = benchmark(backend, n_envs, args.steps, args.repeats)
            results.append(row)
            print(f"{backend:10} n={n_envs:2}: {row['transitions_per_s_median']:.0f} transitions/s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'steps': args.steps, 'repeats': args.repeats, 'results': results}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
