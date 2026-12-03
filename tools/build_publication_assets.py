"""Build the public results summary and figures from saved evaluations only.

Optional plotting dependencies: pip install -r requirements-plots.txt
This script never trains or evaluates a policy and never overwrites source JSON.
"""
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs/assets'
SOURCES = [('Nominal', 'pilot_nominal_eval.json'),
           ('Randomized', 'pilot_randomized_eval.json'),
           ('Stress', 'pilot_stress_100.json')]
COLORS = ['#176f8b', '#23856d', '#a35f28']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evidence():
    results = []
    for label, filename in SOURCES:
        path = ROOT / 'validation' / filename
        data = json.loads(path.read_text(encoding='utf-8'))
        assert data['schema_version'] == 2
        assert data['training_timesteps'] == 1_001_472
        assert data['n_episodes'] == len(data['episodes'])
        assert len({e['seed'] for e in data['episodes']}) == data['n_episodes']
        episodes = data['episodes']
        a = data['aggregate']
        assert np.isclose(sum(e['success'] for e in episodes) / len(episodes), a['success_rate'])
        for field in ['position_rmse_m', 'steady_state_error_m', 'settling_time_s']:
            valid = [e[field] for e in episodes if e[field] is not None]
            assert np.isclose(np.mean(valid), a[field + '_mean'])
        results.append((label, filename, data))
    historical = json.loads((ROOT / 'validation/pilot_stress_eval.json').read_text(encoding='utf-8'))
    assert historical['episodes'] == results[-1][2]['episodes'][:30], 'Stress30 must remain a subset'
    return results


def figures(results, benchmark):
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#23364a', 'text.color': '#23364a',
                         'axes.edgecolor': '#afbcc8', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    for ax, (label, _, data), color in zip(axes, results, COLORS):
        time = np.array(data['episodes'][0]['time_s'])
        distances = np.array([e['dist_to_target'] for e in data['episodes']])
        for row in distances:
            ax.plot(time, row, color=color, alpha=.12, linewidth=.55)
        ax.plot(time, np.median(distances, axis=0), color=color, linewidth=2.3, label='Median')
        ax.axhline(.3, color='#667788', linestyle='--', linewidth=1, label='Position threshold')
        a = data['aggregate']
        ax.set_title(f"{label} | {sum(e['success'] for e in data['episodes'])}/{data['n_episodes']} successful", fontsize=12, pad=12)
        ax.set_xlabel('Simulated time (s)')
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 1.15)
        ax.grid(axis='y', color='#e5ebf0', linewidth=.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Distance to hover target (m)')
    axes[0].legend(frameon=False, loc='upper right', fontsize=9)
    fig.suptitle('Hover control on held-out simulation seeds', fontsize=17, weight='bold', y=.99)
    fig.text(.5, .015, 'Each thin line is one episode; position alone does not determine hover success. One training seed.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .93))
    fig.savefig(ASSETS / 'evaluation.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    configs = [1, 4, 8]
    x = np.arange(len(configs))
    width = .24
    names = [('dummy', 'Serial clients'), ('multibody', 'Shared world'), ('subproc', 'Subprocesses')]
    for i, ((key, label), color) in enumerate(zip(names, COLORS)):
        values = [next(r['transitions_per_s_median'] for r in benchmark['results']
                       if r['backend'] == key and r['n_envs'] == n) for n in configs]
        bars = ax.bar(x + (i - 1) * width, values, width, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:,.0f}' for v in values], padding=4, fontsize=9)
    ax.set_xticks(x, ['1 environment', '4 environments', '8 environments'])
    ax.set_ylabel('Aggregate environment transitions / s')
    ax.set_ylim(0, 8300)
    ax.legend(frameon=False, loc='upper left', ncol=3, fontsize=9)
    ax.grid(axis='y', color='#e5ebf0', linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_title('Simulation throughput by execution backend', fontsize=15, weight='bold', pad=16)
    fig.text(.5, .015, 'Historical machine-specific benchmark: 300 vector steps, 3 repeats; startup and PPO excluded.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(ASSETS / 'throughput.png', dpi=160)
    plt.close(fig)


def summary(results, benchmark):
    checkpoint = ROOT / 'runs/pilot/best_model.zip'
    digest = sha256(checkpoint)
    rows = []
    manifest = {'schema_version': 1, 'checkpoint': 'runs/pilot/best_model.zip',
                'checkpoint_sha256': digest, 'training_seed': 42,
                'training_timesteps': 1_001_472, 'evaluations': [],
                'historical_subset': 'validation/pilot_stress_eval.json',
                'notes': ['Saved evaluation evidence, not newly executed benchmarks.',
                          'Stress100 contains the earlier stress30 exactly; do not double count.',
                          'One training seed; simulation only; no PID comparison or hardware validation.',
                          'Original evaluation JSON did not record checkpoint hashes; this manifest hashes the currently supplied checkpoint.']}
    for label, filename, data in results:
        a, episodes = data['aggregate'], data['episodes']
        low, high = a['success_ci95']
        rows.append(f"| {label} | {sum(e['success'] for e in episodes)}/{len(episodes)} | {100*low:.2f}-{100*high:.2f}% | {100*a['survival_rate']:.0f}% | {a['position_rmse_m_mean']:.4f} | {100*a['steady_state_error_m_mean']:.2f} | {a['settling_time_s_mean']:.3f} |")
        manifest['evaluations'].append({'path': 'validation/' + filename, 'sha256': sha256(ROOT/'validation'/filename),
                                        'n_episodes': len(episodes), 'seed_range': [min(e['seed'] for e in episodes), max(e['seed'] for e in episodes)],
                                        'successes': sum(e['success'] for e in episodes),
                                        'aggregate': a, 'environment': data['environment']})
    manifest['benchmark'] = {'path': 'validation/benchmark_results.json',
                             'sha256': sha256(ROOT/'validation/benchmark_results.json'),
                             'steps': benchmark['steps'], 'repeats': benchmark['repeats']}
    for name in ['config.json', 'resume_1791233545752964900.json', 'training_summary.json']:
        manifest.setdefault('training_metadata', []).append({'path': 'runs/pilot/' + name,
                                                            'sha256': sha256(ROOT/'runs/pilot'/name)})
    (ROOT/'validation/published_summary.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    text = """# Results and evidence

This page is generated from saved schema-v2 evaluations by `tools/build_publication_assets.py`.
It does not rerun training or replace historical JSON. The public README uses the extended
100-episode stress test; the earlier 30-episode stress file is its exact prefix.

## Control performance

| Scenario | Successes / episodes | Wilson 95% success CI | Survival | Mean position RMSE (m) | Mean final error (cm) | Mean capture time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
""" + '\n'.join(rows) + """

There are 160 scenario-episodes: 30 nominal, 30 randomized and 100 stress. Scenarios reuse
test seeds for comparable initial conditions; the historical stress30 is not an extra sample.
All reported episodes lasted 15 simulated seconds (750 control intervals), with a deterministic policy.
Nominal/randomized use seeds 20000-20029; stress uses 20000-20099. Training used seed42;
model-selection validation used a separate range starting at 10000.

![Evaluation trajectories and median distance to target](assets/evaluation.png)

### Definitions

- **Success:** complete the episode and continuously satisfy all hover criteria during the final 2 s:
  distance <= 0.3 m, speed <= 0.3 m/s, tilt <= 10 degrees, body-rate norm <= 0.5 rad/s.
- **Survival:** reach timeout without a task failure; does not imply successful hover.
- **Position RMSE:** root mean squared distance across the full episode, including recovery.
- **Final error:** mean distance over the final 5 s of a completed episode. Crashes are not assigned a steady-state error.
- **Capture time:** onset of the first qualifying two-second hover interval (`settling_time_s`).
  It does not certify that the drone stays settled for the rest of the episode.
- Means weight episodes equally. The Wilson interval describes finite test samples under this simulated
  distribution; it does not measure variability across independent training runs or real aircraft.

### Source files

- [Nominal - 30 episodes](../validation/pilot_nominal_eval.json)
- [Randomized - 30 episodes](../validation/pilot_randomized_eval.json)
- [Stress - 100 episodes, current headline result](../validation/pilot_stress_100.json)
- [Stress - 30 episodes, historical subset](../validation/pilot_stress_eval.json)
- [Machine-readable summary, hashes and configuration](../validation/published_summary.json)

Download a source JSON (Raw/Download on GitHub) and load it into the offline dashboard.
The saved trajectories contain physical positions and timestamps, rather than reconstructed noisy observations.

## Simulation throughput

These are saved results from a fixed zero-action workload, not new performance measurements
made while preparing this publication. Each configuration uses 20 warmup vector steps,
300 timed vector steps and 3 repeats; the table reports the median aggregate transitions/s.
Randomization is disabled and curriculum is zero. Startup, policy inference, PPO optimization
and validation are excluded. The original file does not record CPU/OS specifications, so
the values are descriptive of that historical run rather than a portable hardware comparison.

| Backend | Environments | Median transitions/s | Mean startup (s) |
| --- | ---: | ---: | ---: |
"""
    for r in benchmark['results']:
        text += f"| {r['backend']} | {r['n_envs']} | {r['transitions_per_s_median']:.0f} | {np.mean(r['startup_s_runs']):.3f} |\n"
    text += """
![Throughput by backend and environment count](assets/throughput.png)

At eight environments, subprocess execution is about 1.67x serial and shared-world batching
about 1.10x serial. Multiple environments collect data for one shared policy, not competing agents.
These environment rates are not training throughput or inference latency on a flight computer.

## Checkpoint provenance and reproducibility

The included [checkpoint](../runs/pilot/best_model.zip) has 1,001,472 training transitions.
The original run used eight multibody environments to 262,144 transitions, then resumed with
eight subprocess environments. The saved best and final models are byte-identical locally;
only the best model is published to avoid a duplicate binary.

The adjacent [configuration](../runs/pilot/config.json) records the first invocation.
The [resume metadata](../runs/pilot/resume_1791233545752964900.json) records the second.
The [training summary](../runs/pilot/training_summary.json) records the last invocation's duration,
not total wall time across both invocations. Best-model validation used five episodes;
the trainer's current default is ten.

Current checkpoint SHA-256:

```text
""" + digest + """
```

The original evaluation files did not store a checkpoint hash. Their metadata and a fresh
three-episode headless check support the link to the supplied checkpoint; the publication
manifest records hashes now without claiming that they were recorded at evaluation time.
Cross-platform floating-point and package differences can affect exact reproduction.

Historical replay/debug files are not included in the headline evidence. A local GUI replay
artifact differs from the headless evaluation for matching seeds; GUI/headless equivalence
has not been established. The published results describe headless evaluation.

See [methodology and modelling limits](METHODOLOGY.md) for physics assumptions, reward,
KPI semantics and experiments still needed before hardware transfer.
"""
    text = text.replace('seed42', 'seed 42')
    (ROOT/'docs/RESULTS.md').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    results = load_evidence()
    benchmark = json.loads((ROOT/'validation/benchmark_results.json').read_text(encoding='utf-8'))
    figures(results, benchmark)
    summary(results, benchmark)
    print('Generated two figures, RESULTS.md and published_summary.json from saved evidence.')
