"""Check published evidence, checkpoint and documentation links without simulation."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quad_kpi import aggregate


def verify():
    manifest = json.loads((ROOT / 'validation/published_summary.json').read_text(encoding='utf-8'))
    checked = 0
    for item in manifest['evaluations']:
        path = ROOT / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], item['path']
        data = json.loads(path.read_text(encoding='utf-8'))
        assert len(data['episodes']) == data['n_episodes'] == item['n_episodes']
        assert data['training_timesteps'] == manifest['training_timesteps']
        recomputed = aggregate(data['episodes'])
        for field in ['success_rate', 'survival_rate', 'position_rmse_m_mean',
                      'steady_state_error_m_mean', 'settling_time_s_mean']:
            assert abs(recomputed[field] - data['aggregate'][field]) < 1e-10, (item['path'], field)
        checked += len(data['episodes'])
    assert checked == 160
    checkpoint = ROOT / manifest['checkpoint']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == manifest['checkpoint_sha256']
    for item in [manifest['benchmark']] + manifest['training_metadata']:
        assert hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() == item['sha256'], item['path']
    current = json.loads((ROOT / 'validation/pilot_stress_100.json').read_text(encoding='utf-8'))
    subset = json.loads((ROOT / manifest['historical_subset']).read_text(encoding='utf-8'))
    assert subset['episodes'] == current['episodes'][:30]
    for filename in ['README.md', 'docs/METHODOLOGY.md', 'docs/RESULTS.md']:
        path = ROOT / filename
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'[A-Z]:[\\/](?:Users|Path)', text), filename
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', text):
            if target.startswith(('https://', 'http://', '#')):
                continue
            assert (path.parent / target.split('#', 1)[0]).exists(), (filename, target)
    print(f'Publication verified: {checked} scenario-episodes, source hashes, checkpoint and documentation links.')


if __name__ == '__main__':
    verify()
