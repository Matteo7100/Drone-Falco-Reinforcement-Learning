# Publication verification

Checked locally on 3 December 2026 with CPython 3.12.3 and the project dependency snapshot:

- Python suite: **15 passed**, zero failures/errors; see [JUnit report](publication_tests.xml).
- Offline dashboard: schema-v2 rendering, schema-v1 rejection and repeat upload smoke test passed.
- Included checkpoint: reloaded and evaluated headlessly for seeds 20000-20002 in the randomized scenario.
  All three distance trajectories match the corresponding saved evaluation exactly on this machine.
- Source JSON: stored aggregate metrics were checked against individual episodes; stress30 matches the first 30 of stress100.
- Figures were regenerated from source JSON and inspected.

The numerical tests use headless Bullet; GUI playback was not validated as equivalent.
Saved training and benchmark measurements were not rerun or relabelled as new experiments.
GitHub Actions runs the headless tests, dashboard smoke test and evidence integrity check on pushes and pull requests.
