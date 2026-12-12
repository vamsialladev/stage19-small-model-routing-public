## What and why

## Checks

- [ ] `ruff check .` and `ruff format --check .`
- [ ] `python scripts/check_pins.py` (no pinned file changed; a change is a new amendment)
- [ ] `python -m pytest --cov` (full output saved)
- [ ] gitleaks before the commit (pre-commit hook)
- [ ] No sealed file, key, weights or email text from a model run is in the diff
- [ ] STATUS.md updated

Simulated engagement, synthetic data.
