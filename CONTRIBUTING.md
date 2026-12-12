# Contributing

Simulated engagement, synthetic data. One pull request per part; merged only when every check passes.

- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`,
  `ci:`, `chore:`). Author: the GitHub noreply address.
- **Before a commit:** `git config core.hooksPath hooks` once per clone; the pre-commit hook runs gitleaks (Docker,
  pinned image) and refuses anything under `sealed/`.
- **Pass marks:** `docs/preregistration.md` is pinned in `prereg.sha256`. Never edit it. A change is a new file
  `docs/amendment-NNN-*.md`, added to `prereg.sha256` in its own commit, before any run it applies to.
- **Held-out:** never open, print or tune on `sealed/`. The held-out set is scored once.
- **Adding an intent or urgency rule:** change `docs/labelling-guide.md` and the generator together, regenerate
  train and validation, and say so in the verification log; the sealed held-out set is never regenerated.
- **Edits:** file tools only; no shell heredocs.
