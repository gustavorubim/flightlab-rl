# Contributing to FlightLab RL

Thanks for helping improve this project. Keep changes reviewable: open a focused issue or pull request, describe the problem and expected result, and include evidence for the change.

## Development

Use Python 3.13, as declared in [pyproject.toml](pyproject.toml). Follow [Quick Start](README.md#quick-start) and install the dev extras: `python -m pip install -e '.[dev]' 'matplotlib>=3.10.0'` (the artifact tests exercise plotting). The full Stable-Baselines3 and JSBSim extras are not required by the headless quality gate.

## Before submitting a pull request

Run `python -m pytest` with the existing coverage configuration and inspect Ruff results using `ruff check .` and `ruff format --check .`. Optional simulator runs and training are not performed by routine CI; report them separately if you used them.

- Keep implementation changes separate from formatting or documentation cleanup. Avoid checking in caches, credentials, or unrelated generated artifacts.
- Describe what you tested and any limitations or skipped checks. Preserve attribution, fixture provenance and reproducibility information.
- For documentation, check relative links, images and diagrams in GitHub's rendered preview.
- Do not use this project for real-world flight operations; examples and results concern simulation or research only.

