# CHeSS: notes for Claude and other agents

## Python environment

- The project uses a uv-managed virtual environment at `.venv/` (git-ignored), on Python 3.14.
- Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. Recreate or update the env with `uv sync`.
- Run code with the project env: `uv run python script.py`, or `.venv/bin/python`. For notebooks, pick the `.venv` kernel.
- Python 3.15 is not used yet because TensorFlow has no cp315 wheels. When it does, bump `requires-python` and `.python-version`, then `uv sync`.

## Installing missing packages

You may install any package the code needs into this env without asking. Use `uv add <package>`: it records the dependency in `pyproject.toml`, updates `uv.lock` and installs it in `.venv`. Do not use bare `pip install`, which would leave the project files out of date. Use `uv add --dev <package>` for tools only needed during development.
