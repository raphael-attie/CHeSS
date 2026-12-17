# CHeSS: notes for Claude and other agents

## Python environment

- The project uses a uv-managed virtual environment at `.venv/` (git-ignored), on Python 3.14.
- Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. Recreate or update the env with `uv sync`.
- Run code with the project env: `uv run python script.py`, or `.venv/bin/python`. For notebooks, pick the `.venv` kernel.
- Python 3.15 is not used yet because TensorFlow has no cp315 wheels. When it does, bump `requires-python` and `.python-version`, then `uv sync`.

## Installing missing packages

You may install any package the code needs into this env without asking. Use `uv add <package>`: it records the dependency in `pyproject.toml`, updates `uv.lock` and installs it in `.venv`. Do not use bare `pip install`, which would leave the project files out of date. Use `uv add --dev <package>` for tools only needed during development.

## On the spark server

This section applies only when the repo is on the spark server (Linux aarch64, NVIDIA GB10, home `/home/rattie`). It replaces the two sections above there.

- Use only the conda environment `.venv-gpu/` at the repo root (git-ignored, Python 3.13): `.venv-gpu/bin/python script.py`. For notebooks, pick the `.venv-gpu` kernel. It has TensorFlow 2.21 built for CUDA 13.0, which uses the GPU.
- Do not run `uv sync` or `uv run` there, and do not create `.venv/`. PyPI has no GPU TensorFlow for Linux aarch64, so a uv environment would be CPU-only.
- To install a missing package: `.venv-gpu/bin/python -m pip install <package>`, then record it with `uv add --no-sync <package>` so `pyproject.toml` and `uv.lock` stay up to date without building `.venv/`. Never let pip replace `tensorflow` or `numpy`. The env was made with `~/.local/bin/micromamba`; the README has the commands to recreate it.
- Memory is shared between CPU and GPU. Check `nvidia-smi` and `free -g` before training, and call `tf.config.experimental.set_memory_growth` on the GPU.
- `glymurrc` on the spark points to the system OpenJPEG and is marked `skip-worktree`. Leave it as it is.
- The data are in `~/data/CHESS`, the same path relative to `~` as on the Mac.
