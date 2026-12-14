# AGENTS.md

Stable Diffusion WebUI Forge - Neo (branch `neo`). An A1111 WebUI fork with a Comfy-derived inference backend and support for newer models. Python 3.13, Gradio 4.40.

## Run

- Windows: `webui-user.bat`; Unix: `./webui-user.sh`; (optionally) edit `COMMANDLINE_ARGS`
- Direct: `venv\Scripts\python.exe launch.py` / `venv/bin/python launch.py`
    - `webui.py` is imported by `launch.py`; running it directly raises `SystemError`
- First launch installs PyTorch and other dependencies from `requirements.txt` via `modules/launch_utils.py`

## Layout

- `modules/` inherited A1111 layer: UI (`ui.py`), pipeline (`processing.py`, `txt2img.py`, `img2img.py`), samplers, scripts, extensions, API (`modules/api`)
- `modules_forge/` Forge glue: `initialization.py` (startup), `main_entry.py` (preset/checkpoint/modules UI, called from `modules/ui.py`), `presets.py` (per-architecture defaults), `shared.py`, `supported_controlnet.py`, `supported_preprocessor.py`, `forge_canvas/`, `uv_hook.py`
- `backend/` Comfy-derived engine: `loader.py` (state_dict to engine), `memory_management.py`, `operations.py`, `attention.py`, `patcher/`, `diffusion_engine/`, `nn/`, `sampling/`, `text_processing/`, `args.py`
- `backend/huggingface/` committed model configs (`model_index.json` plus component configs)
    - refresh with `python download_configs.py` after editing `PIPELINE_PATHS`
- `modules_forge/packages/` vendored code: `comfy` (lora adapters), `huggingface_guess` (model detection), `k_diffusion` (samplers), `gguf`
- `extensions-builtin/` built-in extensions; `scripts/` built-in scripts

## Model Loading

1. `modules_forge/packages/huggingface_guess/` detects the architecture from the state_dict (`detection.py`, `model_list.py`, `latent.py`)
2. `backend/loader.py:forge_loader` builds the components and picks a `backend/diffusion_engine/*` class
3. `modules/sd_models.py:forge_model_reload` calls it and caches by `model_data.forge_loading_parameters`

## Conventions

- Lazy-import heavy or optional modules inside functions to keep startup fast and avoid circular imports
- Use `logging.getLogger(...)` with `backend.logging.setup_logger` for user-facing information; `print` is legacy
- Keep behavior in the layer that owns it
    - inference in `backend/`
    - pipeline in `modules/`
    - UI glue in `modules_forge/`
- Do not add dependencies; `requirements.txt` is pinned
- Do **NOT** commit or push unless explicitly instructed

## Check

- There is no test suite
- Lint only the files you changed: `ruff check <paths>`
- Config lives in `pyproject.toml`
- The project has pre-existing errors inherited from legacy A1111 code
    - Do **NOT** mass-fix
