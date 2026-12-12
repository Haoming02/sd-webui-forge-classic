import json
import logging
import os
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from backend.logging import setup_logger
from modules.paths_internal import presets_dir

logger = logging.getLogger("presets")
setup_logger(logger)

_PRESET_SET = False
_registered_presets: dict[str, dict] = {}


class PresetArch(Enum):
    sd = 1  # SD1
    xl = 2  # SDXL
    flux = 3  # Flux.1
    klein = 4  # Flux.2
    qwen = 5  # Qwen-Image
    lumina = 6  # Lumina-Image-2.0
    zit = 7  # Z-Image-Turbo
    wan = 8  # Wan2.2
    anima = 9  # Anima
    pid = 11  # PiD
    krea = 12  # Krea2
    qwen21 = 13  # Qwen-Image-2.1
    moss = 14  # MOSS-Image
    minimax = 15  # MiniMax-H3

    @staticmethod
    def choices() -> list[str]:
        return [member.name for member in PresetArch] + list(_registered_presets.keys())

    @staticmethod
    def builtin_choices() -> list[str]:
        return [member.name for member in PresetArch]


def register_arch(arch: str, preset: "dict | Preset"):
    """
    Register an additional architecture and its Preset from an extension

    Registered architectures are included in `PresetArch.choices()` and in `load_presets()`

    Call this function in `modules.script_callbacks.on_ui_settings`
    """
    if _PRESET_SET:
        raise RuntimeError("Cannot register architecture after forge_main_entry")

    assert (arch := arch.strip())
    if arch in PresetArch.builtin_choices() or arch in _registered_presets:
        raise ValueError(f'Architecture "{arch}" is already registered...')

    if isinstance(preset, dict):
        assert preset["arch"] == arch
    else:
        assert isinstance(preset, Preset) and preset.arch == arch
        preset = asdict(preset)

    _registered_presets[arch] = preset


@dataclass
class Sampling:
    sampler: str
    scheduler: str
    step: int
    cfg: float
    width: int
    height: int
    batch_size: Optional[int] = 1
    dcfg: Optional[float] = 1.0
    shift: Optional[float] = 1.0


@dataclass
class Preset:
    name: str
    arch: str
    t2i: Sampling
    hr: Sampling
    i2i: Sampling
    distill: Optional[bool] = False
    shift: Optional[bool] = False
    fps: Optional[int] = 0

    def __post_init__(self):
        for field in ("t2i", "hr", "i2i"):
            if isinstance(value := getattr(self, field), dict):
                setattr(self, field, Sampling(**value))


def load_presets(disabled: set[str], *, log: bool = True, main: bool = False) -> tuple[dict[str, "Preset"], dict[str, "Preset"]]:

    def load_json(filename: str, default: type) -> list | dict:
        if not os.path.isfile((path := os.path.join(presets_dir, filename))):
            return default()
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f'Failed to load "{path}":\n{e}')
            return default()

    # 1. Built-In Presets ; should not be modified except for upstream updates
    builtin_presets: list[dict] = load_json("builtin.json", list)

    if not all(
        (
            isinstance(builtin_presets, list),
            all(isinstance(preset, dict) for preset in builtin_presets),
            all(preset["arch"] in PresetArch.builtin_choices() for preset in builtin_presets),
        )
    ):
        raise ValueError("Invalid Built-In Presets...")

    # 2. Override Presets ; modified and/or renamed built-in presets, override default entries
    overrides: dict[str, dict] = load_json("overrides.json", dict)

    if not all(
        (
            isinstance(overrides, dict),
            all(isinstance(k, str) and isinstance(v, dict) for k, v in overrides.items()),
            all(arch in PresetArch.builtin_choices() for arch in overrides.keys()),
        )
    ):
        raise ValueError("Invalid Override Presets...")

    # 3. Registry
    all_presets: dict[str, "Preset"] = {}
    defaults: dict[str, "Preset"] = {}
    loaded: set[str] = set()

    def add_preset(preset: dict, *, is_override: bool = False):
        if not isinstance(preset, dict):
            logger.error(f"Skipping non-dict Preset:\n{preset!r}")
            return

        if not (name := str(preset.get("name", "")).strip()):
            logger.error(f"Skipping no-name Preset:\n{preset!r}")
            return

        if (arch := str(preset.get("arch", "")).strip()) not in PresetArch.choices():
            logger.error(f'Skipping Preset "{name}": unknown architecture "{arch}"...')
            return

        if name in loaded and not is_override:
            logger.error(f'Skipping Preset "{name}": duplicated name...')
            return

        if arch in disabled:
            return

        try:
            preset = Preset(**{**preset, "name": name, "arch": arch})
        except Exception as e:
            logger.error(f'Failed to load Preset "{name}":\n{e}')
            return

        all_presets[name] = preset
        loaded.add(name)

    for preset in builtin_presets:
        arch = preset["arch"]
        if (override := overrides.get(arch, None)) is not None:
            add_preset(override)
        else:
            add_preset(preset)

    for preset in _registered_presets.values():
        add_preset(preset)

    defaults.update({p.arch: p for p in all_presets.values()})
    extension_names = {p["name"].strip() for p in _registered_presets.values()}

    # 4. User Presets ; newly added presets / modified Extension presets
    user_presets: list[dict] = load_json("user.json", list)

    if isinstance(user_presets, dict):
        user_presets = [user_presets]

    if not (isinstance(user_presets, list) and all(isinstance(preset, dict) for preset in user_presets)):
        logger.error('Invalid "user.json": expected a list of presets...')
        user_presets = []

    for preset in user_presets:
        name = str(preset.get("name", "")).strip()
        add_preset(preset, is_override=name in extension_names)

    if log:
        logger.info(f"Loaded {len(all_presets)} UI Presets")

    if main:
        global _PRESET_SET
        _PRESET_SET = True

    return defaults, all_presets


def reset_registration():
    global _PRESET_SET
    _PRESET_SET = False
    _registered_presets.clear()
