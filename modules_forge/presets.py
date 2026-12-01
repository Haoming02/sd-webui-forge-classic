import json
import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from backend.logging import setup_logger
from modules.paths_internal import presets_dir

logger = logging.getLogger("presets")
setup_logger(logger)

_registered_presets: dict[str, "Preset"] = {}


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

    @staticmethod
    def choices() -> list[str]:
        return [member.name for member in PresetArch] + list(_registered_presets)

    @staticmethod
    def builtin_choices() -> list[str]:
        return [member.name for member in PresetArch]


def register_arch(arch: str, preset: dict | "Preset") -> "Preset":
    """
    Register an additional architecture and its Preset from an extension.
    Registered architectures are included in `PresetArch.choices()` and in `load_presets()`.
    """
    assert (arch := arch.strip())
    if arch in PresetArch.builtin_choices() or arch in _registered_presets:
        raise ValueError(f'Architecture "{arch}" is already registered...')
    if isinstance(preset, dict):
        assert preset["arch"] == arch
        preset = Preset(**{**preset, "arch": arch})
    else:
        assert isinstance(preset, Preset)
        assert preset.arch == arch

    _registered_presets[arch] = preset
    return preset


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


def load_presets(disabled: set[str], *, log: bool = True) -> tuple[dict[str, "Preset"], dict[str, "Preset"]]:
    builtin = os.path.join(presets_dir, "builtin.json")
    assert os.path.isfile(builtin)

    with open(builtin, "r", encoding="utf8") as f:
        builtin_presets: list[dict] = json.load(f)

    assert len(builtin_presets) == len(PresetArch)
    assert {p["arch"] for p in builtin_presets} == set(PresetArch.builtin_choices())

    overrides_presets: dict[str, dict] = {}
    overrides = os.path.join(presets_dir, "overrides.json")
    if os.path.isfile(overrides):
        with open(overrides, "r", encoding="utf8") as f:
            overrides_presets = json.load(f)
        assert all(arch in PresetArch.builtin_choices() and value["arch"] == arch for arch, value in overrides_presets.items())
        builtin_presets = [overrides_presets.get(p["arch"], p) for p in builtin_presets]

    all_presets: dict[str, "Preset"] = dict()
    _loaded: set[str] = set()

    def register_preset(preset: dict[str, str | int | float]):
        assert isinstance(preset, dict)
        arch = preset["arch"].strip()
        assert arch in PresetArch.choices()
        name = preset["name"].strip()
        assert name not in _loaded
        if arch not in disabled:
            all_presets[name] = Preset(**preset)
            _loaded.add(name)

    for preset in builtin_presets:
        try:
            register_preset(preset)
        except Exception as e:
            logger.error(e)
            raise SystemExit

    for arch, r_preset in _registered_presets.items():
        if (override := overrides_presets.get(arch)) is not None:
            r_preset = Preset(**{**override, "arch": arch})
        if r_preset.name in _loaded:
            logger.error(f'Ignoring Extension Preset "{r_preset.name}": name is already taken...')
            continue
        all_presets[r_preset.name] = r_preset
        _loaded.add(r_preset.name)

    defaults: dict[str, "Preset"] = {p.arch: p for p in all_presets.values()}

    for path in os.listdir(presets_dir):
        if not path.endswith(".json"):
            continue
        if path in ("builtin.json", "overrides.json"):
            continue

        with open(os.path.join(presets_dir, path), "r", encoding="utf8") as f:
            _presets = json.load(f)
            if isinstance(_presets, dict):
                _presets = [_presets]

        for _preset in _presets:
            try:
                register_preset(_preset)
            except Exception as e:
                logger.error(e)

    if log:
        logger.info(f"Loaded {len(all_presets)} UI Presets")

    return defaults, all_presets
