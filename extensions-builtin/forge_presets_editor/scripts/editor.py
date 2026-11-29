import json
import os

import gradio as gr
from gradio.context import Context

from modules.paths_internal import presets_dir
from modules.script_callbacks import on_ui_settings
from modules.shared import OptionInfo, cmd_opts, opts
from modules.shared_items import list_samplers, list_schedulers
from modules.ui import _STEP, refresh_symbol
from modules.ui_common import ToolButton
from modules_forge.presets import Preset, PresetArch, load_presets


def editor_ui(*args, **kwargs):
    SAMPLING = ("txt2img", "txt2img Hires. Fix", "img2img")

    ALL_SAMPLERS = list_samplers()
    ALL_SCHEDULERS = list_schedulers()
    ARCHITECTURES = sorted(PresetArch.choices()) if cmd_opts.sort_preset else PresetArch.choices()

    DEFAULTS: dict[str, Preset] = {}
    ALL_PRESETS: dict[str, Preset] = {}

    def _refresh():
        nonlocal DEFAULTS, ALL_PRESETS
        DEFAULTS, ALL_PRESETS = load_presets(set(cmd_opts.disable_preset), log=False)
        CHOICES = sorted(ALL_PRESETS) if cmd_opts.sort_preset else list(ALL_PRESETS)
        return gr.update(value=CHOICES[0], choices=CHOICES)

    def on_preset(preset: str):
        CURRENT: Preset = ALL_PRESETS[preset]

        if CURRENT.arch in ["flux"]:
            _label = "Distilled CFG"
            _val = CURRENT.distill
            _key = "dcfg"
        else:
            _label = "Shift"
            _val = CURRENT.shift
            _key = "shift"

        return [
            # arch, show_shift
            gr.update(value=CURRENT.arch),
            gr.update(value=_val, label=f"Show {_label} Slider"),
            # t2i
            gr.update(value=CURRENT.t2i.sampler),
            gr.update(value=CURRENT.t2i.scheduler),
            gr.update(value=CURRENT.t2i.step),
            gr.update(value=CURRENT.t2i.cfg),
            gr.update(value=getattr(CURRENT.t2i, _key)),
            gr.update(value=CURRENT.t2i.width),
            gr.update(value=CURRENT.t2i.height),
            # hr
            gr.update(value=CURRENT.hr.sampler),
            gr.update(value=CURRENT.hr.scheduler),
            gr.update(value=CURRENT.hr.step),
            gr.update(value=CURRENT.hr.cfg),
            gr.update(value=getattr(CURRENT.hr, _key)),
            gr.update(value=CURRENT.hr.width),
            gr.update(value=CURRENT.hr.height),
            # i2i
            gr.update(value=CURRENT.i2i.sampler),
            gr.update(value=CURRENT.i2i.scheduler),
            gr.update(value=CURRENT.i2i.step),
            gr.update(value=CURRENT.i2i.cfg),
            gr.update(value=getattr(CURRENT.i2i, _key)),
            gr.update(value=CURRENT.i2i.width),
            gr.update(value=CURRENT.i2i.height),
        ]

    with gr.Group(elem_id="_internal_preset_editor"):
        with gr.Row(elem_id="_internal_preset_editor_main_row"):
            choice = gr.Dropdown(label="Preset", scale=3)
            refresh_button = ToolButton(value=refresh_symbol, elem_id="preset_editor_refresh", scale=1)
            arch = gr.Dropdown(label="Architecture", choices=ARCHITECTURES, scale=3)
            show_shift = gr.Checkbox(label="Display Shift Slider", scale=2)

        with gr.Accordion(label="Actions", open=False):
            with gr.Row():
                name = gr.Textbox(label="Preset Name", scale=7, lines=1, max_lines=1)
                new_button = gr.Button("New Preset", scale=1)
                ren_button = gr.Button("Rename Preset", scale=1)
                del_button = gr.Button("Delete Preset", scale=1)

        params = []

        for group in SAMPLING:
            gr.Markdown(f"## {group}")
            _params = []

            with gr.Row():
                _params.append(gr.Dropdown(label="Sampler", choices=ALL_SAMPLERS, allow_custom_value=True))
                _params.append(gr.Dropdown(label="Scheduler", choices=ALL_SCHEDULERS, allow_custom_value=True))
            with gr.Row():
                _params.append(gr.Slider(label="Steps", value=0, minimum=0, maximum=150, step=1))
                _params.append(gr.Slider(label="CFG", value=0, minimum=0, maximum=24, step=0.5))
                _params.append(gr.Slider(label="Shift", value=0, minimum=0, maximum=24, step=0.5))
            with gr.Row():
                _params.append(gr.Slider(label="Width", value=0, minimum=0, maximum=4096, step=_STEP))
                _params.append(gr.Slider(label="Height", value=0, minimum=0, maximum=4096, step=_STEP))

            params.append(_params)

        gr.Markdown('Use "Reload UI" to refresh the main Preset dropdown')
        save_button = gr.Button("Save Preset", variant="primary")

    refresh_button.click(fn=_refresh, outputs=choice)
    Context.root_block.load(fn=_refresh, outputs=choice)

    def _save(selected: str, arch: str, show_shift: bool, *values):
        name: str = selected.strip()
        current: Preset = ALL_PRESETS[name]
        key: str = "dcfg" if arch in ["flux"] else "shift"
        flag: str = "distill" if arch in ["flux"] else "shift"

        fields = ("sampler", "scheduler", "step", "cfg", key, "width", "height")
        types = [str, str, int, float, float, int, int] * 3
        values = [t(v) for t, v in zip(types, values)]

        groups = []
        for i in range(len(SAMPLING)):
            group = dict(zip(fields, values[i * 7 : i * 7 + 7]))
            groups.append(group)

        groups[0]["batch_size"] = current.t2i.batch_size
        groups[2]["batch_size"] = current.i2i.batch_size

        preset: dict = {"name": name, "arch": arch, flag: show_shift, "t2i": groups[0], "hr": groups[1], "i2i": groups[2]}
        if current.fps:
            preset["fps"] = current.fps

        builtins = {p.name for p in DEFAULTS.values()}

        if selected in builtins:
            path = os.path.join(presets_dir, "overrides.json")
            overrides: dict[str, dict] = {}

            if os.path.isfile(path):
                with open(path, "r", encoding="utf8") as f:
                    overrides = json.load(f)

            overrides[arch] = preset
            data = overrides
        else:
            path = os.path.join(presets_dir, "user.json")
            user: list[dict] = []

            if os.path.isfile(path):
                with open(path, "r", encoding="utf8") as f:
                    user = json.load(f)

            if (i := next((i for i, p in enumerate(user) if p["name"] == name), None)) is not None:
                user[i] = preset
            else:
                user.append(preset)

            data = user

        with open(path, "w", encoding="utf8") as f:
            json.dump(data, f)

    save_button.click(
        fn=_save,
        inputs=[choice, arch, show_shift, *(item for param in params for item in param)],
    )

    choice.change(
        fn=on_preset,
        inputs=[choice],
        outputs=[arch, show_shift, *(item for param in params for item in param)],
        show_progress=False,
    )

    for comp in (
        choice,
        refresh_button,
        arch,
        show_shift,
        name,
        new_button,
        ren_button,
        del_button,
        save_button,
        *(item for param in params for item in param),
    ):
        comp.do_not_save_to_config = True

    return gr.State(None)


def create_editor():
    opt = OptionInfo(component=editor_ui, section=("forge_preset_editor", "Preset Editor"), category_id="system")
    opt.do_not_save = True
    opts.add_option("_internal_preset_editor", opt)


on_ui_settings(create_editor)
