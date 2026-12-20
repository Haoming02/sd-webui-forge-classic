import math

import gradio as gr

from modules import errors, infotext_utils, scripts, shared, ui_components, ui_settings
from modules.ui_components import FormColumn


class ExtraOptionsSection(scripts.Script):
    section = "extra_options"

    def __init__(self):
        self.comps = None
        self.setting_names = None

    def title(self):
        return "Extra Options"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        self.comps = []
        self.setting_names = []
        self.infotext_fields = []
        extra_options = shared.opts.extra_options_img2img if is_img2img else shared.opts.extra_options_txt2img
        elem_id_tabname = "extra_options_" + ("img2img" if is_img2img else "txt2img")

        not_allowed = ("sd_model_checkpoint", "sd_vae", "CLIP_stop_at_last_layers", "forge_additional_modules")
        for na in not_allowed:
            if na in extra_options:
                extra_options.remove(na)

        if not extra_options:
            return None

        mapping = {k: v for v, k in infotext_utils.INFOTEXT_TO_SETTING}

        with gr.Blocks() as interface:
            with gr.Accordion("Options", open=False, elem_id=elem_id_tabname) if shared.opts.extra_options_accordion else gr.Group(elem_id=elem_id_tabname):

                row_count = math.ceil(len(extra_options) / shared.opts.extra_options_cols)

                for row in range(row_count):
                    with gr.Row():
                        for col in range(shared.opts.extra_options_cols):
                            index = row * shared.opts.extra_options_cols + col
                            if index >= len(extra_options):
                                break

                            setting_name = extra_options[index]

                            with FormColumn():
                                try:
                                    comp = ui_settings.create_setting_component(setting_name)
                                except KeyError:
                                    errors.report(f"Can't add extra options for {setting_name} in ui")
                                    continue

                            self.comps.append(comp)
                            self.setting_names.append(setting_name)

                            setting_infotext_name = mapping.get(setting_name)
                            if setting_infotext_name is not None:
                                self.infotext_fields.append((comp, setting_infotext_name))

        def get_settings_values():
            res = [ui_settings.get_value_for_setting(key) for key in self.setting_names]
            return res[0] if len(res) == 1 else res

        interface.load(fn=get_settings_values, inputs=[], outputs=self.comps, queue=False, show_progress=False)

        return self.comps

    def before_process(self, p, *args):
        for name, value in zip(self.setting_names, args):
            if name not in p.override_settings:
                p.override_settings[name] = value


shared.options_templates.update(
    shared.options_section(
        ("settings_in_ui", "Settings in UI", "ui"),
        {
            "settings_in_ui": shared.OptionHTML("This page allows you to duplicate settings into the txt2img and img2img tabs, which override the set value <ins>during</ins> generation. The changes are reverted once the generation is finished.<br><b>e.g.</b> for quick A/B testing"),
            "extra_options_txt2img": shared.OptionInfo(
                [],
                "Settings for txt2img",
                ui_components.DropdownMulti,
                lambda: {"choices": list(shared.opts.data_labels.keys())},
            )
            .js("info", "settingsHintsShowQuicksettings")
            .info("entries to also appear in txt2img interface")
            .needs_reload_ui(),
            "extra_options_img2img": shared.OptionInfo(
                [],
                "Settings for img2img",
                ui_components.DropdownMulti,
                lambda: {"choices": list(shared.opts.data_labels.keys())},
            )
            .js("info", "settingsHintsShowQuicksettings")
            .info("entries to also appear in img2img interface")
            .needs_reload_ui(),
            "extra_options_cols": shared.OptionInfo(
                1,
                "Number of Columns for the added Settings",
                gr.Slider,
                {"step": 1, "minimum": 1, "maximum": 10},
            )
            .info("actual count depends on the browser window width")
            .needs_reload_ui(),
            "extra_options_accordion": shared.OptionInfo(False, "Place the added Settings under an Accordion").needs_reload_ui(),
        },
    )
)
