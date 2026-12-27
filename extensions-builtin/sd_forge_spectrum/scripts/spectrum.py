import gradio as gr
from lib_spectrum import SpectrumNode
from lib_spectrum.forecast_cache import ForecastCache
from lib_spectrum.presets import PresetManager

from modules import scripts
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion

PresetManager.load_presets()


class SpectrumForForge(scripts.Script):
    sorting_priority = 2026
    spectrum_fields = ("spec_w", "spec_m", "spec_lam", "spec_window_size", "spec_flex_window", "spec_warmup_steps", "spec_stop_caching_step")
    forecast_fields = ("forecast_threshold", "forecast_start", "forecast_end", "forecast_max_skip")

    def title(self):
        return "Spectrum Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with InputAccordion(False, label=self.title()) as enable:
            mode = gr.Radio(["Spectrum", "Forecast Cache"], value="Spectrum", label="Mode")
            spectrum, spectrum_args = self.spectrum_ui()
            forecast, forecast_args = self.forecast_ui()

            mode.change(
                fn=lambda m: [gr.update(visible=m == "Spectrum"), gr.update(visible=m == "Forecast Cache")],
                inputs=[mode],
                outputs=[spectrum, forecast],
                show_progress=False,
                queue=False,
            )

        controls = [*spectrum_args, mode, *forecast_args]
        self.paste_field_names = [*self.spectrum_fields, "Spectrum Mode", *self.forecast_fields]
        self.infotext_fields = [PasteField(control, name) for control, name in zip(controls, self.paste_field_names)]
        return [enable, *controls]

    @staticmethod
    def spectrum_ui():
        with gr.Column(visible=True) as spectrum:
            with gr.Row():
                w = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.25,
                    step=0.05,
                    label="Prediction Weighting",
                    info="higher = long-term trend ; lower = short-term changes",
                )
                m = gr.Slider(
                    minimum=1,
                    maximum=8,
                    value=6,
                    step=1,
                    label="Polynomial Degree",
                    info="higher = complex & subtle patterns ; lower = stable & faster",
                )
            with gr.Row():
                lam = gr.Slider(
                    minimum=0.0,
                    maximum=2.0,
                    value=0.5,
                    step=0.05,
                    label="Regularization",
                    info="higher = reduce overfitting ; lower = fit more data",
                )
                window_size = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=2,
                    step=1,
                    label="Cache Window",
                    info="higher = skip more steps ; lower = slower but more accurate",
                )
            flex_window = gr.Slider(
                minimum=0.0,
                maximum=2.0,
                value=0.0,
                step=0.05,
                label="Window Growth",
                info="higher = more speed & less accurate ; lower = more consistent accuracy but less speed gain",
            )
            with gr.Row():
                warmup_steps = gr.Slider(
                    minimum=0,
                    maximum=20,
                    value=6,
                    step=1,
                    label="Warmup Steps",
                    info="Run the full model before caching starts",
                )
                stop_caching_step = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.9,
                    step=0.05,
                    label="Stop Caching Step",
                    info="Run the full model for the last few steps",
                )

            with gr.Accordion("Presets", open=False):
                _preset = gr.Dropdown(
                    value=None,
                    label="Preset Name",
                    choices=PresetManager.list_preset(),
                    allow_custom_value=True,
                )
                with gr.Row():
                    _load = gr.Button("Apply Preset", variant="secondary")
                    _save = gr.Button("Save Preset", variant="primary")
                    _del = gr.Button("Delete Preset", variant="stop")

                for comp in (_preset, _load, _save, _del):
                    comp.do_not_save_to_config = True

                args = (w, m, lam, window_size, flex_window, warmup_steps, stop_caching_step)

                _load.click(
                    fn=lambda name: PresetManager.get_preset(name),
                    inputs=[_preset],
                    outputs=[*args],
                    queue=False,
                )
                _save.click(
                    fn=lambda *args: PresetManager.save_preset(*args),
                    inputs=[_preset, *args],
                    outputs=[_preset],
                    queue=False,
                )
                _del.click(
                    fn=lambda name: PresetManager.delete_preset(name),
                    inputs=[_preset],
                    outputs=[_preset],
                    queue=False,
                )

        return spectrum, args

    @staticmethod
    def forecast_ui():
        with gr.Column(visible=False) as forecast:
            with gr.Row():
                threshold = gr.Slider(
                    minimum=0.0,
                    maximum=3.0,
                    value=0.2,
                    step=0.05,
                    label="Reuse Threshold",
                    info="higher = more speed & less accurate",
                )
                max_skip = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=2,
                    step=1,
                    label="Max Skip",
                    info="higher = skip more steps",
                )
            with gr.Row():
                start = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.15,
                    step=0.05,
                    label="Start Percent",
                    info="Run the full model before caching starts",
                )
                end = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.9,
                    step=0.05,
                    label="End Percent",
                    info="Run the full model for the last few steps",
                )

        args = (threshold, start, end, max_skip)
        return forecast, args

    def process_before_every_sampling(self, p, enable: bool, *args, **kwargs):
        if not enable:
            return

        s_args, mode, f_args = args[0:7], args[7], args[8:12]

        if mode == "Forecast Cache":
            ForecastCache(*f_args).patch(p.sampler)
            p.extra_generation_params.update(zip(self.forecast_fields, f_args))
        else:
            unet = p.sd_model.forge_objects.unet
            steps = p.hr_second_pass_steps if getattr(p, "txt2img_upscale", False) else p.steps
            p.sd_model.forge_objects.unet = SpectrumNode.patch(unet, steps, *s_args)
            p.extra_generation_params.update(zip(self.spectrum_fields, s_args))

        p.extra_generation_params["Spectrum Mode"] = mode
