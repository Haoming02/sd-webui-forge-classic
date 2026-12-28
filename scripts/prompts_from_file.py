import copy
import shlex
from itertools import groupby
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import gradio as gr

import modules.scripts as scripts
from modules import (
    conditioning_batch,
    errors,
    sd_models,
    sd_samplers,
    sd_schedulers,
    sd_vae,
)
from modules.processing import (
    Processed,
    StableDiffusionProcessingTxt2Img,
    fix_seed,
    process_images,
)
from modules.shared import state, total_tqdm


def process_model_tag(tag):
    info = sd_models.get_closet_checkpoint_match(tag)
    assert info is not None, f"Unknown checkpoint: {tag}"
    return info.name


def process_vae_tag(tag):
    return sd_vae.vae_dict.get(tag, tag)


def process_string_tag(tag):
    return str(tag)


def process_int_tag(tag):
    return int(tag)


def process_float_tag(tag):
    return float(tag)


def process_boolean_tag(tag):
    return True if tag.lower() in ("1", "t", "true") else False


prompt_tags = {
    "sd_model": process_model_tag,
    "sd_vae": process_vae_tag,
    "outpath_samples": process_string_tag,
    "outpath_grids": process_string_tag,
    "prompt_for_display": process_string_tag,
    "prompt": process_string_tag,
    "negative_prompt": process_string_tag,
    "styles": process_string_tag,
    "seed": process_int_tag,
    "subseed": process_int_tag,
    "subseed_strength": process_float_tag,
    "seed_resize_from_w": process_int_tag,
    "seed_resize_from_h": process_int_tag,
    "sampler_index": process_int_tag,
    "sampler_name": process_string_tag,
    "scheduler": process_string_tag,
    "batch_size": process_int_tag,
    "n_iter": process_int_tag,
    "steps": process_int_tag,
    "cfg_scale": process_float_tag,
    "shift": process_float_tag,
    "width": process_int_tag,
    "height": process_int_tag,
    "restore_faces": process_boolean_tag,
    "tiling": process_boolean_tag,
    "do_not_save_samples": process_boolean_tag,
    "do_not_save_grid": process_boolean_tag,
    "denoising_strength": process_float_tag,
    "enable_hr": process_boolean_tag,
    "hr_sampler_name": process_string_tag,
    "hr_scheduler": process_string_tag,
    "hr_second_pass_steps": process_int_tag,
    "hr_cfg": process_float_tag,
    "hr_shift": process_float_tag,
    "hr_scale": process_float_tag,
    "hr_upscaler": process_string_tag,
    "hr_resize_x": process_int_tag,
    "hr_resize_y": process_int_tag,
    "hr_prompt": process_string_tag,
    "hr_negative_prompt": process_string_tag,
    "clip_skip": process_int_tag,
    "filename_pattern": process_string_tag,
}


def cmdargs(line):
    args = shlex.split(line)
    pos = 0
    res = {}

    while pos < len(args):
        arg = args[pos]

        assert arg.startswith("--"), f'must start with "--": {arg}'
        assert pos + 1 < len(args), f"missing argument for command line option {arg}"

        tag = arg[2:]

        if tag in ("prompt", "negative_prompt", "hr_prompt", "hr_negative_prompt"):
            pos += 1
            prompt = args[pos]
            pos += 1
            while pos < len(args) and not args[pos].startswith("--"):
                prompt += " "
                prompt += args[pos]
                pos += 1
            res[tag] = prompt
            continue

        func = prompt_tags.get(tag, None)
        assert func, f"unknown commandline option: {arg}"

        val: str = args[pos + 1]

        if tag in ("sampler_name", "hr_sampler_name"):
            if tag == "hr_sampler_name" and val == "Use same sampler":
                val = None
            else:
                val = sd_samplers.samplers_map.get(val.lower(), val)
        elif tag in ("scheduler", "hr_scheduler"):
            if tag == "hr_scheduler" and val == "Use same scheduler":
                val = None
            else:
                val = sd_schedulers.schedulers_map.get(val.lower(), val)
                val = val.label if isinstance(val, sd_schedulers.Scheduler) else val

        field = {"shift": "distilled_cfg_scale", "hr_shift": "hr_distilled_cfg"}.get(tag, tag)
        res[field] = func(val)

        pos += 2

    return res


def load_prompt_file(file):
    if file is None:
        return None, gr.skip()
    else:
        lines = [x.strip() for x in file.decode("utf8", errors="ignore").split("\n")]
        return None, gr.update(value="\n".join(lines), lines=7)


class PromptsFromTexts(scripts.Script):
    def title(self):
        return "Prompts from File or Textbox"

    def ui(self, is_img2img):
        checkbox_iterate = gr.Checkbox(value=False, label="Iterate seed every line", elem_id=self.elem_id("checkbox_iterate"))
        checkbox_iterate_batch = gr.Checkbox(value=False, label="Use same random seed for all lines", elem_id=self.elem_id("checkbox_iterate_batch"))
        prompt_position = gr.Radio(label="Insert prompts at the", choices=("start", "end"), value="start", elem_id=self.elem_id("prompt_position"))

        prompt_txt = gr.Textbox(label="List of prompt inputs", lines=2, elem_id=self.elem_id("prompt_txt"))
        file = gr.File(label="Upload prompt inputs", type="binary", elem_id=self.elem_id("file"))

        prompt_txt.change(lambda tb: gr.update(lines=7) if ("\n" in tb) else gr.update(lines=2), inputs=[prompt_txt], outputs=[prompt_txt], show_progress=False)
        file.change(fn=load_prompt_file, inputs=[file], outputs=[file, prompt_txt], show_progress=False)

        return [checkbox_iterate, checkbox_iterate_batch, prompt_position, prompt_txt]

    def run(self, p: "StableDiffusionProcessing", checkbox_iterate: bool, checkbox_iterate_batch: bool, prompt_position: str, prompt_txt: str):
        lines = [x for x in (x.strip() for x in prompt_txt.splitlines()) if x]

        p.do_not_save_grid = True

        job_count = hires_jobs = total_steps = 0
        txt2img = isinstance(p, StableDiffusionProcessingTxt2Img)
        jobs = []

        for line in lines:
            if "--" in line:
                try:
                    args = cmdargs(line)
                except Exception:
                    errors.report(f'Error parsing line "{line}"', exc_info=True)
                    args = {"prompt": line}
            else:
                args = {"prompt": line}

            n_iter = args.get("n_iter", p.n_iter)
            job_count += n_iter
            if txt2img:
                args.setdefault("enable_hr", p.enable_hr or any(tag.startswith("hr_") for tag in args))
                steps = args.get("steps", p.steps)
                total_steps += steps * n_iter
                if args["enable_hr"]:
                    hires_jobs += n_iter
                    total_steps += (args.get("hr_second_pass_steps", p.hr_second_pass_steps) or steps) * n_iter
            else:
                args = {tag: value for tag, value in args.items() if tag != "enable_hr" and not tag.startswith("hr_")}

            jobs.append(args)

        print(f"Processing {len(lines)} lines in {job_count} jobs")
        if (checkbox_iterate or checkbox_iterate_batch) and p.seed == -1:
            fix_seed(p)

        state.job_count = job_count + hires_jobs
        if hires_jobs:
            state.processing_has_refined_job_count = True
            total_tqdm.updateTotal(total_steps)

        def prepare_job(args):
            copy_p: "StableDiffusionProcessing" = copy.copy(p)
            copy_p.override_settings = p.override_settings.copy()
            copy_p.extra_generation_params = p.extra_generation_params.copy()

            for k, v in args.items():
                if k == "sd_model":
                    copy_p.override_settings["sd_model_checkpoint"] = v
                elif k == "clip_skip":
                    copy_p.override_settings["CLIP_stop_at_last_layers"] = v
                elif k == "sd_vae":
                    copy_p.override_settings["sd_vae"] = v
                elif k == "filename_pattern":
                    copy_p.override_settings["samples_filename_pattern"] = v
                else:
                    setattr(copy_p, k, v)

            if args.get("prompt") and p.prompt:
                if prompt_position == "start":
                    copy_p.prompt = f'{args.get("prompt")} {p.prompt}'
                else:
                    copy_p.prompt = f'{p.prompt} {args.get("prompt")}'

            if args.get("negative_prompt") and p.negative_prompt:
                if prompt_position == "start":
                    copy_p.negative_prompt = f'{args.get("negative_prompt")} {p.negative_prompt}'
                else:
                    copy_p.negative_prompt = f'{p.negative_prompt} {args.get("negative_prompt")}'

            return copy_p

        def grouped_jobs():
            size = conditioning_batch.group_size(p)
            for (hires, _, _), compatible in groupby(jobs, key=lambda args: (args.get("enable_hr"), args.get("sd_model"), args.get("clip_skip"))):
                yield from conditioning_batch.grouped_jobs(compatible, 1 if hires else size, prepare_job)

        images = []
        all_prompts = []
        all_negative_prompts = []
        all_seeds = []
        all_subseeds = []
        infotexts = []
        for args, group in grouped_jobs():
            if state.interrupted or state.stopping_generation:
                break

            state.job = f"{state.job_no + 1} out of {state.job_count}"
            proc = process_images(prepare_job(args), conditioning_group=group)
            images += proc.images

            if checkbox_iterate:
                p.seed = p.seed + (p.batch_size * p.n_iter)

            if not proc.images:
                continue

            all_prompts += proc.all_prompts
            all_negative_prompts += proc.all_negative_prompts
            all_seeds += proc.all_seeds
            all_subseeds += proc.all_subseeds
            infotexts += proc.infotexts

        info = infotexts[0] if infotexts else ""
        seed = all_seeds[0] if all_seeds else p.seed
        subseed = all_subseeds[0] if all_subseeds else p.subseed

        return Processed(p, images, seed, info, subseed=subseed, all_prompts=all_prompts, all_negative_prompts=all_negative_prompts, all_seeds=all_seeds, all_subseeds=all_subseeds, infotexts=infotexts)
