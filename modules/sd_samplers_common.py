import inspect
import re
from collections import namedtuple
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine
    from modules.sd_samplers_cfg_denoiser import CFGDenoiser

from functools import lru_cache

import k_diffusion.sampling
import numpy as np
import torch
from PIL import Image

from backend import memory_management
from backend.args import dynamic_args
from backend.sampling.sampling_function import sampling_cleanup, sampling_prepare
from modules import (
    devices,
    extra_networks,
    images,
    sd_models,
    sd_samplers,
    sd_vae_approx,
    sd_vae_taesd,
    shared,
)
from modules.shared import opts, state
from modules_forge import main_entry

SamplerDataTuple = namedtuple("SamplerData", ["name", "constructor", "aliases", "options"])


class SamplerData(SamplerDataTuple):
    def total_steps(self, steps):
        if self.options.get("second_order", False):
            steps = steps * 2

        return steps


def setup_img2img_steps(p, steps=None):
    if opts.img2img_fix_steps or steps is not None:
        requested_steps = steps or p.steps
        steps = int(requested_steps / min(p.denoising_strength, 0.999)) if p.denoising_strength > 0 else 0
        t_enc = requested_steps - 1
    else:
        steps = p.steps
        t_enc = int(min(p.denoising_strength, 0.999) * steps)

    return steps, t_enc


approximation_indexes = {"Full": 0, "Approx NN": 1, "RGB": 2, "TAESD": 3}


def taesd_decode(mdl: "sd_vae_taesd.TAESDDecoder", sample: torch.Tensor, tile: int = 64) -> torch.Tensor:
    """
    Decode the latent with TAESD;
    if the full-size decode would not fit in the free VRAM, perform tiled decoding instead
    """
    if sample.ndim != 4 or not isinstance(mdl, sd_vae_taesd.TAESDDecoder) or mdl.latent_channels == 32:
        return mdl(sample).detach().mul_(2).sub_(1)  # 128-channel TAESD uses GroupNorm (i.e. does not tile)

    B, _, H, W = sample.shape
    if H <= tile and W <= tile:
        return mdl(sample).detach().mul_(2).sub_(1)

    memory_required = lambda h, w: 3 * 64 * B * (h * 8) * (w * 8) * memory_management.dtype_size(sample.dtype)
    free_memory = memory_management.get_free_memory(sample.device)

    if memory_required(H, W) < free_memory:
        return mdl(sample).detach().mul_(2).sub_(1)

    tile = min(H, W)
    overlap = max(round(tile / 3 / 4) * 4, 20)

    while True:
        if memory_required(tile + 2 * overlap, tile + 2 * overlap) < free_memory:
            break
        tile = round(tile * 0.45) * 2
        overlap = max(round(tile / 3 / 4) * 4, 20)
        if tile <= overlap:
            return None

    output = None

    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            ya, xa, yb, xb = max(0, y0 - overlap), max(0, x0 - overlap), min(H, y1 + overlap), min(W, x1 + overlap)
            result = mdl(sample[:, :, ya:yb, xa:xb]).detach()
            f = result.shape[-1] // (xb - xa)
            if output is None:
                output = torch.empty((B, result.shape[1], H * f, W * f), device=result.device, dtype=result.dtype)
            output[:, :, y0 * f : y1 * f, x0 * f : x1 * f] = result[:, :, (y0 - ya) * f : (y1 - ya) * f, (x0 - xa) * f : (x1 - xa) * f]
            del result

    return output.mul_(2).sub_(1)


def samples_to_images_tensor(sample, approximation=None, model=None):
    """Transforms 4-channel latent space images into 3-channel RGB image tensors, with values in range [-1, 1]."""
    x_sample = None

    if approximation is None or (shared.state.interrupted and opts.live_preview_fast_interrupt):
        approximation = approximation_indexes.get(opts.show_progress_type, 0)
        if approximation == 0:
            approximation = 2

    if approximation == 1:
        if (mdl := sd_vae_approx.model()) is None:
            approximation = 2
        elif (x_sample := mdl(sample.to(devices.device, devices.dtype)).detach()) is None:
            approximation = 2
    elif approximation == 3:
        if (mdl := sd_vae_taesd.decoder_model()) is None:
            approximation = 2
        elif (x_sample := taesd_decode(mdl, sample.to(devices.device, devices.dtype))) is None:
            approximation = 2

    if approximation == 2:
        x_sample = sd_vae_approx.cheap_approximation(sample).detach()
    if x_sample is None:
        x_sample = (model or shared.sd_model).decode_first_stage(sample)

    return x_sample


def single_sample_to_image(sample, approximation=None):
    x_sample = samples_to_images_tensor(sample.unsqueeze(0), approximation)[0] * 0.5 + 0.5
    if x_sample.ndim == 4:
        x_sample = x_sample.squeeze(0)

    x_sample = x_sample.cpu()
    x_sample.mul_(255.0)
    x_sample.round_()
    x_sample.clamp_(0.0, 255.0)
    x_sample = x_sample.to(torch.uint8)
    x_sample = np.moveaxis(x_sample.numpy(), 0, 2)

    return Image.fromarray(x_sample)


def decode_first_stage(model, x):
    approx_index = approximation_indexes.get(opts.sd_vae_decode_method, 0)
    return samples_to_images_tensor(x, approx_index, model)


def sample_to_image(samples, index=0, approximation=None):
    return single_sample_to_image(samples[index], approximation)


def samples_to_image_grid(samples, approximation=None):
    return images.image_grid([single_sample_to_image(sample, approximation) for sample in samples])


def frames_to_gif(frames: list[Image.Image], fps=16):
    import io

    buffer = io.BytesIO()

    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )

    buffer.seek(0)

    gif_image = Image.open(buffer)
    gif_image.load()

    return gif_image


def sample_to_video(samples, approximation=None):
    x_sample = samples_to_images_tensor(samples, approximation)[0] * 0.5 + 0.5

    x_sample = x_sample.cpu()
    x_sample.mul_(255.0)
    x_sample.round_()
    x_sample.clamp_(0.0, 255.0)
    x_sample = x_sample.to(torch.uint8)

    frames = [Image.fromarray(np.moveaxis(_sample.numpy(), 0, 2)) for _sample in x_sample]
    return frames_to_gif(frames)


def images_tensor_to_samples(image, approximation=None, model=None):
    """image[0, 1] -> latent"""
    x_latent = None

    if approximation is None:
        approximation = approximation_indexes.get(opts.sd_vae_encode_method, 0)

    if approximation == 3:
        if (mdl := sd_vae_taesd.encoder_model()) is not None:
            x_latent = mdl(image.to(devices.device, devices.dtype)).detach()

    if x_latent is None:
        if model is None:
            model = shared.sd_model

        image = image.to(shared.device, dtype=devices.dtype_vae)
        image = image * 2 - 1
        if len(image) > 1 and not model.is_wan:
            x_latent = torch.stack([model.get_first_stage_encoding(model.encode_first_stage(torch.unsqueeze(img, 0)))[0] for img in image])
        else:
            x_latent = model.get_first_stage_encoding(model.encode_first_stage(image))

    return x_latent


def store_latent(decoded):
    state.current_latent = decoded


def is_sampler_using_eta_noise_seed_delta(p):
    """returns whether sampler from config will use eta noise seed delta for image creation"""

    sampler_config = sd_samplers.find_sampler_config(p.sampler_name)

    eta = p.eta

    if eta is None and p.sampler is not None:
        eta = p.sampler.eta

    if eta is None and sampler_config is not None:
        eta = 0 if sampler_config.options.get("default_eta_is_0", False) else 1.0

    if eta == 0:
        return False

    return sampler_config.options.get("uses_ensd", False)


class InterruptedException(BaseException):
    pass


def replace_torchsde_browinan():
    import torchsde._brownian.brownian_interval

    def torchsde_randn(size, dtype, device, seed):
        return devices.randn_local(seed, size).to(device=device, dtype=dtype)

    torchsde._brownian.brownian_interval._randn = torchsde_randn


replace_torchsde_browinan()


@lru_cache(maxsize=1, typed=False)
def _parse_replacements(setting: str) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, float]]]:
    remove, replace, append = [], [], []

    for entry in setting.split("\n"):
        if m := re.search(r"^\s*(.+?)\s*([=+])\s*(.+?)\s*$", entry):
            if m.group(2) == "=":
                replace.append((m.group(1), m.group(3)))
            if m.group(2) == "+":
                append.append((m.group(1), float(m.group(3))))
        elif entry.startswith("-"):
            remove.append(entry[1:].strip())

    return remove, replace, append


def apply_lora_for_refiner(loras: list[extra_networks.ExtraNetworkParams]) -> list[extra_networks.ExtraNetworkParams]:
    if not loras:
        return []

    _remove, _replace, _append = _parse_replacements(opts.refiner_lora_replacement.strip())

    result = []
    for lora in loras:
        items: list[str, float] = lora.items
        assert isinstance(items[0], str)

        if any(key in items[0] for key in _remove):
            continue

        for before, after in _replace:
            items[0] = items[0].replace(before, after)

        result.append(extra_networks.ExtraNetworkParams(items))

    for name, weight in _append:
        result.append(extra_networks.ExtraNetworkParams([name, weight]))

    return result


ORIGINAL_CHECKPOINT: str = None


def apply_refiner(cfg_denoiser: "CFGDenoiser", x: torch.Tensor, sigma: torch.Tensor) -> bool:
    if not (refiner_switch_at := cfg_denoiser.p.refiner_switch_at):
        return False

    if opts.refiner_use_steps:
        if refiner_switch_at > cfg_denoiser.step / cfg_denoiser.total_steps:
            return False
    else:
        if float(sigma) > refiner_switch_at:
            return False

    global ORIGINAL_CHECKPOINT
    if ORIGINAL_CHECKPOINT is not None:
        return False

    refiner_checkpoint_info: sd_models.CheckpointInfo = cfg_denoiser.p.refiner_checkpoint_info
    if refiner_checkpoint_info is None or shared.sd_model.sd_checkpoint_info == refiner_checkpoint_info:
        return False

    if getattr(cfg_denoiser.p, "enable_hr", False):
        print("\n\n[Error]Refiner does not support Hires. fix\n\n")
        return False

    cfg_denoiser.p.extra_generation_params["Refiner"] = refiner_checkpoint_info.short_title
    cfg_denoiser.p.extra_generation_params["Refiner switch at"] = refiner_switch_at

    if opts.refiner_fast_sd:
        sd_model: "ForgeDiffusionEngine" = shared.sd_model

        import huggingface_guess

        from backend.loader import preprocess_state_dict
        from backend.memory_management import LoadedModel, current_loaded_models
        from backend.patcher.unet import UnetPatcher
        from backend.state_dict import (
            convert_quantization,
            load_state_dict,
            try_filter_state_dict,
        )
        from backend.utils import load_torch_file

        for i, loaded_models in enumerate(current_loaded_models):
            if isinstance(loaded_models.model, UnetPatcher):
                idx = i
                break

        mdl: LoadedModel = current_loaded_models.pop(idx)
        mdl.model_unload()
        del mdl

        model = sd_model.forge_objects.unet.model.diffusion_model

        sd, metadata = load_torch_file(refiner_checkpoint_info.filename, return_metadata=True)
        sd, metadata = convert_quantization(sd, metadata)
        sd = preprocess_state_dict(sd)

        guess = huggingface_guess.guess(sd)

        sd = try_filter_state_dict(sd, guess.unet_key_prefix)

        main_entry.logger.info("Reloading state_dict...")
        ORIGINAL_CHECKPOINT = shared.sd_model.sd_checkpoint_info.filename
        load_state_dict(model, sd, ignore_start="llm")

        if refiner_checkpoint_info.filename.lower().endswith(".gguf"):

            from backend.memory_management import bake_gguf_model

            sd_model.forge_objects.unet.model.gguf_baked = False
            sd_model.forge_objects.unet.model = bake_gguf_model(sd_model.forge_objects.unet.model)

        # 1. reset the current_lora_hash so networks.py load_networks() parse the LoRA again
        sd_model.current_lora_hash = str([])

        # 2. parse the LoRA to update ModelPatcher patches
        if not cfg_denoiser.p.disable_extra_networks:
            loras = cfg_denoiser.p.extra_network_data.pop("lora", None)
            cfg_denoiser.p.extra_network_data["lora"] = apply_lora_for_refiner(loras)
            extra_networks.activate(cfg_denoiser.p, cfg_denoiser.p.extra_network_data)

        # 3. reload the LoRA
        sampling_prepare(shared.sd_model.forge_objects.unet, x=x)

        # 4. reset the current_lora_hash again for the non-refiner pass
        sd_model.current_lora_hash = str([])

        return True

    sampling_cleanup(shared.sd_model.forge_objects.unet)

    original_checkpoint = getattr(shared.opts, "sd_model_checkpoint")
    checkpoint_changed = main_entry.checkpoint_change(refiner_checkpoint_info.short_title, preset=None, save=False, refresh=False)
    if not checkpoint_changed:
        return False

    del cfg_denoiser.model_wrap

    try:
        dynamic_args.loading_refiner = True
        main_entry.refresh_model_loading_parameters()
        sd_models.forge_model_reload()
    finally:
        main_entry.checkpoint_change(original_checkpoint, preset=None, save=False, refresh=True)
        dynamic_args.loading_refiner = False

    if not cfg_denoiser.p.disable_extra_networks:
        loras = cfg_denoiser.p.extra_network_data.pop("lora", None)
        cfg_denoiser.p.extra_network_data["lora"] = apply_lora_for_refiner(loras)
        extra_networks.activate(cfg_denoiser.p, cfg_denoiser.p.extra_network_data)

    cfg_denoiser.p.clear_prompt_cache()
    cfg_denoiser.p.setup_conds()
    cfg_denoiser.update_inner_model()

    sampling_prepare(shared.sd_model.forge_objects.unet, x=x)
    return True


class TorchHijack:
    """This is here to replace torch.randn_like of k-diffusion.

    k-diffusion has random_sampler argument for most samplers, but not for all, so
    this is needed to properly replace every use of torch.randn_like.

    We need to replace to make images generated in batches to be same as images generated individually."""

    def __init__(self, p):
        self.rng = p.rng

    def __getattr__(self, item):
        if item == "randn_like":
            return self.randn_like

        if hasattr(torch, item):
            return getattr(torch, item)

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

    def randn_like(self, x):
        return self.rng.next()


class Sampler:
    def __init__(self, funcname):
        self.funcname = funcname
        self.func = funcname
        self.extra_params = []
        self.sampler_noises = None
        self.stop_at = None
        self.eta = None
        self.config: SamplerData = None  # set by the function calling the constructor
        self.s_min_uncond = None
        self.s_churn = 0.0
        self.s_tmin = 0.0
        self.s_tmax = float("inf")
        self.s_noise = 1.0

        self.eta_option_field = "eta_ancestral"
        self.eta_infotext_field = "Eta"
        self.eta_default = 1.0

        self.conditioning_key = "crossattn"

        self.p = None
        self.model_wrap_cfg = None
        self.sampler_extra_args = None
        self.options = {}

    def callback_state(self, d):
        step = d["i"]

        if self.stop_at is not None and step > self.stop_at:
            raise InterruptedException

        state.sampling_step = step
        state.preview_step = step + 1
        state.set_current_image()
        shared.total_tqdm.update()

    def launch_sampling(self, steps, func):
        self.model_wrap_cfg.steps = steps
        self.model_wrap_cfg.total_steps = self.config.total_steps(steps)
        state.sampling_steps = steps
        state.sampling_step = 0
        state.preview_step = 0

        try:
            return func()
        except RecursionError:
            print("Encountered RecursionError during sampling; try to use a smaller rho value instead")
            return state.current_latent
        except InterruptedException:
            return state.current_latent

    def number_of_needed_noises(self, p):
        return p.steps

    def initialize(self, p) -> dict:
        self.p = p
        self.model_wrap_cfg.p = p
        self.model_wrap_cfg.mask = p.mask if hasattr(p, "mask") else None
        self.model_wrap_cfg.nmask = p.nmask if hasattr(p, "nmask") else None
        self.model_wrap_cfg.step = 0
        self.model_wrap_cfg.image_cfg_scale = getattr(p, "image_cfg_scale", None)
        self.eta = p.eta if p.eta is not None else getattr(opts, self.eta_option_field, 0.0)
        self.s_min_uncond = getattr(p, "s_min_uncond", 0.0)

        k_diffusion.sampling.torch = TorchHijack(p)

        extra_params_kwargs = {}
        for param_name in self.extra_params:
            if hasattr(p, param_name) and param_name in inspect.signature(self.func).parameters:
                extra_params_kwargs[param_name] = getattr(p, param_name)

        if "eta" in inspect.signature(self.func).parameters:
            if self.eta != self.eta_default:
                p.extra_generation_params[self.eta_infotext_field] = self.eta

            extra_params_kwargs["eta"] = self.eta

        if len(self.extra_params) > 0:
            s_churn = getattr(opts, "s_churn", p.s_churn)
            s_tmin = getattr(opts, "s_tmin", p.s_tmin)
            s_tmax = getattr(opts, "s_tmax", p.s_tmax) or self.s_tmax  # 0 = inf
            s_noise = getattr(opts, "s_noise", p.s_noise)

            if "s_churn" in extra_params_kwargs and s_churn != self.s_churn:
                extra_params_kwargs["s_churn"] = s_churn
                p.s_churn = s_churn
                p.extra_generation_params["Sigma churn"] = s_churn
            if "s_tmin" in extra_params_kwargs and s_tmin != self.s_tmin:
                extra_params_kwargs["s_tmin"] = s_tmin
                p.s_tmin = s_tmin
                p.extra_generation_params["Sigma tmin"] = s_tmin
            if "s_tmax" in extra_params_kwargs and s_tmax != self.s_tmax:
                extra_params_kwargs["s_tmax"] = s_tmax
                p.s_tmax = s_tmax
                p.extra_generation_params["Sigma tmax"] = s_tmax
            if "s_noise" in extra_params_kwargs and s_noise != self.s_noise:
                extra_params_kwargs["s_noise"] = s_noise
                p.s_noise = s_noise
                p.extra_generation_params["Sigma noise"] = s_noise

        return extra_params_kwargs

    def create_noise_sampler(self, x, sigmas, p):
        # manually create noise sampler to enable deterministic results across different batch sizes
        from k_diffusion.sampling import BrownianTreeNoiseSampler

        sigma_min, sigma_max = sigmas[sigmas > 0].min(), sigmas.max()
        current_iter_seeds = p.all_seeds[p.iteration * p.batch_size : (p.iteration + 1) * p.batch_size]
        return BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=current_iter_seeds)

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        raise NotImplementedError()

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        raise NotImplementedError()

    def add_infotext(self, p):
        if self.model_wrap_cfg.padded_cond_uncond:
            p.extra_generation_params["Pad conds"] = True

        if self.model_wrap_cfg.padded_cond_uncond_v0:
            p.extra_generation_params["Pad conds v0"] = True
