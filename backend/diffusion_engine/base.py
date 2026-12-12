import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from diffusers import SchedulerMixin

    from backend.patcher.clip import CLIP
    from backend.patcher.unet import UnetPatcher
    from backend.patcher.vae import VAE
    from modules_forge.packages.huggingface_guess.model_list import BASE

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from safetensors.torch import save_file

from backend import memory_management, utils
from backend.args import args, dynamic_args
from backend.misc.image_resize import resize_reference
from backend.modules.k_prediction import PredictionDiscreteFlow, PredictionFlux


class ForgeObjects:
    def __init__(self, unet, clip, vae, clipvision):
        self.unet: "UnetPatcher" = unet
        self.clip: "CLIP" = clip
        self.vae: "VAE" = vae
        self.clipvision = clipvision

    def shallow_copy(self):
        return ForgeObjects(self.unet, self.clip, self.vae, self.clipvision)


class ForgeDiffusionEngine:
    matched_guesses = []

    def __init__(self, estimated_config: "BASE", huggingface_components: dict[str, "torch.nn.Module"]):
        huggingface_components["vae"].latent_format = estimated_config.latent_format

        self.model_config: "BASE" = estimated_config
        self.is_inpaint: bool = estimated_config.inpaint_model()

        self.forge_objects: "ForgeObjects" = None
        self.forge_objects_original: "ForgeObjects" = None
        self.forge_objects_after_applying_lora: "ForgeObjects" = None

        self.current_lora_hash = str([])

        self.tiling_enabled = False
        self.use_distilled_cfg_scale = False
        self.use_shift = False
        self.is_sd1 = False
        self.is_sdxl = False
        self.is_audio_video = False
        self.is_wan = False  # affects the usage of WanVAE (B, C, T, H, W)

        self.ini_latent: "torch.Tensor" = None  # image from img2img input
        self.ref_latents: list["torch.Tensor"] = []  # images from ImageStitch
        self._sampling: "Sampling" = None

    def _get_predictor(self) -> PredictionDiscreteFlow | PredictionFlux:
        if self.model_config.model_type.name == "FLOW":
            return PredictionDiscreteFlow(self.model_config)
        else:
            return PredictionFlux(self.model_config)

    def _set_scheduler(self, vae: "VAE", scheduler: "SchedulerMixin"):
        if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler) or not scheduler.use_dynamic_shifting:
            return

        self._sampling = Sampling(
            vae.downscale_ratio if isinstance(vae.downscale_ratio, int) else 8,
            scheduler.base_shift,
            scheduler.max_shift,
            scheduler.base_image_seq_len,
            scheduler.max_image_seq_len,
            scheduler.time_shift_type,
        )

    def set_clip_skip(self, clip_skip):
        pass

    def get_first_stage_encoding(self, x):
        return x

    @abstractmethod
    def get_learned_conditioning(self, prompt: list[str]):
        raise NotImplementedError

    @abstractmethod
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        raise NotImplementedError

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor, *, multiple: int = -1):
        if multiple < 1:
            return self._encode_first_stage(x)

        reference = resize_reference(x[:1], multiple)
        if dynamic_args.is_referencing:
            self.store_reference(self._encode_first_stage(reference).cpu())
            return

        samples = self._encode_first_stage(x)
        latent = samples[:1].clone() if reference.shape[-2:] == x.shape[-2:] else self._encode_first_stage(reference)
        self.store_reference(latent.cpu())
        return samples

    def _encode_first_stage(self, x: torch.Tensor):
        if self.is_wan:  # otherwise image batch turns into video...
            samples: list[torch.Tensor] = []
            for i in range(x.size(0)):
                start_image = x[i : i + 1].movedim(1, -1).mul(0.5).add(0.5)
                sample = self.forge_objects.vae.encode(start_image)
                sample = self.forge_objects.vae.first_stage_model.process_in(sample)
                samples.append(sample)
            return torch.cat(samples, dim=0).to(x)
        else:
            start_image = x.movedim(1, -1).mul(0.5).add(0.5)
            sample = self.forge_objects.vae.encode(start_image)
            sample = self.forge_objects.vae.first_stage_model.process_in(sample)
            return sample.to(x)

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor):
        sample = self.forge_objects.vae.first_stage_model.process_out(x)
        sample = self.forge_objects.vae.decode(sample).movedim(-1, (2 if self.is_wan else 1)).mul_(2.0).sub_(1.0)
        return sample.to(x)

    def is_webui_legacy_model(self):
        return self.is_sd1 or self.is_sdxl

    @property
    def first_stage_model(self):
        try:
            return self.forge_objects.vae.first_stage_model
        except Exception:
            return None

    @property
    def cond_stage_model(self):
        try:
            return self.forge_objects.clip.cond_stage_model
        except Exception:
            return None

    def clear_references(self):
        # called by ImageStitch
        self.ref_latents.clear()
        memory_management.soft_empty_cache()

    def store_reference(self, reference: torch.Tensor):
        if dynamic_args.is_referencing:
            self.ref_latents.append(reference)
        else:
            self.ini_latent = reference

    def set_shift(self, shift: float, width: int, height: int) -> float:
        if not self.use_shift:
            return None

        predictor = self.forge_objects.unet.model.predictor
        if args.automatic_shift and self._sampling is not None:
            shift = self._sampling.calculate_shift(width, height)
            # PredictionFlux takes log(alpha), while PredictionDiscreteFlow takes alpha directly.
            if self._sampling.time_shift_type == "exponential" and isinstance(predictor, PredictionDiscreteFlow):
                shift = math.exp(shift)
            elif self._sampling.time_shift_type == "linear" and isinstance(predictor, PredictionFlux):
                shift = math.log(shift)

        predictor.set_parameters(shift=shift)
        memory_management.logger.debug(f"Shift: {shift}")
        return shift

    def save_unet(self, filename: str) -> str:
        sd = utils.get_state_dict_after_quant(self.forge_objects.unet.model.diffusion_model)
        save_file(sd, filename)
        return filename

    def save_checkpoint(self, filename: str) -> str:
        sd = {}

        sd.update(self.model_config.process_unet_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.unet.model.diffusion_model)))
        sd.update(self.model_config.process_clip_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.clip.cond_stage_model)))
        sd.update(self.model_config.process_vae_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.vae.first_stage_model)))

        save_file(sd, filename)
        return filename


@dataclass
class Sampling:
    ratio: int
    base_shift: float
    max_shift: float
    base_image_seq_len: int
    max_image_seq_len: int
    time_shift_type: str

    def calculate_shift(self, width: int, height: int) -> float:
        seq_len = width * height / (self.ratio * self.ratio)
        return self.base_shift + (self.max_shift - self.base_shift) * (seq_len - self.base_image_seq_len) / (self.max_image_seq_len - self.base_image_seq_len)
