import math

import torch

from backend import args, attention, memory_management
from backend.modules.k_prediction import k_prediction_from_diffusers_scheduler
from backend.utils import pack_latents, unpack_latents


class KModel(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, diffusers_scheduler, config, k_predictor):
        super().__init__()

        self.config = config

        self.storage_dtype = model.storage_dtype
        self.computation_dtype = model.computation_dtype

        _store = f"storage: {self.storage_dtype}"
        _compute = f"computation: {self.computation_dtype}"

        if args.dynamic_args.ops.endswith("FP8"):
            _compute += f" + {torch.float8_e4m3fn}"
        if args.dynamic_args.ops.startswith("Mixed"):
            _compute = "computation: Mixed"

        memory_management.logger.info(f"Diffusion Model: {{{_store}, {_compute}}}")

        self.diffusion_model = model
        self.diffusion_model.eval()
        self.diffusion_model.requires_grad_(False)

        if diffusers_scheduler is not None:
            self.predictor = k_prediction_from_diffusers_scheduler(diffusers_scheduler)
        else:
            self.predictor = k_predictor

    def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        sigma = t
        xc = self.predictor.calculate_input(sigma, x)
        if c_concat is not None:
            xc = torch.cat([xc] + [c_concat], dim=1)

        context = c_crossattn
        dtype = self.computation_dtype

        xc = xc.to(dtype)
        t = self.predictor.timestep(t).float()
        context = context.to(dtype)
        extra_conds = {}
        for o in kwargs:
            extra = kwargs[o]
            if hasattr(extra, "dtype"):
                if extra.dtype != torch.int and extra.dtype != torch.long:
                    extra = extra.to(dtype)
            extra_conds[o] = extra

        latent_shapes = extra_conds.pop("latent_shapes", None)
        if latent_shapes is None:
            latent_shapes = transformer_options.get("latent_shapes", None)
        if latent_shapes is not None and len(latent_shapes) > 1:
            xc = unpack_latents(xc.flatten(2), latent_shapes)

        model_output = self.diffusion_model(xc, t, context=context, control=control, transformer_options=transformer_options, **extra_conds)
        if isinstance(model_output, (list, tuple)) and len(model_output) > 1:
            model_output, _ = pack_latents(model_output)
            model_output = model_output.view_as(x)
        model_output = model_output.float()
        return self.predictor.calculate_denoised(sigma, model_output, x)

    def memory_required(self, input_shape: list[int]) -> float:
        """https://github.com/comfyanonymous/ComfyUI/blob/v0.3.64/comfy/model_base.py#L354"""
        input_shapes = [input_shape]
        area = sum(map(lambda input_shape: input_shape[0] * math.prod(input_shape[2:]), input_shapes))

        if attention.attention_function is attention.attention_basic:
            _size = 8
        elif args.dynamic_args.ops.startswith("Mixed"):
            _size = 1
        else:
            _size = memory_management.dtype_size(self.computation_dtype)

        return (area * _size * 0.02 * self.config.memory_usage_factor) * (1024 * 1024)
