"""Prepare text conditioning for a bounded group before its first denoising pass"""

import logging
from copy import copy
from itertools import batched
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from backend.args import dynamic_args
from backend.logging import setup_logger
from modules import shared

logger = logging.getLogger("batching")
setup_logger(logger)


def group_size(p: "StableDiffusionProcessing") -> int:
    if getattr(p, "enable_hr", False) or p.is_hr_pass or p.refiner_checkpoint not in (None, "None", "none", ""):
        return 1

    # Scripts group jobs before process_images applies per-request overrides
    size = p.override_settings.get("deferred_sampling_group_size", shared.opts.deferred_sampling_group_size)
    return min(32, max(1, int(size)))


def _uses_image_reference(p: "StableDiffusionProcessing") -> bool:
    from modules.processing import StableDiffusionProcessingImg2Img

    if not isinstance(p, StableDiffusionProcessingImg2Img) or not dynamic_args.can_reference():
        return False

    if dynamic_args.moss:
        return shared.opts.moss_do_reference != "Disable"
    for family in ("klein", "qwen21", "anima", "krea2"):
        if getattr(dynamic_args, family):
            return getattr(shared.opts, f"{family}_do_reference")

    # Kontext, Qwen-Image-Edit, Wan I2V
    return True


def grouped_jobs(jobs, size, prepare):
    """Preview the first batch of each upcoming job without running its scripts"""
    for chunk in batched(jobs, size):
        group = None
        if len(chunk) > 1:
            group = ConditioningBatch((prepare(job), 0) for job in chunk[1:])
        for job in chunk:
            yield job, group


class _CacheFull(Exception):
    """Stop preparation even when the parser is midway through an `AND` prompt"""


class ConditioningBatch:
    """Stand in for the encoder in the prompt parser, scoped to one group"""

    def __init__(self, upcoming):
        self.upcoming = upcoming
        self.cache = {}
        self.remaining = 256 * 1024**2
        self.context = None
        self.preparing = False

    def get_learned_conditioning(self, texts):
        if self.preparing and not self.remaining:
            raise _CacheFull

        # TI metadata can accumulate across AND components of the same prompt
        params = dynamic_args.last_extra_generation_params
        key = (tuple(texts), texts.is_negative_prompt, texts.width, texts.height, texts.distilled_cfg_scale, tuple(params.items()))
        if key in self.cache:
            values, indices, spec, metadata = self.cache[key]
            params.update(metadata)
            restored = [v if self.preparing else v.to(device, copy=True) for v, device in values]
            return tree_unflatten([restored[i] for i in indices], spec)

        result = shared.sd_model.get_learned_conditioning(texts)
        if not self.remaining:
            return result

        tensors, spec = tree_flatten(result)

        views = {}
        unique = []
        indices = []
        size = 0
        for t in tensors:
            if not torch.is_tensor(t) or t.layout != torch.strided:
                self.remaining = 0
                return result
            view = (t.device, t.dtype, t.data_ptr(), t.shape, t.stride(), t.is_conj(), t.is_neg())
            if view not in views:
                size += t.nbytes
                if size > self.remaining:
                    self.remaining = 0
                    return result
                views[view] = len(unique)
                unique.append(t)
            indices.append(views[view])

        try:
            # Copy slices so a short prompt cannot retain a full encoder allocation
            values = [(t.to("cpu", copy=True, memory_format=torch.contiguous_format), t.device) for t in unique]
        except (MemoryError, RuntimeError):
            self.remaining = 0
            return result
        self.cache[key] = values, indices, spec, params.copy()
        self.remaining -= size
        return tree_unflatten([values[i][0] for i in indices], spec) if self.preparing else result

    def setup_conds(self, p: "StableDiffusionProcessing"):
        upcoming, self.upcoming = self.upcoming, None
        model = p.sd_model

        # Check after model reload and overrides, even if an earlier batch consumed the reference
        if dynamic_args.wan or dynamic_args.is_referencing or dynamic_args.ref_latents or model.ref_latents or model.ini_latent is not None or _uses_image_reference(p) or getattr(p, "enable_hr", False) or p.refiner_checkpoint_info:
            return p.setup_conds()

        patcher = model.forge_objects.clip.patcher
        if patcher.object_patches or patcher.weight_wrapper_patches:
            return p.setup_conds()

        opts = shared.opts
        context = (
            patcher.patches_uuid,
            model.current_lora_hash,
            p.extra_network_data,
            opts.CLIP_stop_at_last_layers,
            opts.emphasis,
            opts.sdxl_crop_left,
            opts.sdxl_crop_top,
            opts.sdxl_zero_neg,
            opts.comma_padding_backtrack,
            opts.neta_template_positive,
            opts.neta_template_negative,
        )
        if self.context is not None and context != self.context:
            return p.setup_conds()

        self.context = context
        p._conditioning_batch = self
        try:
            p.setup_conds()
        finally:
            p._conditioning_batch = None

        if upcoming is None:
            return

        # Only the real iteration runs hooks, activates networks and publishes metadata
        saved_params, saved_comments = model.extra_generation_params, model.comments
        model.extra_generation_params, model.comments = {}, []
        self.preparing = True
        try:
            cached_c, cached_uc = p.cached_c.copy(), p.cached_uc.copy()
            for source, n in upcoming:
                if not self.remaining or shared.state.interrupted or shared.state.stopping_generation or shared.state.skipped:
                    break
                if source.override_settings.get("sd_model_checkpoint") != p.override_settings.get("sd_model_checkpoint"):
                    break
                future = copy(source)
                if source is not p:
                    future.setup_prompts()
                start = n * future.batch_size
                future.prompts = future.all_prompts[start : start + future.batch_size]
                future.negative_prompts = future.all_negative_prompts[start : start + future.batch_size]
                future.parse_extra_network_prompts()
                if not future.prompts or future.extra_network_data != p.extra_network_data:
                    break
                future.cached_c, future.cached_uc = cached_c, cached_uc
                future._conditioning_batch = self
                future.setup_conds()
        except _CacheFull:
            pass
        except Exception as e:
            logger.warning(f"Could not prepare upcoming conditioning, continuing on demand...\n{e}")
        finally:
            self.preparing = False
            dynamic_args.last_extra_generation_params.clear()
            model.extra_generation_params, model.comments = saved_params, saved_comments
