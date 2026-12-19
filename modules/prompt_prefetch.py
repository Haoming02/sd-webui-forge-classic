"""Job-local text-only conditioning for multi-batch txt2img."""

import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import torch

from backend import memory_management
from backend.logging import setup_logger
from modules import extra_networks, prompt_parser, shared

logger = logging.getLogger("prompt_prefetch")
setup_logger(logger)


def upcoming_texts(p, stop):
    """Expand schedules on the main thread without running scripts ahead of time."""
    for batch in range(p.iteration + 1, stop):
        start = batch * p.batch_size
        end = start + p.batch_size
        positive, networks = extra_networks.parse_prompts(p.all_prompts[start:end])
        if networks != p.extra_network_data:
            break
        _, positive, _ = prompt_parser.get_multicond_prompt_list(positive)
        prompts = list(positive)
        if p.cfg_scale != 1:
            prompts.extend(p.all_negative_prompts[start:end])
        for schedule in prompt_parser.get_learned_conditioning_prompt_schedules(prompts, p.firstpass_steps):
            for _, text in schedule:
                yield text


class PromptPrefetch:
    byte_limit = 256 * 1024**2

    def __init__(self, group_size):
        self.group_size = group_size
        self.key = None
        self.cache = OrderedDict()
        self.used = 0
        self.disabled = False
        self.patcher = None

    def store(self, text, tensor, *, speculative=False):
        size = tensor.numel() * tensor.element_size()
        if size > self.byte_limit:
            return False
        while self.used + size > self.byte_limit:
            if speculative:
                return False
            _, old = self.cache.popitem(last=False)
            self.used -= old.numel() * old.element_size()

        # A slice can retain the entire encoder output. Store only the visible elements.
        try:
            self.cache[text] = tensor.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        except (RuntimeError, MemoryError):
            self.disable()
            return False
        self.used += size
        return True

    def load_encoder(self):
        if self.patcher is not None:
            memory_management.load_model_gpu(self.patcher)
            self.patcher = None

    def encode(self, texts, encode):
        result = []
        for text in texts:
            if text in self.cache:
                self.cache.move_to_end(text)
                tensor = self.cache[text].to(device=memory_management.intermediate_device(), copy=True)
            else:
                self.load_encoder()
                tensor = encode([text])[0]
                self.store(text, tensor)
            result.append(tensor)
        return result

    def setup_conds(self, p):
        model = p.sd_model
        if self.disabled or not hasattr(model, "can_prefetch_prompts") or not model.can_prefetch_prompts():
            p.setup_conds()
            return

        patcher = model.forge_objects.clip.patcher
        if patcher.object_patches or patcher.weight_wrapper_patches:
            p.setup_conds()
            return

        key = (patcher.patches_uuid, shared.opts.CLIP_stop_at_last_layers)
        if key != self.key:
            self.cache.clear()
            self.used = 0
            self.key = key

        self.patcher = patcher
        previous = model.prompt_cache
        model.prompt_cache = self
        try:
            p.setup_conds()
        finally:
            model.prompt_cache = previous

        if self.disabled or p.iteration % self.group_size:
            return

        try:
            stop = min(p.iteration + self.group_size, p.n_iter)
            texts = list(dict.fromkeys(t for t in upcoming_texts(p, stop) if t not in self.cache))
            if not texts:
                return
            # The loader is shared with sampling. Only run inference in the worker.
            self.load_encoder()
            encoder = model.text_processing_engine_qwen
            device = patcher.load_device
            unet_device = model.forge_objects.unet.load_device
            if device.type == unet_device.type == "cuda" and device != unet_device:
                def run(cancel):
                    try:
                        with torch.cuda.device(device), torch.inference_mode():
                            self.prefetch(encoder, texts, cancel)
                    except Exception:
                        self.disable()

                return run

            self.prefetch(encoder, texts, Event())
        except Exception:
            self.disable()

    def prefetch(self, encoder, texts, cancel):
        for text in texts:
            if cancel.is_set() or shared.state.interrupted or shared.state.stopping_generation or shared.state.skipped:
                break
            # Speculative prompts must not update the current image's generation metadata.
            if self.used >= self.byte_limit or not self.store(text, encoder.encode([text])[0], speculative=True):
                break

    def disable(self):
        self.disabled = True
        self.cache.clear()
        self.used = 0
        logger.warning("Prompt prefetch failed, falling back to on-demand encoding", exc_info=True)


@contextmanager
def during_sampling(work):
    if work is None:
        yield
        return

    cancel = Event()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="prompt-prefetch") as executor:
        future = executor.submit(work, cancel)
        try:
            yield
        except BaseException:
            cancel.set()
            raise
        finally:
            try:
                future.result()
            except Exception:
                logger.warning("Background prompt prefetch failed, continuing on demand", exc_info=True)
