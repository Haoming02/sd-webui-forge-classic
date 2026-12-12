import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.minimax_engine import MiniMaxH3Engine


class MiniMaxH3(ForgeDiffusionEngine):
    matched_guesses = [model_list.MiniMaxH3, model_list.MiniMaxH3Image]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"qwen3vl_32b": huggingface_components["text_encoder"]}, tokenizer_dict={"qwen3vl_32b": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_wan=True)

        self.audio_vae = huggingface_components.get("audio_vae", None)

        k_predictor = self._get_predictor()
        self._set_scheduler(vae, huggingface_components["scheduler"])

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine_minimax = MiniMaxH3Engine(
            text_encoder=clip.cond_stage_model.qwen3vl_32b,
            tokenizer=clip.tokenizer.qwen3vl_32b,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_wan = True
        self.use_shift = True

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine_minimax(prompt)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_minimax.tokenize(prompt))
        return token_count, max(999, token_count)
