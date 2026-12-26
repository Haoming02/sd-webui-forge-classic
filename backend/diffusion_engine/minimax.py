import math

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.base import ModelPatcher
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.minimax_engine import MiniMaxH3Engine
from backend.utils import unpack_latents


class MiniMaxH3(ForgeDiffusionEngine):
    fps = 24
    matched_guesses = [model_list.MiniMaxH3, model_list.MiniMaxH3Image]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"qwen3vl_32b": huggingface_components["text_encoder"]}, tokenizer_dict={"qwen3vl_32b": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_wan=True)

        self.is_audio_video = type(estimated_config) is model_list.MiniMaxH3
        if self.is_audio_video:
            audio = huggingface_components["audio_vae"].eval().to(vae.vae_dtype)
            self.audio_vae = ModelPatcher(audio, load_device=vae.device, offload_device=memory_management.vae_offload_device())
            self.audio_shift = estimated_config.sampling_settings["audio_shift"]

        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        unet.model_options["disable_cfg_batching"] = True

        self.text_processing_engine_minimax = MiniMaxH3Engine(
            text_encoder=clip.cond_stage_model.qwen3vl_32b,
            tokenizer=clip.tokenizer.qwen3vl_32b,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_wan = True
        self.use_shift = True

    @staticmethod
    def fix_dimensions(width, height):
        return max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)

    @staticmethod
    def align_frames(length):
        return 5 + 17 * max(0, math.ceil((length - 5) / 17))

    def video_shapes(self, width, height, frames):
        # Keep Forge's BCHW sampler interface while the DiT sees two native tensors.
        video_t = 2 + (frames - 5) // 17 * 5
        audio_t = round(frames * self.audio_vae.model.latents_per_second / self.fps)
        ratio = self.first_stage_model.vae_ratio
        video = (1, self.forge_objects.vae.latent_channels, video_t, height // ratio, width // ratio)
        audio = (1, self.audio_vae.model.config.latent_channels, 2, audio_t)
        return video, audio

    def prepare_video(self, shapes, seed, first_frame=None):
        payload = {"seed": seed}
        if first_frame is not None:
            payload["keyframes"] = [{"resolved_frame_index": 0, "latent": first_frame}]
            payload["cond_video_latents"] = [first_frame]

        unet = self.forge_objects.unet
        unet.set_transformer_option("latent_shapes", shapes)
        unet.set_transformer_option("minimax_payload", payload)
        unet.set_transformer_option("minimax_h3_sigma_shift_audio", self.audio_shift)

    def set_shift(self, shift, width, height):
        if shift <= 0:
            raise ValueError("MiniMax-H3 requires a positive shift.")
        shift = super().set_shift(shift, width, height)
        if self.is_audio_video:
            self.forge_objects.unet.set_transformer_option("minimax_h3_sigma_shift_video", shift)
        return shift

    def unpack_video(self, samples):
        shapes = self.forge_objects.unet.model_options["transformer_options"]["latent_shapes"]
        return unpack_latents(samples.flatten(2), shapes)

    @torch.inference_mode()
    def decode_video(self, samples):
        video, audio = self.unpack_video(samples)
        vae = self.forge_objects.vae
        model = self.audio_vae.model
        memory_management.load_models_gpu([self.audio_vae], force_full_load=True)
        scale = self.forge_objects.unet.model.predictor.shift / self.audio_shift
        waveform = model.decode((audio / scale).to(device=vae.device, dtype=vae.vae_dtype))[0].float().cpu()

        # The H3 decoder handles spatial tiling and writes temporal chunks directly to CPU.
        memory_management.load_models_gpu([vae.patcher], force_full_load=True)
        decoder = vae.first_stage_model
        output = torch.empty(decoder.decode_output_shape(video.shape), dtype=torch.float32, device="cpu")
        decoder.decode(video.to(device=vae.device, dtype=vae.vae_dtype), output_buffer=output)
        # Match the last audio sample to the clip duration after rounding to 40 Hz latents.
        length = round(output.shape[2] * model.sample_rate / self.fps)
        waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[-1]))
        return output[0].transpose(0, 1), (waveform.T.contiguous().numpy(), model.sample_rate)

    @torch.inference_mode()
    def encode_first_frame(self, image):
        vae = self.forge_objects.vae
        self.ini_latent = image.movedim(1, -1).cpu()
        memory_management.load_models_gpu([vae.patcher], force_full_load=True)
        return vae.first_stage_model.encode(image.to(device=vae.device, dtype=vae.vae_dtype) * 2 - 1).cpu()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        if self.ini_latent is not None and not getattr(prompt, "is_negative_prompt", False):
            return self.text_processing_engine_minimax(prompt, images=[self.ini_latent])
        return self.text_processing_engine_minimax(prompt)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_minimax.tokenize(prompt))
        return token_count, max(999, token_count)
