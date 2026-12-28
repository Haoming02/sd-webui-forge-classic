# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/minimax.py

import torch

from backend.args import dynamic_args
from backend.text_processing import emphasis

from ._comfy import EMBEDDINGS, INF, TOKEN_WEIGHTS, SDClipModel, SDTokenizer

VISION_START = 151652
VISION_END = 151653
# FL2VA/Ref2VA tokenizer_config extends Qwen with these, ids fixed by the released tokenizer
MINIMAX_EXTRA_TOKENS = {"<d>": 151669, "</d>": 151670, "<|cutoff|>": 151671,
                        "<|lyrics_start|>": 151672, "<|lyrics_end|>": 151673,
                        "<|caption_start|>": 151674, "<|caption_end|>": 151675}


class MiniMaxH3Engine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="last", layer_idx=None, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=False, return_attention_masks=False)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)
        tokenizer.add_special_tokens({"additional_special_tokens": list(MINIMAX_EXTRA_TOKENS)})

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    def tokenize(self, texts: str | list[str]) -> EMBEDDINGS | list[EMBEDDINGS]:
        if isinstance(texts, str):
            return self.tokenizer.tokenizer(texts)["input_ids"]
        else:
            return [self.tokenizer.tokenizer(t)["input_ids"] for t in texts]

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor]) -> TOKEN_WEIGHTS:
        entries = []

        def add_text(s):
            if not s:
                return
            entries.extend(self.tokenizer.tokenize_with_weights(s, disable_weights=True)[0])

        def add_vision(data):
            entries.append((VISION_START, 1.0))
            entries.append(({"type": "image", "data": data, "original_type": "image"}, 1.0))
            entries.append((VISION_END, 1.0))

        for i, img in enumerate(images):
            add_text("<Picture %d>: " % (i + 1))
            add_vision(img)

        add_text(text)
        if len(entries) == 0:
            entries.append((151643, 1.0))
        return [entries]

    def __call__(self, texts: list[str], images=()):
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs = []
        cache = {}

        for line in texts:
            if line not in cache:
                chunk = self._tokenize_with_weights(line, images)
                cond = self.text_encoder.encode_token_weights(chunk)[0][0]
                if images:
                    # The first-frame vision block includes both Qwen boundary tokens.
                    start = chunk[0].index((VISION_START, 1.0))
                    end = chunk[0].index((VISION_END, 1.0)) + 1
                    tags = torch.ones(cond.shape[0], dtype=torch.long)
                    tags[start : end + cond.shape[0] - len(chunk[0])] = 0
                    cond = {"crossattn": cond, "vector": tags}
                cache[line] = cond

            zs.append(cache[line])

        return zs
