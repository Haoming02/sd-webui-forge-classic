# https://github.com/Comfy-Org/ComfyUI/blob/v0.38.0/comfy/model_detection.py

import json
import logging

import torch

from . import model_list


def count_blocks(state_dict_keys: list[str], prefix_string: str) -> int:
    count = 0
    while True:
        c = False
        for k in state_dict_keys:
            if k.startswith(prefix_string.format(count)):
                c = True
                break
        if c == False:
            break
        count += 1
    return count


def calculate_transformer_depth(prefix, state_dict_keys, state_dict):
    context_dim = None
    use_linear_in_transformer = False

    transformer_prefix = prefix + "1.transformer_blocks."
    transformer_keys = sorted(list(filter(lambda a: a.startswith(transformer_prefix), state_dict_keys)))
    if len(transformer_keys) > 0:
        last_transformer_depth = count_blocks(state_dict_keys, transformer_prefix + "{}")
        context_dim = int(state_dict["{}0.attn2.to_k.weight".format(transformer_prefix)].shape[1])
        use_linear_in_transformer = len(state_dict["{}1.proj_in.weight".format(prefix)].shape) == 2
        time_stack = "{}1.time_stack.0.attn1.to_q.weight".format(prefix) in state_dict or "{}1.time_mix_blocks.0.attn1.to_q.weight".format(prefix) in state_dict
        time_stack_cross = "{}1.time_stack.0.attn2.to_q.weight".format(prefix) in state_dict or "{}1.time_mix_blocks.0.attn2.to_q.weight".format(prefix) in state_dict
        return last_transformer_depth, context_dim, use_linear_in_transformer, time_stack, time_stack_cross
    return None


def detect_unet_config(state_dict: dict, key_prefix: str, metadata: dict = None) -> dict:
    state_dict_keys = list(state_dict.keys())

    if "{}cap_embedder.1.weight".format(key_prefix) in state_dict_keys and ("{}noise_refiner.0.attention.k_norm.weight".format(key_prefix) in state_dict_keys or "{}layers.0.attention.to_out.0.qweight".format(key_prefix) in state_dict_keys):  # Lumina 2
        dit_config = {}
        dit_config["image_model"] = "lumina2"
        dit_config["patch_size"] = 2
        dit_config["in_channels"] = 16
        w = state_dict["{}cap_embedder.1.weight".format(key_prefix)]
        dit_config["dim"] = int(w.shape[0])
        dit_config["cap_feat_dim"] = int(w.shape[1])
        dit_config["n_layers"] = count_blocks(state_dict_keys, "{}layers.".format(key_prefix) + "{}.")
        dit_config["qk_norm"] = True

        if dit_config["dim"] == 2304:  # Original Lumina 2
            dit_config["n_heads"] = 24
            dit_config["n_kv_heads"] = 8
            dit_config["axes_dims"] = [32, 32, 32]
            dit_config["axes_lens"] = [300, 512, 512]
            dit_config["rope_theta"] = 10000.0
            dit_config["ffn_dim_multiplier"] = 4.0
        elif dit_config["dim"] == 3840:  # Z-image
            dit_config["nunchaku"] = "{}layers.0.attention.to_out.0.qweight".format(key_prefix) in state_dict_keys
            dit_config["n_heads"] = 30
            dit_config["n_kv_heads"] = 30
            dit_config["axes_dims"] = [32, 48, 48]
            dit_config["axes_lens"] = [1536, 512, 512]
            dit_config["rope_theta"] = 256.0
            dit_config["ffn_dim_multiplier"] = 8.0 / 3.0
            dit_config["z_image_modulation"] = True
            dit_config["time_scale"] = 1000.0
            try:
                dit_config["allow_fp16"] = torch.std(state_dict["{}layers.{}.ffn_norm1.weight".format(key_prefix, dit_config["n_layers"] - 2)], unbiased=False).item() < 0.42
            except Exception:
                pass
            if "{}cap_pad_token".format(key_prefix) in state_dict_keys:
                dit_config["pad_tokens_multiple"] = 32

        return dit_config

    if "{}head.modulation".format(key_prefix) in state_dict_keys:  # Wan 2.1
        dit_config = {}
        dit_config["image_model"] = "wan2.1"
        dim = int(state_dict["{}head.modulation".format(key_prefix)].shape[-1])
        out_dim = int(state_dict["{}head.head.weight".format(key_prefix)].shape[0]) // 4
        dit_config["dim"] = int(dim)
        dit_config["out_dim"] = int(out_dim)
        dit_config["num_heads"] = int(dim // 128)
        dit_config["ffn_dim"] = int(state_dict["{}blocks.0.ffn.0.weight".format(key_prefix)].shape[0])
        dit_config["num_layers"] = count_blocks(state_dict_keys, "{}blocks.".format(key_prefix) + "{}.")
        dit_config["patch_size"] = (1, 2, 2)
        dit_config["freq_dim"] = 256
        dit_config["window_size"] = (-1, -1)
        dit_config["qk_norm"] = True
        dit_config["cross_attn_norm"] = True
        dit_config["eps"] = 1e-6
        dit_config["in_dim"] = int(state_dict["{}patch_embedding.weight".format(key_prefix)].shape[1])
        if "{}img_emb.proj.0.bias".format(key_prefix) in state_dict_keys:
            dit_config["model_type"] = "i2v"
        else:
            dit_config["model_type"] = "t2v"
        flf_weight = state_dict.get("{}img_emb.emb_pos".format(key_prefix))
        if flf_weight is not None:
            dit_config["flf_pos_embed_token_number"] = int(flf_weight.shape[1])
        return dit_config

    if "{}single_transformer_blocks.0.mlp_fc1.qweight".format(key_prefix) in state_dict_keys:  # SVDQ Flux
        dit_config = {"nunchaku": True}
        dit_config["image_model"] = "flux"
        dit_config["guidance_embed"] = "{}time_text_embed.guidance_embedder.linear_1.weight".format(key_prefix) in state_dict_keys
        return dit_config

    if ("{}double_blocks.0.img_attn.norm.key_norm.scale".format(key_prefix) in state_dict_keys or "{}double_blocks.0.img_attn.norm.key_norm.weight".format(key_prefix) in state_dict_keys) and ("{}img_in.weight".format(key_prefix) in state_dict_keys or f"{key_prefix}distilled_guidance_layer.norms.0.scale" in state_dict_keys):  # Flux.1 / Flux.2
        dit_config = {}
        if "{}double_stream_modulation_img.lin.weight".format(key_prefix) in state_dict_keys:
            dit_config["image_model"] = "flux2"
            dit_config["axes_dim"] = [32, 32, 32, 32]
            dit_config["num_heads"] = 48
            dit_config["mlp_ratio"] = 3.0
            dit_config["theta"] = 2000
            dit_config["out_channels"] = 128
            dit_config["global_modulation"] = True
            dit_config["mlp_silu_act"] = True
            dit_config["qkv_bias"] = False
            dit_config["ops_bias"] = False
            dit_config["default_ref_method"] = "index"
            dit_config["ref_index_scale"] = 10.0
            dit_config["txt_ids_dims"] = [3]
            patch_size = 1
        else:
            dit_config["image_model"] = "flux"
            dit_config["axes_dim"] = [16, 56, 56]
            dit_config["num_heads"] = 24
            dit_config["mlp_ratio"] = 4.0
            dit_config["theta"] = 10000
            dit_config["out_channels"] = 16
            dit_config["qkv_bias"] = True
            dit_config["txt_ids_dims"] = []
            patch_size = 2

        dit_config["in_channels"] = 16
        dit_config["hidden_size"] = 3072
        dit_config["context_in_dim"] = 4096

        dit_config["patch_size"] = patch_size
        in_key = "{}img_in.weight".format(key_prefix)
        if in_key in state_dict_keys:
            w = state_dict[in_key]
            dit_config["in_channels"] = int(w.shape[1] // (patch_size * patch_size))
            dit_config["hidden_size"] = int(w.shape[0])

        txt_in_key = "{}txt_in.weight".format(key_prefix)
        if txt_in_key in state_dict_keys:
            w = state_dict[txt_in_key]
            dit_config["context_in_dim"] = int(w.shape[1])
            dit_config["hidden_size"] = int(w.shape[0])

        vec_in_key = "{}vector_in.in_layer.weight".format(key_prefix)
        if vec_in_key in state_dict_keys:
            dit_config["vec_in_dim"] = int(state_dict[vec_in_key].shape[1])
        else:
            dit_config["vec_in_dim"] = None

        dit_config["num_heads"] = int(dit_config["hidden_size"] // sum(dit_config["axes_dim"]))
        dit_config["depth"] = count_blocks(state_dict_keys, "{}double_blocks.".format(key_prefix) + "{}.")
        dit_config["depth_single_blocks"] = count_blocks(state_dict_keys, "{}single_blocks.".format(key_prefix) + "{}.")

        if "{}distilled_guidance_layer.0.norms.0.scale".format(key_prefix) in state_dict_keys or "{}distilled_guidance_layer.norms.0.scale".format(key_prefix) in state_dict_keys:  # Chroma
            dit_config["image_model"] = "chroma"
            dit_config["in_channels"] = 64
            dit_config["out_channels"] = 64
            dit_config["in_dim"] = 64
            dit_config["out_dim"] = 3072
            dit_config["hidden_dim"] = 5120
            dit_config["n_layers"] = 5
        else:
            dit_config["guidance_embed"] = "{}guidance_in.in_layer.weight".format(key_prefix) in state_dict_keys
            dit_config["yak_mlp"] = "{}double_blocks.0.img_mlp.gate_proj.weight".format(key_prefix) in state_dict_keys
            dit_config["txt_norm"] = "{}txt_norm.scale".format(key_prefix) in state_dict_keys

        return dit_config

    if "{}blocks.0.mlp.layer1.weight".format(key_prefix) in state_dict_keys:  # Anima
        dit_config = {}
        assert "{}llm_adapter.blocks.0.cross_attn.q_proj.weight".format(key_prefix) in state_dict_keys
        dit_config["image_model"] = "anima"
        dit_config["in_channels"] = int(state_dict["{}x_embedder.proj.1.weight".format(key_prefix)].shape[1] / 4) - 1
        assert dit_config["in_channels"] == 16
        dit_config["out_channels"] = 16
        dit_config["patch_spatial"] = 2
        dit_config["patch_temporal"] = 1
        dit_config["model_channels"] = int(state_dict["{}x_embedder.proj.1.weight".format(key_prefix)].shape[0])
        assert dit_config["model_channels"] == 2048
        dit_config["concat_padding_mask"] = True
        dit_config["crossattn_emb_channels"] = 1024
        dit_config["adaln_lora_dim"] = 256
        dit_config["num_blocks"] = count_blocks(state_dict_keys, "{}blocks.".format(key_prefix) + "{}.")
        dit_config["num_heads"] = 16
        dit_config["rope_h_extrapolation_ratio"] = 4.0
        dit_config["rope_w_extrapolation_ratio"] = 4.0
        dit_config["rope_t_extrapolation_ratio"] = 1.0

        return dit_config

    if (_lq_w_key := "{}lq_proj.latent_proj.0.weight".format(key_prefix)) in state_dict_keys:  # PiD
        v15: bool = "{}lq_proj.pit_head.weight".format(key_prefix) in state_dict_keys
        _gate_prefix = "{}lq_proj.gate_modules.".format(key_prefix)
        num_gates = len({k[len(_gate_prefix) :].split(".")[0] for k in state_dict_keys if k.startswith(_gate_prefix)})
        latent_proj_in_channels = int(state_dict[_lq_w_key].shape[1])
        dit_config = {"image_model": "pid"}
        dit_config["lq_hidden_dim"] = int(state_dict[_lq_w_key].shape[0])
        dit_config["lq_latent_channels"] = latent_proj_in_channels
        dit_config["latent_spatial_down_factor"] = 16 if latent_proj_in_channels >= 64 else 8
        if num_gates > 0:
            dit_config["lq_interval"] = (14 + num_gates - 1) // num_gates
        if v15:
            match latent_proj_in_channels:
                case 16:  # Flux & QwenImage
                    dit_config.update(
                        {
                            "lq_latent_channels": 16,
                            "latent_spatial_down_factor": 8,
                            "lq_latent_unpatchify_factor": 1,
                        }
                    )
                case 32:  # Flux2
                    dit_config.update(
                        {
                            "lq_latent_channels": 128,
                            "latent_spatial_down_factor": 16,
                            "lq_latent_unpatchify_factor": 2,
                        }
                    )

            gate_weight = int(state_dict["{}lq_proj.gate_modules.0.content_proj.weight".format(key_prefix)].shape[0])
            dit_config.update(
                {
                    "lq_conv_padding_mode": "replicate",
                    "lq_gate_per_token": gate_weight == 1,
                    "pit_lq_inject": True,
                    "rope_ref_h": 2048,
                    "rope_ref_w": 2048,
                }
            )
        return dit_config

    q21_keys = ["txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.attn.norm_q.weight", "img_in.weight", "proj_out.weight"]
    if all("{}{}".format(key_prefix, k) in state_dict_keys for k in q21_keys) and any("{}transformer_blocks.0.img_mlp.{}.weight".format(key_prefix, k) in state_dict_keys for k in ("gate_up", "proj")):  # Qwen Image 2.1
        dit_config = {}

        dit_config["image_model"] = "qwen_image21"
        head_dim = int(state_dict["{}transformer_blocks.0.attn.norm_q.weight".format(key_prefix)].shape[0])
        inner_dim = int(state_dict["{}img_in.weight".format(key_prefix)].shape[0])
        dit_config["in_channels"] = int(state_dict["{}img_in.weight".format(key_prefix)].shape[1])
        dit_config["out_channels"] = int(state_dict["{}proj_out.weight".format(key_prefix)].shape[0])
        dit_config["num_layers"] = count_blocks(state_dict_keys, "{}transformer_blocks.".format(key_prefix) + "{}.")
        dit_config["attention_head_dim"] = head_dim
        dit_config["num_attention_heads"] = inner_dim // head_dim
        dit_config["context_in_dim"] = int(state_dict["{}txt_in.text_norm.weight".format(key_prefix)].shape[0])

        gate_up = state_dict.get("{}transformer_blocks.0.img_mlp.gate_up.weight".format(key_prefix), None)
        if gate_up is not None:
            dit_config["mlp_ratio"] = int(gate_up.shape[0]) // 2 // inner_dim
        else:
            dit_config["mlp_ratio"] = int(state_dict["{}transformer_blocks.0.img_mlp.proj.weight".format(key_prefix)].shape[0]) // inner_dim
        dit_config["fused_mlp"] = gate_up is not None

        return dit_config

    if "{}shared_block_modulation.weight".format(key_prefix) in state_dict_keys and "{}layers.0.proj.ffn_up_gate.weight".format(key_prefix) in state_dict_keys:  # MOSS-Image
        dit_config = {}
        dit_config["image_model"] = "moss_image"
        dit_config["dim"] = int(state_dict["{}shared_block_modulation.weight".format(key_prefix)].shape[0]) // 6
        dit_config["ffn_dim"] = int(state_dict["{}layers.0.proj.ffn_up_gate.weight".format(key_prefix)].shape[0]) // 2
        dit_config["num_heads"] = dit_config["dim"] // 128
        dit_config["num_layers"] = count_blocks(state_dict_keys, "{}layers.".format(key_prefix) + "{}.")
        dit_config["fused_qkv"] = "{}layers.0.proj.qkv.weight".format(key_prefix) in state_dict_keys
        return dit_config

    if "{}txt_norm.weight".format(key_prefix) in state_dict_keys:  # Qwen Image
        _qweight: bool = "{}transformer_blocks.0.attn.to_qkv.qweight".format(key_prefix) in state_dict_keys
        dit_config = {"nunchaku": _qweight}
        dit_config["image_model"] = "qwen_image"
        dit_config["in_channels"] = int(state_dict["{}img_in.weight".format(key_prefix)].shape[1])
        dit_config["num_layers"] = count_blocks(state_dict_keys, "{}transformer_blocks.".format(key_prefix) + "{}.")
        return dit_config

    if "{}txtfusion.projector.weight".format(key_prefix) in state_dict_keys:  # Krea 2
        dit_config = {}
        dit_config["image_model"] = "krea2"
        head_dim = 128
        first_w = state_dict["{}first.weight".format(key_prefix)]
        dit_config["features"] = int(first_w.shape[0])
        dit_config["channels"] = int(first_w.shape[1]) // (2 * 2)
        dit_config["patch"] = 2
        dit_config["layers"] = count_blocks(state_dict_keys, "{}blocks.".format(key_prefix) + "{}.")
        dit_config["heads"] = int(state_dict["{}blocks.0.attn.wq.weight".format(key_prefix)].shape[0]) // head_dim
        dit_config["kvheads"] = int(state_dict["{}blocks.0.attn.wk.weight".format(key_prefix)].shape[0]) // head_dim
        dit_config["txtlayers"] = int(state_dict["{}txtfusion.projector.weight".format(key_prefix)].shape[1])
        dit_config["txtdim"] = int(state_dict["{}txtfusion.layerwise_blocks.0.prenorm.scale".format(key_prefix)].shape[0])
        return dit_config

    if "{}video_patch_proj.weight".format(key_prefix) in state_dict_keys and "{}condition_proj.weight".format(key_prefix) in state_dict_keys:  # MiniMax H3
        dit_config = {}
        audio = "{}audio_patch_proj.weight".format(key_prefix) in state_dict_keys  # the image checkpoints have no audio stream
        dit_config["image_model"] = "minimax_h3" if audio else "minimax_h3_image"
        dit_config["num_layers"] = count_blocks(state_dict_keys, "{}blocks.".format(key_prefix) + "{}.")
        dit_config["token_refiner_num_layers"] = count_blocks(state_dict_keys, "{}token_refiner.blocks.".format(key_prefix) + "{}.")
        dit_config["hidden_size"] = int(state_dict["{}video_patch_proj.weight".format(key_prefix)].shape[0])
        # a PDD checkpoint stacks pdd_steps output heads per stream (declared in its config metadata)
        pdd_steps = 1
        if metadata is not None and "config" in metadata:
            pdd_steps = json.loads(metadata["config"]).get("transformer", {}).get("pdd_steps", 1)
        dit_config["latents_dim"] = int(state_dict["{}final_layer.video_out.weight".format(key_prefix)].shape[0]) // (4 * pdd_steps)  # patch 1x2x2
        if audio:
            dit_config["audio_latents_dim"] = int(state_dict["{}final_layer.audio_out.weight".format(key_prefix)].shape[0]) // pdd_steps
        dit_config["attention_head_dim"] = int(state_dict["{}blocks.0.attn.q_norm.weight".format(key_prefix)].shape[0])
        qkv = state_dict["{}blocks.0.attn.qkv_proj.weight".format(key_prefix)]
        dit_config["num_attention_heads"] = int(qkv.shape[0]) // (3 * dit_config["attention_head_dim"])
        dit_config["ffn_hidden_size"] = int(state_dict["{}blocks.0.mlp.fc1.weight".format(key_prefix)].shape[0]) // 2
        dit_config["text_dim"] = int(state_dict["{}condition_proj.weight".format(key_prefix)].shape[1])
        table_key = "{}adaln_t_table".format(key_prefix)
        if table_key in state_dict_keys:
            # adaln shipped over a precomputed curve basis: the adaln linears span a small shared basis of the time-embedding curve (no time embedder)
            table = state_dict[table_key].shape  # [grid, k]
            dit_config["adaln_curve_grid"] = int(table[0])
            dit_config["time_embed_dim"] = int(table[1])
        else:
            te = state_dict["{}time_embedder.proj_in.weight".format(key_prefix)]
            dit_config["timestep_input_dim"] = int(te.shape[1])
            dit_config["time_embed_hidden_size"] = int(te.shape[0])
            dit_config["time_embed_dim"] = int(state_dict["{}time_embedder.proj_out.weight".format(key_prefix)].shape[0])
        dit_config["rope_inv_freq_len"] = int(state_dict["{}rope.inv_freq".format(key_prefix)].shape[0])
        dit_config["gate_compress"] = "{}blocks.0.attn.to_gate_compress.weight".format(key_prefix) in state_dict_keys  # VSA-trained
        if metadata is not None and "config" in metadata:
            dit_config.update(json.loads(metadata["config"]).get("transformer", {}))
        return dit_config

    if "{}input_blocks.0.0.weight".format(key_prefix) not in state_dict_keys:
        return None

    unet_config = {"use_checkpoint": False, "use_spatial_transformer": True}

    y_input = "{}label_emb.0.0.weight".format(key_prefix)
    if y_input in state_dict_keys:
        unet_config["num_classes"] = "sequential"
        unet_config["adm_in_channels"] = int(state_dict[y_input].shape[1])
    else:
        unet_config["adm_in_channels"] = None

    model_channels = int(state_dict["{}input_blocks.0.0.weight".format(key_prefix)].shape[0])
    in_channels = int(state_dict["{}input_blocks.0.0.weight".format(key_prefix)].shape[1])

    out_key = "{}out.2.weight".format(key_prefix)
    if out_key in state_dict:
        out_channels = int(state_dict[out_key].shape[0])
    else:
        out_channels = 4

    num_res_blocks = []
    channel_mult = []
    transformer_depth = []
    transformer_depth_output = []
    context_dim = None
    use_linear_in_transformer = False

    video_model = False

    current_res = 1
    count = 0

    last_res_blocks = 0
    last_channel_mult = 0

    input_block_count = count_blocks(state_dict_keys, "{}input_blocks".format(key_prefix) + ".{}.")
    for count in range(input_block_count):
        prefix = "{}input_blocks.{}.".format(key_prefix, count)
        prefix_output = "{}output_blocks.{}.".format(key_prefix, input_block_count - count - 1)

        block_keys = sorted(list(filter(lambda a: a.startswith(prefix), state_dict_keys)))
        if len(block_keys) == 0:
            break

        block_keys_output = sorted(list(filter(lambda a: a.startswith(prefix_output), state_dict_keys)))

        if "{}0.op.weight".format(prefix) in block_keys:
            num_res_blocks.append(last_res_blocks)
            channel_mult.append(last_channel_mult)

            current_res *= 2
            last_res_blocks = 0
            last_channel_mult = 0
            out = calculate_transformer_depth(prefix_output, state_dict_keys, state_dict)
            if out is not None:
                transformer_depth_output.append(out[0])
            else:
                transformer_depth_output.append(0)
        else:
            res_block_prefix = "{}0.in_layers.0.weight".format(prefix)
            if res_block_prefix in block_keys:
                last_res_blocks += 1
                last_channel_mult = int(state_dict["{}0.out_layers.3.weight".format(prefix)].shape[0]) // model_channels

                out = calculate_transformer_depth(prefix, state_dict_keys, state_dict)
                if out is not None:
                    transformer_depth.append(out[0])
                    if context_dim is None:
                        context_dim = out[1]
                        use_linear_in_transformer = out[2]
                        video_model = out[3]
                else:
                    transformer_depth.append(0)

            res_block_prefix = "{}0.in_layers.0.weight".format(prefix_output)
            if res_block_prefix in block_keys_output:
                out = calculate_transformer_depth(prefix_output, state_dict_keys, state_dict)
                if out is not None:
                    transformer_depth_output.append(out[0])
                else:
                    transformer_depth_output.append(0)

    num_res_blocks.append(last_res_blocks)
    channel_mult.append(last_channel_mult)
    if "{}middle_block.1.proj_in.weight".format(key_prefix) in state_dict_keys:
        transformer_depth_middle = count_blocks(state_dict_keys, "{}middle_block.1.transformer_blocks.".format(key_prefix) + "{}")
    elif "{}middle_block.0.in_layers.0.weight".format(key_prefix) in state_dict_keys:
        transformer_depth_middle = -1
    else:
        transformer_depth_middle = -2

    unet_config["in_channels"] = in_channels
    unet_config["out_channels"] = out_channels
    unet_config["model_channels"] = model_channels
    unet_config["num_res_blocks"] = num_res_blocks
    unet_config["transformer_depth"] = transformer_depth
    unet_config["transformer_depth_output"] = transformer_depth_output
    unet_config["channel_mult"] = channel_mult
    unet_config["transformer_depth_middle"] = transformer_depth_middle
    unet_config["use_linear_in_transformer"] = use_linear_in_transformer
    unet_config["context_dim"] = context_dim

    assert not video_model
    return unet_config


def model_config_from_unet_config(unet_config, state_dict=None):
    for model_config in model_list.models:
        if model_config.matches(unet_config, state_dict):
            return model_config(unet_config)

    logging.error("no match {}".format(unet_config))
    return None


def model_config_from_unet(state_dict, unet_key_prefix, use_base_if_no_match=False, metadata=None):
    unet_config = detect_unet_config(state_dict, unet_key_prefix, metadata=metadata)
    if unet_config is None:
        return None
    model_config = model_config_from_unet_config(unet_config, state_dict)
    if model_config is None and use_base_if_no_match:
        return model_list.BASE(unet_config)
    else:
        return model_config


def top_candidate(state_dict, candidates):
    counts = {k: 0 for k in candidates}
    for k in state_dict:
        for c in candidates:
            if k.startswith(c):
                counts[c] += 1
                break
    top = max(counts, key=counts.get)
    return top, counts[top]


def unet_prefix_from_state_dict(state_dict: dict) -> str:
    candidates = (
        "model.diffusion_model.",  # ldm/sgm models
        "net.",  # cosmos
    )
    for prefix in candidates:
        if sum(1 for k in state_dict if k.startswith(prefix)) > 5:
            return prefix
    return "model."  # etc.


def convert_config(unet_config):
    new_config = unet_config.copy()
    num_res_blocks = new_config.get("num_res_blocks", None)
    channel_mult = new_config.get("channel_mult", None)

    if isinstance(num_res_blocks, int):
        num_res_blocks = len(channel_mult) * [num_res_blocks]

    if "attention_resolutions" in new_config:
        attention_resolutions = new_config.pop("attention_resolutions")
        transformer_depth = new_config.get("transformer_depth", None)
        transformer_depth_middle = new_config.get("transformer_depth_middle", None)

        if isinstance(transformer_depth, int):
            transformer_depth = len(channel_mult) * [transformer_depth]
        if transformer_depth_middle is None:
            transformer_depth_middle = transformer_depth[-1]
        t_in = []
        t_out = []
        s = 1
        for i in range(len(num_res_blocks)):
            res = num_res_blocks[i]
            d = 0
            if s in attention_resolutions:
                d = transformer_depth[i]

            t_in += [d] * res
            t_out += [d] * (res + 1)
            s *= 2
        transformer_depth = t_in
        new_config["transformer_depth"] = t_in
        new_config["transformer_depth_output"] = t_out
        new_config["transformer_depth_middle"] = transformer_depth_middle

    new_config["num_res_blocks"] = num_res_blocks
    return new_config


def unet_config_from_diffusers_unet(state_dict, dtype=None):
    match = {}
    transformer_depth = []

    attn_res = 1
    down_blocks = count_blocks(state_dict, "down_blocks.{}")
    for i in range(down_blocks):
        attn_blocks = count_blocks(state_dict, "down_blocks.{}.attentions.".format(i) + "{}")
        res_blocks = count_blocks(state_dict, "down_blocks.{}.resnets.".format(i) + "{}")
        for ab in range(attn_blocks):
            transformer_count = count_blocks(
                state_dict,
                "down_blocks.{}.attentions.{}.transformer_blocks.".format(i, ab) + "{}",
            )
            transformer_depth.append(transformer_count)
            if transformer_count > 0:
                match["context_dim"] = int(state_dict["down_blocks.{}.attentions.{}.transformer_blocks.0.attn2.to_k.weight".format(i, ab)].shape[1])

        attn_res *= 2
        if attn_blocks == 0:
            for i in range(res_blocks):
                transformer_depth.append(0)

    match["transformer_depth"] = transformer_depth

    match["model_channels"] = int(state_dict["conv_in.weight"].shape[0])
    match["in_channels"] = int(state_dict["conv_in.weight"].shape[1])
    match["adm_in_channels"] = None
    if "class_embedding.linear_1.weight" in state_dict:
        match["adm_in_channels"] = int(state_dict["class_embedding.linear_1.weight"].shape[1])
    elif "add_embedding.linear_1.weight" in state_dict:
        match["adm_in_channels"] = int(state_dict["add_embedding.linear_1.weight"].shape[1])

    SDXL = {
        "use_checkpoint": False,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "num_classes": "sequential",
        "adm_in_channels": 2816,
        "dtype": dtype,
        "in_channels": 4,
        "model_channels": 320,
        "num_res_blocks": [2, 2, 2],
        "transformer_depth": [0, 0, 2, 2, 10, 10],
        "channel_mult": [1, 2, 4],
        "transformer_depth_middle": 10,
        "use_linear_in_transformer": True,
        "context_dim": 2048,
        "num_head_channels": 64,
        "transformer_depth_output": [0, 0, 0, 2, 2, 2, 10, 10, 10],
    }

    SDXL_refiner = {
        "use_checkpoint": False,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "num_classes": "sequential",
        "adm_in_channels": 2560,
        "dtype": dtype,
        "in_channels": 4,
        "model_channels": 384,
        "num_res_blocks": [2, 2, 2, 2],
        "transformer_depth": [0, 0, 4, 4, 4, 4, 0, 0],
        "channel_mult": [1, 2, 4, 4],
        "transformer_depth_middle": 4,
        "use_linear_in_transformer": True,
        "context_dim": 1280,
        "num_head_channels": 64,
        "transformer_depth_output": [0, 0, 0, 4, 4, 4, 4, 4, 4, 0, 0, 0],
    }

    SD15 = {
        "use_checkpoint": False,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "adm_in_channels": None,
        "dtype": dtype,
        "in_channels": 4,
        "model_channels": 320,
        "num_res_blocks": [2, 2, 2, 2],
        "transformer_depth": [1, 1, 1, 1, 1, 1, 0, 0],
        "channel_mult": [1, 2, 4, 4],
        "transformer_depth_middle": 1,
        "use_linear_in_transformer": False,
        "context_dim": 768,
        "num_heads": 8,
        "transformer_depth_output": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    }

    SDXL_mid_cnet = {
        "use_checkpoint": False,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "num_classes": "sequential",
        "adm_in_channels": 2816,
        "dtype": dtype,
        "in_channels": 4,
        "model_channels": 320,
        "num_res_blocks": [2, 2, 2],
        "transformer_depth": [0, 0, 0, 0, 1, 1],
        "channel_mult": [1, 2, 4],
        "transformer_depth_middle": 1,
        "use_linear_in_transformer": True,
        "context_dim": 2048,
        "num_head_channels": 64,
        "transformer_depth_output": [0, 0, 0, 0, 0, 0, 1, 1, 1],
    }

    SDXL_small_cnet = {
        "use_checkpoint": False,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "num_classes": "sequential",
        "adm_in_channels": 2816,
        "dtype": dtype,
        "in_channels": 4,
        "model_channels": 320,
        "num_res_blocks": [2, 2, 2],
        "transformer_depth": [0, 0, 0, 0, 0, 0],
        "channel_mult": [1, 2, 4],
        "transformer_depth_middle": 0,
        "use_linear_in_transformer": True,
        "num_head_channels": 64,
        "context_dim": 1,
        "transformer_depth_output": [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }

    SDXL_diffusers_inpaint = {
        "use_checkpoint": False,
        "out_channels": 4,
        "use_spatial_transformer": True,
        "num_classes": "sequential",
        "adm_in_channels": 2816,
        "dtype": dtype,
        "in_channels": 9,
        "model_channels": 320,
        "num_res_blocks": [2, 2, 2],
        "transformer_depth": [0, 0, 2, 2, 10, 10],
        "channel_mult": [1, 2, 4],
        "transformer_depth_middle": 10,
        "use_linear_in_transformer": True,
        "context_dim": 2048,
        "num_head_channels": 64,
        "transformer_depth_output": [0, 0, 0, 2, 2, 2, 10, 10, 10],
    }

    supported_models = [
        SD15,
        SDXL,
        SDXL_refiner,
        SDXL_mid_cnet,
        SDXL_small_cnet,
        SDXL_diffusers_inpaint,
    ]

    for unet_config in supported_models:
        matches = True
        for k in match:
            if match[k] != unet_config[k]:
                matches = False
                break
        if matches:
            return convert_config(unet_config)
    return None


def model_config_from_diffusers_unet(state_dict):
    unet_config = unet_config_from_diffusers_unet(state_dict)
    if unet_config is not None:
        return model_config_from_unet_config(unet_config)
    return None
