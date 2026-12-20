"""Standalone SAM2 Hiera-Tiny PyTorch reference, ORT parity verifier, and FP16 weight exporter.

No dependency on the `sam2` package — only torch, numpy, onnxruntime, Pillow.
Downloads/caches:
  scripts/.cache/sam2_hiera_tiny.pt
  scripts/.cache/sam2_hiera_tiny_encoder.with_runtime_opt.ort
  scripts/.cache/sam2_hiera_tiny_decoder_pr1.onnx

Exports:
  public/models/sam2_hiera_tiny_fp16.bin

Also writes parity reference vectors when --refs-dir is passed.
"""
import argparse
import math
import os
import struct
import urllib.request

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

CACHE_DIR = os.path.join("scripts", ".cache")
PT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
ENC_ORT_URL = "https://huggingface.co/g-ronimo/sam2-tiny/resolve/main/sam2_hiera_tiny_encoder.with_runtime_opt.ort"
DEC_ONNX_URL = "https://huggingface.co/g-ronimo/sam2-tiny/resolve/main/sam2_hiera_tiny_decoder_pr1.onnx"

MAGIC = 0x324D4153  # "SAM2" LE
VERSION = 1

# Hiera-Tiny config (sam2_hiera_t.yaml)
STAGES = (1, 2, 7, 2)  # 12 blocks total
BLOCK_DIMS = [96, 96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 768]
BLOCK_OUT_DIMS = [96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 768, 768]
BLOCK_HEADS = [1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 8, 8]
BLOCK_WINDOWS = [8, 8, 4, 4, 14, 14, 14, 14, 14, 14, 14, 7]
Q_POOL_BLOCKS = {1, 3, 10}
GLOBAL_ATT_BLOCKS = {5, 7, 9}
FPN_BACKBONE_DIMS = [768, 384, 192, 96]  # neck.convs.0..3


def download_if_missing(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading {url} -> {path} ...")
    urllib.request.urlretrieve(url, path)
    return path


def load_image_1024(img_path):
    """Match next-sam page.jsx: pad to square, resize to 1024x1024, RGB [0, 1] NCHW."""
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    largest = max(w, h)
    canvas = Image.new("RGB", (largest, largest), (0, 0, 0))
    if h == w:
        canvas.paste(img, (0, 0))
    elif h > w:
        canvas.paste(img, ((largest - w) // 2, 0))
    else:
        canvas.paste(img, (0, (largest - h) // 2))
    canvas = canvas.resize((1024, 1024), Image.BILINEAR)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 1024, 1024]


def round_fp16(t):
    return t.to(torch.float16).to(torch.float32)


def ln(x, w, b, eps=1e-6):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def ln2d(x, w, b, eps=1e-6):
    # x: [B, C, H, W]
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + eps)
    return w[:, None, None] * x + b[:, None, None]


def window_partition(x, win):
    B, H, W, C = x.shape
    pad_h = (win - H % win) % win
    pad_w = (win - W % win) % win
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // win, win, Wp // win, win, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win * win, C)
    return windows, (Hp, Wp)


def window_unpartition(windows, win, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // ((Hp // win) * (Wp // win))
    x = windows.view(B, Hp // win, Wp // win, win, win, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def mha_sdpa(q, k, v, num_heads):
    # q: [B, Nq, C], k/v: [B, Nk, C]
    B, Nq, C = q.shape
    Nk = k.shape[1]
    hd = C // num_heads
    q = q.view(B, Nq, num_heads, hd).transpose(1, 2)
    k = k.view(B, Nk, num_heads, hd).transpose(1, 2)
    v = v.view(B, Nk, num_heads, hd).transpose(1, 2)
    attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
    attn = F.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    return out.transpose(1, 2).contiguous().view(B, Nq, C)


def run_encoder(sd, img, fp16_weights=False, use_no_mem_embed=True):
    """img: [1, 3, 1024, 1024] float32"""
    def W(k):
        t = sd[k].float()
        return round_fp16(t) if fp16_weights else t

    def B(k):
        return sd[k].float()

    # Patch embed: [1, 96, 256, 256] -> [1, 256, 256, 96]
    x = F.conv2d(
        img,
        W("image_encoder.trunk.patch_embed.proj.weight"),
        B("image_encoder.trunk.patch_embed.proj.bias"),
        stride=4,
        padding=3,
    )
    x = x.permute(0, 2, 3, 1).contiguous()

    # Positional embedding: bicubic 7x7 -> 256x256 + tiled 8x8 window embed
    pos_embed = B("image_encoder.trunk.pos_embed")  # [1, 96, 7, 7]
    pos_win = B("image_encoder.trunk.pos_embed_window")  # [1, 96, 8, 8]
    global_pos = F.interpolate(pos_embed, size=(256, 256), mode="bicubic", align_corners=False)
    win_pos = pos_win.tile((1, 1, 256 // 8, 256 // 8))
    x = x + (global_pos + win_pos).permute(0, 2, 3, 1)

    # Hiera blocks
    stage_outputs = []
    stage_end_blocks = {0, 2, 9, 11}  # cumulative sum of (1, 2, 7, 2) minus 1
    for i in range(12):
        pfx = f"image_encoder.trunk.blocks.{i}."
        dim_in = BLOCK_DIMS[i]
        dim_out = BLOCK_OUT_DIMS[i]
        heads = BLOCK_HEADS[i]
        win = BLOCK_WINDOWS[i]
        is_pool = i in Q_POOL_BLOCKS
        is_global = i in GLOBAL_ATT_BLOCKS

        shortcut = x
        x_norm = ln(x, B(pfx + "norm1.weight"), B(pfx + "norm1.bias"))
        if is_pool:
            x_proj = F.linear(x_norm, W(pfx + "proj.weight"), B(pfx + "proj.bias"))
            shortcut = F.max_pool2d(x_proj.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)
        x_in = x_norm

        H, W_sz = x_in.shape[1], x_in.shape[2]
        if is_global:
            x_flat = x_in.view(1, H * W_sz, dim_in)
            qkv = F.linear(x_flat, W(pfx + "attn.qkv.weight"), B(pfx + "attn.qkv.bias"))
            q, k, v = qkv.view(1, H * W_sz, 3, heads, dim_out // heads).permute(2, 0, 3, 1, 4)
            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dim_out // heads)
            attn = F.softmax(attn, dim=-1)
            attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(1, H, W_sz, dim_out)
        else:
            xw, pad_hw = window_partition(x_in, win)
            Bw, Nw, _ = xw.shape
            qkv = F.linear(xw, W(pfx + "attn.qkv.weight"), B(pfx + "attn.qkv.bias"))
            q, k, v = qkv.view(Bw, Nw, 3, heads, dim_out // heads).permute(2, 0, 3, 1, 4)
            if is_pool:
                # Pool Q inside each window: [Bw, heads, win, win, hd] -> maxpool 2x2
                hd = dim_out // heads
                q_2d = q.reshape(Bw * heads, win, win, hd).permute(0, 3, 1, 2)
                q = F.max_pool2d(q_2d, kernel_size=2, stride=2).permute(0, 2, 3, 1).reshape(Bw, heads, (win // 2) ** 2, hd)
            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dim_out // heads)
            attn = F.softmax(attn, dim=-1)
            out_w = torch.matmul(attn, v).transpose(1, 2).contiguous().view(Bw, -1, dim_out)
            if is_pool:
                out_hw = (H // 2, W_sz // 2)
                out_pad = (pad_hw[0] // 2, pad_hw[1] // 2)
                attn_out = window_unpartition(out_w, win // 2, out_pad, out_hw)
            else:
                attn_out = window_unpartition(out_w, win, pad_hw, (H, W_sz))

        attn_out = F.linear(attn_out, W(pfx + "attn.proj.weight"), B(pfx + "attn.proj.bias"))
        x = shortcut + attn_out

        # MLP
        m = ln(x, B(pfx + "norm2.weight"), B(pfx + "norm2.bias"))
        m = F.linear(m, W(pfx + "mlp.layers.0.weight"), B(pfx + "mlp.layers.0.bias"))
        m = F.gelu(m)
        m = F.linear(m, W(pfx + "mlp.layers.1.weight"), B(pfx + "mlp.layers.1.bias"))
        x = x + m

        if i in stage_end_blocks:
            stage_outputs.append(x.permute(0, 3, 1, 2).contiguous())  # [1, C, H, W]

    # FPN neck: convs.0..3 take stages [3, 2, 1, 0] (dims 768, 384, 192, 96)
    xs = stage_outputs[::-1]  # [768@16, 384@32, 192@64, 96@128] Wait: 1024/4=256, 128, 64, 32!
    # Double check: patch_embed=256, b0->256, b1(pool)->128, b2->128, b3(pool)->64, b4..9->64, b10(pool)->32, b11->32
    laterals = []
    for k in range(4):
        w = W(f"image_encoder.neck.convs.{k}.conv.weight")
        b = B(f"image_encoder.neck.convs.{k}.conv.bias")
        laterals.append(F.conv2d(xs[k], w, b))

    # Top-down fusion: level 3 (32x32) -> 2 (64x64) -> 1 (128x128) -> 0 (256x256)
    # sam2_hiera_t.yaml: fpn_top_down_levels=[2, 3], so in reversed neck order:
    # i=0 (32x32) -> i=1 (64x64): fused!  Wait: check exact order below against ORT!
    prev = None
    out = [None] * 4
    for i in range(4):
        cur = laterals[i]
        if prev is not None and i in (1,):  # only 32->64 is fused in sam2_hiera_t? Will verify!
            cur = cur + F.interpolate(prev, scale_factor=2, mode="nearest")
        prev = cur
        out[3 - i] = cur

    # Select last 3 feature levels: [256x256, 128x128, 64x64]
    f0, f1, f2 = out[0], out[1], out[2]
    f0 = F.conv2d(f0, W("sam_mask_decoder.conv_s0.weight"), B("sam_mask_decoder.conv_s0.bias"))
    f1 = F.conv2d(f1, W("sam_mask_decoder.conv_s1.weight"), B("sam_mask_decoder.conv_s1.bias"))
    if use_no_mem_embed:
        f2 = f2 + B("no_mem_embed").view(1, 256, 1, 1)
    return f0, f1, f2


def get_dense_pe(gauss, size=64):
    grid = torch.ones((size, size), dtype=torch.float32)
    y_embed = (grid.cumsum(dim=0) - 0.5) / size
    x_embed = (grid.cumsum(dim=1) - 0.5) / size
    coords = torch.stack([x_embed, y_embed], dim=-1)  # [H, W, 2]
    coords = 2.0 * coords - 1.0
    coords = (coords @ gauss) * (2.0 * math.pi)
    pe = torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)  # [H, W, 256]
    return pe.permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, 256, 64, 64]


def run_decoder(sd, image_embed, hr0, hr1, point_coords, point_labels, mask_input, has_mask_input,
                fp16_weights=False, use_obj_score_token=True):
    def W(k):
        t = sd[k].float()
        return round_fp16(t) if fp16_weights else t

    def B(k):
        return sd[k].float()

    gauss = B("sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix")
    image_pe = get_dense_pe(gauss, 64)

    # Sparse prompt embeddings
    pc = point_coords.clone().float() + 0.5
    pad_pt = torch.zeros((1, 1, 2), dtype=torch.float32)
    pad_lb = -torch.ones((1, 1), dtype=torch.float32)
    pc = torch.cat([pc, pad_pt], dim=1) / 1024.0
    pl = torch.cat([point_labels.float(), pad_lb], dim=1)
    c_pe = ((2.0 * pc - 1.0) @ gauss) * (2.0 * math.pi)
    pt_embed = torch.cat([torch.sin(c_pe), torch.cos(c_pe)], dim=-1)
    pl_exp = pl.unsqueeze(-1).expand_as(pt_embed)
    pt_embed = pt_embed * (pl_exp != -1)
    pt_embed = pt_embed + B("sam_prompt_encoder.not_a_point_embed.weight") * (pl_exp == -1)
    for i in range(4):
        pt_embed = pt_embed + B(f"sam_prompt_encoder.point_embeddings.{i}.weight") * (pl_exp == i)

    # Dense prompt embeddings
    if has_mask_input.item() == 1.0:
        m = mask_input[:, :1]
        m = F.conv2d(m, W("sam_prompt_encoder.mask_downscaling.0.weight"), B("sam_prompt_encoder.mask_downscaling.0.bias"), stride=2)
        m = ln2d(m, B("sam_prompt_encoder.mask_downscaling.1.weight"), B("sam_prompt_encoder.mask_downscaling.1.bias"))
        m = F.gelu(m)
        m = F.conv2d(m, W("sam_prompt_encoder.mask_downscaling.3.weight"), B("sam_prompt_encoder.mask_downscaling.3.bias"), stride=2)
        m = ln2d(m, B("sam_prompt_encoder.mask_downscaling.4.weight"), B("sam_prompt_encoder.mask_downscaling.4.bias"))
        m = F.gelu(m)
        dense = F.conv2d(m, W("sam_prompt_encoder.mask_downscaling.6.weight"), B("sam_prompt_encoder.mask_downscaling.6.bias"))
    else:
        dense = B("sam_prompt_encoder.no_mask_embed.weight").view(1, 256, 1, 1).expand(1, 256, 64, 64)

    # Tokens
    s = 1 if use_obj_score_token else 0
    toks = []
    if use_obj_score_token:
        toks.append(B("sam_mask_decoder.obj_score_token.weight"))
    toks.append(B("sam_mask_decoder.iou_token.weight"))
    toks.append(B("sam_mask_decoder.mask_tokens.weight"))
    output_tokens = torch.cat(toks, dim=0).unsqueeze(0)  # [1, 5 or 6, 256]
    tokens = torch.cat([output_tokens, pt_embed], dim=1)

    src = (image_embed + dense).flatten(2).permute(0, 2, 1).contiguous()  # [1, 4096, 256]
    pos_src = image_pe.flatten(2).permute(0, 2, 1).contiguous()  # [1, 4096, 256]

    queries = tokens
    keys = src

    def attn_block(pfx, q, k, v, heads):
        qp = F.linear(q, W(pfx + "q_proj.weight"), B(pfx + "q_proj.bias"))
        kp = F.linear(k, W(pfx + "k_proj.weight"), B(pfx + "k_proj.bias"))
        vp = F.linear(v, W(pfx + "v_proj.weight"), B(pfx + "v_proj.bias"))
        ao = mha_sdpa(qp, kp, vp, heads)
        return F.linear(ao, W(pfx + "out_proj.weight"), B(pfx + "out_proj.bias"))

    for i in range(2):
        pfx = f"sam_mask_decoder.transformer.layers.{i}."
        if i == 0:
            queries = attn_block(pfx + "self_attn.", queries, queries, queries, 8)
        else:
            q_pe = queries + tokens
            queries = queries + attn_block(pfx + "self_attn.", q_pe, q_pe, queries, 8)
        queries = ln(queries, B(pfx + "norm1.weight"), B(pfx + "norm1.bias"), eps=1e-5)

        q_pe = queries + tokens
        k_pe = keys + pos_src
        queries = queries + attn_block(pfx + "cross_attn_token_to_image.", q_pe, k_pe, keys, 8)
        queries = ln(queries, B(pfx + "norm2.weight"), B(pfx + "norm2.bias"), eps=1e-5)

        mp = F.linear(queries, W(pfx + "mlp.layers.0.weight"), B(pfx + "mlp.layers.0.bias"))
        mp = F.relu(mp)
        mp = F.linear(mp, W(pfx + "mlp.layers.1.weight"), B(pfx + "mlp.layers.1.bias"))
        queries = queries + mp
        queries = ln(queries, B(pfx + "norm3.weight"), B(pfx + "norm3.bias"), eps=1e-5)

        q_pe = queries + tokens
        k_pe = keys + pos_src
        keys = keys + attn_block(pfx + "cross_attn_image_to_token.", k_pe, q_pe, queries, 8)
        keys = ln(keys, B(pfx + "norm4.weight"), B(pfx + "norm4.bias"), eps=1e-5)

    q_pe = queries + tokens
    k_pe = keys + pos_src
    queries = queries + attn_block("sam_mask_decoder.transformer.final_attn_token_to_image.", q_pe, k_pe, keys, 8)
    hs = ln(queries, B("sam_mask_decoder.transformer.norm_final_attn.weight"), B("sam_mask_decoder.transformer.norm_final_attn.bias"), eps=1e-5)

    iou_tok_out = hs[:, s, :]
    mask_tok_out = hs[:, s + 1 : s + 5, :]

    # Upscaling
    feat = keys.transpose(1, 2).view(1, 256, 64, 64)
    feat = F.conv_transpose2d(feat, W("sam_mask_decoder.output_upscaling.0.weight"), B("sam_mask_decoder.output_upscaling.0.bias"), stride=2)
    feat = feat + hr1
    feat = ln2d(feat, B("sam_mask_decoder.output_upscaling.1.weight"), B("sam_mask_decoder.output_upscaling.1.bias"))
    feat = F.gelu(feat)
    feat = F.conv_transpose2d(feat, W("sam_mask_decoder.output_upscaling.3.weight"), B("sam_mask_decoder.output_upscaling.3.bias"), stride=2)
    feat = feat + hr0
    feat = F.gelu(feat)  # [1, 32, 256, 256]

    # Hypernetworks
    hyper_in = []
    for i in range(4):
        p = f"sam_mask_decoder.output_hypernetworks_mlps.{i}.layers."
        h = mask_tok_out[:, i, :]
        h = F.relu(F.linear(h, W(p + "0.weight"), B(p + "0.bias")))
        h = F.relu(F.linear(h, W(p + "1.weight"), B(p + "1.bias")))
        h = F.linear(h, W(p + "2.weight"), B(p + "2.bias"))
        hyper_in.append(h)
    hyper_in = torch.stack(hyper_in, dim=1)  # [1, 4, 32]
    masks = (hyper_in @ feat.view(1, 32, 256 * 256)).view(1, 4, 256, 256)

    # IoU prediction head
    ip = "sam_mask_decoder.iou_prediction_head.layers."
    iou = F.relu(F.linear(iou_tok_out, W(ip + "0.weight"), B(ip + "0.bias")))
    iou = F.relu(F.linear(iou, W(ip + "1.weight"), B(ip + "1.bias")))
    iou = torch.sigmoid(F.linear(iou, W(ip + "2.weight"), B(ip + "2.bias")))

    # multimask_output=True -> slice [1:], clamp [-32, 32]
    masks = torch.clamp(masks[:, 1:, :, :], -32.0, 32.0)
    iou = iou[:, 1:]
    return masks, iou


def mask_iou(a, b):
    am = (a > 0)
    bm = (b > 0)
    inter = np.logical_and(am, bm).sum()
    union = np.logical_or(am, bm).sum()
    return float(inter) / float(union) if union > 0 else 1.0


def export_bin(sd, out_path, use_obj_score_token=True):
    f16_parts = []
    f32_parts = []

    def add_f16(t, name=""):
        arr = t.detach().cpu().float().numpy().astype(np.float16).ravel()
        f16_parts.append(arr)

    def add_f32(t, name=""):
        arr = t.detach().cpu().float().numpy().astype(np.float32).ravel()
        f32_parts.append(arr)

    def reorder_convt2x2(w):
        # [inC, outC, 2, 2] -> [4 * outC, inC] with out row = (ky * 2 + kx) * outC + oc
        ic, oc, kh, kw = w.shape
        assert kh == 2 and kw == 2
        return w.permute(2, 3, 1, 0).contiguous().view(4 * oc, ic)

    # --- SECTION 1: FP16 weights ---
    # Encoder
    add_f16(sd["image_encoder.trunk.patch_embed.proj.weight"])
    for i in range(12):
        pfx = f"image_encoder.trunk.blocks.{i}."
        if i in Q_POOL_BLOCKS:
            add_f16(sd[pfx + "proj.weight"])
        add_f16(sd[pfx + "attn.qkv.weight"])
        add_f16(sd[pfx + "attn.proj.weight"])
        add_f16(sd[pfx + "mlp.layers.0.weight"])
        add_f16(sd[pfx + "mlp.layers.1.weight"])
    for k in range(4):
        add_f16(sd[f"image_encoder.neck.convs.{k}.conv.weight"])  # [256, C, 1, 1]
    add_f16(sd["sam_mask_decoder.conv_s0.weight"])
    add_f16(sd["sam_mask_decoder.conv_s1.weight"])

    # Decoder
    add_f16(sd["sam_prompt_encoder.mask_downscaling.0.weight"])
    add_f16(sd["sam_prompt_encoder.mask_downscaling.3.weight"])
    add_f16(sd["sam_prompt_encoder.mask_downscaling.6.weight"])
    for i in range(2):
        pfx = f"sam_mask_decoder.transformer.layers.{i}."
        for sub in ("self_attn.", "cross_attn_token_to_image."):
            for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
                add_f16(sd[pfx + sub + nm + ".weight"])
        add_f16(sd[pfx + "mlp.layers.0.weight"])
        add_f16(sd[pfx + "mlp.layers.1.weight"])
        for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_f16(sd[pfx + "cross_attn_image_to_token." + nm + ".weight"])
    for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
        add_f16(sd["sam_mask_decoder.transformer.final_attn_token_to_image." + nm + ".weight"])
    add_f16(reorder_convt2x2(sd["sam_mask_decoder.output_upscaling.0.weight"]))
    add_f16(reorder_convt2x2(sd["sam_mask_decoder.output_upscaling.3.weight"]))
    for i in range(4):
        for l in range(3):
            add_f16(sd[f"sam_mask_decoder.output_hypernetworks_mlps.{i}.layers.{l}.weight"])
    for l in range(3):
        add_f16(sd[f"sam_mask_decoder.iou_prediction_head.layers.{l}.weight"])

    # --- SECTION 2: FP32 biases, norms, embeddings ---
    # Encoder
    add_f32(sd["image_encoder.trunk.patch_embed.proj.bias"])
    for i in range(12):
        pfx = f"image_encoder.trunk.blocks.{i}."
        add_f32(sd[pfx + "norm1.weight"])
        add_f32(sd[pfx + "norm1.bias"])
        if i in Q_POOL_BLOCKS:
            add_f32(sd[pfx + "proj.bias"])
        add_f32(sd[pfx + "attn.qkv.bias"])
        add_f32(sd[pfx + "attn.proj.bias"])
        add_f32(sd[pfx + "norm2.weight"])
        add_f32(sd[pfx + "norm2.bias"])
        add_f32(sd[pfx + "mlp.layers.0.bias"])
        add_f32(sd[pfx + "mlp.layers.1.bias"])
    for k in range(4):
        add_f32(sd[f"image_encoder.neck.convs.{k}.conv.bias"])
    add_f32(sd["sam_mask_decoder.conv_s0.bias"])
    add_f32(sd["sam_mask_decoder.conv_s1.bias"])
    add_f32(sd["image_encoder.trunk.pos_embed"])         # [1, 96, 7, 7]
    add_f32(sd["image_encoder.trunk.pos_embed_window"])  # [1, 96, 8, 8]
    add_f32(sd["no_mem_embed"])                          # [1, 1, 256]

    # Decoder
    add_f32(sd["sam_prompt_encoder.mask_downscaling.0.bias"])
    add_f32(sd["sam_prompt_encoder.mask_downscaling.1.weight"])
    add_f32(sd["sam_prompt_encoder.mask_downscaling.1.bias"])
    add_f32(sd["sam_prompt_encoder.mask_downscaling.3.bias"])
    add_f32(sd["sam_prompt_encoder.mask_downscaling.4.weight"])
    add_f32(sd["sam_prompt_encoder.mask_downscaling.4.bias"])
    add_f32(sd["sam_prompt_encoder.mask_downscaling.6.bias"])
    for i in range(2):
        pfx = f"sam_mask_decoder.transformer.layers.{i}."
        for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_f32(sd[pfx + "self_attn." + nm + ".bias"])
        add_f32(sd[pfx + "norm1.weight"])
        add_f32(sd[pfx + "norm1.bias"])
        for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_f32(sd[pfx + "cross_attn_token_to_image." + nm + ".bias"])
        add_f32(sd[pfx + "norm2.weight"])
        add_f32(sd[pfx + "norm2.bias"])
        add_f32(sd[pfx + "mlp.layers.0.bias"])
        add_f32(sd[pfx + "mlp.layers.1.bias"])
        add_f32(sd[pfx + "norm3.weight"])
        add_f32(sd[pfx + "norm3.bias"])
        add_f32(sd[pfx + "norm4.weight"])
        add_f32(sd[pfx + "norm4.bias"])
        for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_f32(sd[pfx + "cross_attn_image_to_token." + nm + ".bias"])
    for nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
        add_f32(sd["sam_mask_decoder.transformer.final_attn_token_to_image." + nm + ".bias"])
    add_f32(sd["sam_mask_decoder.transformer.norm_final_attn.weight"])
    add_f32(sd["sam_mask_decoder.transformer.norm_final_attn.bias"])
    add_f32(sd["sam_mask_decoder.output_upscaling.0.bias"])
    add_f32(sd["sam_mask_decoder.output_upscaling.1.weight"])
    add_f32(sd["sam_mask_decoder.output_upscaling.1.bias"])
    add_f32(sd["sam_mask_decoder.output_upscaling.3.bias"])
    for i in range(4):
        for l in range(3):
            add_f32(sd[f"sam_mask_decoder.output_hypernetworks_mlps.{i}.layers.{l}.bias"])
    for l in range(3):
        add_f32(sd[f"sam_mask_decoder.iou_prediction_head.layers.{l}.bias"])
    add_f32(sd["sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"])
    for i in range(4):
        add_f32(sd[f"sam_prompt_encoder.point_embeddings.{i}.weight"])
    add_f32(sd["sam_prompt_encoder.not_a_point_embed.weight"])
    add_f32(sd["sam_prompt_encoder.no_mask_embed.weight"])
    if use_obj_score_token:
        add_f32(sd["sam_mask_decoder.obj_score_token.weight"])
    add_f32(sd["sam_mask_decoder.iou_token.weight"])
    add_f32(sd["sam_mask_decoder.mask_tokens.weight"])

    f16_arr = np.concatenate(f16_parts)
    if f16_arr.size % 2 == 1:
        f16_arr = np.append(f16_arr, np.float16(0))
    f32_arr = np.concatenate(f32_parts)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", MAGIC, VERSION, int(f16_arr.size), int(f32_arr.size)))
        f.write(f16_arr.tobytes())
        f.write(f32_arr.tobytes())

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported {out_path}: f16={f16_arr.size} f32={f32_arr.size} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="public/models/sam2_hiera_tiny_fp16.bin")
    parser.add_argument("--image", default="public/image_square.png")
    parser.add_argument("--refs-dir", default=None)
    args = parser.parse_args()

    pt_path = download_if_missing(PT_URL, os.path.join(CACHE_DIR, "sam2_hiera_tiny.pt"))
    enc_ort_path = download_if_missing(ENC_ORT_URL, os.path.join(CACHE_DIR, "sam2_hiera_tiny_encoder.with_runtime_opt.ort"))
    dec_onnx_path = download_if_missing(DEC_ONNX_URL, os.path.join(CACHE_DIR, "sam2_hiera_tiny_decoder_pr1.onnx"))

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"]

    img_np = load_image_1024(args.image)
    img_t = torch.from_numpy(img_np)

    print("Running ORT encoder...")
    enc_sess = ort.InferenceSession(enc_ort_path, providers=["CPUExecutionProvider"])
    ort_hr0, ort_hr1, ort_emb = enc_sess.run(None, {"image": img_np})

    print("Running standalone PyTorch FP32 encoder...")
    with torch.no_grad():
        pt_hr0, pt_hr1, pt_emb = run_encoder(sd, img_t, fp16_weights=False)
    for name, a, b in [("hr0", pt_hr0.numpy(), ort_hr0), ("hr1", pt_hr1.numpy(), ort_hr1), ("emb", pt_emb.numpy(), ort_emb)]:
        diff = np.abs(a - b).max()
        print(f"  Encoder FP32 {name} max_abs_diff vs ORT: {diff:.6f}")

    # Test decoder with Case A & Case B
    dec_sess = ort.InferenceSession(dec_onnx_path, providers=["CPUExecutionProvider"])
    pts_a = np.array([[[512.0, 512.0]]], dtype=np.float32)
    lbl_a = np.array([[1.0]], dtype=np.float32)
    zero_mask = np.zeros((1, 1, 256, 256), dtype=np.float32)
    has_m0 = np.array([0.0], dtype=np.float32)

    ort_masks_a, ort_iou_a = dec_sess.run(None, {
        "image_embed": ort_emb,
        "high_res_feats_0": ort_hr0,
        "high_res_feats_1": ort_hr1,
        "point_coords": pts_a,
        "point_labels": lbl_a,
        "mask_input": zero_mask,
        "has_mask_input": has_m0,
    })

    # Check whether decoder uses obj_score_token
    use_obj = True
    with torch.no_grad():
        m_a_t, iou_a_t = run_decoder(sd, pt_emb, pt_hr0, pt_hr1, torch.from_numpy(pts_a), torch.from_numpy(lbl_a),
                                     torch.from_numpy(zero_mask), torch.from_numpy(has_m0),
                                     fp16_weights=False, use_obj_score_token=True)
        diff_t = np.abs(m_a_t.numpy() - ort_masks_a).max()
        m_a_f, iou_a_f = run_decoder(sd, pt_emb, pt_hr0, pt_hr1, torch.from_numpy(pts_a), torch.from_numpy(lbl_a),
                                     torch.from_numpy(zero_mask), torch.from_numpy(has_m0),
                                     fp16_weights=False, use_obj_score_token=False)
        diff_f = np.abs(m_a_f.numpy() - ort_masks_a).max()
    print(f"  Decoder Case A max_abs_diff (use_obj_score_token=True):  {diff_t:.6f}")
    print(f"  Decoder Case A max_abs_diff (use_obj_score_token=False): {diff_f:.6f}")
    use_obj = diff_t <= diff_f
    pt_masks_a, pt_iou_a = (m_a_t, iou_a_t) if use_obj else (m_a_f, iou_a_f)
    print(f"  Selected use_obj_score_token={use_obj}, iou_diff={np.abs(pt_iou_a.numpy() - ort_iou_a).max():.6f}")

    # Case B: 2 positive + 1 negative, has_mask_input=1 (best mask from Case A)
    best_a = int(np.argmax(ort_iou_a[0]))
    prev_mask = ort_masks_a[:, best_a:best_a + 1, :, :].astype(np.float32)
    pts_b = np.array([[[512.0, 512.0], [420.0, 480.0], [200.0, 200.0]]], dtype=np.float32)
    lbl_b = np.array([[1.0, 1.0, 0.0]], dtype=np.float32)
    has_m1 = np.array([1.0], dtype=np.float32)

    ort_masks_b, ort_iou_b = dec_sess.run(None, {
        "image_embed": ort_emb,
        "high_res_feats_0": ort_hr0,
        "high_res_feats_1": ort_hr1,
        "point_coords": pts_b,
        "point_labels": lbl_b,
        "mask_input": prev_mask,
        "has_mask_input": has_m1,
    })
    with torch.no_grad():
        pt_masks_b, pt_iou_b = run_decoder(sd, pt_emb, pt_hr0, pt_hr1, torch.from_numpy(pts_b), torch.from_numpy(lbl_b),
                                           torch.from_numpy(prev_mask), torch.from_numpy(has_m1),
                                           fp16_weights=False, use_obj_score_token=use_obj)
    print(f"  Decoder Case B max_abs_diff masks={np.abs(pt_masks_b.numpy() - ort_masks_b).max():.6f} iou={np.abs(pt_iou_b.numpy() - ort_iou_b).max():.6f}")

    # Check FP16 weight-rounded parity
    print("Running FP16-weight-rounded parity check...")
    with torch.no_grad():
        h_hr0, h_hr1, h_emb = run_encoder(sd, img_t, fp16_weights=True)
        hm_a, hi_a = run_decoder(sd, h_emb, h_hr0, h_hr1, torch.from_numpy(pts_a), torch.from_numpy(lbl_a),
                                 torch.from_numpy(zero_mask), torch.from_numpy(has_m0),
                                 fp16_weights=True, use_obj_score_token=use_obj)
        hm_b, hi_b = run_decoder(sd, h_emb, h_hr0, h_hr1, torch.from_numpy(pts_b), torch.from_numpy(lbl_b),
                                 torch.from_numpy(prev_mask), torch.from_numpy(has_m1),
                                 fp16_weights=True, use_obj_score_token=use_obj)
    print(f"  FP16 Enc max_diff: hr0={np.abs(h_hr0.numpy()-ort_hr0).max():.5f} hr1={np.abs(h_hr1.numpy()-ort_hr1).max():.5f} emb={np.abs(h_emb.numpy()-ort_emb).max():.5f}")
    best_pt_a = int(np.argmax(ort_iou_a[0]))
    best_pt_b = int(np.argmax(ort_iou_b[0]))
    print(f"  FP16 Case A best mask IoU={mask_iou(hm_a.numpy()[0, best_pt_a], ort_masks_a[0, best_pt_a]):.5f} iou_diff={np.abs(hi_a.numpy()-ort_iou_a).max():.5f}")
    print(f"  FP16 Case B best mask IoU={mask_iou(hm_b.numpy()[0, best_pt_b], ort_masks_b[0, best_pt_b]):.5f} iou_diff={np.abs(hi_b.numpy()-ort_iou_b).max():.5f}")

    # Export binary
    export_bin(sd, args.out, use_obj_score_token=use_obj)

    if args.refs_dir:
        os.makedirs(args.refs_dir, exist_ok=True)
        img_np.astype(np.float32).tofile(os.path.join(args.refs_dir, "input_rgb.f32"))
        ort_hr0.astype(np.float32).tofile(os.path.join(args.refs_dir, "hr0.f32"))
        ort_hr1.astype(np.float32).tofile(os.path.join(args.refs_dir, "hr1.f32"))
        ort_emb.astype(np.float32).tofile(os.path.join(args.refs_dir, "emb.f32"))
        ort_masks_a.astype(np.float32).tofile(os.path.join(args.refs_dir, "masks_a.f32"))
        ort_iou_a.astype(np.float32).tofile(os.path.join(args.refs_dir, "iou_a.f32"))
        ort_masks_b.astype(np.float32).tofile(os.path.join(args.refs_dir, "masks_b.f32"))
        ort_iou_b.astype(np.float32).tofile(os.path.join(args.refs_dir, "iou_b.f32"))
        prev_mask.astype(np.float32).tofile(os.path.join(args.refs_dir, "prev_mask_a.f32"))
        print(f"Wrote reference vectors to {args.refs_dir}")


if __name__ == "__main__":
    main()
