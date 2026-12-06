"""RhythmGPT-1M: 4-layer Pre-LN AdaLN-ALiBi Causal Transformer with SwiGLU & Bivariate MDN."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.features import CompiledSpec, load_model_spec


def parameterize_mdn(raw_mdn: torch.Tensor, spec_mdn: dict[str, float] | None = None) -> torch.Tensor:
    """Map raw [..., 48] logits into safe [..., 48] physical Bivariate MDN parameters."""
    if spec_mdn is None:
        mu_i_center = 5.0
        mu_i_scale = 4.5
        mu_d_center = 4.6
        mu_d_scale = 3.0
        sigma_min_i = 0.05
        sigma_max_i = 2.0
        sigma_min_d = 0.04
        sigma_max_d = 1.2
        rho_max = 0.85
        num_comp = 8
    else:
        mu_i_center = float(spec_mdn["mu_i_center"])
        mu_i_scale = float(spec_mdn["mu_i_scale"])
        mu_d_center = float(spec_mdn["mu_d_center"])
        mu_d_scale = float(spec_mdn["mu_d_scale"])
        sigma_min_i = float(spec_mdn["sigma_min_i"])
        sigma_max_i = float(spec_mdn["sigma_max_i"])
        sigma_min_d = float(spec_mdn["sigma_min_d"])
        sigma_max_d = float(spec_mdn["sigma_max_d"])
        rho_max = float(spec_mdn["rho_max"])
        num_comp = int(spec_mdn["num_components"])

    orig_shape = raw_mdn.shape
    raw = raw_mdn.reshape(*orig_shape[:-1], num_comp, 6)

    log_pi = F.log_softmax(raw[..., 0], dim=-1)
    mu_i = mu_i_center + mu_i_scale * torch.tanh(raw[..., 1] / mu_i_scale)
    mu_d = mu_d_center + mu_d_scale * torch.tanh(raw[..., 2] / mu_d_scale)
    sigma_i = sigma_min_i + (sigma_max_i - sigma_min_i) * torch.sigmoid(raw[..., 3])
    sigma_d = sigma_min_d + (sigma_max_d - sigma_min_d) * torch.sigmoid(raw[..., 4])
    rho = rho_max * torch.tanh(raw[..., 5])

    out = torch.stack((log_pi, mu_i, mu_d, sigma_i, sigma_d, rho), dim=-1)
    return out.reshape(*orig_shape[:-1], num_comp * 6)


class AdaLNAlibiBlock(nn.Module):
    """Single Pre-LN AdaLN-FiLM + Causal ALiBi MHA + SwiGLU Transformer Block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        cond_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ada_ln = nn.Linear(cond_dim, 4 * d_model, bias=True)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.zeros_(self.ada_ln.bias)

        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def _modulate(self, norm_x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return (1.0 + scale) * norm_x + shift

    def forward_train(
        self,
        x: torch.Tensor,
        cond_act: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, L, D], cond_act: [B, L, cond_dim], attn_bias: [1, H, L, L]
        bsz, seq_len, _ = x.shape
        g1, b1, g2, b2 = self.ada_ln(cond_act).chunk(4, dim=-1)

        h = self._modulate(self.norm1(x), g1, b1)
        qkv = self.w_qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, d_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        probs = F.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + self.resid_drop(self.w_o(ctx))

        h2 = self._modulate(self.norm2(x), g2, b2)
        ffn_out = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        x = x + self.resid_drop(ffn_out)
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        cond_act: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        step_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, 1, D], cond_act: [B, 1, cond_dim], past_k/v: [B, H, W, d_h], step_bias: [B, H, 1, W+1]
        bsz = x.shape[0]
        g1, b1, g2, b2 = self.ada_ln(cond_act).chunk(4, dim=-1)

        h = self._modulate(self.norm1(x), g1, b1)
        qkv = self.w_qkv(h).reshape(bsz, 1, 3, self.n_heads, self.head_dim)
        q, k_t, v_t = qkv.unbind(dim=2)
        q = q.transpose(1, 2)    # [B, H, 1, d_h]
        k_t = k_t.transpose(1, 2)  # [B, H, 1, d_h]
        v_t = v_t.transpose(1, 2)  # [B, H, 1, d_h]

        k_full = torch.cat((past_k, k_t), dim=2)  # [B, H, W+1, d_h]
        v_full = torch.cat((past_v, v_t), dim=2)  # [B, H, W+1, d_h]
        present_k = k_full[:, :, 1:, :]           # [B, H, W, d_h]
        present_v = v_full[:, :, 1:, :]           # [B, H, W, d_h]

        scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale + step_bias
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_full).transpose(1, 2).reshape(bsz, 1, self.d_model)
        x = x + self.w_o(ctx)

        h2 = self._modulate(self.norm2(x), g2, b2)
        ffn_out = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        x = x + ffn_out
        return x, present_k, present_v


class RhythmGPT1M(nn.Module):
    """~1M-parameter causal typing rhythm generator (exact parameter count = 980,320)."""

    def __init__(
        self,
        spec: CompiledSpec | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if spec is None:
            spec = load_model_spec()
        self.spec = spec
        cfg = spec.raw["model_config"]
        mdn_cfg = spec.raw["mdn"]

        self.n_layers = int(cfg["n_layers"])
        self.d_model = int(cfg["d_model"])
        self.n_heads = int(cfg["n_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.d_ff = int(cfg["d_ff"])
        self.cond_dim = int(cfg["cond_dim"])
        self.infer_window = int(cfg["infer_window"])
        self.mdn_components = int(cfg["mdn_components"])
        self.mdn_cfg = {k: v for k, v in mdn_cfg.items() if isinstance(v, (int, float))}

        # 1. Discrete Feature Embeddings (1,968 params)
        self.e_key = nn.Embedding(len(spec.key_id_to_code), 32)
        self.e_hand = nn.Embedding(len(spec.raw["hand_vocab"]), 6)
        self.e_finger = nn.Embedding(len(spec.raw["finger_vocab"]), 8)
        self.e_char = nn.Embedding(len(spec.raw["char_class_vocab"]), 8)
        self.e_bound = nn.Embedding(len(spec.raw["boundary_vocab"]), 8)

        # 2. Global Condition Encoder (1,664 params)
        self.e_task = nn.Embedding(len(spec.raw["task_mode_vocab"]), 16)
        self.cond_fc1 = nn.Linear(17, self.cond_dim, bias=True)
        self.cond_fc2 = nn.Linear(self.cond_dim, self.cond_dim, bias=True)

        # 3. Input Fusion Stem (23,680 params)
        in_dim = 3 * 32 + 3 * 6 + 3 * 8 + 8 + 8 + len(spec.raw["cont_feature_names"])  # 154 + 28 = 182
        self.stem_proj = nn.Linear(in_dim, self.d_model, bias=True)
        self.stem_norm = nn.LayerNorm(self.d_model)
        self.stem_drop = nn.Dropout(dropout)

        # 4. 4x Transformer Blocks (921,600 params)
        self.blocks = nn.ModuleList(
            [
                AdaLNAlibiBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    cond_dim=self.cond_dim,
                    dropout=dropout,
                )
                for _ in range(self.n_layers)
            ]
        )

        # 5. Bivariate MDN Output Head (31,408 params)
        self.final_norm = nn.LayerNorm(self.d_model)
        self.final_ada_ln = nn.Linear(self.cond_dim, 2 * self.d_model, bias=True)
        nn.init.zeros_(self.final_ada_ln.weight)
        nn.init.zeros_(self.final_ada_ln.bias)
        self.mdn_fc1 = nn.Linear(self.d_model, self.d_model, bias=True)
        self.mdn_fc2 = nn.Linear(self.d_model, self.mdn_components * 6, bias=True)

        # Static ALiBi buffers (non-parameter)
        slopes = torch.tensor(cfg["alibi_slopes"], dtype=torch.float32)  # [4]
        self.register_buffer("alibi_slopes", slopes, persistent=True)
        dists = torch.arange(self.infer_window, -1, -1, dtype=torch.float32)  # [129]: 128..0
        step_alibi = -slopes.view(1, self.n_heads, 1, 1) * dists.view(1, 1, 1, self.infer_window + 1)
        self.register_buffer("alibi_step_bias", step_alibi, persistent=True)

        self._init_weights(mdn_cfg)

        expected = int(cfg["expected_param_count"])
        actual = self.count_parameters()
        assert actual == expected, f"Expected exact {expected} params, got {actual}"

    def _init_weights(self, mdn_cfg: dict) -> None:
        for emb in (self.e_key, self.e_hand, self.e_finger, self.e_char, self.e_bound, self.e_task):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

        for mod in (self.cond_fc1, self.cond_fc2, self.stem_proj, self.mdn_fc1, self.mdn_fc2):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

        for blk in self.blocks:
            nn.init.normal_(blk.w_qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.w_o.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * self.n_layers))
            nn.init.normal_(blk.w_gate.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.w_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.w_down.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * self.n_layers))

        # Anchor-initialize MDN means to cover 65ms..4000ms IKI and 60ms..160ms Dwell.
        mu_i_center = float(mdn_cfg["mu_i_center"])
        mu_i_scale = float(mdn_cfg["mu_i_scale"])
        mu_d_center = float(mdn_cfg["mu_d_center"])
        mu_d_scale = float(mdn_cfg["mu_d_scale"])
        init_i_ms = mdn_cfg["init_mu_i_ms"]
        init_d_ms = mdn_cfg["init_mu_d_ms"]

        with torch.no_grad():
            bias = self.mdn_fc2.bias.view(self.mdn_components, 6)
            bias.zero_()
            for k in range(self.mdn_components):
                target_i = (math.log(float(init_i_ms[k])) - mu_i_center) / mu_i_scale
                target_i = max(-0.95, min(0.95, target_i))
                bias[k, 1] = mu_i_scale * math.atanh(target_i)

                target_d = (math.log(float(init_d_ms[k])) - mu_d_center) / mu_d_scale
                target_d = max(-0.95, min(0.95, target_d))
                bias[k, 2] = mu_d_scale * math.atanh(target_d)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_dropout(self, p: float) -> None:
        self.stem_drop.p = p
        for blk in self.blocks:
            blk.attn_drop.p = p
            blk.resid_drop.p = p

    def _encode_inputs(
        self,
        cat_ids: torch.Tensor,
        cont_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # cat_ids: [..., 12], cont_feats: [..., 28]
        emb = torch.cat(
            (
                self.e_key(cat_ids[..., 0]),
                self.e_key(cat_ids[..., 1]),
                self.e_key(cat_ids[..., 2]),
                self.e_hand(cat_ids[..., 3]),
                self.e_hand(cat_ids[..., 4]),
                self.e_hand(cat_ids[..., 5]),
                self.e_finger(cat_ids[..., 6]),
                self.e_finger(cat_ids[..., 7]),
                self.e_finger(cat_ids[..., 8]),
                self.e_char(cat_ids[..., 9]),
                self.e_bound(cat_ids[..., 10]),
            ),
            dim=-1,
        )
        x = self.stem_norm(self.stem_proj(torch.cat((emb, cont_feats), dim=-1)))
        x = self.stem_drop(x)

        task_emb = self.e_task(cat_ids[..., 11])
        target_log_wpm = cont_feats[..., 22:23]
        cond_in = torch.cat((task_emb, target_log_wpm), dim=-1)
        cond = self.cond_fc2(F.silu(self.cond_fc1(cond_in)))
        cond_act = F.silu(cond)
        return x, cond_act

    def _build_train_alibi_bias(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        window_size: int | None,
    ) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device)
        dist = pos[:, None] - pos[None, :]  # i - j: >=0 is causal
        if window_size is not None:
            valid = (dist >= 0) & (dist <= window_size)
        else:
            valid = dist >= 0
        clamped_dist = dist.clamp(min=0).to(dtype=torch.float32)
        bias = -self.alibi_slopes.to(device=device, dtype=torch.float32).view(1, self.n_heads, 1, 1) * clamped_dist.view(1, 1, seq_len, seq_len)
        bias = bias.masked_fill(~valid.view(1, 1, seq_len, seq_len), -1e4)
        return bias.to(dtype=dtype)

    def _run_mdn_head(self, x: torch.Tensor, cond_act: torch.Tensor) -> torch.Tensor:
        gf, bf = self.final_ada_ln(cond_act).chunk(2, dim=-1)
        hf = (1.0 + gf) * self.final_norm(x) + bf
        raw_mdn = self.mdn_fc2(F.silu(self.mdn_fc1(hf)))
        return parameterize_mdn(raw_mdn, self.mdn_cfg)

    def forward_train(
        self,
        cat_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        window_size: int | None = 128,
    ) -> torch.Tensor:
        """Parallel causal forward pass returning parameterized MDN params [B, L, 48] in FP32."""
        seq_len = cat_ids.shape[1]
        x, cond_act = self._encode_inputs(cat_ids, cont_feats)
        attn_bias = self._build_train_alibi_bias(seq_len, x.device, x.dtype, window_size=window_size)

        for blk in self.blocks:
            x = blk.forward_train(x, cond_act, attn_bias)

        # MDN head forced to FP32 even during BF16 autocast.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return self._run_mdn_head(x.float(), cond_act.float())

    def forward_step(
        self,
        cat_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step static sliding-window KV-cache decode (ONNX Opset 17 contract).

        Inputs:
            cat_ids: int64[B, 12]
            cont_feats: float32[B, 28]
            past_k: float32[4, B, 4, 128, 32]
            past_v: float32[4, B, 4, 128, 32]
            attn_mask: float32[B, 1, 1, 129]
        Returns:
            mdn_params: float32[B, 48]
            present_k: float32[4, B, 4, 128, 32]
            present_v: float32[4, B, 4, 128, 32]
        """
        x, cond_act = self._encode_inputs(cat_ids.unsqueeze(1), cont_feats.unsqueeze(1))
        step_bias = self.alibi_step_bias + attn_mask  # [B, 4, 1, 129]

        past_k_layers = torch.unbind(past_k, dim=0)
        past_v_layers = torch.unbind(past_v, dim=0)
        present_k_list: list[torch.Tensor] = []
        present_v_list: list[torch.Tensor] = []

        for l, blk in enumerate(self.blocks):
            x, pk_out, pv_out = blk.forward_step(
                x, cond_act, past_k_layers[l], past_v_layers[l], step_bias
            )
            present_k_list.append(pk_out)
            present_v_list.append(pv_out)

        mdn_params = self._run_mdn_head(x, cond_act).squeeze(1)
        return mdn_params, torch.stack(present_k_list, dim=0), torch.stack(present_v_list, dim=0)

    def forward(
        self,
        cat_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_step(cat_ids, cont_feats, past_k, past_v, attn_mask)
