import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mask_neg_value(dtype: torch.dtype) -> float:
    """Return a finite large negative mask value safe for FP16, BF16, and FP32 softmax."""
    if dtype == torch.float16:
        return -1e4
    return -1e9


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Causal dilated residual block."""

    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.norm = nn.LayerNorm(n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.relu1(self.chomp1(self.conv1(x))))
        out = self.drop2(self.relu2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        out = out + res
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        return out


class TCN(nn.Module):
    """Temporal Convolutional Network (2 causal dilated residual blocks)."""

    def __init__(self, dim: int, num_levels: int = 2, kernel_size: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        for i in range(num_levels):
            dilation = 2 ** i
            layers.append(TemporalBlock(dim, dim, kernel_size=kernel_size, dilation=dilation, dropout=dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.transpose(1, 2)).transpose(1, 2)


class ContextConfidenceHead(nn.Module):
    """
    Context- & Structure-Aware Confidence Head:
    Scores each short-range H-T path using:
      1. Path representation h_p (B, M, D)
      2. Query entity-role context interaction h_p * LayerNorm(W_q([h_h || h_t]))
      3. Structural path features f_p = [1/len_p, mean_dt/L, min_dt/L, max_dt/L]
    Outputs unconstrained confidence logits u_p and probabilities c_hat_p = sigmoid(u_p).
    """

    def __init__(self, dim: int, use_context: bool = True, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.use_context = use_context
        hidden = max(64, dim // 2)
        if use_context:
            self.ctx_proj = nn.Sequential(
                nn.Linear(2 * dim, dim),
                nn.LayerNorm(dim),
                nn.Tanh(),
            )
            in_dim = 2 * dim + 4
        else:
            self.ctx_proj = None
            in_dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        h_paths: torch.Tensor,
        h_h: torch.Tensor = None,
        h_t: torch.Tensor = None,
        path_struct: torch.Tensor = None,
    ):
        B, M, _ = h_paths.shape
        if self.use_context and h_h is not None and h_t is not None:
            q_ctx = self.ctx_proj(torch.cat([h_h, h_t], dim=-1)).unsqueeze(1)
            inter = h_paths * q_ctx
            if path_struct is None:
                path_struct = h_paths.new_zeros((B, M, 4))
            feats = torch.cat([h_paths, inter, path_struct], dim=-1)
        else:
            feats = h_paths
        logits = self.mlp(feats).squeeze(-1)
        c_hat = torch.sigmoid(logits)
        return logits, c_hat


class HTPathEncoder(nn.Module):
    """
    Short-range Head-to-Tail (H-T) path encoder with causal TCN, masked intra-path
    self-attention, and Stage-1 prior-guided confidence aggregation.
    """

    def __init__(
        self,
        dim: int,
        max_paths: int = 8,
        dropout: float = 0.1,
        use_ht_conf: bool = True,
        use_conf_ctx: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.max_paths = max_paths
        self.use_ht_conf = use_ht_conf

        self.tcn = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)

        self.conf_head = ContextConfidenceHead(dim, use_context=use_conf_ctx, dropout=dropout)
        self.alpha_conf = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.alpha_len = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.alpha_dt = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def encode_individual_paths(
        self,
        rel_emb_table: nn.Embedding,
        path_rels: torch.Tensor,
        path_dts: torch.Tensor,
        path_lens: torch.Tensor,
        decay_lambda: float,
    ) -> torch.Tensor:
        B, M, K = path_rels.shape
        device = path_rels.device
        d = self.dim

        pos = torch.arange(K, device=device).view(1, 1, K)
        hop_mask = pos < path_lens.unsqueeze(-1)
        path_valid = path_lens > 0

        emb = rel_emb_table(path_rels)
        gamma = (decay_lambda ** path_dts.float()).unsqueeze(-1)
        p_ht = emb * gamma * hop_mask.unsqueeze(-1).float()

        flat_valid = path_valid.view(-1)
        h_paths = torch.zeros(B * M, d, device=device, dtype=p_ht.dtype)

        if flat_valid.any():
            p_v = p_ht.view(B * M, K, d)[flat_valid]
            hm_v = hop_mask.view(B * M, K)[flat_valid]
            lens_v = path_lens.view(-1)[flat_valid].float()

            h_tcn = self.tcn(p_v) * hm_v.unsqueeze(-1).float()
            Q = self.W_q(h_tcn)
            K_mat = self.W_k(h_tcn)
            V = self.W_v(h_tcn)
            attn_scores = torch.bmm(Q, K_mat.transpose(1, 2)) / math.sqrt(d)
            attn_scores = attn_scores.masked_fill(~hm_v.unsqueeze(1), _mask_neg_value(attn_scores.dtype))
            attn_weights = F.softmax(attn_scores, dim=-1)
            a_ht = torch.bmm(attn_weights, V) * hm_v.unsqueeze(-1).float()
            h_paths[flat_valid] = a_ht.sum(dim=1) / lens_v.unsqueeze(-1).clamp(min=1.0)

        return h_paths.view(B, M, d)

    @staticmethod
    def _compute_path_struct_features(path_dts: torch.Tensor, path_lens: torch.Tensor, history_len: int):
        B, M, K = path_dts.shape
        device = path_dts.device
        pos = torch.arange(K, device=device).view(1, 1, K)
        hop_mask = pos < path_lens.unsqueeze(-1)
        path_valid = path_lens > 0
        L = float(max(history_len, 1))
        dts_f = path_dts.float()
        lens_f = path_lens.float().clamp(min=1.0)

        inv_len = torch.where(path_valid, 1.0 / lens_f, torch.zeros_like(lens_f))
        mean_dt = (dts_f * hop_mask.float()).sum(dim=-1) / lens_f
        mean_dt_norm = torch.where(path_valid, mean_dt / L, torch.zeros_like(lens_f))
        min_dt = dts_f.masked_fill(~hop_mask, L).min(dim=-1).values
        min_dt_norm = torch.where(path_valid, min_dt / L, torch.zeros_like(lens_f))
        max_dt = (dts_f * hop_mask.float()).max(dim=-1).values
        max_dt_norm = torch.where(path_valid, max_dt / L, torch.zeros_like(lens_f))

        struct = torch.stack([inv_len, mean_dt_norm, min_dt_norm, max_dt_norm], dim=-1)
        return struct, mean_dt_norm

    def forward(
        self,
        rel_emb_table: nn.Embedding,
        path_rels: torch.Tensor,
        path_dts: torch.Tensor,
        path_lens: torch.Tensor,
        decay_lambda: float,
        path_reached: torch.Tensor = None,
        h_h: torch.Tensor = None,
        h_t: torch.Tensor = None,
        history_len: int = 3,
    ):
        B, M, _ = path_rels.shape
        path_valid = path_lens > 0
        reached_mask = (path_valid & (path_reached > 0)) if path_reached is not None else path_valid
        rm_f = reached_mask.float()

        h_paths = self.encode_individual_paths(rel_emb_table, path_rels, path_dts, path_lens, decay_lambda)
        path_struct, mean_dt_norm = self._compute_path_struct_features(path_dts, path_lens, history_len)

        conf_logits, c_hat = self.conf_head(h_paths, h_h=h_h, h_t=h_t, path_struct=path_struct)
        h_h_det = h_h.detach() if h_h is not None else None
        h_t_det = h_t.detach() if h_t is not None else None
        conf_logits_detached, _ = self.conf_head(h_paths.detach(), h_h=h_h_det, h_t=h_t_det, path_struct=path_struct)

        log_len = torch.log(path_lens.float().clamp(min=1.0))
        if self.use_ht_conf:
            agg_logits = (
                self.alpha_conf * conf_logits
                - self.alpha_len * log_len
                - self.alpha_dt * mean_dt_norm
            )
        else:
            agg_logits = -log_len

        masked_logits = agg_logits.masked_fill(~reached_mask, _mask_neg_value(agg_logits.dtype))
        beta = F.softmax(masked_logits, dim=-1) * rm_f
        has_reached = reached_mask.any(dim=1, keepdim=True).float()
        beta = beta * has_reached
        h_ht = (h_paths * beta.unsqueeze(-1)).sum(dim=1)

        n_rc = rm_f.sum(dim=1, keepdim=True)
        log_cnt = torch.log1p(n_rc) / math.log(1.0 + max(M, 1))
        max_c = (c_hat * rm_f).max(dim=1, keepdim=True).values
        w_mean_c = (c_hat * beta).sum(dim=1, keepdim=True)
        inv_len = path_struct[:, :, 0]
        max_inv_len = (inv_len * rm_f).max(dim=1, keepdim=True).values
        inv_dt = torch.where(reached_mask, 1.0 / (mean_dt_norm * float(max(history_len, 1))).clamp(min=1.0), torch.zeros_like(rm_f))
        max_inv_dt = inv_dt.max(dim=1, keepdim=True).values
        ht_evidence = torch.cat([has_reached, log_cnt, max_c, w_mean_c, max_inv_len, max_inv_dt], dim=-1) * has_reached

        aux = {
            "h_paths": h_paths,
            "path_valid": path_valid,
            "reached_mask": reached_mask,
            "conf_logits": conf_logits,
            "conf_logits_detached": conf_logits_detached,
            "c_hat": c_hat,
            "beta": beta,
            "ht_evidence": ht_evidence,
            "path_struct": path_struct,
        }
        return h_ht, aux


class SharedPathEncoder(nn.Module):
    """GPU EmbeddingBag pooling over short-range shared-head (P_hh) and shared-tail (P_tt) relations."""

    def __init__(self, dim: int, num_e: int, num_t: int, csr: dict, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_e = num_e
        self.num_t = num_t

        self.register_buffer("hh_offsets", torch.from_numpy(csr["hh_offsets"]).long(), persistent=False)
        self.register_buffer("hh_rels", torch.from_numpy(csr["hh_rels"]).long(), persistent=False)
        self.register_buffer("hh_weights", torch.from_numpy(csr["hh_weights"]).float(), persistent=False)

        self.register_buffer("tt_offsets", torch.from_numpy(csr["tt_offsets"]).long(), persistent=False)
        self.register_buffer("tt_rels", torch.from_numpy(csr["tt_rels"]).long(), persistent=False)
        self.register_buffer("tt_weights", torch.from_numpy(csr["tt_weights"]).float(), persistent=False)

        self.tcn_hh = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)
        self.tcn_tt = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)

    @staticmethod
    def _pool_slots(
        slots: torch.Tensor,
        offsets: torch.Tensor,
        rels: torch.Tensor,
        weights: torch.Tensor,
        emb_weight: torch.Tensor,
    ) -> torch.Tensor:
        device = slots.device
        N = slots.numel()
        out = torch.zeros(N, emb_weight.shape[1], device=device, dtype=emb_weight.dtype)

        valid_slot = slots >= 0
        if not valid_slot.any():
            return out

        safe_slots = slots.clamp(min=0)
        starts = offsets[safe_slots]
        ends = offsets[safe_slots + 1]
        lengths = torch.where(valid_slot, ends - starts, torch.zeros_like(starts))
        total_nnz = int(lengths.sum().item())
        if total_nnz == 0:
            return out

        nz_mask = lengths > 0
        nz_pos = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
        nz_starts = starts[nz_pos]
        nz_lens = lengths[nz_pos]

        bag_offsets = torch.cumsum(nz_lens, dim=0) - nz_lens
        global_idx = torch.arange(total_nnz, device=device, dtype=torch.long)
        intra_idx = global_idx - torch.repeat_interleave(bag_offsets, nz_lens)
        flat_csr_idx = torch.repeat_interleave(nz_starts, nz_lens) + intra_idx

        flat_rels = rels[flat_csr_idx]
        flat_w = weights[flat_csr_idx].to(emb_weight.dtype)

        pooled_nz = F.embedding_bag(
            flat_rels,
            emb_weight,
            offsets=bag_offsets,
            per_sample_weights=flat_w,
            mode="sum",
        )
        out[nz_pos] = pooled_nz
        return out

    def forward(
        self,
        rel_emb_weight: torch.Tensor,
        e_s: torch.Tensor,
        e_o: torch.Tensor,
        t_q: torch.Tensor,
        history_len: int,
        decay_lambda: float,
    ):
        B = e_s.shape[0]
        L = history_len
        device = e_s.device

        dts = torch.arange(L, 0, -1, device=device)
        tau = t_q.unsqueeze(1) - dts.unsqueeze(0)
        valid_t = (tau >= 0) & (tau < self.num_t)
        valid_s = valid_t & (e_s.unsqueeze(1) >= 0) & (e_s.unsqueeze(1) < self.num_e)
        valid_o = valid_t & (e_o.unsqueeze(1) >= 0) & (e_o.unsqueeze(1) < self.num_e)

        hh_slots = torch.where(valid_s, tau * self.num_e + e_s.unsqueeze(1), torch.full_like(tau, -1))
        tt_slots = torch.where(valid_o, tau * self.num_e + e_o.unsqueeze(1), torch.full_like(tau, -1))

        p_hh = self._pool_slots(
            hh_slots.reshape(-1), self.hh_offsets, self.hh_rels, self.hh_weights, rel_emb_weight
        ).view(B, L, self.dim)
        p_tt = self._pool_slots(
            tt_slots.reshape(-1), self.tt_offsets, self.tt_rels, self.tt_weights, rel_emb_weight
        ).view(B, L, self.dim)

        gamma = (decay_lambda ** dts.float()).view(1, L, 1)
        h_h = self.tcn_hh(p_hh * gamma)[:, -1, :]
        h_t = self.tcn_tt(p_tt * gamma)[:, -1, :]
        return h_h, h_t


class CausalEntityProfileEncoder(nn.Module):
    """Strictly causal (t' < t_q), strictly inductive multi-scale entity role profile encoder."""

    def __init__(self, dim: int, num_e: int, num_t: int, causal_mem: dict, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_e = num_e
        self.num_t = num_t

        for prefix in ("ent_med", "ent_slow"):
            self.register_buffer(f"{prefix}_offsets", torch.from_numpy(causal_mem[f"{prefix}_offsets"]).long(), persistent=False)
            self.register_buffer(f"{prefix}_rels", torch.from_numpy(causal_mem[f"{prefix}_rels"]).long(), persistent=False)
            self.register_buffer(f"{prefix}_weights", torch.from_numpy(causal_mem[f"{prefix}_weights"]).float(), persistent=False)
            self.register_buffer(f"{prefix}_activity", torch.from_numpy(causal_mem[f"{prefix}_activity"].astype(np.float32)), persistent=False)

        self.head_proj = nn.Sequential(
            nn.Linear(2 * dim + 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tail_proj = nn.Sequential(
            nn.Linear(2 * dim + 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _lookup_slots(self, ent: torch.Tensor, t_q: torch.Tensor):
        valid = (ent >= 0) & (ent < self.num_e) & (t_q >= 0) & (t_q < self.num_t)
        slots = torch.where(valid, t_q * self.num_e + ent, torch.full_like(ent, -1))
        safe = slots.clamp(min=0)
        act_m = torch.where(valid, self.ent_med_activity[safe], torch.zeros_like(self.ent_med_activity[safe]))
        act_s = torch.where(valid, self.ent_slow_activity[safe], torch.zeros_like(self.ent_slow_activity[safe]))
        return slots, valid.float().unsqueeze(-1), torch.stack([act_m, act_s], dim=-1)

    def forward(self, rel_emb_weight: torch.Tensor, e_s: torch.Tensor, e_o: torch.Tensor, t_q: torch.Tensor):
        s_slots, s_valid, s_act = self._lookup_slots(e_s, t_q)
        o_slots, o_valid, o_act = self._lookup_slots(e_o, t_q)

        s_med = SharedPathEncoder._pool_slots(s_slots, self.ent_med_offsets, self.ent_med_rels, self.ent_med_weights, rel_emb_weight)
        s_slow = SharedPathEncoder._pool_slots(s_slots, self.ent_slow_offsets, self.ent_slow_rels, self.ent_slow_weights, rel_emb_weight)
        o_med = SharedPathEncoder._pool_slots(o_slots, self.ent_med_offsets, self.ent_med_rels, self.ent_med_weights, rel_emb_weight)
        o_slow = SharedPathEncoder._pool_slots(o_slots, self.ent_slow_offsets, self.ent_slow_rels, self.ent_slow_weights, rel_emb_weight)

        s_has = ((s_act.sum(dim=-1, keepdim=True) > 0).float()) * s_valid
        o_has = ((o_act.sum(dim=-1, keepdim=True) > 0).float()) * o_valid

        h_h_long = self.head_proj(torch.cat([s_med, s_slow, s_act], dim=-1)) * s_has
        h_t_long = self.tail_proj(torch.cat([o_med, o_slow, o_act], dim=-1)) * o_has
        ent_activity = torch.cat([s_act * s_has, o_act * o_has], dim=-1)
        return h_h_long, h_t_long, ent_activity


class CausalPairHistoryEncoder(nn.Module):
    """Strictly causal (t' < t_q), strictly inductive multi-scale pairwise history encoder + recurrence residual."""

    def __init__(self, dim: int, num_r_total: int, dropout: float = 0.1, use_recur: bool = True):
        super().__init__()
        self.dim = dim
        self.num_r_total = num_r_total
        self.num_r = num_r_total // 2
        self.pad_rel = num_r_total
        self.use_recur = use_recur

        self.pool_attn = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(2 * dim + 4, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if use_recur:
            self.rel_recur_w = nn.Parameter(torch.full((num_r_total, 4), 0.25))
            self.rel_recip_w = nn.Parameter(torch.full((num_r_total, 4), 0.10))
            self.recur_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
            self.recip_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        else:
            self.rel_recur_w = None
            self.rel_recip_w = None
            self.recur_mlp = None
            self.recip_mlp = None

    def forward(
        self,
        rel_emb_table: nn.Embedding,
        pair_rels: torch.Tensor,
        pair_feats: torch.Tensor,
        pair_summary: torch.Tensor,
    ):
        B, _ = pair_rels.shape
        valid = pair_rels < self.pad_rel
        has_pair = valid.any(dim=1, keepdim=True).float()

        emb = rel_emb_table(pair_rels.clamp(min=0, max=self.pad_rel))
        pf = pair_feats.to(emb.dtype)
        ps = pair_summary.to(emb.dtype)

        attn_logits = self.pool_attn(pf)
        attn_logits = attn_logits.masked_fill(~valid.unsqueeze(-1), _mask_neg_value(attn_logits.dtype))
        attn_w = F.softmax(attn_logits, dim=1) * valid.unsqueeze(-1).to(emb.dtype) * has_pair.unsqueeze(-1).to(emb.dtype)

        pooled_0 = (emb * attn_w[:, :, 0:1]).sum(dim=1)
        pooled_1 = (emb * attn_w[:, :, 1:2]).sum(dim=1)
        h_pair = self.pair_proj(torch.cat([pooled_0, pooled_1, ps], dim=-1)) * has_pair.to(emb.dtype)

        score_recur = None
        if self.use_recur:
            score_recur = emb.new_zeros((B, self.num_r_total))
            if valid.any():
                r_idx = pair_rels.clamp(min=0, max=self.num_r_total - 1)
                inv_idx = torch.where(r_idx < self.num_r, r_idx + self.num_r, r_idx - self.num_r)
                vf = valid.to(emb.dtype)
                w_rec = self.rel_recur_w.to(emb.dtype)[r_idx]
                s_rec = ((w_rec * pf).sum(dim=-1) + self.recur_mlp(pf).squeeze(-1)) * vf
                score_recur.scatter_add_(1, r_idx, s_rec)
                w_rcp = self.rel_recip_w.to(emb.dtype)[inv_idx]
                s_rcp = ((w_rcp * pf).sum(dim=-1) + self.recip_mlp(pf).squeeze(-1)) * vf
                score_recur.scatter_add_(1, inv_idx, s_rcp)

        return h_pair, score_recur


class CausalBridgeEncoder(nn.Module):
    """Optional strictly causal (t' < t_q) long-range 2-hop common-neighbor bridge encoder."""

    def __init__(self, dim: int, num_r_total: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.pad_rel = num_r_total
        self.comp_mlp = nn.Sequential(
            nn.Linear(3 * dim + 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_net = nn.Sequential(nn.Linear(dim + 3, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(
        self,
        rel_emb_table: nn.Embedding,
        bridge_rels: torch.Tensor,
        bridge_feats: torch.Tensor,
        bridge_summary: torch.Tensor,
    ):
        r1 = bridge_rels[:, :, 0]
        r2 = bridge_rels[:, :, 1]
        valid = (r1 < self.pad_rel) & (r2 < self.pad_rel)
        has_br = valid.any(dim=1, keepdim=True).float()

        e1 = rel_emb_table(r1.clamp(min=0, max=self.pad_rel))
        e2 = rel_emb_table(r2.clamp(min=0, max=self.pad_rel))
        bf = bridge_feats.to(e1.dtype)
        bs = bridge_summary.to(e1.dtype)

        h_each = self.comp_mlp(torch.cat([e1, e2, e1 * e2, bf], dim=-1))
        logits = self.attn_net(torch.cat([h_each, bf], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~valid, _mask_neg_value(logits.dtype))
        w = F.softmax(logits, dim=-1) * valid.to(e1.dtype) * has_br.to(e1.dtype)
        h_bridge = (h_each * w.unsqueeze(-1)).sum(dim=1) * has_br.to(e1.dtype)
        return h_bridge, bs


class MultiSourceConfidenceFusion(nn.Module):
    """
    Stage-2 Multi-Source Confidence Arbitration:
      - Multi-scale entity short+long blending
      - Head-tail role compatibility interaction: MLP([h_h * h_t || |h_h - h_t|])
      - Reliability-conditioned 5-way (or 6-way with bridges) bottleneck gate
      - Residual LayerNorm refinement + context-conditioned recurrence gate
    """

    def __init__(
        self,
        dim: int,
        evidence_dim: int = 14,
        dropout: float = 0.1,
        use_inter: bool = True,
        use_ent_long: bool = True,
        stage2_fusion: str = "conf_gate",
        use_bridge: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.evidence_dim = evidence_dim
        self.use_inter = use_inter
        self.use_ent_long = use_ent_long
        self.stage2_fusion = stage2_fusion
        self.use_bridge = use_bridge
        self.num_branches = 6 if use_bridge else 5

        if use_ent_long:
            self.h_blend_gate = nn.Linear(2 * dim + 2, dim)
            self.t_blend_gate = nn.Linear(2 * dim + 2, dim)
        else:
            self.h_blend_gate = None
            self.t_blend_gate = None

        if use_inter:
            self.inter_mlp = nn.Sequential(
                nn.Linear(2 * dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.out_ffn = nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
            )
            self.out_norm = nn.LayerNorm(dim)
        else:
            self.inter_mlp = None
            self.out_ffn = None
            self.out_norm = None

        if stage2_fusion == "conf_gate":
            self.gate_net = nn.Sequential(
                nn.Linear(self.num_branches * dim + evidence_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, self.num_branches * dim),
            )
            self.recur_gate = nn.Sequential(nn.Linear(dim + evidence_dim, 64), nn.GELU(), nn.Linear(64, 1))
            self.concat_proj = None
        elif stage2_fusion == "plain_gate":
            self.gate_net = nn.Sequential(
                nn.Linear(self.num_branches * dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, self.num_branches * dim),
            )
            self.recur_gate = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
            self.concat_proj = None
        elif stage2_fusion == "concat":
            self.gate_net = None
            self.concat_proj = nn.Linear(self.num_branches * dim, dim)
            self.recur_gate = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        elif stage2_fusion == "mean":
            self.gate_net = None
            self.concat_proj = None
            self.recur_gate = None
        else:
            raise ValueError(f"Unknown stage2_fusion: {stage2_fusion}")

    def combine_entity_roles(
        self,
        h_h_short: torch.Tensor,
        h_t_short: torch.Tensor,
        h_h_long: torch.Tensor = None,
        h_t_long: torch.Tensor = None,
        ent_activity: torch.Tensor = None,
    ):
        if self.use_ent_long and h_h_long is not None and h_t_long is not None:
            if ent_activity is None:
                ent_activity = h_h_short.new_zeros((h_h_short.shape[0], 4))
            g_hl = torch.sigmoid(self.h_blend_gate(torch.cat([h_h_short, h_h_long, ent_activity[:, :2]], dim=-1)))
            g_tl = torch.sigmoid(self.t_blend_gate(torch.cat([h_t_short, h_t_long, ent_activity[:, 2:]], dim=-1)))
            h_h = h_h_short + g_hl * h_h_long
            h_t = h_t_short + g_tl * h_t_long
        else:
            h_h, h_t = h_h_short, h_t_short

        if self.use_inter:
            h_inter = self.inter_mlp(torch.cat([h_h * h_t, (h_h - h_t).abs()], dim=-1))
        else:
            h_inter = torch.zeros_like(h_h)
        return h_h, h_t, h_inter

    def fuse(
        self,
        h_ht: torch.Tensor,
        h_pair: torch.Tensor,
        h_h: torch.Tensor,
        h_t: torch.Tensor,
        h_inter: torch.Tensor,
        e_all: torch.Tensor,
        h_bridge: torch.Tensor = None,
    ):
        branches = [h_ht, h_pair, h_h, h_t, h_inter]
        if self.use_bridge:
            branches.append(h_bridge if h_bridge is not None else torch.zeros_like(h_h))
        cat_b = torch.cat(branches, dim=-1)

        if self.stage2_fusion == "conf_gate":
            gates = torch.sigmoid(self.gate_net(torch.cat([cat_b, e_all], dim=-1)))
            g_tuple = gates.chunk(self.num_branches, dim=-1)
            h_sum = sum(g * b for g, b in zip(g_tuple, branches))
        elif self.stage2_fusion == "plain_gate":
            gates = torch.sigmoid(self.gate_net(cat_b))
            g_tuple = gates.chunk(self.num_branches, dim=-1)
            h_sum = sum(g * b for g, b in zip(g_tuple, branches))
        elif self.stage2_fusion == "concat":
            h_sum = self.concat_proj(cat_b)
            ones_g = torch.ones_like(h_h)
            g_tuple = tuple(ones_g for _ in range(self.num_branches))
        else:
            h_sum = sum(branches) / float(self.num_branches)
            w_g = h_h.new_full(h_h.shape, 1.0 / float(self.num_branches))
            g_tuple = tuple(w_g for _ in range(self.num_branches))

        h_fused = self.out_norm(h_sum + self.out_ffn(h_sum)) if self.use_inter else h_sum

        if self.stage2_fusion == "conf_gate":
            gamma_rec = 2.0 * torch.sigmoid(self.recur_gate(torch.cat([h_fused, e_all], dim=-1)))
        elif self.stage2_fusion in ("plain_gate", "concat"):
            gamma_rec = 2.0 * torch.sigmoid(self.recur_gate(h_fused))
        else:
            gamma_rec = h_fused.new_ones((h_fused.shape[0], 1))
        return h_fused, gamma_rec, g_tuple


class CRME(nn.Module):
    """
    CRME: Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement for TKGs.
    100% strictly causal (t' < t_q) and 100% strictly inductive (zero entity ID embedding tables).
    """

    def __init__(
        self,
        num_r_total: int,
        num_e: int,
        num_t: int,
        csr: dict,
        causal_mem: dict = None,
        dim: int = 256,
        history_len: int = 3,
        decay_lambda: float = 0.9,
        max_paths: int = 10,
        dropout: float = 0.1,
        tie_decoder: bool = False,
        conf_tau: float = 1.0,
        conf_lambda: float = 0.1,
        use_pair: bool = True,
        use_recur: bool = True,
        use_ent_long: bool = True,
        use_inter: bool = True,
        use_ht_conf: bool = True,
        stage2_fusion: str = "conf_gate",
        use_bridge: bool = False,
    ):
        super().__init__()
        self.num_r_total = num_r_total
        self.pad_rel = num_r_total
        self.dim = dim
        self.history_len = history_len
        self.decay_lambda = decay_lambda
        self.tie_decoder = tie_decoder
        self.conf_tau = conf_tau
        self.conf_lambda = conf_lambda
        self.use_pair = use_pair
        self.use_recur = use_recur
        self.use_ent_long = use_ent_long
        self.use_inter = use_inter
        self.use_ht_conf = use_ht_conf
        self.stage2_fusion = stage2_fusion
        self.use_bridge = use_bridge

        self.rel_emb = nn.Embedding(num_r_total + 1, dim, padding_idx=self.pad_rel)
        self.ht_encoder = HTPathEncoder(
            dim=dim, max_paths=max_paths, dropout=dropout, use_ht_conf=use_ht_conf, use_conf_ctx=True
        )
        self.shared_encoder = SharedPathEncoder(dim=dim, num_e=num_e, num_t=num_t, csr=csr, dropout=dropout)

        ev_dim = 17 if use_bridge else 14
        self.fusion = MultiSourceConfidenceFusion(
            dim=dim,
            evidence_dim=ev_dim,
            dropout=dropout,
            use_inter=use_inter,
            use_ent_long=use_ent_long,
            stage2_fusion=stage2_fusion,
            use_bridge=use_bridge,
        )
        self.ent_profile_encoder = (
            CausalEntityProfileEncoder(dim=dim, num_e=num_e, num_t=num_t, causal_mem=causal_mem, dropout=dropout)
            if (use_ent_long and causal_mem is not None)
            else None
        )
        self.pair_encoder = (
            CausalPairHistoryEncoder(dim=dim, num_r_total=num_r_total, dropout=dropout, use_recur=use_recur)
            if use_pair
            else None
        )
        self.bridge_encoder = (
            CausalBridgeEncoder(dim=dim, num_r_total=num_r_total, dropout=dropout) if use_bridge else None
        )

        self.decoder_R = None if tie_decoder else nn.Parameter(torch.empty(num_r_total, dim))
        self._init_parameters()

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        # Seamless compatibility if loading checkpoints saved with earlier 'v3_fusion.*' key prefix,
        # and PyTorch 2.0.0 compatibility (avoid passing unsupported 'assign' kwarg unconditionally).
        if any(k.startswith("v3_fusion.") for k in state_dict.keys()):
            state_dict = {
                (k.replace("v3_fusion.", "fusion.", 1) if k.startswith("v3_fusion.") else k): v
                for k, v in state_dict.items()
            }
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def _init_parameters(self):
        for name, p in self.named_parameters():
            if "bias" in name or "norm" in name:
                if "weight" in name:
                    nn.init.ones_(p)
                else:
                    nn.init.zeros_(p)
            elif p.dim() >= 2:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            nn.init.normal_(self.ht_encoder.conf_head.mlp[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ht_encoder.conf_head.mlp[-1].bias)
            self.ht_encoder.alpha_conf.fill_(0.5)
            self.ht_encoder.alpha_len.fill_(1.0)
            self.ht_encoder.alpha_dt.fill_(0.5)
            if self.pair_encoder is not None and self.pair_encoder.use_recur:
                self.pair_encoder.rel_recur_w.fill_(0.25)
                self.pair_encoder.rel_recip_w.fill_(0.10)
                nn.init.normal_(self.pair_encoder.recur_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pair_encoder.recur_mlp[-1].bias)
                nn.init.normal_(self.pair_encoder.recip_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pair_encoder.recip_mlp[-1].bias)
            self.rel_emb.weight[self.pad_rel].zero_()

    def get_decoder_R(self) -> torch.Tensor:
        if self.tie_decoder:
            return self.rel_emb.weight[:self.num_r_total]
        return self.decoder_R

    def forward(
        self,
        e_s: torch.Tensor,
        e_o: torch.Tensor,
        t_q: torch.Tensor,
        path_rels: torch.Tensor,
        path_dts: torch.Tensor,
        path_lens: torch.Tensor,
        path_reached: torch.Tensor = None,
        return_aux: bool = False,
        pair_rels: torch.Tensor = None,
        pair_feats: torch.Tensor = None,
        pair_summary: torch.Tensor = None,
        bridge_rels: torch.Tensor = None,
        bridge_feats: torch.Tensor = None,
        bridge_summary: torch.Tensor = None,
    ):
        B = e_s.shape[0]
        h_h_short, h_t_short = self.shared_encoder(
            self.rel_emb.weight, e_s, e_o, t_q, self.history_len, self.decay_lambda
        )
        if self.ent_profile_encoder is not None:
            h_h_long, h_t_long, ent_act = self.ent_profile_encoder(self.rel_emb.weight, e_s, e_o, t_q)
        else:
            h_h_long, h_t_long = None, None
            ent_act = h_h_short.new_zeros((B, 4))

        h_h, h_t, h_inter = self.fusion.combine_entity_roles(
            h_h_short, h_t_short, h_h_long=h_h_long, h_t_long=h_t_long, ent_activity=ent_act
        )

        h_ht, aux = self.ht_encoder(
            self.rel_emb,
            path_rels,
            path_dts,
            path_lens,
            self.decay_lambda,
            path_reached=path_reached,
            h_h=h_h,
            h_t=h_t,
            history_len=self.history_len,
        )
        aux["h_h"] = h_h
        aux["h_t"] = h_t

        if self.pair_encoder is not None and pair_rels is not None:
            h_pair, score_recur = self.pair_encoder(self.rel_emb, pair_rels, pair_feats, pair_summary)
            p_sum = pair_summary.to(h_h.dtype)
        else:
            h_pair = torch.zeros_like(h_h)
            score_recur = None
            p_sum = h_h.new_zeros((B, 4))

        ht_ev = aux["ht_evidence"]
        if self.use_bridge:
            if self.bridge_encoder is not None and bridge_rels is not None:
                h_bridge, b_sum = self.bridge_encoder(self.rel_emb, bridge_rels, bridge_feats, bridge_summary)
            else:
                h_bridge = torch.zeros_like(h_h)
                b_sum = h_h.new_zeros((B, 3))
            e_all = torch.cat([ht_ev, p_sum, ent_act.to(h_h.dtype), b_sum], dim=-1)
        else:
            h_bridge, b_sum = None, None
            e_all = torch.cat([ht_ev, p_sum, ent_act.to(h_h.dtype)], dim=-1)

        h_fused, gamma_rec, gates = self.fusion.fuse(h_ht, h_pair, h_h, h_t, h_inter, e_all, h_bridge=h_bridge)
        R_mat = self.get_decoder_R()
        scores = torch.matmul(h_fused, R_mat.t()) / math.sqrt(self.dim)
        if score_recur is not None:
            scores = scores + gamma_rec * score_recur

        aux.update({
            "h_pair": h_pair,
            "h_inter": h_inter,
            "h_bridge": h_bridge,
            "pair_summary": p_sum,
            "bridge_summary": b_sum,
            "ent_activity": ent_act.to(h_h.dtype),
            "score_recur": score_recur,
            "gamma_rec": gamma_rec,
            "gates": gates,
        })
        if return_aux:
            return scores, aux
        return scores

    def compute_confidence_loss(self, aux: dict, target_r: torch.Tensor) -> torch.Tensor:
        """Counterfactual fused log-likelihood gain pseudo-labels, strictly gradient-isolated to conf_head."""
        h_paths = aux["h_paths"]
        path_valid = aux["path_valid"]
        conf_logits = aux["conf_logits_detached"]

        if (not self.use_ht_conf) or conf_logits is None or not path_valid.any():
            return h_paths.new_tensor(0.0)

        with torch.no_grad():
            R_mat = self.get_decoder_R()
            B, M, D = h_paths.shape
            h_h, h_t = aux["h_h"], aux["h_t"]
            path_struct = aux["path_struct"]
            scale = 1.0 / math.sqrt(self.dim)

            flat_valid = path_valid.view(-1)
            q_idx = torch.arange(B, device=h_paths.device).unsqueeze(1).expand(B, M).reshape(-1)[flat_valid]
            hp_v = h_paths.reshape(B * M, D)[flat_valid]
            hh_v, ht_v, tgt_v = h_h[q_idx], h_t[q_idx], target_r[q_idx]

            ps_v = path_struct.reshape(B * M, 4)[flat_valid]
            ones_v = hp_v.new_ones((hp_v.shape[0], 1))
            log1_v = hp_v.new_full((hp_v.shape[0], 1), math.log(2.0) / math.log(1.0 + max(M, 1)))
            half_v = hp_v.new_full((hp_v.shape[0], 1), 0.5)
            inv_len_v = ps_v[:, 0:1]
            inv_dt_v = 1.0 / (ps_v[:, 1:2] * float(max(self.history_len, 1))).clamp(min=1.0)
            ev_ht_v = torch.cat([ones_v, log1_v, half_v, half_v, inv_len_v, inv_dt_v], dim=-1)

            h_pair, h_inter, h_bridge = aux["h_pair"], aux["h_inter"], aux.get("h_bridge")
            p_sum, b_sum, ent_act, s_rec = aux["pair_summary"], aux.get("bridge_summary"), aux["ent_activity"], aux["score_recur"]

            zero_ht = torch.zeros_like(h_h)
            if self.use_bridge:
                zero_ev = torch.cat([h_h.new_zeros((B, 6)), p_sum, ent_act, b_sum], dim=-1)
                e_all_v = torch.cat([ev_ht_v, p_sum[q_idx], ent_act[q_idx], b_sum[q_idx]], dim=-1)
                hb_q = h_bridge[q_idx] if h_bridge is not None else None
            else:
                zero_ev = torch.cat([h_h.new_zeros((B, 6)), p_sum, ent_act], dim=-1)
                e_all_v = torch.cat([ev_ht_v, p_sum[q_idx], ent_act[q_idx]], dim=-1)
                hb_q = None

            h_base_fused, g_rec_0, _ = self.fusion.fuse(zero_ht, h_pair, h_h, h_t, h_inter, zero_ev, h_bridge=h_bridge)
            base_logits = torch.matmul(h_base_fused, R_mat.t()) * scale
            if s_rec is not None:
                base_logits = base_logits + g_rec_0 * s_rec
            base_lp = F.log_softmax(base_logits, dim=-1).gather(1, target_r.unsqueeze(1)).squeeze(1)

            h_p_fused, g_rec_v, _ = self.fusion.fuse(hp_v, h_pair[q_idx], hh_v, ht_v, h_inter[q_idx], e_all_v, h_bridge=hb_q)
            p_logits = torch.matmul(h_p_fused, R_mat.t()) * scale
            if s_rec is not None:
                p_logits = p_logits + g_rec_v * s_rec[q_idx]
            p_lp = F.log_softmax(p_logits, dim=-1).gather(1, tgt_v.unsqueeze(1)).squeeze(1)

            delta_flat = h_paths.new_zeros((B * M,))
            delta_flat[flat_valid] = p_lp - base_lp[q_idx]
            c_pseudo = torch.sigmoid(delta_flat.view(B, M) / max(self.conf_tau, 1e-6))

        bce = F.binary_cross_entropy_with_logits(conf_logits, c_pseudo, reduction="none") * path_valid.float()
        has_valid = path_valid.any(dim=1).float()
        per_q_bce = bce.sum(dim=1) / path_valid.float().sum(dim=1).clamp(min=1.0)
        return (per_q_bce * has_valid).sum() / has_valid.sum().clamp(min=1.0)

    def compute_loss(
        self,
        scores: torch.Tensor,
        target_r: torch.Tensor,
        neg_rels: torch.Tensor = None,
        neg_weight: float = 1.0,
        aux: dict = None,
        return_components: bool = False,
    ):
        log_probs = F.log_softmax(scores, dim=-1)
        pos_loss = -log_probs.gather(1, target_r.unsqueeze(1)).squeeze(1).mean()

        if neg_rels is not None and neg_weight > 0.0:
            probs = torch.exp(log_probs)
            valid_neg = neg_rels < self.num_r_total
            safe_neg = neg_rels.clamp(min=0, max=self.num_r_total - 1)
            neg_probs = probs.gather(1, safe_neg)
            neg_log = torch.log((1.0 - neg_probs).clamp(min=1e-7)) * valid_neg.float()
            neg_loss = -neg_log.sum(dim=1).mean()
            pred_loss = pos_loss + neg_weight * neg_loss
        else:
            pred_loss = pos_loss

        if aux is not None and self.conf_lambda > 0.0:
            conf_loss = self.compute_confidence_loss(aux, target_r)
            total_loss = pred_loss + self.conf_lambda * conf_loss
        else:
            conf_loss = pred_loss.new_tensor(0.0)
            total_loss = pred_loss

        if return_components:
            return total_loss, pred_loss, conf_loss
        return total_loss
