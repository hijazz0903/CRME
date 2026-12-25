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
    """Causal dilated residual block following Bai et al. (2018) [3]."""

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


class ConfidenceHead(nn.Module):
    """
    CRME v1 Section 4.3.2 (Eqs. 4.6-4.7):
    Independent confidence projection space W_c in R^{d x d} and scoring vector w in R^d:
        z_p = W_c h_p
        c_hat_p = sigmoid((w^T z_p) / sqrt(d))
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.W_c = nn.Linear(dim, dim, bias=False)
        self.w = nn.Linear(dim, 1, bias=False)

    def forward(self, h_paths: torch.Tensor):
        # h_paths: (B, M, D)
        z_p = self.W_c(h_paths)                                 # (B, M, D)
        logits = self.w(z_p).squeeze(-1) / math.sqrt(self.dim)  # (B, M)
        c_hat = torch.sigmoid(logits)                           # (B, M) in (0, 1)
        return logits, c_hat


class ContextConfidenceHead(nn.Module):
    """
    CRME v2 Context- & Structure-Aware Confidence Head:
    Conditions path quality scoring on:
      1. Path representation h_p (B, M, D)
      2. Query shared-path context interaction h_p * q_ctx (when use_context=True),
         where q_ctx = LayerNorm(W_q([h_h || h_t]))
      3. Compact structural features f_p = [1/len_p, mean_dt/L, min_dt/L, max_dt/L] (when use_context=True)
    Outputs unconstrained confidence logits u_p and calibrated probabilities c_hat_p = sigmoid(u_p).
    """

    def __init__(self, dim: int, use_context: bool = True, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.use_context = use_context
        hidden = max(64, dim // 2)
        self.path_norm = nn.LayerNorm(dim)
        if use_context:
            self.ctx_proj = nn.Sequential(
                nn.Linear(2 * dim, dim),
                nn.LayerNorm(dim),
                nn.Tanh(),
            )
            self.struct_proj = nn.Sequential(
                nn.Linear(4, 32),
                nn.LayerNorm(32),
                nn.GELU(),
            )
            in_dim = 2 * dim + 32
        else:
            self.ctx_proj = None
            self.struct_proj = None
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
        B, M, D = h_paths.shape
        hp_n = self.path_norm(h_paths)
        if self.use_context and h_h is not None and h_t is not None:
            q_ctx = self.ctx_proj(torch.cat([h_h, h_t], dim=-1)).unsqueeze(1)  # (B, 1, D)
            inter = hp_n * q_ctx                                                # (B, M, D)
            if path_struct is None:
                path_struct = h_paths.new_zeros((B, M, 4))
            s_emb = self.struct_proj(path_struct)                               # (B, M, 32)
            feats = torch.cat([hp_n, inter, s_emb], dim=-1)
        else:
            feats = hp_n
        logits = self.mlp(feats).squeeze(-1)  # (B, M) unconstrained
        c_hat = torch.sigmoid(logits)
        return logits, c_hat


class HTPathEncoder(nn.Module):
    """
    RME Section 3.5 (Eqs. 8-13) + Table 5 aggregation modes,
    upgraded with CRME Stage-1 confidence-weighted aggregation (Section 4.3.3, Eqs. 4.9-4.10).
    """

    def __init__(
        self,
        dim: int,
        max_paths: int = 8,
        ht_agg: str = "len-weight",
        dropout: float = 0.1,
        v2_stage1_mode: str = "prior_logit",
        v2_conf_ctx: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.max_paths = max_paths
        self.ht_agg = ht_agg
        self.v2_stage1_mode = v2_stage1_mode
        self.v2_conf_ctx = v2_conf_ctx

        self.tcn = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)

        # Intra-path self-attention (Eqs. 10-12)
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)

        # Multi-path aggregation modules
        if ht_agg == "confidence":
            self.conf_head = ConfidenceHead(dim)
        elif ht_agg == "confidence_v2":
            self.conf_head = ContextConfidenceHead(dim, use_context=v2_conf_ctx, dropout=dropout)
            # Learnable log-prior / confidence scales for Stage-1 unconstrained Softmax:
            # u_tilde = alpha_conf * u_p - alpha_len * log(len_p) - alpha_dt * (mean_dt / L)
            self.alpha_conf = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.alpha_len = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.alpha_dt = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        elif ht_agg == "concat":
            self.concat_proj = nn.Linear(max_paths * dim, dim)
        elif ht_agg == "self-attn":
            self.p_Wq = nn.Linear(dim, dim, bias=False)
            self.p_Wk = nn.Linear(dim, dim, bias=False)
            self.p_Wv = nn.Linear(dim, dim, bias=False)
        elif ht_agg == "attn":
            self.path_attn = nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.Tanh(),
                nn.Linear(dim // 2, 1, bias=False),
            )
        elif ht_agg == "w-mean":
            w = torch.tensor([1.0 / (i + 1) for i in range(max_paths)], dtype=torch.float32)
            self.register_buffer("fixed_weights", w)

    def encode_individual_paths(
        self,
        rel_emb_table: nn.Embedding,
        path_rels: torch.Tensor,   # (B, M, K)
        path_dts: torch.Tensor,    # (B, M, K)
        path_lens: torch.Tensor,   # (B, M)
        decay_lambda: float,
    ) -> torch.Tensor:
        """Encode each valid path p into h_p in R^d (Eqs. 8-13)."""
        B, M, K = path_rels.shape
        device = path_rels.device
        d = self.dim

        pos = torch.arange(K, device=device).view(1, 1, K)
        hop_mask = pos < path_lens.unsqueeze(-1)  # (B, M, K)
        path_valid = path_lens > 0                # (B, M)

        # Eq. (8): time-decayed relation embeddings
        emb = rel_emb_table(path_rels)
        gamma = (decay_lambda ** path_dts.float()).unsqueeze(-1)
        p_ht = emb * gamma * hop_mask.unsqueeze(-1).float()

        flat_valid = path_valid.view(-1)
        h_paths = torch.zeros(B * M, d, device=device, dtype=p_ht.dtype)

        if flat_valid.any():
            p_v = p_ht.view(B * M, K, d)[flat_valid]
            hm_v = hop_mask.view(B * M, K)[flat_valid]
            lens_v = path_lens.view(-1)[flat_valid].float()

            # Eq. (9): TCN
            h_tcn = self.tcn(p_v) * hm_v.unsqueeze(-1).float()

            # Eqs. (10)-(12): masked intra-path self-attention
            Q = self.W_q(h_tcn)
            K_mat = self.W_k(h_tcn)
            V = self.W_v(h_tcn)
            attn_scores = torch.bmm(Q, K_mat.transpose(1, 2)) / math.sqrt(d)
            attn_scores = attn_scores.masked_fill(~hm_v.unsqueeze(1), _mask_neg_value(attn_scores.dtype))
            attn_weights = F.softmax(attn_scores, dim=-1)
            a_ht = torch.bmm(attn_weights, V)

            # Eq. (13): average over valid steps 1..k
            a_ht = a_ht * hm_v.unsqueeze(-1).float()
            h_valid = a_ht.sum(dim=1) / lens_v.unsqueeze(-1).clamp(min=1.0)
            h_paths[flat_valid] = h_valid

        return h_paths.view(B, M, d)

    @staticmethod
    def _compute_path_struct_features(
        path_dts: torch.Tensor,
        path_lens: torch.Tensor,
        history_len: int,
    ):
        """
        Compute per-path structural features (B, M, 4):
          [1 / len_p, mean_dt / L, min_dt / L, max_dt / L]
        and mean_dt_norm = mean_dt / L (B, M) for Stage-1 recency prior.
        """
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
        d = self.dim
        path_valid = path_lens > 0
        # Reached H-T closed paths mask (for Stage-1 aggregation)
        if path_reached is not None:
            reached_mask = path_valid & (path_reached > 0)
        else:
            reached_mask = path_valid

        h_paths = self.encode_individual_paths(
            rel_emb_table, path_rels, path_dts, path_lens, decay_lambda
        )
        rm_f = reached_mask.float()
        aux = {
            "h_paths": h_paths,
            "path_valid": path_valid,
            "reached_mask": reached_mask,
            "conf_logits": None,
            "c_hat": None,
            "beta": None,
            "ht_evidence": None,
            "path_struct": None,
        }

        if self.ht_agg == "confidence":
            # CRME v1 Stage-1 (Eqs. 4.6-4.7, 4.9-4.10):
            # Predict confidence for ALL valid paths (including R9 weak paths for BCE loss),
            # but aggregate ONLY reached H-T closed paths with Softmax(c_hat).
            conf_logits, c_hat = self.conf_head(h_paths)
            # Auxiliary detached logits for clean multi-task BCE without distorting h_paths
            conf_logits_detached, _ = self.conf_head(h_paths.detach())

            c_for_softmax = c_hat.masked_fill(~reached_mask, _mask_neg_value(c_hat.dtype))
            beta = F.softmax(c_for_softmax, dim=-1) * rm_f
            # Zero out queries with zero reached paths
            has_reached = reached_mask.any(dim=1, keepdim=True).float()
            beta = beta * has_reached
            h_ht = (h_paths * beta.unsqueeze(-1)).sum(dim=1)

            aux["conf_logits"] = conf_logits
            aux["conf_logits_detached"] = conf_logits_detached
            aux["c_hat"] = c_hat
            aux["beta"] = beta
            return h_ht, aux

        elif self.ht_agg == "confidence_v2":
            # CRME v2/v3 Stage-1: Context- & Structure-Aware unconstrained logit Softmax
            # with learnable length & recency log-priors.
            # Stop-gradient isolation: conf_head is trained strictly by counterfactual L_conf
            # (via conf_logits_detached) without conflicting L_pred gradients distorting z_k;
            # alpha_conf / alpha_len / alpha_dt are trained end-to-end by L_pred.
            path_struct, mean_dt_norm = self._compute_path_struct_features(path_dts, path_lens, history_len)
            h_h_det = h_h.detach() if h_h is not None else None
            h_t_det = h_t.detach() if h_t is not None else None
            conf_logits_detached, c_hat_detached = self.conf_head(
                h_paths.detach(), h_h=h_h_det, h_t=h_t_det, path_struct=path_struct
            )
            conf_logits = conf_logits_detached.detach()
            c_hat = c_hat_detached.detach()

            log_len = torch.log(path_lens.float().clamp(min=1.0))
            a_conf = F.softplus(self.alpha_conf)
            a_len = F.softplus(self.alpha_len)
            a_dt = F.softplus(self.alpha_dt)
            if self.v2_stage1_mode == "prior_logit":
                agg_logits = (
                    a_conf * conf_logits
                    - a_len * log_len
                    - a_dt * mean_dt_norm
                )
            elif self.v2_stage1_mode == "logit_only":
                agg_logits = a_conf * conf_logits
            elif self.v2_stage1_mode == "len_weight":
                agg_logits = -log_len
            else:
                raise ValueError(f"Unknown v2_stage1_mode: {self.v2_stage1_mode}")

            masked_logits = agg_logits.masked_fill(~reached_mask, _mask_neg_value(agg_logits.dtype))
            beta = F.softmax(masked_logits, dim=-1) * rm_f
            has_reached = reached_mask.any(dim=1, keepdim=True).float()
            beta = beta * has_reached
            h_ht = (h_paths * beta.unsqueeze(-1)).sum(dim=1)

            # Compact 6-dim H-T evidence reliability summary for Stage-2 confidence-aware gating
            n_rc = rm_f.sum(dim=1, keepdim=True)
            log_cnt = torch.log1p(n_rc) / math.log(1.0 + max(M, 1))
            max_c = (c_hat * rm_f).max(dim=1, keepdim=True).values
            w_mean_c = (c_hat * beta).sum(dim=1, keepdim=True)
            inv_len = path_struct[:, :, 0]
            max_inv_len = (inv_len * rm_f).max(dim=1, keepdim=True).values
            inv_dt = torch.where(reached_mask, 1.0 / (mean_dt_norm * float(max(history_len, 1))).clamp(min=1.0), torch.zeros_like(rm_f))
            max_inv_dt = inv_dt.max(dim=-1, keepdim=True).values
            ht_evidence = torch.cat([has_reached, log_cnt, max_c, w_mean_c, max_inv_len, max_inv_dt], dim=-1) * has_reached

            aux["conf_logits"] = conf_logits
            aux["conf_logits_detached"] = conf_logits_detached
            aux["c_hat"] = c_hat
            aux["beta"] = beta
            aux["ht_evidence"] = ht_evidence
            aux["path_struct"] = path_struct
            return h_ht, aux

        elif self.ht_agg == "len-weight":
            inv_len = torch.where(reached_mask, 1.0 / path_lens.float().clamp(min=1.0), torch.zeros_like(rm_f))
            denom = inv_len.sum(dim=1, keepdim=True).clamp(min=1e-8)
            w = inv_len / denom
            h_ht = (h_paths * w.unsqueeze(-1)).sum(dim=1)
            aux["beta"] = w
        elif self.ht_agg == "mean":
            denom = rm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_ht = (h_paths * rm_f.unsqueeze(-1)).sum(dim=1) / denom
        elif self.ht_agg == "concat":
            h_ht = self.concat_proj((h_paths * rm_f.unsqueeze(-1)).reshape(B, M * d))
            has_any = reached_mask.any(dim=1, keepdim=True).float()
            h_ht = h_ht * has_any
        elif self.ht_agg == "w-mean":
            w_raw = self.fixed_weights[:M].unsqueeze(0) * rm_f
            denom = w_raw.sum(dim=1, keepdim=True).clamp(min=1e-8)
            w = w_raw / denom
            h_ht = (h_paths * w.unsqueeze(-1)).sum(dim=1)
        elif self.ht_agg == "attn":
            scores = self.path_attn(h_paths).squeeze(-1)
            scores = scores.masked_fill(~reached_mask, _mask_neg_value(scores.dtype))
            w = F.softmax(scores, dim=-1) * rm_f
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
            h_ht = (h_paths * w.unsqueeze(-1)).sum(dim=1)
            aux["beta"] = w
        elif self.ht_agg == "self-attn":
            Qp = self.p_Wq(h_paths)
            Kp = self.p_Wk(h_paths)
            Vp = self.p_Wv(h_paths)
            sc = torch.bmm(Qp, Kp.transpose(1, 2)) / math.sqrt(d)
            sc = sc.masked_fill(~reached_mask.unsqueeze(1), _mask_neg_value(sc.dtype))
            aw = F.softmax(sc, dim=-1)
            out = torch.bmm(aw, Vp) * rm_f.unsqueeze(-1)
            denom = rm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_ht = out.sum(dim=1) / denom
        else:
            raise ValueError(f"Unknown ht_agg: {self.ht_agg}")

        return h_ht, aux


class SharedPathEncoder(nn.Module):
    """
    Section 3.4 & 3.5 (Eqs. 2-7, 14-15):
    Exact GPU EmbeddingBag pooling over P_hh(tau_k) and P_tt(tau_k),
    time-decayed by gamma_k = lambda^(t_q - tau_k), chronologically ordered,
    and independently encoded via TCN_hh and TCN_tt.
    """

    def __init__(self, dim: int, num_e: int, num_t: int, csr: dict, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_e = num_e
        self.num_t = num_t

        # Non-persistent buffers: static graph CSR indices belong to the dataset config,
        # not learned weights, preventing checkpoints from silently overriding runtime CSR configs.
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
        D = emb_weight.shape[1]

        valid_slot = slots >= 0
        safe_slots = slots.clamp(min=0)
        starts = offsets[safe_slots]
        ends = offsets[safe_slots + 1]
        lens = torch.where(valid_slot, ends - starts, torch.zeros_like(starts))

        total = int(lens.sum().item())
        if total == 0:
            return torch.zeros(N, D, device=device, dtype=emb_weight.dtype)

        bag_offsets = torch.zeros(N, dtype=torch.long, device=device)
        if N > 1:
            bag_offsets[1:] = lens[:-1].cumsum(0)

        flat_pos = (
            torch.arange(total, device=device)
            - bag_offsets.repeat_interleave(lens)
            + starts.repeat_interleave(lens)
        )
        flat_rels = rels[flat_pos]
        flat_weights = weights[flat_pos]

        pooled = F.embedding_bag(
            flat_rels,
            emb_weight,
            bag_offsets,
            mode="sum",
            per_sample_weights=flat_weights,
        )
        return pooled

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
        V_hh = p_hh * gamma
        V_tt = p_tt * gamma

        h_h = self.tcn_hh(V_hh)[:, -1, :]
        h_t = self.tcn_tt(V_tt)[:, -1, :]
        return h_h, h_t


class CausalEntityProfileEncoder(nn.Module):
    """
    CRME-v3 Branch B: Strictly causal (t' < t_q), strictly inductive (zero entity ID embeddings)
    multi-scale entity role profile encoder.
    Uses non-persistent GPU CSR buffers built from strictly earlier snapshots t' < t_q
    at medium (gamma=0.95) and slow (gamma=0.995) exponential decay scales.
    """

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
        ent_activity = torch.cat([s_act * s_has, o_act * o_has], dim=-1)  # (B, 4)
        return h_h_long, h_t_long, ent_activity


class CausalPairHistoryEncoder(nn.Module):
    """
    CRME-v3 Branch A: Strictly causal (t' < t_q), strictly inductive (zero entity ID embeddings)
    multi-scale pairwise history encoder + direct/reciprocal causal recurrence residual.
    """

    def __init__(self, dim: int, num_r_total: int, dropout: float = 0.1, use_recur: bool = True):
        super().__init__()
        self.dim = dim
        self.num_r_total = num_r_total
        self.num_r = num_r_total // 2
        self.pad_rel = num_r_total
        self.use_recur = use_recur

        # Two-head scale-aware pooling over historical pair relations (recent-focused + long-term)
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
            # Relation-level (inductive, zero entity IDs) direct persistence & reciprocity weights
            self.rel_recur_w = nn.Parameter(torch.full((num_r_total, 4), 0.25))
            self.rel_recip_w = nn.Parameter(torch.full((num_r_total, 4), 0.10))
            self.recur_mlp = nn.Sequential(
                nn.Linear(4, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            self.recip_mlp = nn.Sequential(
                nn.Linear(4, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
        else:
            self.rel_recur_w = None
            self.rel_recip_w = None
            self.recur_mlp = None
            self.recip_mlp = None

    def forward(
        self,
        rel_emb_table: nn.Embedding,
        pair_rels: torch.Tensor,     # (B, K_p) int64
        pair_feats: torch.Tensor,    # (B, K_p, 4) float
        pair_summary: torch.Tensor,  # (B, 4) float
    ):
        B, Kp = pair_rels.shape
        device = pair_rels.device
        valid = pair_rels < self.pad_rel                        # (B, K_p)
        has_pair = valid.any(dim=1, keepdim=True).float()       # (B, 1)

        safe_rels = pair_rels.clamp(min=0, max=self.pad_rel)
        emb = rel_emb_table(safe_rels)                          # (B, K_p, D)
        pf = pair_feats.to(emb.dtype)
        ps = pair_summary.to(emb.dtype)

        attn_logits = self.pool_attn(pf)                        # (B, K_p, 2)
        attn_logits = attn_logits.masked_fill(~valid.unsqueeze(-1), _mask_neg_value(attn_logits.dtype))
        attn_w = F.softmax(attn_logits, dim=1) * valid.unsqueeze(-1).to(emb.dtype) * has_pair.unsqueeze(-1).to(emb.dtype)

        pooled_0 = (emb * attn_w[:, :, 0:1]).sum(dim=1)         # (B, D)
        pooled_1 = (emb * attn_w[:, :, 1:2]).sum(dim=1)         # (B, D)
        h_pair = self.pair_proj(torch.cat([pooled_0, pooled_1, ps], dim=-1)) * has_pair.to(emb.dtype)

        score_recur = None
        if self.use_recur:
            score_recur = emb.new_zeros((B, self.num_r_total))
            if valid.any():
                r_idx = pair_rels.clamp(min=0, max=self.num_r_total - 1)
                inv_idx = torch.where(r_idx < self.num_r, r_idx + self.num_r, r_idx - self.num_r)
                vf = valid.to(emb.dtype)
                # Direct repetition: past (s, r, o) -> future (s, r, o)
                w_rec = self.rel_recur_w.to(emb.dtype)[r_idx]
                s_rec = ((w_rec * pf).sum(dim=-1) + self.recur_mlp(pf).squeeze(-1)) * vf
                score_recur.scatter_add_(1, r_idx, s_rec)
                # Reciprocal symmetry: past (o, r, s) [stored as r+R] -> future (s, r, o) [inv_idx = r]
                w_rcp = self.rel_recip_w.to(emb.dtype)[inv_idx]
                s_rcp = ((w_rcp * pf).sum(dim=-1) + self.recip_mlp(pf).squeeze(-1)) * vf
                score_recur.scatter_add_(1, inv_idx, s_rcp)

        return h_pair, score_recur


class CausalBridgeEncoder(nn.Module):
    """
    Strictly causal (t' < t_q), strictly inductive (zero entity IDs) long-range 2-hop
    common-neighbor bridge encoder: encodes (s --r1--> w --r2--> o) relation pairs + recency
    via relation composition [e(r1) || e(r2) || e(r1)*e(r2) || bridge_feats] and context-aware
    confidence attention pooling.
    """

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
        self.attn_net = nn.Sequential(
            nn.Linear(dim + 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        rel_emb_table: nn.Embedding,
        bridge_rels: torch.Tensor,     # (B, K_b, 2) int64
        bridge_feats: torch.Tensor,    # (B, K_b, 3) float
        bridge_summary: torch.Tensor,  # (B, 3) float
    ):
        r1 = bridge_rels[:, :, 0]
        r2 = bridge_rels[:, :, 1]
        valid = (r1 < self.pad_rel) & (r2 < self.pad_rel)          # (B, K_b)
        has_br = valid.any(dim=1, keepdim=True).float()            # (B, 1)

        e1 = rel_emb_table(r1.clamp(min=0, max=self.pad_rel))      # (B, K_b, D)
        e2 = rel_emb_table(r2.clamp(min=0, max=self.pad_rel))      # (B, K_b, D)
        bf = bridge_feats.to(e1.dtype)
        bs = bridge_summary.to(e1.dtype)

        h_each = self.comp_mlp(torch.cat([e1, e2, e1 * e2, bf], dim=-1))  # (B, K_b, D)
        logits = self.attn_net(torch.cat([h_each, bf], dim=-1)).squeeze(-1)  # (B, K_b)
        logits = logits.masked_fill(~valid, _mask_neg_value(logits.dtype))
        w = F.softmax(logits, dim=-1) * valid.to(e1.dtype) * has_br.to(e1.dtype)
        h_bridge = (h_each * w.unsqueeze(-1)).sum(dim=1) * has_br.to(e1.dtype)
        return h_bridge, bs


class MultiSourceConfidenceFusion(nn.Module):
    """
    CRME-v3 Branches C + D:
      - High-order head-tail role interaction: MLP([h_h * h_t, |h_h - h_t|])
      - Multi-scale entity short+long blending
      - Confidence-driven 5-way (or 6-way with causal bridges) bottleneck gated arbitration over
        (h_ht, h_pair, h_h, h_t, h_inter[, h_bridge]) conditioned on reliability summary e_all
      - Stage-2 fusion ablation modes: 'conf_gate' (default), 'plain_gate', 'mean', 'concat'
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

        self.branch_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(self.num_branches)])

        if stage2_fusion == "conf_gate":
            # Dedicated evidence-reliability simplex router driven strictly by 14-D (or 17-D) e_all
            # so low-dimensional reliability statistics are never drowned by 5*D feature concatenation.
            self.rel_router = nn.Sequential(
                nn.Linear(evidence_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, self.num_branches),
            )
            self.gate_net = nn.Sequential(
                nn.Linear(self.num_branches * dim + evidence_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, self.num_branches * dim),
            )
            # Non-saturating adaptive recurrence gate (softplus, zeroed when pair absent)
            self.recur_gate = nn.Sequential(
                nn.Linear(dim + evidence_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.concat_proj = None
        elif stage2_fusion == "plain_gate":
            self.rel_router = None
            # Same bottleneck multi-way gate WITHOUT confidence/reliability summary e_all
            self.gate_net = nn.Sequential(
                nn.Linear(self.num_branches * dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, self.num_branches * dim),
            )
            self.recur_gate = nn.Sequential(
                nn.Linear(dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.concat_proj = None
        elif stage2_fusion == "concat":
            self.rel_router = None
            self.gate_net = None
            self.concat_proj = nn.Linear(self.num_branches * dim, dim)
            self.recur_gate = nn.Sequential(
                nn.Linear(dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
        elif stage2_fusion == "mean":
            self.rel_router = None
            self.gate_net = None
            self.concat_proj = None
            self.recur_gate = None
        else:
            raise ValueError(f"Unknown v3 stage2_fusion: {stage2_fusion}")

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
        raw_branches = [h_ht, h_pair, h_h, h_t, h_inter]
        if self.use_bridge:
            raw_branches.append(h_bridge if h_bridge is not None else torch.zeros_like(h_h))

        # Strictly causal per-branch availability mask (B, num_branches)
        has_ht = (e_all[:, 0] > 0.5) & (h_ht.abs().sum(dim=-1) > 1e-6)
        has_pair = (e_all[:, 6] > 0.5) & (h_pair.abs().sum(dim=-1) > 1e-6)
        has_h = h_h.abs().sum(dim=-1) > 1e-6
        has_t = h_t.abs().sum(dim=-1) > 1e-6
        has_inter = (has_h & has_t) if self.use_inter else torch.zeros_like(has_h)
        avail_list = [has_ht, has_pair, has_h, has_t, has_inter]
        if self.use_bridge:
            has_br = (e_all[:, 14] > 0.5) & (raw_branches[5].abs().sum(dim=-1) > 1e-6)
            avail_list.append(has_br)
        avail_mask = torch.stack(avail_list, dim=-1)  # (B, num_branches) bool
        # Guard against completely cold queries with zero history across all branches
        all_empty = ~avail_mask.any(dim=1)
        if all_empty.any():
            avail_mask = avail_mask.clone()
            avail_mask[all_empty, 2] = True
            avail_mask[all_empty, 3] = True
        avail_f = avail_mask.to(h_h.dtype)

        # Normalize each active branch to comparable variance; keep absent branches strictly 0
        branches = [
            self.branch_norms[i](b) * avail_f[:, i:i+1]
            for i, b in enumerate(raw_branches)
        ]
        cat_b = torch.cat(branches, dim=-1)

        if self.stage2_fusion == "conf_gate":
            # 1) Source-level reliability simplex weights w_src from e_all ONLY (zero on missing sources)
            rel_logits = self.rel_router(e_all)
            rel_logits = rel_logits.masked_fill(~avail_mask, _mask_neg_value(rel_logits.dtype))
            w_src = F.softmax(rel_logits, dim=-1) * avail_f  # (B, num_branches), sums to 1 over available
            # 2) Fine-grained channel modulation gated by source reliability (scaled by num_branches for stable variance)
            ch_gates = torch.sigmoid(self.gate_net(torch.cat([cat_b, e_all], dim=-1)))
            ch_tuple = ch_gates.chunk(self.num_branches, dim=-1)
            scale_k = float(self.num_branches)
            g_tuple = tuple(w_src[:, i:i+1] * scale_k * cg * avail_f[:, i:i+1] for i, cg in enumerate(ch_tuple))
            h_sum = sum(g * b for g, b in zip(g_tuple, branches))
        elif self.stage2_fusion == "plain_gate":
            w_src = avail_f / avail_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            gates = torch.sigmoid(self.gate_net(cat_b))
            g_tuple = tuple(cg * avail_f[:, i:i+1] for i, cg in enumerate(gates.chunk(self.num_branches, dim=-1)))
            h_sum = sum(g * b for g, b in zip(g_tuple, branches))
        elif self.stage2_fusion == "concat":
            w_src = avail_f / avail_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_sum = self.concat_proj(cat_b)
            g_tuple = tuple(avail_f[:, i:i+1].expand_as(h_h) for i in range(self.num_branches))
        else:  # 'mean'
            w_src = avail_f / avail_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_sum = sum(w_src[:, i:i+1] * b for i, b in enumerate(branches))
            g_tuple = tuple(w_src[:, i:i+1].expand_as(h_h) for i in range(self.num_branches))

        if self.use_inter:
            h_fused = self.out_norm(h_sum + self.out_ffn(h_sum))
        else:
            h_fused = h_sum

        has_pair_f = (e_all[:, 6:7] > 0.5).to(h_fused.dtype)
        if self.stage2_fusion == "conf_gate":
            # Non-saturating softplus adaptive recurrence multiplier, strictly 0 when pair absent
            gamma_rec = F.softplus(self.recur_gate(torch.cat([h_fused, e_all], dim=-1))) * has_pair_f
        elif self.stage2_fusion in ("plain_gate", "concat"):
            gamma_rec = F.softplus(self.recur_gate(h_fused)) * has_pair_f
        else:
            gamma_rec = has_pair_f
        return h_fused, gamma_rec, g_tuple, w_src


class GatedAggregation(nn.Module):
    """
    Section 3.6 & CRME Stage-2 (Eqs. 16-17, 4.11):
    Gated Relation Graph Information Aggregation + Table 4 ablation strategies
    + CRME v2 evidence-aware gating ('conf_2way' and 'conf_3way').
    """

    def __init__(self, dim: int, fusion_mode: str = "gate", evidence_dim: int = 6):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.evidence_dim = evidence_dim
        if fusion_mode == "gate":
            self.gate_linear = nn.Linear(3 * dim, dim)
        elif fusion_mode == "conf_2way":
            self.gate_linear = nn.Linear(3 * dim + evidence_dim, dim)
        elif fusion_mode == "conf_3way":
            self.gate_linear = nn.Linear(3 * dim + evidence_dim, 3 * dim)
        elif fusion_mode == "concat":
            self.concat_linear = nn.Linear(3 * dim, dim)
        elif fusion_mode in ("main", "mean"):
            pass
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    def forward(
        self,
        h_ht: torch.Tensor,
        h_h: torch.Tensor,
        h_t: torch.Tensor,
        ht_evidence: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.fusion_mode == "gate":
            g = torch.sigmoid(self.gate_linear(torch.cat([h_ht, h_h, h_t], dim=-1)))
            return g * h_ht + (1.0 - g) * (h_h + h_t)
        elif self.fusion_mode == "conf_2way":
            if ht_evidence is None:
                ht_evidence = h_ht.new_zeros((h_ht.shape[0], self.evidence_dim))
            g = torch.sigmoid(self.gate_linear(torch.cat([h_ht, h_h, h_t, ht_evidence], dim=-1)))
            return g * h_ht + (1.0 - g) * (h_h + h_t)
        elif self.fusion_mode == "conf_3way":
            if ht_evidence is None:
                ht_evidence = h_ht.new_zeros((h_ht.shape[0], self.evidence_dim))
            gates = torch.sigmoid(self.gate_linear(torch.cat([h_ht, h_h, h_t, ht_evidence], dim=-1)))
            g_ht, g_h, g_t = gates.chunk(3, dim=-1)
            return g_ht * h_ht + g_h * h_h + g_t * h_t
        elif self.fusion_mode == "main":
            return h_ht
        elif self.fusion_mode == "mean":
            return (h_ht + h_h + h_t) / 3.0
        elif self.fusion_mode == "concat":
            return self.concat_linear(torch.cat([h_ht, h_h, h_t], dim=-1))


class RME(nn.Module):
    """
    Unified RME (CIKM '25) & CRME (Confidence-aware Relational Multi-Path Enhancement) network.

    Set model_type='rme' (default ht_agg='len-weight') or model_type='crme' (ht_agg='confidence')
    with CRME confidence head, mean-baseline marginal contribution pseudo-labels, Stage-1
    confidence-weighted H-T aggregation, and multi-task loss L = L_pred + lambda_conf * L_conf.
    """

    def __init__(
        self,
        num_r_total: int,
        num_e: int,
        num_t: int,
        csr: dict,
        dim: int = 256,
        history_len: int = 3,
        decay_lambda: float = 0.9,
        max_paths: int = 8,
        fusion_mode: str = "gate",
        ht_agg: str = "len-weight",
        dropout: float = 0.1,
        tie_decoder: bool = False,
        model_type: str = "rme",
        conf_tau: float = 1.0,
        conf_lambda: float = 0.1,
        use_baseline_sub: bool = True,
        crme_version: str = "v1",
        v2_stage1_mode: str = "prior_logit",
        v2_conf_ctx: bool = True,
        v2_conf_loss: str = "counterfactual",
        v2_stage2_gate: str = "conf_3way",
        causal_mem: dict = None,
        v3_use_pair: bool = True,
        v3_use_recur: bool = True,
        v3_use_ent_long: bool = True,
        v3_use_inter: bool = True,
        v3_use_ht_conf: bool = True,
        v3_stage2_fusion: str = "conf_gate",
        v3_use_bridge: bool = False,
    ):
        super().__init__()
        self.num_r_total = num_r_total
        self.pad_rel = num_r_total
        self.dim = dim
        self.history_len = history_len
        self.decay_lambda = decay_lambda
        self.tie_decoder = tie_decoder
        self.model_type = model_type
        self.conf_tau = conf_tau
        self.conf_lambda = conf_lambda
        self.use_baseline_sub = use_baseline_sub
        self.crme_version = crme_version
        self.v2_stage1_mode = v2_stage1_mode
        self.v2_conf_ctx = v2_conf_ctx
        self.v2_conf_loss = v2_conf_loss
        self.v2_stage2_gate = v2_stage2_gate
        self.v3_use_pair = v3_use_pair
        self.v3_use_recur = v3_use_recur
        self.v3_use_ent_long = v3_use_ent_long
        self.v3_use_inter = v3_use_inter
        self.v3_use_ht_conf = v3_use_ht_conf
        self.v3_stage2_fusion = v3_stage2_fusion
        self.v3_use_bridge = v3_use_bridge

        if model_type == "crme":
            if crme_version == "v3":
                ht_agg = "confidence_v2"
                v2_stage1_mode = "prior_logit" if v3_use_ht_conf else "len_weight"
                self.v2_stage1_mode = v2_stage1_mode
                fusion_mode = "multisource_v3"
            elif crme_version == "v2":
                ht_agg = "confidence_v2"
                if fusion_mode == "gate" and v2_stage2_gate in ("conf_3way", "conf_2way"):
                    fusion_mode = v2_stage2_gate
            else:
                ht_agg = "confidence"
        self.ht_agg = ht_agg
        self.fusion_mode = fusion_mode

        self.rel_emb = nn.Embedding(num_r_total + 1, dim, padding_idx=self.pad_rel)

        self.ht_encoder = HTPathEncoder(
            dim=dim,
            max_paths=max_paths,
            ht_agg=ht_agg,
            dropout=dropout,
            v2_stage1_mode=v2_stage1_mode,
            v2_conf_ctx=v2_conf_ctx,
        )
        self.shared_encoder = SharedPathEncoder(
            dim=dim, num_e=num_e, num_t=num_t, csr=csr, dropout=dropout
        )

        if model_type == "crme" and crme_version == "v3":
            self.fusion = None
            ev_dim = 17 if v3_use_bridge else 14
            self.v3_fusion = MultiSourceConfidenceFusion(
                dim=dim, evidence_dim=ev_dim, dropout=dropout,
                use_inter=v3_use_inter, use_ent_long=v3_use_ent_long,
                stage2_fusion=v3_stage2_fusion, use_bridge=v3_use_bridge,
            )
            if v3_use_ent_long and causal_mem is not None:
                self.ent_profile_encoder = CausalEntityProfileEncoder(
                    dim=dim, num_e=num_e, num_t=num_t, causal_mem=causal_mem, dropout=dropout
                )
            else:
                self.ent_profile_encoder = None
            if v3_use_pair:
                self.pair_encoder = CausalPairHistoryEncoder(
                    dim=dim, num_r_total=num_r_total, dropout=dropout, use_recur=v3_use_recur
                )
            else:
                self.pair_encoder = None
            if v3_use_bridge:
                self.bridge_encoder = CausalBridgeEncoder(
                    dim=dim, num_r_total=num_r_total, dropout=dropout
                )
            else:
                self.bridge_encoder = None
            # Decoupled Path-Only Counterfactual Information-Gain Probe (zero extra role head needed!):
            # Trained on reached paths (h_p) and null path (0) with detached R_mat so it measures exact
            # pointwise path information gain Delta_k^cf = log P_path(r_q | p_k) - log P_path(r_q | 0)
            # without h_pair/score_recur credit-stealing.
            self.path_aux_proj = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
            )
            self.role_aux_proj = None
            self.path_role_norm = None
        else:
            self.fusion = GatedAggregation(dim=dim, fusion_mode=fusion_mode)
            self.v3_fusion = None
            self.ent_profile_encoder = None
            self.pair_encoder = None
            self.bridge_encoder = None
            self.role_aux_proj = None
            self.path_aux_proj = None
            self.path_role_norm = None

        if not tie_decoder:
            self.decoder_R = nn.Parameter(torch.empty(num_r_total, dim))
        else:
            self.decoder_R = None

        self._init_parameters()

    def _init_parameters(self):
        """Xavier initialization (Section 4.1.3)."""
        for name, p in self.named_parameters():
            if "bias" in name or "norm" in name:
                if "weight" in name:
                    nn.init.ones_(p)
                else:
                    nn.init.zeros_(p)
            elif p.dim() >= 2:
                nn.init.xavier_uniform_(p)
        # Preserve clean small init on CRME-v2/v3 ContextConfidenceHead and recurrence priors
        if self.ht_agg == "confidence_v2":
            with torch.no_grad():
                nn.init.normal_(self.ht_encoder.conf_head.mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.ht_encoder.conf_head.mlp[-1].bias)
                # softplus(-0.4328) ~= 0.50, softplus(0.5413) ~= 1.00
                self.ht_encoder.alpha_conf.fill_(-0.4328)
                self.ht_encoder.alpha_len.fill_(0.5413)
                self.ht_encoder.alpha_dt.fill_(-0.4328)
        if self.pair_encoder is not None and self.pair_encoder.use_recur:
            with torch.no_grad():
                self.pair_encoder.rel_recur_w.fill_(0.25)
                self.pair_encoder.rel_recip_w.fill_(0.10)
                nn.init.normal_(self.pair_encoder.recur_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pair_encoder.recur_mlp[-1].bias)
                nn.init.normal_(self.pair_encoder.recip_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pair_encoder.recip_mlp[-1].bias)
        if self.v3_fusion is not None:
            with torch.no_grad():
                if self.v3_fusion.rel_router is not None:
                    nn.init.normal_(self.v3_fusion.rel_router[-1].weight, mean=0.0, std=0.02)
                    nn.init.zeros_(self.v3_fusion.rel_router[-1].bias)
                if self.v3_fusion.recur_gate is not None:
                    nn.init.normal_(self.v3_fusion.recur_gate[-1].weight, mean=0.0, std=0.02)
                    # softplus(0.55) ~= 1.00 initial non-saturating recurrence scale
                    self.v3_fusion.recur_gate[-1].bias.fill_(0.55)
        with torch.no_grad():
            self.rel_emb.weight[self.pad_rel].zero_()

    def get_decoder_R(self) -> torch.Tensor:
        return self.rel_emb.weight[:self.num_r_total] if self.tie_decoder else self.decoder_R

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
        # Shared-Head & Shared-Tail short-range TCN encoding
        h_h_short, h_t_short = self.shared_encoder(
            self.rel_emb.weight, e_s, e_o, t_q, self.history_len, self.decay_lambda
        )

        # CRME-v3 multi-scale entity role profile & head-tail interaction
        if self.v3_fusion is not None:
            if self.ent_profile_encoder is not None:
                h_h_long, h_t_long, ent_act = self.ent_profile_encoder(self.rel_emb.weight, e_s, e_o, t_q)
            else:
                h_h_long = None
                h_t_long = None
                ent_act = h_h_short.new_zeros((e_s.shape[0], 4))
            h_h, h_t, h_inter = self.v3_fusion.combine_entity_roles(
                h_h_short, h_t_short, h_h_long=h_h_long, h_t_long=h_t_long, ent_activity=ent_act
            )
        else:
            h_h, h_t = h_h_short, h_t_short
            h_inter = None
            ent_act = None

        # Stage-1: Encode H-T paths (v1 thesis confidence, v2/v3 context+prior confidence, or RME ht_agg)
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
        aux["h_ht"] = h_ht
        aux["h_h"] = h_h
        aux["h_t"] = h_t

        R_mat = self.get_decoder_R()

        if self.v3_fusion is not None:
            B = e_s.shape[0]
            if self.pair_encoder is not None and pair_rels is not None:
                h_pair, score_recur = self.pair_encoder(self.rel_emb, pair_rels, pair_feats, pair_summary)
                p_sum = pair_summary.to(h_h.dtype)
            else:
                h_pair = torch.zeros_like(h_h)
                score_recur = None
                p_sum = h_h.new_zeros((B, 4))

            ht_ev = aux.get("ht_evidence")
            if ht_ev is None:
                ht_ev = h_h.new_zeros((B, 6))
            if self.v3_use_bridge:
                if self.bridge_encoder is not None and bridge_rels is not None:
                    h_bridge, b_sum = self.bridge_encoder(self.rel_emb, bridge_rels, bridge_feats, bridge_summary)
                else:
                    h_bridge = torch.zeros_like(h_h)
                    b_sum = h_h.new_zeros((B, 3))
                e_all = torch.cat([ht_ev, p_sum, ent_act.to(h_h.dtype), b_sum], dim=-1)  # (B, 17)
            else:
                h_bridge = None
                b_sum = None
                e_all = torch.cat([ht_ev, p_sum, ent_act.to(h_h.dtype)], dim=-1)  # (B, 14)

            h_fused, gamma_rec, v3_gates, v3_src_weights = self.v3_fusion.fuse(
                h_ht, h_pair, h_h, h_t, h_inter, e_all, h_bridge=h_bridge
            )
            scores = torch.matmul(h_fused, R_mat.t()) / math.sqrt(self.dim)
            if score_recur is not None:
                scores = scores + gamma_rec * score_recur

            aux["h_pair"] = h_pair
            aux["h_inter"] = h_inter
            aux["h_bridge"] = h_bridge
            aux["pair_summary"] = p_sum
            aux["bridge_summary"] = b_sum
            aux["ent_activity"] = ent_act.to(h_h.dtype)
            aux["score_recur"] = score_recur
            aux["gamma_rec"] = gamma_rec
            aux["v3_gates"] = v3_gates
            aux["v3_src_weights"] = v3_src_weights
        else:
            # Stage-2: Inter-type gated aggregation (evidence-aware in CRME v2, standard gate in RME/CRME v1)
            h_fused = self.fusion(h_ht, h_h, h_t, ht_evidence=aux.get("ht_evidence"))
            scores = torch.matmul(h_fused, R_mat.t()) / math.sqrt(self.dim)

        if return_aux:
            return scores, aux
        return scores

    def compute_confidence_loss(
        self,
        aux: dict,
        target_r: torch.Tensor,
        loss_type: str = "softmax",
        cand_space: str = "2R",
    ) -> torch.Tensor:
        """
        CRME v1 (Eqs. 4.1-4.5, 4.8): mean-baseline marginal contribution pseudo-labels.
        CRME v2 / v3 ('counterfactual'): exact counterfactual fused log-likelihood gain
          Delta_p^cf = log P(r_q | Fusion(h_p, context, e_p_neutral))
                     - log P(r_q | Fusion(0,   context, e_0))
          c_p = sigmoid(Delta_p^cf / tau)
        Aligned with the real Stage-2 gate + softmax decoder, non-degenerate for single-path queries,
        and strictly detached so L_conf trains only the confidence head without distorting encoders.
        """
        h_paths = aux["h_paths"]                          # (B, M, D)
        path_valid = aux["path_valid"]                    # (B, M) bool
        conf_logits = aux["conf_logits_detached"]         # (B, M)

        if conf_logits is None or not path_valid.any():
            return h_paths.new_tensor(0.0)

        if self.crme_version in ("v2", "v3") and (self.v2_conf_loss == "none" or (self.crme_version == "v3" and not self.v3_use_ht_conf)):
            return h_paths.new_tensor(0.0)

        with torch.no_grad():
            R_mat = self.get_decoder_R()                  # (|R|, D)
            B, M, D = h_paths.shape

            if self.crme_version in ("v2", "v3") and self.v2_conf_loss == "counterfactual":
                h_h = aux["h_h"]
                h_t = aux["h_t"]
                path_struct = aux["path_struct"]
                scale = 1.0 / math.sqrt(self.dim)

                flat_valid = path_valid.view(-1)
                q_idx = torch.arange(B, device=h_paths.device).unsqueeze(1).expand(B, M).reshape(-1)[flat_valid]
                hp_v = h_paths.reshape(B * M, D)[flat_valid]
                hh_v = h_h[q_idx]
                ht_v = h_t[q_idx]
                tgt_v = target_r[q_idx]

                ps_v = path_struct.reshape(B * M, 4)[flat_valid]
                ones_v = hp_v.new_ones((hp_v.shape[0], 1))
                log1_v = hp_v.new_full((hp_v.shape[0], 1), math.log(2.0) / math.log(1.0 + max(M, 1)))
                half_v = hp_v.new_full((hp_v.shape[0], 1), 0.5)
                inv_len_v = ps_v[:, 0:1]
                inv_dt_v = (1.0 / (ps_v[:, 1:2] * float(max(self.history_len, 1))).clamp(min=1.0))
                ev_ht_v = torch.cat([ones_v, log1_v, half_v, half_v, inv_len_v, inv_dt_v], dim=-1)

                if self.v3_fusion is not None and self.path_aux_proj is not None:
                    # Exact decoupled counterfactual path information gain (Pointwise Mutual Information):
                    #   Delta_k^cf = log P_path(r_q | p_k) - log P_path(r_q | null_path=0)
                    # Compares candidate path p_k against the learned null-path marginal prior (zero h_pair stealing)
                    h_null = self.path_aux_proj(torch.zeros((1, D), device=h_paths.device, dtype=h_paths.dtype))
                    null_logits = (torch.matmul(h_null, R_mat.t()) * scale).expand(B, -1)
                    if cand_space == "R":
                        null_logits = null_logits[:, : self.num_r_total // 2]
                    if loss_type == "bce":
                        base_lp = F.logsigmoid(null_logits).gather(1, target_r.unsqueeze(1)).squeeze(1)
                    else:
                        base_lp = F.log_softmax(null_logits, dim=-1).gather(1, target_r.unsqueeze(1)).squeeze(1)

                    h_p_only = self.path_aux_proj(hp_v)
                    p_logits = torch.matmul(h_p_only, R_mat.t()) * scale
                    if cand_space == "R":
                        p_logits = p_logits[:, : self.num_r_total // 2]
                    if loss_type == "bce":
                        p_lp = F.logsigmoid(p_logits).gather(1, tgt_v.unsqueeze(1)).squeeze(1)
                    else:
                        p_lp = F.log_softmax(p_logits, dim=-1).gather(1, tgt_v.unsqueeze(1)).squeeze(1)
                elif self.v3_fusion is not None:
                    h_pair = aux["h_pair"]
                    h_inter = aux["h_inter"]
                    h_bridge = aux.get("h_bridge")
                    p_sum = aux["pair_summary"]
                    b_sum = aux.get("bridge_summary")
                    ent_act = aux["ent_activity"]
                    s_rec = aux["score_recur"]

                    zero_ht = torch.zeros_like(h_h)
                    if self.v3_use_bridge:
                        zero_ev = torch.cat([h_h.new_zeros((B, 6)), p_sum, ent_act, b_sum], dim=-1)
                        e_all_v = torch.cat([ev_ht_v, p_sum[q_idx], ent_act[q_idx], b_sum[q_idx]], dim=-1)
                        hb_q = h_bridge[q_idx] if h_bridge is not None else None
                    else:
                        zero_ev = torch.cat([h_h.new_zeros((B, 6)), p_sum, ent_act], dim=-1)
                        e_all_v = torch.cat([ev_ht_v, p_sum[q_idx], ent_act[q_idx]], dim=-1)
                        hb_q = None
                    h_base_fused, g_rec_0, _, _ = self.v3_fusion.fuse(
                        zero_ht, h_pair, h_h, h_t, h_inter, zero_ev, h_bridge=h_bridge
                    )
                    base_logits = torch.matmul(h_base_fused, R_mat.t()) * scale
                    if s_rec is not None:
                        base_logits = base_logits + g_rec_0 * s_rec
                    if cand_space == "R":
                        base_logits = base_logits[:, : self.num_r_total // 2]
                    if loss_type == "bce":
                        base_lp = F.logsigmoid(base_logits).gather(1, target_r.unsqueeze(1)).squeeze(1)
                    else:
                        base_lp = F.log_softmax(base_logits, dim=-1).gather(1, target_r.unsqueeze(1)).squeeze(1)

                    h_p_fused, g_rec_v, _, _ = self.v3_fusion.fuse(
                        hp_v, h_pair[q_idx], hh_v, ht_v, h_inter[q_idx], e_all_v, h_bridge=hb_q
                    )
                    p_logits = torch.matmul(h_p_fused, R_mat.t()) * scale
                    if s_rec is not None:
                        p_logits = p_logits + g_rec_v * s_rec[q_idx]
                    if cand_space == "R":
                        p_logits = p_logits[:, : self.num_r_total // 2]
                    if loss_type == "bce":
                        p_lp = F.logsigmoid(p_logits).gather(1, tgt_v.unsqueeze(1)).squeeze(1)
                    else:
                        p_lp = F.log_softmax(p_logits, dim=-1).gather(1, tgt_v.unsqueeze(1)).squeeze(1)
                else:
                    zero_ht = torch.zeros_like(h_h)
                    zero_ev = h_h.new_zeros((B, self.fusion.evidence_dim))
                    h_base_fused = self.fusion(zero_ht, h_h, h_t, ht_evidence=zero_ev)
                    base_logits = torch.matmul(h_base_fused, R_mat.t()) * scale
                    if cand_space == "R":
                        base_logits = base_logits[:, : self.num_r_total // 2]
                    if loss_type == "bce":
                        base_lp = F.logsigmoid(base_logits).gather(1, target_r.unsqueeze(1)).squeeze(1)
                    else:
                        base_lp = F.log_softmax(base_logits, dim=-1).gather(1, target_r.unsqueeze(1)).squeeze(1)

                    ev_v = ev_ht_v if self.fusion.fusion_mode in ("conf_2way", "conf_3way") else None
                    h_p_fused = self.fusion(hp_v, hh_v, ht_v, ht_evidence=ev_v)
                    p_logits = torch.matmul(h_p_fused, R_mat.t()) * scale
                    if cand_space == "R":
                        p_logits = p_logits[:, : self.num_r_total // 2]
                    if loss_type == "bce":
                        p_lp = F.logsigmoid(p_logits).gather(1, tgt_v.unsqueeze(1)).squeeze(1)
                    else:
                        p_lp = F.log_softmax(p_logits, dim=-1).gather(1, tgt_v.unsqueeze(1)).squeeze(1)

                delta_flat = h_paths.new_zeros((B * M,))
                delta_flat[flat_valid] = p_lp - base_lp[q_idx]
                delta_p = delta_flat.view(B, M)
            else:
                R_target = R_mat[target_r]                # (B, D)
                pv_f = path_valid.float()                 # (B, M)
                s_p = torch.einsum("bmd,bd->bm", h_paths, R_target) / math.sqrt(self.dim)
                if self.use_baseline_sub:
                    cnt = pv_f.sum(dim=1, keepdim=True).clamp(min=1.0)
                    h_base = (h_paths * pv_f.unsqueeze(-1)).sum(dim=1) / cnt
                    s_base = (h_base * R_target).sum(dim=-1, keepdim=True) / math.sqrt(self.dim)
                    delta_p = s_p - s_base
                else:
                    delta_p = s_p

            c_pseudo = torch.sigmoid(delta_p / max(self.conf_tau, 1e-6))

        # Weakly-supervised BCE over valid candidate paths
        bce = F.binary_cross_entropy_with_logits(conf_logits, c_pseudo, reduction="none") * path_valid.float()
        has_valid = path_valid.any(dim=1).float()
        per_q_bce = bce.sum(dim=1) / path_valid.float().sum(dim=1).clamp(min=1.0)
        denom_q = has_valid.sum().clamp(min=1.0)
        return (per_q_bce * has_valid).sum() / denom_q

    def compute_loss(
        self,
        scores: torch.Tensor,
        target_r: torch.Tensor,
        neg_rels: torch.Tensor = None,
        neg_weight: float = 1.0,
        aux: dict = None,
        return_components: bool = False,
        loss_type: str = "softmax",
        cand_space: str = "2R",
    ):
        """
        RME Eq. (20) prediction loss + CRME Eq. (4.12-4.13) multi-task confidence loss:
            L = L_pred + lambda_conf * L_conf
        Supports optional loss_type='bce' (HEDRA Eq. 16 independent Sigmoid BCE) and
        cand_space='R' (forward-only R-way relation candidates) for controlled ablations.
        """
        if cand_space == "R":
            num_r = self.num_r_total // 2
            if (target_r >= num_r).any():
                raise ValueError("cand_space='R' requires forward-only target_r in [0, R)")
            active_scores = scores[:, :num_r]
        elif cand_space == "2R":
            active_scores = scores
        else:
            raise ValueError(f"Unknown cand_space: {cand_space!r}")

        active_n = active_scores.shape[1]

        if loss_type == "softmax":
            log_probs = F.log_softmax(active_scores, dim=-1)
            pos_loss = F.nll_loss(log_probs, target_r, reduction="none")

            if neg_rels is not None and neg_weight > 0.0:
                probs = log_probs.exp()
                valid_neg = (neg_rels < active_n) & (neg_rels != target_r.unsqueeze(1))
                safe_neg = neg_rels.clamp(min=0, max=active_n - 1)
                neg_p = probs.gather(1, safe_neg)
                neg_term = -torch.log((1.0 - neg_p).clamp(min=1e-6)) * valid_neg.float()
                denom = valid_neg.float().sum(dim=1).clamp(min=1.0)
                neg_loss = (neg_term.sum(dim=1) / denom) * (valid_neg.any(dim=1).float())
                pred_loss = (pos_loss + neg_weight * neg_loss).mean()
            else:
                pred_loss = pos_loss.mean()
        elif loss_type == "bce":
            y = torch.zeros_like(active_scores)
            y.scatter_(1, target_r.unsqueeze(1), 1.0)
            pred_loss = F.binary_cross_entropy_with_logits(active_scores, y, reduction="none").sum(dim=-1).mean()
        else:
            raise ValueError(f"Unknown loss_type: {loss_type!r}")

        # Train Path-Only Counterfactual Oracle Probe on reached paths + null path (detached R_mat)
        # so Delta_k^cf = log P_path(r_q | p_k) - log P_path(r_q | 0) is exact calibrated path information gain
        if (
            self.model_type == "crme"
            and self.crme_version == "v3"
            and self.v3_use_ht_conf
            and self.path_aux_proj is not None
            and aux is not None
        ):
            R_det = self.get_decoder_R().detach()
            if cand_space == "R":
                R_det = R_det[: self.num_r_total // 2]
            scale = 1.0 / math.sqrt(self.dim)
            B_p, M_p, D_p = aux["h_paths"].shape

            # 1) Null-path marginal prior calibration P_path(r | 0) over all batch targets
            h_null = self.path_aux_proj(torch.zeros((1, D_p), device=scores.device, dtype=scores.dtype))
            null_logits = (torch.matmul(h_null, R_det.t()) * scale).expand(B_p, -1)
            if loss_type == "bce":
                y_n = torch.zeros_like(null_logits)
                y_n.scatter_(1, target_r.unsqueeze(1), 1.0)
                l_null_aux = F.binary_cross_entropy_with_logits(null_logits, y_n, reduction="none").sum(dim=-1).mean()
            else:
                l_null_aux = F.cross_entropy(null_logits, target_r)

            # 2) Individual reached-path calibration P_path(r | p_k)
            rc_mask = aux["reached_mask"]
            if rc_mask.any():
                flat_rc = rc_mask.view(-1)
                q_rc = torch.arange(B_p, device=scores.device).unsqueeze(1).expand(B_p, M_p).reshape(-1)[flat_rc]
                hp_rc = aux["h_paths"].reshape(B_p * M_p, D_p)[flat_rc]
                h_p_only = self.path_aux_proj(hp_rc)
                pr_logits = torch.matmul(h_p_only, R_det.t()) * scale
                tgt_rc = target_r[q_rc]
                if loss_type == "bce":
                    y_p = torch.zeros_like(pr_logits)
                    y_p.scatter_(1, tgt_rc.unsqueeze(1), 1.0)
                    l_path_aux = F.binary_cross_entropy_with_logits(pr_logits, y_p, reduction="none").sum(dim=-1).mean()
                else:
                    l_path_aux = F.cross_entropy(pr_logits, tgt_rc)
                pred_loss = pred_loss + 0.05 * (l_null_aux + l_path_aux)
            else:
                pred_loss = pred_loss + 0.05 * l_null_aux

        conf_loss = scores.new_tensor(0.0)
        total_loss = pred_loss
        if self.model_type == "crme" and aux is not None and self.conf_lambda > 0.0:
            conf_loss = self.compute_confidence_loss(aux, target_r, loss_type=loss_type, cand_space=cand_space)
            total_loss = pred_loss + self.conf_lambda * conf_loss

        if return_components:
            return total_loss, pred_loss, conf_loss
        return total_loss


# Clean alias for CRME
class CRME(RME):
    def __init__(self, *args, **kwargs):
        kwargs["model_type"] = "crme"
        kwargs["ht_agg"] = "confidence"
        super().__init__(*args, **kwargs)
