"""Fast, Strictly Causal CRME-Entity Probe for Temporal Knowledge Graph Entity Prediction (s, r, ?, t_q).

Dualizes CRME v3's multi-scale causal memory & confidence-aware multi-source arbitration
to standard bidirectional TKG entity prediction:
  - Forward object queries:  (s, r, ?, t_q)       -> target o
  - Inverse subject queries: (o, r + R, ?, t_q)   -> target s

Strict Guarantees:
  1. Strict causality (t' < t_q): READ-BEFORE-WRITE chronological extraction; zero same-t or future leakage.
  2. Supports BOTH:
       - Purely Inductive mode (--use_ent_emb False, default): ZERO entity ID embedding table!
         All entity representations derive solely from causal multi-scale incident relation profiles.
       - Hybrid Transductive mode (--use_ent_emb True): adds learnable entity ID residual for
         apples-to-apples comparison against RE-GCN / TiRGN / LogCL / MS3M.
  3. Evaluates BOTH Time-aware Filtered (entity-prediction standard) and Raw MRR / Hits@1/3/10
     with deterministic average tie-breaking and unseen-entity breakdown.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crme.dataset import load_raw_tkg, build_snapshot_csr
from crme.model import SharedPathEncoder
from crme.evaluate import _compute_ranks
from scripts.run_entity_suite import (
    ENTITY_PROFILE_VERSION,
    extract_all_entity_causal_profiles,
    VersionedAllEntityProfileEncoder,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_entity_time_filter(tkg: dict) -> dict:
    """Map (s, r_aug, t) -> list of all true target entities at exact timestamp t (across splits)."""
    num_r = int(tkg["num_r"])
    fdict = defaultdict(set)
    for sp in ("train", "valid", "test"):
        for s, r, o, t in tkg[sp]:
            s_i, r_i, o_i, t_i = int(s), int(r), int(o), int(t)
            fdict[(s_i, r_i, t_i)].add(o_i)
            fdict[(o_i, r_i + num_r, t_i)].add(s_i)
    return {k: sorted(v) for k, v in fdict.items()}


def expand_bidirectional_queries(quads: np.ndarray, num_r: int) -> np.ndarray:
    """Expand (s, r, o, t) into bidirectional (q_subj, q_rel_aug, q_target, t) array."""
    if len(quads) == 0:
        return np.empty((0, 4), dtype=np.int32)
    fwd = quads.astype(np.int32, copy=True)
    inv = np.stack([quads[:, 2], quads[:, 1] + num_r, quads[:, 0], quads[:, 3]], axis=1).astype(np.int32)
    return np.concatenate([fwd, inv], axis=0)


def extract_entity_causal_features(
    tkg: dict,
    max_cands: int = 64,
    history_len: int = 3,
    pair_gammas=(0.85, 0.97, 0.995),
    act_gammas=(0.85, 0.97, 0.995),
) -> dict:
    """
    Strictly causal (t' < t_q) single-pass chronological extractor for entity prediction.
    READ-BEFORE-WRITE at every timestamp t = 0 .. num_t - 1:
      - ent_act[t, e, 4]: strictly earlier entity activity [log1p(d_fast), log1p(d_med), log1p(d_slow), 1/(1+dt)]
      - For each bidirectional query (s, r_aug, o_target, t):
          * Top-C candidate entities (union of exact (s,r) repeat, reciprocal (s,r_inv),
            cross-relation (s,*,o'), and local L-step 2-hop bridges s->w->o')
          * cand_pair_feats (C, 16), cand_last_rel (C,), cand_2hop_rels (C, 2), cand_2hop_feats (C, 3)
          * q_evid (10,) query-level evidence reliability summary
    """
    t0 = time.time()
    num_e = int(tkg["num_e"])
    num_r = int(tkg["num_r"])
    num_r_total = int(tkg["num_r_total"])
    pad_rel = num_r_total
    num_t = int(tkg["num_t"])
    g0, g1, g2 = [float(x) for x in pair_gammas]
    ag0, ag1, ag2 = [float(x) for x in act_gammas]

    split_names = ("train", "valid", "test")
    bi_queries = {sp: expand_bidirectional_queries(tkg[sp], num_r) for sp in split_names}

    # Group bidirectional query indices by timestamp
    q_by_t = defaultdict(list)
    for sp_id, sp in enumerate(split_names):
        arr = bi_queries[sp]
        for qi in range(len(arr)):
            q_by_t[int(arr[qi, 3])].append((sp_id, qi, int(arr[qi, 0]), int(arr[qi, 1])))

    # Group raw edges by timestamp for WRITE step
    edges_by_t = defaultdict(list)
    for sp in split_names:
        for s, r, o, t in tkg[sp]:
            edges_by_t[int(t)].append((int(s), int(r), int(o)))

    # Output buffers
    out = {"bi_queries": bi_queries}
    ent_act = np.zeros((num_t, num_e, 4), dtype=np.float16)
    out_cids = [np.full((len(bi_queries[sp]), max_cands), -1, dtype=np.int32) for sp in split_names]
    out_pfeats = [np.zeros((len(bi_queries[sp]), max_cands, 16), dtype=np.float16) for sp in split_names]
    out_lrel = [np.full((len(bi_queries[sp]), max_cands), pad_rel, dtype=np.int16) for sp in split_names]
    out_2rels = [np.full((len(bi_queries[sp]), max_cands, 2), pad_rel, dtype=np.int16) for sp in split_names]
    out_2feats = [np.zeros((len(bi_queries[sp]), max_cands, 3), dtype=np.float16) for sp in split_names]
    out_qevid = [np.zeros((len(bi_queries[sp]), 10), dtype=np.float16) for sp in split_names]

    # Running strictly causal state (only timestamps t' < t)
    act_d0 = np.zeros(num_e, dtype=np.float32)
    act_d1 = np.zeros(num_e, dtype=np.float32)
    act_d2 = np.zeros(num_e, dtype=np.float32)
    act_last_t = np.full(num_e, -1, dtype=np.int32)

    # subj_nbrs[s][o] = [d0, d1, d2, last_t, cnt, last_r]
    subj_nbrs = [dict() for _ in range(num_e)]
    # sr_hist[(s, r_aug)][o] = [d0, d1, d2, last_t, cnt]
    sr_hist = defaultdict(dict)
    # Sliding local window edges: snap_adj[t][u] = list of (r_aug, v)
    snap_adj = {}

    # Precompute small decay powers for speed
    max_dt_cache = num_t + 5
    pow_g0 = g0 ** np.arange(max_dt_cache, dtype=np.float64)
    pow_g1 = g1 ** np.arange(max_dt_cache, dtype=np.float64)
    pow_g2 = g2 ** np.arange(max_dt_cache, dtype=np.float64)

    for t in range(num_t):
        # ==================== STEP 1: READ ONLY (strictly t' < t) ====================
        if t > 0:
            act_d0 *= ag0
            act_d1 *= ag1
            act_d2 *= ag2
        seen_e = act_last_t >= 0
        ent_act[t, :, 0] = np.log1p(act_d0).astype(np.float16)
        ent_act[t, :, 1] = np.log1p(act_d1).astype(np.float16)
        ent_act[t, :, 2] = np.log1p(act_d2).astype(np.float16)
        if seen_e.any():
            dts = np.where(seen_e, t - act_last_t, 1_000_000)
            ent_act[t, :, 3] = np.where(seen_e, 1.0 / (1.0 + dts), 0.0).astype(np.float16)

        q_list = q_by_t.get(t)
        if q_list:
            # Build temporary local [t - history_len, t - 1] adjacency for active query subjects
            t_lo = max(0, t - history_len)
            local_2hop_cache = {}
            local_1hop_by_u = defaultdict(list)
            for tt in range(t - 1, t_lo - 1, -1):
                adj_tt = snap_adj.get(tt)
                if adj_tt is None:
                    continue
                dt_edge = t - tt
                for u, elist in adj_tt.items():
                    local_1hop_by_u[u].append((dt_edge, elist))

            def get_2hop_targets(u: int):
                cached = local_2hop_cache.get(u)
                if cached is not None:
                    return cached
                # target -> (best_score, r1, r2, dt1, dt2, count)
                res = {}
                hop1_groups = local_1hop_by_u.get(u)
                if hop1_groups:
                    # Cap 1-hop expansions to keep worst-case hub queries fast
                    n_w_exp = 0
                    for dt1, elist1 in hop1_groups:
                        for r1, w in elist1:
                            if w == u:
                                continue
                            hop2_groups = local_1hop_by_u.get(w)
                            if not hop2_groups:
                                continue
                            n_w_exp += 1
                            if n_w_exp > 64:
                                break
                            r1_inv = (r1 + num_r) if r1 < num_r else (r1 - num_r)
                            w_dt1 = 1.0 / (1.0 + dt1)
                            for dt2, elist2 in hop2_groups:
                                w_sc = w_dt1 * (1.0 / (1.0 + dt2))
                                for r2, v in elist2:
                                    if v == u or r2 == r1_inv:
                                        continue
                                    prev = res.get(v)
                                    if prev is None:
                                        res[v] = [w_sc, r1, r2, dt1, dt2, 1]
                                    else:
                                        prev[5] += 1
                                        if w_sc > prev[0]:
                                            prev[0] = w_sc
                                            prev[1] = r1
                                            prev[2] = r2
                                            prev[3] = dt1
                                            prev[4] = dt2
                        if n_w_exp > 64:
                            break
                local_2hop_cache[u] = res
                return res

            for sp_id, qi, s, r_aug in q_list:
                r_inv = (r_aug + num_r) if r_aug < num_r else (r_aug - num_r)
                same_d = sr_hist.get((s, r_aug))
                recip_d = sr_hist.get((s, r_inv))
                any_d = subj_nbrs[s]
                hop2_d = get_2hop_targets(s)

                # Gather candidate pool strictly from causal history
                cand_scores = {}
                total_same_slow = 0.0
                if same_d:
                    for o_c, st in same_d.items():
                        dt = t - st[3]
                        s0 = st[0] * pow_g0[dt]
                        s1 = st[1] * pow_g1[dt]
                        s2 = st[2] * pow_g2[dt]
                        total_same_slow += s2
                        cand_scores[o_c] = cand_scores.get(o_c, 0.0) + 4.0 * (s0 + s1 + 0.5 * s2 + 1.0 / (1.0 + dt))
                if recip_d:
                    for o_c, st in recip_d.items():
                        dt = t - st[3]
                        s0 = st[0] * pow_g0[dt]
                        s1 = st[1] * pow_g1[dt]
                        s2 = st[2] * pow_g2[dt]
                        cand_scores[o_c] = cand_scores.get(o_c, 0.0) + 2.0 * (s0 + s1 + 0.5 * s2 + 1.0 / (1.0 + dt))
                total_any_slow = 0.0
                if any_d:
                    for o_c, st in any_d.items():
                        dt = t - st[3]
                        a2 = st[2] * pow_g2[dt]
                        total_any_slow += a2
                        a0 = st[0] * pow_g0[dt]
                        a1 = st[1] * pow_g1[dt]
                        cand_scores[o_c] = cand_scores.get(o_c, 0.0) + (a0 + a1 + 0.3 * a2 + 0.5 / (1.0 + dt))
                if hop2_d:
                    for o_c, hst in hop2_d.items():
                        cand_scores[o_c] = cand_scores.get(o_c, 0.0) + 0.6 * hst[0] * math.log1p(hst[5])

                # Query-level evidence summary (strictly causal)
                n_same = len(same_d) if same_d else 0
                n_recip = len(recip_d) if recip_d else 0
                n_any = len(any_d)
                n_2hop = len(hop2_d)
                max_same_share = 0.0
                if same_d and total_same_slow > 1e-8:
                    for o_c, st in same_d.items():
                        sh = (st[2] * pow_g2[t - st[3]]) / total_same_slow
                        if sh > max_same_share:
                            max_same_share = sh
                out_qevid[sp_id][qi, 0] = 1.0 if n_same > 0 else 0.0
                out_qevid[sp_id][qi, 1] = math.log1p(n_same)
                out_qevid[sp_id][qi, 2] = max_same_share
                out_qevid[sp_id][qi, 3] = 1.0 if n_recip > 0 else 0.0
                out_qevid[sp_id][qi, 4] = 1.0 if n_any > 0 else 0.0
                out_qevid[sp_id][qi, 5] = math.log1p(n_any)
                out_qevid[sp_id][qi, 6] = 1.0 if n_2hop > 0 else 0.0
                out_qevid[sp_id][qi, 7] = math.log1p(n_2hop)
                out_qevid[sp_id][qi, 8] = ent_act[t, s, 2]
                out_qevid[sp_id][qi, 9] = ent_act[t, s, 3]

                if not cand_scores:
                    continue
                if len(cand_scores) > max_cands:
                    top_cands = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_cands]
                else:
                    top_cands = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))

                inv_same_tot = 1.0 / (total_same_slow + 1e-8)
                inv_any_tot = 1.0 / (total_any_slow + 1e-8)
                for ci, (o_c, _) in enumerate(top_cands):
                    out_cids[sp_id][qi, ci] = o_c
                    pf = out_pfeats[sp_id][qi, ci]
                    if same_d and o_c in same_d:
                        st = same_d[o_c]
                        dt = t - st[3]
                        s0, s1, s2 = st[0] * pow_g0[dt], st[1] * pow_g1[dt], st[2] * pow_g2[dt]
                        pf[0] = math.log1p(s0)
                        pf[1] = math.log1p(s1)
                        pf[2] = math.log1p(s2)
                        pf[3] = 1.0 / (1.0 + dt)
                        pf[4] = 1.0
                        pf[5] = s2 * inv_same_tot
                    if recip_d and o_c in recip_d:
                        st = recip_d[o_c]
                        dt = t - st[3]
                        r0, r1v, r2v = st[0] * pow_g0[dt], st[1] * pow_g1[dt], st[2] * pow_g2[dt]
                        pf[6] = math.log1p(r0)
                        pf[7] = math.log1p(r1v)
                        pf[8] = math.log1p(r2v)
                        pf[9] = 1.0 / (1.0 + dt)
                        pf[10] = 1.0
                    if o_c in any_d:
                        st = any_d[o_c]
                        dt = t - st[3]
                        a0, a1, a2 = st[0] * pow_g0[dt], st[1] * pow_g1[dt], st[2] * pow_g2[dt]
                        pf[11] = math.log1p(a0)
                        pf[12] = math.log1p(a1)
                        pf[13] = math.log1p(a2)
                        pf[14] = 1.0 / (1.0 + dt)
                        pf[15] = a2 * inv_any_tot
                        out_lrel[sp_id][qi, ci] = st[5]
                    if o_c in hop2_d:
                        hst = hop2_d[o_c]
                        out_2rels[sp_id][qi, ci, 0] = hst[1]
                        out_2rels[sp_id][qi, ci, 1] = hst[2]
                        out_2feats[sp_id][qi, ci, 0] = 1.0 / (1.0 + hst[3])
                        out_2feats[sp_id][qi, ci, 1] = 1.0 / (1.0 + hst[4])
                        out_2feats[sp_id][qi, ci, 2] = math.log1p(hst[5])

        # ==================== STEP 2: WRITE TIMESTAMP t EDGES ====================
        elist = edges_by_t.get(t)
        if elist:
            cur_adj = defaultdict(list)
            for s, r, o in elist:
                r_inv = r + num_r
                cur_adj[s].append((r, o))
                cur_adj[o].append((r_inv, s))

                # Update entity activity
                act_d0[s] += 1.0; act_d1[s] += 1.0; act_d2[s] += 1.0; act_last_t[s] = t
                act_d0[o] += 1.0; act_d1[o] += 1.0; act_d2[o] += 1.0; act_last_t[o] = t

                # Update both directions in subj_nbrs & sr_hist
                for u, ra, v in ((s, r, o), (o, r_inv, s)):
                    st = subj_nbrs[u].get(v)
                    if st is None:
                        subj_nbrs[u][v] = [1.0, 1.0, 1.0, t, 1, ra]
                    else:
                        dt = t - st[3]
                        if dt > 0:
                            st[0] *= pow_g0[dt]
                            st[1] *= pow_g1[dt]
                            st[2] *= pow_g2[dt]
                            st[3] = t
                        st[0] += 1.0; st[1] += 1.0; st[2] += 1.0; st[4] += 1; st[5] = ra

                    sd = sr_hist[(u, ra)]
                    sst = sd.get(v)
                    if sst is None:
                        sd[v] = [1.0, 1.0, 1.0, t, 1]
                    else:
                        dt = t - sst[3]
                        if dt > 0:
                            sst[0] *= pow_g0[dt]
                            sst[1] *= pow_g1[dt]
                            sst[2] *= pow_g2[dt]
                            sst[3] = t
                        sst[0] += 1.0; sst[1] += 1.0; sst[2] += 1.0; sst[4] += 1
            snap_adj[t] = dict(cur_adj)
            # Evict snapshots older than history_len to keep memory tiny
            evict_t = t - history_len - 1
            if evict_t in snap_adj:
                del snap_adj[evict_t]

    out["ent_act"] = ent_act
    for sp_id, sp in enumerate(split_names):
        out[f"{sp}_cids"] = out_cids[sp_id]
        out[f"{sp}_pfeats"] = out_pfeats[sp_id]
        out[f"{sp}_lrel"] = out_lrel[sp_id]
        out[f"{sp}_2rels"] = out_2rels[sp_id]
        out[f"{sp}_2feats"] = out_2feats[sp_id]
        out[f"{sp}_qevid"] = out_qevid[sp_id]
    out["extract_sec"] = time.time() - t0
    return out


class CRMEEntityModel(nn.Module):
    """
    CRME v3 Dual for Entity Prediction (s, r, ?, t_q):
      - Branch 1 (Global Causal Entity Role): SharedPathEncoder (L=3 TCN) + CausalEntityProfileEncoder
        (gamma=0.95/0.995) + causal activity prior -> scores ALL N_e entities densely (ZERO entity IDs
        when use_ent_emb=False; optional entity ID residual when use_ent_emb=True).
      - Branch 2 (Direct Persistence & Reciprocity): relation-conditioned scorer over exact same-(s,r) &
        reciprocal (o,r,s) multi-scale decays, gated by non-saturating softplus(gamma_rec).
      - Branch 3 (Cross-Relation Pair Context): multi-scale all-relation (s,*,o') history + last relation.
      - Branch 4 (Local L=3 2-Hop Causal Bridge Path + Stage-1 Path Confidence Gate).
      - Stage-2 Evidence-Reliability Router: simplex w_src(q_evid, e_r) strictly masking missing sparse branches.
    """

    def __init__(
        self,
        num_r_total: int,
        num_e: int,
        num_t: int,
        csr_dict: dict,
        causal_mem: dict,
        ent_act_np: np.ndarray,
        dim: int = 192,
        history_len: int = 3,
        decay_lambda: float = 0.9,
        dropout: float = 0.15,
        use_ent_emb: bool = False,
    ):
        super().__init__()
        self.num_r_total = int(num_r_total)
        self.pad_rel = int(num_r_total)
        self.num_e = int(num_e)
        self.num_t = int(num_t)
        self.dim = int(dim)
        self.history_len = int(history_len)
        self.decay_lambda = float(decay_lambda)
        self.use_ent_emb = bool(use_ent_emb)

        self.rel_emb = nn.Embedding(num_r_total + 1, dim, padding_idx=self.pad_rel)
        nn.init.xavier_uniform_(self.rel_emb.weight[:-1])
        with torch.no_grad():
            self.rel_emb.weight[-1].zero_()

        # Strictly causal short-term & query-independent versioned all-entity long-term role encoders
        self.shared_encoder = SharedPathEncoder(dim, num_e, num_t, csr_dict, dropout=dropout)
        self.ent_profile_enc = VersionedAllEntityProfileEncoder(dim, causal_mem, dropout=dropout)
        self.register_buffer("ent_act", torch.from_numpy(ent_act_np).float(), persistent=False)

        self.ent_role_gate = nn.Sequential(
            nn.Linear(dim * 2 + 2, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid(),
        )
        self.ent_role_norm = nn.LayerNorm(dim)

        if self.use_ent_emb:
            self.ent_emb = nn.Embedding(num_e, dim)
            nn.init.xavier_uniform_(self.ent_emb.weight)
            self.ent_id_gate = nn.Sequential(
                nn.Linear(dim * 2 + 4, dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, dim),
                nn.Sigmoid(),
            )
            self.ent_final_norm = nn.LayerNorm(dim)

        # Global query & popularity scorers
        self.query_proj = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.pop_rel_proj = nn.Linear(dim, 4)
        self.pop_bias = nn.Linear(4, 1)

        # Sparse Branch 2: Direct persistence & reciprocity (dual of score_recur)
        self.recur_rel_proj = nn.Linear(dim, 32)
        self.recur_mlp = nn.Sequential(
            nn.Linear(11 + 32, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        # Non-saturating softplus gamma_rec
        self.recur_gate = nn.Sequential(
            nn.Linear(10 + dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.recur_gate[-1].bias, 0.55)

        # Sparse Branch 3: Cross-relation pair context
        self.pair_rel_proj = nn.Linear(dim, 32)
        self.pair_ctx_mlp = nn.Sequential(
            nn.Linear(32 + 32 + 5, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Sparse Branch 4: Local L=3 2-hop causal bridge path + Stage-1 confidence gate
        self.hop2_rel_proj = nn.Linear(dim, 32)
        self.hop2_conf = nn.Sequential(
            nn.Linear(32 * 3 + 3, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        self.hop2_score = nn.Sequential(
            nn.Linear(32 * 3 + 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Stage-2 Evidence-Reliability Simplex Router over [global, pair_ctx, hop2_path]
        self.rel_router = nn.Sequential(
            nn.Linear(10 + dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.global_scale = nn.Parameter(torch.tensor(1.0))
        self.pair_scale = nn.Parameter(torch.tensor(1.0))
        self.hop2_scale = nn.Parameter(torch.tensor(1.0))

    def encode_all_entities_at_t(self, t_val: int, device: torch.device) -> torch.Tensor:
        """Compute strictly causal (t' < t_val) multi-scale role embeddings for ALL N_e entities once per snapshot."""
        all_e = torch.arange(self.num_e, device=device, dtype=torch.long)
        t_vec = torch.full((self.num_e,), int(t_val), device=device, dtype=torch.long)
        w = self.rel_emb.weight
        # Short-term L=3 role (outgoing + incoming via SharedPathEncoder's hh/tt tables)
        h_hh, h_tt = self.shared_encoder(w, all_e, all_e, t_vec, self.history_len, self.decay_lambda)
        h_short = 0.5 * (h_hh + h_tt)
        # Long-term multi-scale causal role (gamma=0.95/0.995, query-independent over ALL E entities)
        h_h_long, h_t_long, ent_act_2 = self.ent_profile_enc.forward_all_at_t(w, t_val)
        h_long = 0.5 * (h_h_long + h_t_long)
        g_ent = self.ent_role_gate(torch.cat([h_short, h_long, ent_act_2], dim=-1))
        h_role = self.ent_role_norm(h_short + g_ent * h_long)

        if self.use_ent_emb:
            e_id = self.ent_emb.weight
            act_t = self.ent_act[t_val]
            g_id = self.ent_id_gate(torch.cat([h_role, e_id, act_t], dim=-1))
            h_ent = self.ent_final_norm(h_role + g_id * e_id)
            return h_ent
        return h_role

    def forward_snapshot(
        self,
        t_val: int,
        q_s: torch.Tensor,
        q_r: torch.Tensor,
        cids: torch.Tensor,
        pfeats: torch.Tensor,
        lrel: torch.Tensor,
        r2_rels: torch.Tensor,
        r2_feats: torch.Tensor,
        q_evid: torch.Tensor,
        H_ent: torch.Tensor = None,
    ):
        device = q_s.device
        B, C = cids.shape
        if H_ent is None:
            H_ent = self.encode_all_entities_at_t(t_val, device)

        # 1. Dense global score over all N_e entities
        h_s = H_ent[q_s]                                         # (B, D)
        e_r = self.rel_emb(q_r)                                  # (B, D)
        q_vec = self.query_proj(torch.cat([h_s, e_r, h_s * e_r], dim=-1))
        scale = 1.0 / math.sqrt(self.dim)
        s_global = torch.matmul(q_vec, H_ent.t()) * scale        # (B, N_e)

        # Causal activity/recency prior conditioned on query relation
        act_t = self.ent_act[t_val]                              # (N_e, 4)
        pop_w = self.pop_rel_proj(e_r)                           # (B, 4)
        s_global = s_global + torch.matmul(pop_w, act_t.t()) + self.pop_bias(act_t).squeeze(-1).unsqueeze(0)

        # 2. Sparse candidate branch scores on (B, C)
        valid_c = cids >= 0                                      # (B, C)
        safe_cids = cids.clamp(min=0)

        # Branch 2: Direct persistence & reciprocity
        er_rec = self.recur_rel_proj(e_r).unsqueeze(1).expand(B, C, -1)
        has_rec = (pfeats[:, :, 4] > 0.5) | (pfeats[:, :, 10] > 0.5)
        s_recur_c = self.recur_mlp(torch.cat([pfeats[:, :, :11], er_rec], dim=-1)).squeeze(-1)
        s_recur_c = torch.where(valid_c & has_rec, s_recur_c, torch.zeros_like(s_recur_c))

        # Branch 3: Cross-relation pair context
        er_pair = self.pair_rel_proj(e_r).unsqueeze(1).expand(B, C, -1)
        el_pair = self.pair_rel_proj(self.rel_emb(lrel))
        has_pair_c = valid_c & (lrel < self.pad_rel)
        s_pair_c = self.pair_ctx_mlp(torch.cat([er_pair, el_pair, pfeats[:, :, 11:]], dim=-1)).squeeze(-1)
        s_pair_c = torch.where(has_pair_c, s_pair_c, torch.zeros_like(s_pair_c))

        # Branch 4: Local L=3 2-hop causal bridge path + Stage-1 confidence gate
        er_2h = self.hop2_rel_proj(e_r).unsqueeze(1).expand(B, C, -1)
        e1_2h = self.hop2_rel_proj(self.rel_emb(r2_rels[:, :, 0]))
        e2_2h = self.hop2_rel_proj(self.rel_emb(r2_rels[:, :, 1]))
        has_2h_c = valid_c & (r2_rels[:, :, 0] < self.pad_rel) & (r2_rels[:, :, 1] < self.pad_rel)
        h2_in = torch.cat([er_2h, e1_2h, e2_2h, r2_feats], dim=-1)
        c_hat_2h = torch.sigmoid(self.hop2_conf(h2_in)).squeeze(-1)
        s_2h_c = c_hat_2h * self.hop2_score(h2_in).squeeze(-1)
        s_2h_c = torch.where(has_2h_c, s_2h_c, torch.zeros_like(s_2h_c))

        # 3. Stage-2 Evidence-Reliability Simplex Router (strictly masking absent branches)
        router_in = torch.cat([q_evid, e_r], dim=-1)
        r_logits = self.rel_router(router_in)                    # (B, 3): [global, pair_ctx, hop2]
        has_any_pair_q = has_pair_c.any(dim=1)
        has_any_2h_q = has_2h_c.any(dim=1)
        avail = torch.stack([
            torch.ones(B, dtype=torch.bool, device=device),
            has_any_pair_q,
            has_any_2h_q,
        ], dim=-1)
        r_logits = r_logits.masked_fill(~avail, -1e9)
        w_src = F.softmax(r_logits, dim=-1)                      # (B, 3)

        has_any_rec_q = has_rec.any(dim=1).float()
        gamma_rec = F.softplus(self.recur_gate(router_in)).squeeze(-1) * has_any_rec_q

        # Combine dense global + sparse candidate increments into full (B, N_e) logits
        logits = (3.0 * w_src[:, 0:1]) * (self.global_scale * s_global)
        cand_delta = (
            (3.0 * w_src[:, 1:2]) * (self.pair_scale * s_pair_c)
            + (3.0 * w_src[:, 2:3]) * (self.hop2_scale * s_2h_c)
            + gamma_rec.unsqueeze(1) * s_recur_c
        )
        cand_delta = torch.where(valid_c, cand_delta, torch.zeros_like(cand_delta))
        logits = logits.scatter_add(1, safe_cids, cand_delta)
        return logits, {
            "w_src": w_src.detach(),
            "gamma_rec": gamma_rec.detach(),
            "has_rec_q": has_any_rec_q.detach(),
            "has_pair_q": has_any_pair_q.detach(),
            "has_2h_q": has_any_2h_q.detach(),
        }


def _rank_summary(ranks: torch.Tensor) -> dict:
    if ranks.numel() == 0:
        return {"n": 0, "mrr": 0.0, "hits1": 0.0, "hits3": 0.0, "hits10": 0.0}
    return {
        "n": int(ranks.numel()),
        "mrr": float((1.0 / ranks).mean().item()),
        "hits1": float((ranks <= 1.0).float().mean().item()),
        "hits3": float((ranks <= 3.0).float().mean().item()),
        "hits10": float((ranks <= 10.0).float().mean().item()),
    }


def _compute_entity_filtered_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    q_s: torch.Tensor,
    q_r: torch.Tensor,
    t_val: int,
    fdict: dict,
) -> torch.Tensor:
    s_np = q_s.detach().cpu().numpy()
    r_np = q_r.detach().cpu().numpy()
    t_np = targets.detach().cpu().numpy()
    masked = scores.clone()
    n_cols = masked.shape[1]
    if not torch.isfinite(masked).all():
        raise ValueError("Non-finite values (NaN or Inf) encountered in raw entity scores")
    neg_fill = float(masked.min().item()) - 1e6
    for i in range(len(t_np)):
        others = fdict.get((int(s_np[i]), int(r_np[i]), int(t_val)))
        if not others or len(others) <= 1:
            continue
        tgt = int(t_np[i])
        for o_other in others:
            if o_other != tgt and 0 <= o_other < n_cols:
                masked[i, o_other] = neg_fill
    return _compute_ranks(masked, targets, tie_policy="average")


@torch.no_grad()
def evaluate_entity_split(
    model: CRMEEntityModel,
    ef: dict,
    split: str,
    fdict: dict,
    device: torch.device,
    train_seen_entities: set = None,
):
    model.eval()
    qs = ef["bi_queries"][split]
    cids_all = ef[f"{split}_cids"]
    pf_all = ef[f"{split}_pfeats"]
    lr_all = ef[f"{split}_lrel"]
    r2_all = ef[f"{split}_2rels"]
    f2_all = ef[f"{split}_2feats"]
    qe_all = ef[f"{split}_qevid"]

    by_t = defaultdict(list)
    for qi in range(len(qs)):
        by_t[int(qs[qi, 3])].append(qi)

    raw_ranks = torch.zeros(len(qs), dtype=torch.float32)
    flt_ranks = torch.zeros(len(qs), dtype=torch.float32)
    cand_hit = 0
    w_sum = np.zeros(3, dtype=np.float64)
    g_pos = []
    g_neg_max = 0.0

    for t_val in sorted(by_t.keys()):
        idxs = np.array(by_t[t_val], dtype=np.int64)
        H_ent = model.encode_all_entities_at_t(t_val, device)
        q = qs[idxs]
        q_s = torch.from_numpy(q[:, 0]).long().to(device)
        q_r = torch.from_numpy(q[:, 1]).long().to(device)
        tgt = torch.from_numpy(q[:, 2]).long().to(device)
        cids = torch.from_numpy(cids_all[idxs]).long().to(device)
        pf = torch.from_numpy(pf_all[idxs]).float().to(device)
        lr = torch.from_numpy(lr_all[idxs]).long().to(device)
        r2 = torch.from_numpy(r2_all[idxs]).long().to(device)
        f2 = torch.from_numpy(f2_all[idxs]).float().to(device)
        qe = torch.from_numpy(qe_all[idxs]).float().to(device)

        logits, aux = model.forward_snapshot(t_val, q_s, q_r, cids, pf, lr, r2, f2, qe, H_ent=H_ent)
        raw_ranks[idxs] = _compute_ranks(logits, tgt, tie_policy="average").cpu()
        flt_ranks[idxs] = _compute_entity_filtered_ranks(logits, tgt, q_s, q_r, t_val, fdict).cpu()
        cand_hit += int((cids == tgt.unsqueeze(1)).any(dim=1).sum().item())
        w_sum += aux["w_src"].sum(dim=0).cpu().numpy()
        hr = aux["has_rec_q"] > 0.5
        if hr.any():
            g_pos.append(aux["gamma_rec"][hr].cpu().numpy())
        if (~hr).any():
            g_neg_max = max(g_neg_max, float(aux["gamma_rec"][~hr].max().item()))

    res = {
        "raw": _rank_summary(raw_ranks),
        "filtered": _rank_summary(flt_ranks),
        "cand_recall": float(cand_hit / max(1, len(qs))),
        "w_src_mean": (w_sum / max(1, len(qs))).tolist(),
        "gamma_rec_present_mean": float(np.concatenate(g_pos).mean()) if g_pos else 0.0,
        "gamma_rec_absent_max": float(g_neg_max),
    }
    if train_seen_entities is not None and len(qs) > 0:
        unseen_s = torch.tensor([int(x) not in train_seen_entities for x in qs[:, 0]], dtype=torch.bool)
        unseen_o = torch.tensor([int(x) not in train_seen_entities for x in qs[:, 2]], dtype=torch.bool)
        res["unseen_target_filtered"] = _rank_summary(flt_ranks[unseen_o])
        res["unseen_subj_filtered"] = _rank_summary(flt_ranks[unseen_s])
        res["unseen_any_filtered"] = _rank_summary(flt_ranks[unseen_s | unseen_o])
    return res


def run_self_test():
    """Fast unit test proving strict causality (zero same-t or future leakage) and finite forward/backward."""
    tkg = {
        "name": "SYNTH_ENT", "num_e": 8, "num_r": 3, "num_r_total": 6, "pad_rel": 6, "num_t": 5,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 0], [0, 0, 1, 1], [0, 2, 3, 2]], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 3], [0, 2, 4, 3]], dtype=np.int32),
        "test": np.array([[0, 0, 1, 4], [5, 1, 6, 4]], dtype=np.int32),
    }
    # Perturb test edges at t=4: features read at t=4 must NOT depend on any t=4 edges!
    tkg_mut = dict(tkg)
    tkg_mut["test"] = np.array([[0, 0, 1, 4], [5, 1, 6, 4], [0, 0, 7, 4], [5, 1, 7, 4]], dtype=np.int32)
    ef1 = extract_entity_causal_features(tkg, max_cands=8, history_len=3)
    ef2 = extract_entity_causal_features(tkg_mut, max_cands=8, history_len=3)
    assert np.allclose(ef1["ent_act"], ef2["ent_act"]), "Leakage in ent_act from same-t edges!"
    assert np.array_equal(ef1["test_cids"][0], ef2["test_cids"][0]), "Leakage in test_cids from same-t edges!"
    assert np.allclose(ef1["test_pfeats"][0], ef2["test_pfeats"][0]), "Leakage in test_pfeats from same-t edges!"
    # Brand-new entity 5 at t=4 must have zero history
    assert (ef1["test_cids"][1] == -1).all(), "Unseen entity should have empty causal candidate history!"

    csr1 = build_snapshot_csr(tkg, unique_relations=False, max_shared_rels=0, remove_self_loops=True)
    csr2 = build_snapshot_csr(tkg_mut, unique_relations=False, max_shared_rels=0, remove_self_loops=True)
    cm1 = extract_all_entity_causal_profiles(tkg, max_ent_rels=4)
    cm2 = extract_all_entity_causal_profiles(tkg_mut, max_ent_rels=4)
    set_seed(99)
    m_chk1 = CRMEEntityModel(6, 8, 5, csr1, cm1, ef1["ent_act"], dim=16, history_len=3, use_ent_emb=False)
    set_seed(99)
    m_chk2 = CRMEEntityModel(6, 8, 5, csr2, cm2, ef2["ent_act"], dim=16, history_len=3, use_ent_emb=False)
    m_chk1.eval(); m_chk2.eval()
    with torch.no_grad():
        H1 = m_chk1.encode_all_entities_at_t(4, torch.device("cpu"))
        H2 = m_chk2.encode_all_entities_at_t(4, torch.device("cpu"))
        assert torch.equal(H1, H2), "Leakage in all-entity embeddings from same-t edges!"
    csr, cm = csr1, cm1
    for use_emb in (False, True):
        m = CRMEEntityModel(6, 8, 5, csr, cm, ef1["ent_act"], dim=16, history_len=3, use_ent_emb=use_emb)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        qs = ef1["bi_queries"]["train"]
        idx = np.where(qs[:, 3] == 2)[0]
        logits, aux = m.forward_snapshot(
            2,
            torch.from_numpy(qs[idx, 0]).long(),
            torch.from_numpy(qs[idx, 1]).long(),
            torch.from_numpy(ef1["train_cids"][idx]).long(),
            torch.from_numpy(ef1["train_pfeats"][idx]).float(),
            torch.from_numpy(ef1["train_lrel"][idx]).long(),
            torch.from_numpy(ef1["train_2rels"][idx]).long(),
            torch.from_numpy(ef1["train_2feats"][idx]).float(),
            torch.from_numpy(ef1["train_qevid"][idx]).float(),
        )
        loss = F.cross_entropy(logits, torch.from_numpy(qs[idx, 2]).long())
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss).item(), "Non-finite loss!"
        assert abs(float(aux["w_src"].sum(dim=-1).mean().item()) - 1.0) < 1e-5
    print("[PASS] CRME-Entity self-test (strict causality + inductive/hybrid forward-backward)!")


def train_and_eval_entity(args, precomputed=None):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if precomputed is None:
        tkg = load_raw_tkg(args.dataset)
        fdict = build_entity_time_filter(tkg)
        train_seen = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
        csr = build_snapshot_csr(tkg, unique_relations=False, max_shared_rels=0, remove_self_loops=True)
        cm = extract_all_entity_causal_profiles(tkg, max_ent_rels=16, ent_gammas=(0.95, 0.995))
        ef = extract_entity_causal_features(tkg, max_cands=args.max_cands, history_len=args.history_len)
    else:
        tkg, fdict, train_seen, csr, cm, ef = precomputed
    print(f"[CRME-Entity] {args.dataset} | use_ent_emb={args.use_ent_emb} | E={tkg['num_e']} R={tkg['num_r']} T={tkg['num_t']} | "
          f"bi_train={len(ef['bi_queries']['train'])} bi_test={len(ef['bi_queries']['test'])} | ent_feat_extract={ef['extract_sec']:.1f}s", flush=True)

    model = CRMEEntityModel(
        tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr, cm, ef["ent_act"],
        dim=args.dim, history_len=args.history_len, dropout=args.dropout,
        use_ent_emb=args.use_ent_emb,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,} | device={device}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Group training bidirectional queries by snapshot timestamp t > 0 (t=0 has zero causal history; still include)
    tr_q = ef["bi_queries"]["train"]
    tr_by_t = defaultdict(list)
    for qi in range(len(tr_q)):
        tr_by_t[int(tr_q[qi, 3])].append(qi)
    train_ts = sorted(tr_by_t.keys())
    tr_idx_by_t = {t_val: np.array(tr_by_t[t_val], dtype=np.int64) for t_val in train_ts}

    best_val = -1.0
    best_ep = 0
    best_state = None
    no_imp = 0
    t_train0 = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = list(train_ts)
        random.shuffle(order)
        tot_loss, n_steps = 0.0, 0

        for t_val in order:
            idxs = tr_idx_by_t[t_val]
            # Sub-batch large snapshots if needed
            H_ent = model.encode_all_entities_at_t(t_val, device)
            q = tr_q[idxs]
            q_s = torch.from_numpy(q[:, 0]).long().to(device, non_blocking=True)
            q_r = torch.from_numpy(q[:, 1]).long().to(device, non_blocking=True)
            tgt = torch.from_numpy(q[:, 2]).long().to(device, non_blocking=True)
            cids = torch.from_numpy(ef["train_cids"][idxs]).long().to(device, non_blocking=True)
            pf = torch.from_numpy(ef["train_pfeats"][idxs]).float().to(device, non_blocking=True)
            lr_t = torch.from_numpy(ef["train_lrel"][idxs]).long().to(device, non_blocking=True)
            r2 = torch.from_numpy(ef["train_2rels"][idxs]).long().to(device, non_blocking=True)
            f2 = torch.from_numpy(ef["train_2feats"][idxs]).float().to(device, non_blocking=True)
            qe = torch.from_numpy(ef["train_qevid"][idxs]).float().to(device, non_blocking=True)

            logits, _ = model.forward_snapshot(t_val, q_s, q_r, cids, pf, lr_t, r2, f2, qe, H_ent=H_ent)
            loss = F.cross_entropy(logits, tgt, label_smoothing=args.label_smoothing)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_steps += 1

        val_res = evaluate_entity_split(model, ef, "valid", fdict, device)
        val_mrr = val_res["filtered"]["mrr"]
        star = ""
        if val_mrr > best_val + 1e-5:
            best_val = val_mrr
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            star = "*"
        else:
            no_imp += 1
        print(f"Epoch {ep:03d} | loss={tot_loss/max(1,n_steps):.4f} | "
              f"val Flt MRR={val_res['filtered']['mrr']*100:.2f}% H@1={val_res['filtered']['hits1']*100:.2f}% "
              f"H@3={val_res['filtered']['hits3']*100:.2f}% H@10={val_res['filtered']['hits10']*100:.2f}% | "
              f"Raw={val_res['raw']['mrr']*100:.2f}% | {time.time()-ep_t0:.1f}s {star}", flush=True)
        if no_imp >= args.patience:
            print(f"Early stopping at epoch {ep} (best_ep={best_ep}, best_val_flt_mrr={best_val*100:.2f}%)", flush=True)
            break

    train_sec = time.time() - t_train0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    model.load_state_dict(best_state)
    test_res = evaluate_entity_split(model, ef, "test", fdict, device, train_seen_entities=train_seen)

    print("\n" + "=" * 78)
    mode_tag = "Hybrid (+EntEmb)" if args.use_ent_emb else "Pure-Inductive (Zero EntID)"
    print(f"[CRME-Entity TEST] {args.dataset} | {mode_tag} | params={n_params:,} | train={train_sec:.1f}s")
    print(f"  Time-aware Filtered: MRR={test_res['filtered']['mrr']*100:.2f}%  H@1={test_res['filtered']['hits1']*100:.2f}%  "
          f"H@3={test_res['filtered']['hits3']*100:.2f}%  H@10={test_res['filtered']['hits10']*100:.2f}%")
    print(f"  Raw                : MRR={test_res['raw']['mrr']*100:.2f}%  H@1={test_res['raw']['hits1']*100:.2f}%  "
          f"H@3={test_res['raw']['hits3']*100:.2f}%  H@10={test_res['raw']['hits10']*100:.2f}%")
    print(f"  Cand-Pool Recall@{args.max_cands}: {test_res['cand_recall']*100:.2f}% | "
          f"w_src={np.round(test_res['w_src_mean'], 3).tolist()} | "
          f"gamma_rec={test_res['gamma_rec_present_mean']:.2f} (abs={test_res['gamma_rec_absent_max']:.4f})")
    ua = test_res["unseen_any_filtered"]
    print(f"  Unseen-Any Filtered (n={ua['n']}): MRR={ua['mrr']*100:.2f}% H@1={ua['hits1']*100:.2f}% H@10={ua['hits10']*100:.2f}%")
    print("=" * 78, flush=True)

    out = {
        "profile_version": ENTITY_PROFILE_VERSION,
        "config": vars(args),
        "mode": mode_tag,
        "n_params": int(n_params),
        "peak_gpu_mb": peak_mb,
        "best_epoch": int(best_ep),
        "best_val_filtered_mrr": float(best_val),
        "extract_sec": float(ef["extract_sec"]),
        "train_sec": float(train_sec),
        "test": test_res,
    }
    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved -> {args.save_json}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Fast CRME-Entity prediction probe")
    p.add_argument("--self_test", action="store_true")
    p.add_argument("--dataset", type=str, default="ICEWS14")
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--max_cands", type=int, default=64)
    p.add_argument("--history_len", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_ent_emb", action="store_true")
    p.add_argument("--both_modes", action="store_true", help="Extract once and run both Pure-Inductive and Hybrid modes")
    p.add_argument("--out_dir", type=str, default="results/crme_v3/extended/entity_probe")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save_json", type=str, default="")
    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.both_modes:
        tkg = load_raw_tkg(args.dataset)
        fdict = build_entity_time_filter(tkg)
        train_seen = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
        csr = build_snapshot_csr(tkg, unique_relations=False, max_shared_rels=0, remove_self_loops=True)
        cm = extract_all_entity_causal_profiles(tkg, max_ent_rels=16, ent_gammas=(0.95, 0.995))
        ef = extract_entity_causal_features(tkg, max_cands=args.max_cands, history_len=args.history_len)
        pre = (tkg, fdict, train_seen, csr, cm, ef)
        dl = args.dataset.lower()
        for use_emb, tag in [(False, "inductive"), (True, "hybrid")]:
            a_copy = argparse.Namespace(**vars(args))
            a_copy.use_ent_emb = use_emb
            a_copy.save_json = os.path.join(args.out_dir, f"{dl}_{tag}.json")
            train_and_eval_entity(a_copy, precomputed=pre)
        return
    train_and_eval_entity(args)


if __name__ == "__main__":
    main()
