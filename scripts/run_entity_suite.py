"""Complete 5-Benchmark CRME-Entity Suite (Pure-Inductive Zero-Entity-ID Multi-Scale Causal Framework).

Executes the full publication-grade Entity Prediction suite on all 5 standard TKG benchmarks
(ICEWS14, YAGO, WIKI, ICEWS18, GDELT):
  - Single-Step Rolling (3 seeds: 42, 43, 44) — Time-aware Filtered (primary) & Raw MRR / H@1/3/10
  - Strict Frozen Multi-Step Forecasting (zero test history feedback, cutoff = max(valid_t))
  - Unseen-Entity Inductive Breakdown (Unseen-Any, Unseen-Target, Unseen-Subj)
  - Stage-2 Reliability Router w_src 4-Regime Diagnostics & Non-Saturating gamma_rec
  - Causal Coverage Statistics (exact(s,r), recip, any_pair(s,*,o), L=3 2-hop, union@C)
  - Component Ablations on ICEWS14 (seed=42):
      Full (Pure-Inductive), w/o Recurrence, w/o Cross-Relation Pair Context,
      w/o Local 2-Hop Bridges, w/o Long Entity Profile, w/o Stage-2 Router (Plain Sum),
      and Hybrid (+ Entity ID Embeddings)

Engineering Guarantees:
  - Strictly causal (t' < t_q) READ-BEFORE-WRITE extraction (zero same-t or future leakage).
  - Query deduplication on (s, r_aug, t) during extraction for 2-3x speedup on GDELT/WIKI.
  - Snapshot sub-batching (max_snap_batch=2048) preventing OOM on WIKI/ICEWS18/GDELT.
  - Zero multi-GB disk cache bloat: keeps per-dataset features in RAM across its 3 seeds & ablations,
    and extracts ONLY the test split in memory for Frozen Multi-Step evaluation.
  - Atomic JSON writes + --skip_existing resumability.
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import tempfile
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

ENTITY_PROFILE_VERSION = "all_entity_versioned_v2_leakfree"


def extract_all_entity_causal_profiles(
    tkg: dict,
    max_ent_rels: int = 16,
    ent_gammas=(0.95, 0.995),
    history_cutoff_t: int = -1,
    exclude_test_history: bool = False,
) -> dict:
    """
    Strictly causal (t' < t), query-INDEPENDENT versioned all-entity multi-scale role profiles.

    CRITICAL ANTI-LEAKAGE GUARANTEE:
      Unlike relation prediction's query-scoped `causal_memory.py` (where both endpoints (s, o)
      are GIVEN in the query), entity prediction scores ALL E candidate entities at timestamp t
      where the target endpoint is UNKNOWN. Therefore this extractor NEVER inspects any query
      or edge at timestamp t when constructing timestamp-t profiles.

    Exact exponential-decay scale invariance:
      Between consecutive historical appearances of entity e (t_last < t), scaling ent_med[e, :]
      by gamma^(t - t_last) leaves its normalized top-K_e relation distribution INVARIANT and
      scales its total activity mass exactly by gamma^(t - t_last). We allocate a version ONLY
      in STEP 2 (after ingesting strictly allowed history edges at t) and snapshot
      `ver_id[t] = cur_ver` in STEP 1 BEFORE reading timestamp t.
    """
    t0 = time.time()
    num_e = int(tkg["num_e"])
    num_r = int(tkg["num_r"])
    num_r_tot = int(tkg["num_r_total"])
    num_t = int(tkg["num_t"])
    g_e0, g_e1 = float(ent_gammas[0]), float(ent_gammas[1])

    hist_splits = ("train", "valid") if exclude_test_history else ("train", "valid", "test")
    edges_by_t = defaultdict(list)
    for sp in hist_splits:
        arr = tkg[sp]
        for idx in range(len(arr)):
            t_i = int(arr[idx, 3])
            if history_cutoff_t >= 0 and t_i > history_cutoff_t:
                continue
            edges_by_t[t_i].append((int(arr[idx, 0]), int(arr[idx, 1]), int(arr[idx, 2])))

    ent_med = np.zeros((num_e, num_r_tot), dtype=np.float32)
    ent_slow = np.zeros((num_e, num_r_tot), dtype=np.float32)
    ent_last_t = np.full(num_e, -1, dtype=np.int32)
    cur_ver = np.full(num_e, -1, dtype=np.int32)
    ver_id = np.full((num_t, num_e), -1, dtype=np.int32)

    ver_last_t_list = []
    ver_med_sum_list = []
    ver_slow_sum_list = []

    med_offsets_list = [0]
    med_rels_chunks = []
    med_weights_chunks = []

    slow_offsets_list = [0]
    slow_rels_chunks = []
    slow_weights_chunks = []

    def _emit_row(mat_row: np.ndarray, offsets_acc: list, rels_acc: list, weights_acc: list) -> float:
        tot = float(mat_row.sum())
        if tot <= 1e-7:
            offsets_acc.append(offsets_acc[-1])
            return 0.0
        nz_r = np.nonzero(mat_row > 1e-7)[0]
        if len(nz_r) > max_ent_rels:
            vals = mat_row[nz_r]
            top_idx = np.lexsort((nz_r, -vals))[:max_ent_rels]
            nz_r = nz_r[top_idx]
            nz_r.sort()
        vals = mat_row[nz_r].astype(np.float32)
        vsum = float(vals.sum())
        if vsum > 0.0:
            vals = vals / vsum
            rels_acc.append(nz_r.astype(np.int16))
            weights_acc.append(vals)
            offsets_acc.append(offsets_acc[-1] + len(nz_r))
        else:
            offsets_acc.append(offsets_acc[-1])
        return tot

    for t in range(num_t):
        # ==================== STEP 1 (STRICTLY CAUSAL READ): t' < t ONLY ====================
        ver_id[t] = cur_ver

        # ==================== STEP 2 (CHRONOLOGICAL WRITE): edges at t for future t' > t ====================
        edges_t = edges_by_t.get(t)
        if not edges_t:
            continue

        touched = np.unique(np.array([x for (s, _, o) in edges_t for x in (s, o)], dtype=np.int32))
        seen_mask = ent_last_t[touched] >= 0
        if np.any(seen_mask):
            upd = touched[seen_mask]
            dts = (t - ent_last_t[upd]).astype(np.float32)[:, None]
            ent_med[upd] *= np.power(g_e0, dts, dtype=np.float32)
            ent_slow[upd] *= np.power(g_e1, dts, dtype=np.float32)

        for s, r, o in edges_t:
            ent_med[s, r] += 1.0
            ent_slow[s, r] += 1.0
            r_inv = r + num_r
            ent_med[o, r_inv] += 1.0
            ent_slow[o, r_inv] += 1.0

        ent_last_t[touched] = t

        for e_np in touched:
            e = int(e_np)
            vid = len(ver_last_t_list)
            cur_ver[e] = vid
            ver_last_t_list.append(t)
            ver_med_sum_list.append(_emit_row(ent_med[e], med_offsets_list, med_rels_chunks, med_weights_chunks))
            ver_slow_sum_list.append(_emit_row(ent_slow[e], slow_offsets_list, slow_rels_chunks, slow_weights_chunks))

    n_vers = len(ver_last_t_list)
    ver_last_t = np.array(ver_last_t_list, dtype=np.int32) if n_vers > 0 else np.empty(0, dtype=np.int32)
    ver_med_sum = np.array(ver_med_sum_list, dtype=np.float32) if n_vers > 0 else np.empty(0, dtype=np.float32)
    ver_slow_sum = np.array(ver_slow_sum_list, dtype=np.float32) if n_vers > 0 else np.empty(0, dtype=np.float32)

    # Strict causality invariant check: every referenced version at timestamp t has ver_last_t < t (dt >= 1)
    if n_vers > 0:
        valid_mask = ver_id >= 0
        if np.any(valid_mask):
            t_grid = np.broadcast_to(np.arange(num_t, dtype=np.int32)[:, None], (num_t, num_e))
            min_dt = int((t_grid[valid_mask] - ver_last_t[ver_id[valid_mask]]).min())
            if min_dt < 1:
                raise RuntimeError(f"Causality violation in all-entity profile extractor: min_dt={min_dt}")

    med_offsets = np.array(med_offsets_list, dtype=np.int64)
    slow_offsets = np.array(slow_offsets_list, dtype=np.int64)
    med_rels = np.concatenate(med_rels_chunks) if med_rels_chunks else np.empty(0, dtype=np.int16)
    med_weights = np.concatenate(med_weights_chunks) if med_weights_chunks else np.empty(0, dtype=np.float32)
    slow_rels = np.concatenate(slow_rels_chunks) if slow_rels_chunks else np.empty(0, dtype=np.int16)
    slow_weights = np.concatenate(slow_weights_chunks) if slow_weights_chunks else np.empty(0, dtype=np.float32)

    return {
        "profile_version": ENTITY_PROFILE_VERSION,
        "num_e": num_e,
        "num_t": num_t,
        "n_vers": n_vers,
        "g_e0": g_e0,
        "g_e1": g_e1,
        "ver_id": ver_id,
        "ver_last_t": ver_last_t,
        "ver_med_sum": ver_med_sum,
        "ver_slow_sum": ver_slow_sum,
        "med_offsets": med_offsets,
        "med_rels": med_rels,
        "med_weights": med_weights,
        "slow_offsets": slow_offsets,
        "slow_rels": slow_rels,
        "slow_weights": slow_weights,
        "extract_sec": float(time.time() - t0),
    }


class VersionedAllEntityProfileEncoder(nn.Module):
    """
    Strictly causal (t' < t), query-independent all-entity multi-scale role profile encoder.
    Computes exact medium (gamma=0.95) & slow (gamma=0.995) relation profiles and decayed
    log-activities for ALL N_e entities at timestamp t_val using only history versions t_last < t_val.
    """

    def __init__(self, dim: int, ent_prof: dict, dropout: float = 0.1):
        super().__init__()
        self.dim = int(dim)
        self.num_e = int(ent_prof["num_e"])
        self.num_t = int(ent_prof["num_t"])
        self.n_vers = int(ent_prof["n_vers"])
        self.g_e0 = float(ent_prof["g_e0"])
        self.g_e1 = float(ent_prof["g_e1"])

        self._register_profile_buffers(ent_prof, device=None)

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

    def _register_profile_buffers(self, ent_prof: dict, device=None):
        self.n_vers = int(ent_prof["n_vers"])
        self.g_e0 = float(ent_prof["g_e0"])
        self.g_e1 = float(ent_prof["g_e1"])

        def _t(arr, dtype):
            t = torch.from_numpy(arr).to(dtype=dtype)
            return t.to(device) if device is not None else t

        specs = [
            ("ver_id", ent_prof["ver_id"], torch.int32),
            ("ver_last_t", ent_prof["ver_last_t"], torch.int32),
            ("ver_med_sum", ent_prof["ver_med_sum"], torch.float32),
            ("ver_slow_sum", ent_prof["ver_slow_sum"], torch.float32),
            ("med_offsets", ent_prof["med_offsets"], torch.int64),
            ("med_rels", ent_prof["med_rels"], torch.int16),
            ("med_weights", ent_prof["med_weights"], torch.float32),
            ("slow_offsets", ent_prof["slow_offsets"], torch.int64),
            ("slow_rels", ent_prof["slow_rels"], torch.int16),
            ("slow_weights", ent_prof["slow_weights"], torch.float32),
        ]
        for name, arr, dt in specs:
            val = _t(arr, dt)
            if device is None:
                self.register_buffer(name, val, persistent=False)
            else:
                setattr(self, name, val)

    def swap_profiles(self, ent_prof: dict, device: torch.device):
        self._register_profile_buffers(ent_prof, device=device)

    @staticmethod
    def _pool_versions(
        vids: torch.Tensor,
        offsets: torch.Tensor,
        rels: torch.Tensor,
        weights: torch.Tensor,
        emb_weight: torch.Tensor,
    ) -> torch.Tensor:
        device = vids.device
        N = vids.numel()
        D = emb_weight.shape[1]
        valid = vids >= 0
        safe = vids.clamp(min=0)
        starts = offsets[safe]
        ends = offsets[safe + 1]
        lens = torch.where(valid, ends - starts, torch.zeros_like(starts))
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
        flat_rels = rels[flat_pos].long()
        flat_weights = weights[flat_pos]
        return F.embedding_bag(
            flat_rels,
            emb_weight,
            bag_offsets,
            mode="sum",
            per_sample_weights=flat_weights,
        )

    def forward_all_at_t(self, rel_emb_weight: torch.Tensor, t_val: int):
        device = rel_emb_weight.device
        dtype = rel_emb_weight.dtype
        if self.n_vers == 0 or t_val < 0 or t_val >= self.num_t:
            z = torch.zeros(self.num_e, self.dim, device=device, dtype=dtype)
            za = torch.zeros(self.num_e, 2, device=device, dtype=dtype)
            return z, z, za

        vids = self.ver_id[int(t_val)].long()
        valid = vids >= 0
        if not bool(valid.any().item()):
            z = torch.zeros(self.num_e, self.dim, device=device, dtype=dtype)
            za = torch.zeros(self.num_e, 2, device=device, dtype=dtype)
            return z, z, za

        safe = vids.clamp(min=0)
        dt = (int(t_val) - self.ver_last_t[safe].long()).clamp(min=1).float()
        zeros_e = torch.zeros(self.num_e, device=device, dtype=dtype)
        med_mass = self.ver_med_sum[safe] * (self.g_e0 ** dt)
        slow_mass = self.ver_slow_sum[safe] * (self.g_e1 ** dt)
        act_m = torch.where(valid, torch.log1p(med_mass.clamp(min=0.0, max=65000.0)), zeros_e)
        act_s = torch.where(valid, torch.log1p(slow_mass.clamp(min=0.0, max=65000.0)), zeros_e)
        s_act = torch.stack([act_m, act_s], dim=-1)

        s_med = self._pool_versions(vids, self.med_offsets, self.med_rels, self.med_weights, rel_emb_weight)
        s_slow = self._pool_versions(vids, self.slow_offsets, self.slow_rels, self.slow_weights, rel_emb_weight)

        has_hist = (valid & ((act_m + act_s) > 1e-7)).float().unsqueeze(-1)
        x_in = torch.cat([s_med, s_slow, s_act], dim=-1)
        h_h_long = self.head_proj(x_in) * has_hist
        h_t_long = self.tail_proj(x_in) * has_hist
        return h_h_long, h_t_long, s_act * has_hist


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_json_dump(payload, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, target)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def build_entity_time_filter(tkg: dict) -> dict:
    """Map (s, r_aug, t) -> sorted list of all true target entities at exact timestamp t."""
    num_r = int(tkg["num_r"])
    fdict = defaultdict(set)
    for sp in ("train", "valid", "test"):
        for s, r, o, t in tkg[sp]:
            s_i, r_i, o_i, t_i = int(s), int(r), int(o), int(t)
            fdict[(s_i, r_i, t_i)].add(o_i)
            fdict[(o_i, r_i + num_r, t_i)].add(s_i)
    return {k: sorted(v) for k, v in fdict.items()}


def expand_bidirectional_queries(quads: np.ndarray, num_r: int) -> np.ndarray:
    """Expand (s, r, o, t) into bidirectional (q_subj, q_rel_aug, q_target, t)."""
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
    history_cutoff_t: int = -1,
    exclude_test_history: bool = False,
    target_splits=("train", "valid", "test"),
    max_hop1_expand: int = 48,
) -> dict:
    """
    Strictly causal (t' < t_q) single-pass chronological extractor with (s, r_aug, t) deduplication.
    When history_cutoff_t >= 0 or exclude_test_history=True, edges after cutoff / from test split
    are NEVER written into causal history (strict Frozen Multi-Step protocol).
    """
    t0 = time.time()
    num_e = int(tkg["num_e"])
    num_r = int(tkg["num_r"])
    num_r_total = int(tkg["num_r_total"])
    pad_rel = num_r_total
    num_t = int(tkg["num_t"])
    g0, g1, g2 = [float(x) for x in pair_gammas]
    ag0, ag1, ag2 = [float(x) for x in act_gammas]

    target_splits = tuple(target_splits)
    bi_queries = {sp: expand_bidirectional_queries(tkg[sp], num_r) for sp in target_splits}

    # Group target query indices by timestamp -> (s, r_aug) -> list[(sp_id, qi)]
    q_by_t = defaultdict(lambda: defaultdict(list))
    for sp_id, sp in enumerate(target_splits):
        arr = bi_queries[sp]
        for qi in range(len(arr)):
            q_by_t[int(arr[qi, 3])][(int(arr[qi, 0]), int(arr[qi, 1]))].append((sp_id, qi))

    # Group history edges by timestamp for WRITE step (strictly respecting cutoff & exclude_test_history)
    hist_splits = ("train", "valid") if exclude_test_history else ("train", "valid", "test")
    edges_by_t = defaultdict(list)
    for sp in hist_splits:
        for s, r, o, t in tkg[sp]:
            t_i = int(t)
            if history_cutoff_t >= 0 and t_i > history_cutoff_t:
                continue
            edges_by_t[t_i].append((int(s), int(r), int(o)))

    out = {"bi_queries": bi_queries}
    ent_act = np.zeros((num_t, num_e, 4), dtype=np.float16)
    out_cids = [np.full((len(bi_queries[sp]), max_cands), -1, dtype=np.int32) for sp in target_splits]
    out_pfeats = [np.zeros((len(bi_queries[sp]), max_cands, 16), dtype=np.float16) for sp in target_splits]
    out_lrel = [np.full((len(bi_queries[sp]), max_cands), pad_rel, dtype=np.int16) for sp in target_splits]
    out_2rels = [np.full((len(bi_queries[sp]), max_cands, 2), pad_rel, dtype=np.int16) for sp in target_splits]
    out_2feats = [np.zeros((len(bi_queries[sp]), max_cands, 3), dtype=np.float16) for sp in target_splits]
    out_qevid = [np.zeros((len(bi_queries[sp]), 10), dtype=np.float16) for sp in target_splits]

    act_d0 = np.zeros(num_e, dtype=np.float32)
    act_d1 = np.zeros(num_e, dtype=np.float32)
    act_d2 = np.zeros(num_e, dtype=np.float32)
    act_last_t = np.full(num_e, -1, dtype=np.int32)

    subj_nbrs = [dict() for _ in range(num_e)]
    sr_hist = defaultdict(dict)
    snap_adj = {}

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

        q_groups = q_by_t.get(t)
        if q_groups:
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
                res = {}
                hop1_groups = local_1hop_by_u.get(u)
                if hop1_groups:
                    n_w_exp = 0
                    for dt1, elist1 in hop1_groups:
                        w_dt1 = 1.0 / (1.0 + dt1)
                        for r1, w in elist1:
                            if w == u:
                                continue
                            hop2_groups = local_1hop_by_u.get(w)
                            if not hop2_groups:
                                continue
                            n_w_exp += 1
                            if n_w_exp > max_hop1_expand:
                                break
                            r1_inv = (r1 + num_r) if r1 < num_r else (r1 - num_r)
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
                        if n_w_exp > max_hop1_expand:
                            break
                local_2hop_cache[u] = res
                return res

            # Cache subject-level any_d total_any_slow & base score per subject at timestamp t
            subj_any_cache = {}
            for (s, r_aug), occ_list in q_groups.items():
                r_inv = (r_aug + num_r) if r_aug < num_r else (r_aug - num_r)
                same_d = sr_hist.get((s, r_aug))
                recip_d = sr_hist.get((s, r_inv))
                any_d = subj_nbrs[s]
                hop2_d = get_2hop_targets(s)

                any_info = subj_any_cache.get(s)
                if any_info is None:
                    base_sc = {}
                    tot_any_slow = 0.0
                    if any_d:
                        for o_c, st in any_d.items():
                            dt = t - st[3]
                            a2 = st[2] * pow_g2[dt]
                            tot_any_slow += a2
                            a0 = st[0] * pow_g0[dt]
                            a1 = st[1] * pow_g1[dt]
                            base_sc[o_c] = a0 + a1 + 0.3 * a2 + 0.5 / (1.0 + dt)
                    if hop2_d:
                        for o_c, hst in hop2_d.items():
                            base_sc[o_c] = base_sc.get(o_c, 0.0) + 0.6 * hst[0] * math.log1p(hst[5])
                    any_info = (base_sc, tot_any_slow)
                    subj_any_cache[s] = any_info

                base_sc, total_any_slow = any_info
                cand_scores = dict(base_sc)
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

                qev = np.array([
                    1.0 if n_same > 0 else 0.0,
                    math.log1p(n_same),
                    max_same_share,
                    1.0 if n_recip > 0 else 0.0,
                    1.0 if n_any > 0 else 0.0,
                    math.log1p(n_any),
                    1.0 if n_2hop > 0 else 0.0,
                    math.log1p(n_2hop),
                    float(ent_act[t, s, 2]),
                    float(ent_act[t, s, 3]),
                ], dtype=np.float16)

                sp0, qi0 = occ_list[0]
                out_qevid[sp0][qi0] = qev

                if cand_scores:
                    if len(cand_scores) > max_cands:
                        top_cands = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_cands]
                    else:
                        top_cands = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))

                    inv_same_tot = 1.0 / (total_same_slow + 1e-8)
                    inv_any_tot = 1.0 / (total_any_slow + 1e-8)
                    cids_row = out_cids[sp0][qi0]
                    pf_row = out_pfeats[sp0][qi0]
                    lr_row = out_lrel[sp0][qi0]
                    r2_row = out_2rels[sp0][qi0]
                    f2_row = out_2feats[sp0][qi0]
                    for ci, (o_c, _) in enumerate(top_cands):
                        cids_row[ci] = o_c
                        pf = pf_row[ci]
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
                            lr_row[ci] = st[5]
                        if o_c in hop2_d:
                            hst = hop2_d[o_c]
                            r2_row[ci, 0] = hst[1]
                            r2_row[ci, 1] = hst[2]
                            f2_row[ci, 0] = 1.0 / (1.0 + hst[3])
                            f2_row[ci, 1] = 1.0 / (1.0 + hst[4])
                            f2_row[ci, 2] = math.log1p(hst[5])

                # Copy computed features to any duplicate (s, r_aug, t) occurrences
                if len(occ_list) > 1:
                    for sp_k, qi_k in occ_list[1:]:
                        out_qevid[sp_k][qi_k] = out_qevid[sp0][qi0]
                        if cand_scores:
                            out_cids[sp_k][qi_k] = out_cids[sp0][qi0]
                            out_pfeats[sp_k][qi_k] = out_pfeats[sp0][qi0]
                            out_lrel[sp_k][qi_k] = out_lrel[sp0][qi0]
                            out_2rels[sp_k][qi_k] = out_2rels[sp0][qi0]
                            out_2feats[sp_k][qi_k] = out_2feats[sp0][qi0]

        # ==================== STEP 2: WRITE TIMESTAMP t EDGES ====================
        elist = edges_by_t.get(t)
        if elist:
            cur_adj = defaultdict(list)
            for s, r, o in elist:
                r_inv = r + num_r
                cur_adj[s].append((r, o))
                cur_adj[o].append((r_inv, s))

                act_d0[s] += 1.0; act_d1[s] += 1.0; act_d2[s] += 1.0; act_last_t[s] = t
                act_d0[o] += 1.0; act_d1[o] += 1.0; act_d2[o] += 1.0; act_last_t[o] = t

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
            evict_t = t - history_len - 1
            if evict_t in snap_adj:
                del snap_adj[evict_t]

    out["ent_act"] = ent_act
    for sp_id, sp in enumerate(target_splits):
        out[f"{sp}_cids"] = out_cids[sp_id]
        out[f"{sp}_pfeats"] = out_pfeats[sp_id]
        out[f"{sp}_lrel"] = out_lrel[sp_id]
        out[f"{sp}_2rels"] = out_2rels[sp_id]
        out[f"{sp}_2feats"] = out_2feats[sp_id]
        out[f"{sp}_qevid"] = out_qevid[sp_id]
    out["extract_sec"] = time.time() - t0
    return out


class CRMEEntityModel(nn.Module):
    """Unified CRME v3 Dual for Entity Prediction with full component ablation switches."""

    def __init__(
        self,
        num_r_total: int,
        num_e: int,
        num_t: int,
        csr_dict: dict,
        ent_prof: dict,
        ent_act_np: np.ndarray,
        dim: int = 192,
        history_len: int = 3,
        decay_lambda: float = 0.9,
        dropout: float = 0.15,
        use_ent_emb: bool = False,
        use_recur: bool = True,
        use_pair_ctx: bool = True,
        use_2hop: bool = True,
        use_ent_long: bool = True,
        use_router: bool = True,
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
        self.use_recur = bool(use_recur)
        self.use_pair_ctx = bool(use_pair_ctx)
        self.use_2hop = bool(use_2hop)
        self.use_ent_long = bool(use_ent_long)
        self.use_router = bool(use_router)

        self.rel_emb = nn.Embedding(num_r_total + 1, dim, padding_idx=self.pad_rel)
        nn.init.xavier_uniform_(self.rel_emb.weight[:-1])
        with torch.no_grad():
            self.rel_emb.weight[-1].zero_()

        self.shared_encoder = SharedPathEncoder(dim, num_e, num_t, csr_dict, dropout=dropout)
        self.ent_profile_enc = VersionedAllEntityProfileEncoder(dim, ent_prof, dropout=dropout)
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

        self.recur_rel_proj = nn.Linear(dim, 32)
        self.recur_mlp = nn.Sequential(
            nn.Linear(11 + 32, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.recur_gate = nn.Sequential(
            nn.Linear(10 + dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.recur_gate[-1].bias, 0.55)

        self.pair_rel_proj = nn.Linear(dim, 32)
        self.pair_ctx_mlp = nn.Sequential(
            nn.Linear(32 + 32 + 5, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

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

        self.rel_router = nn.Sequential(
            nn.Linear(10 + dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.global_scale = nn.Parameter(torch.tensor(1.0))
        self.pair_scale = nn.Parameter(torch.tensor(1.0))
        self.hop2_scale = nn.Parameter(torch.tensor(1.0))

    def swap_runtime_history(self, csr_dict: dict, ent_prof: dict, ent_act_np: np.ndarray, device: torch.device):
        """Hot-swap non-persistent history buffers (for Frozen Multi-Step evaluation with identical weights)."""
        self.shared_encoder.hh_offsets = torch.from_numpy(csr_dict["hh_offsets"]).long().to(device)
        self.shared_encoder.hh_rels = torch.from_numpy(csr_dict["hh_rels"]).long().to(device)
        self.shared_encoder.hh_weights = torch.from_numpy(csr_dict["hh_weights"]).float().to(device)
        self.shared_encoder.tt_offsets = torch.from_numpy(csr_dict["tt_offsets"]).long().to(device)
        self.shared_encoder.tt_rels = torch.from_numpy(csr_dict["tt_rels"]).long().to(device)
        self.shared_encoder.tt_weights = torch.from_numpy(csr_dict["tt_weights"]).float().to(device)
        self.ent_profile_enc.swap_profiles(ent_prof, device)
        self.ent_act = torch.from_numpy(ent_act_np).float().to(device)

    def encode_all_entities_at_t(self, t_val: int, device: torch.device) -> torch.Tensor:
        all_e = torch.arange(self.num_e, device=device, dtype=torch.long)
        t_vec = torch.full((self.num_e,), int(t_val), device=device, dtype=torch.long)
        w = self.rel_emb.weight
        h_hh, h_tt = self.shared_encoder(w, all_e, all_e, t_vec, self.history_len, self.decay_lambda)
        h_short = 0.5 * (h_hh + h_tt)
        if self.use_ent_long:
            h_h_long, h_t_long, ent_act_2 = self.ent_profile_enc.forward_all_at_t(w, t_val)
            h_long = 0.5 * (h_h_long + h_t_long)
            g_ent = self.ent_role_gate(torch.cat([h_short, h_long, ent_act_2], dim=-1))
            h_role = self.ent_role_norm(h_short + g_ent * h_long)
        else:
            h_role = self.ent_role_norm(h_short)

        if self.use_ent_emb:
            e_id = self.ent_emb.weight
            act_t = self.ent_act[t_val]
            g_id = self.ent_id_gate(torch.cat([h_role, e_id, act_t], dim=-1))
            return self.ent_final_norm(h_role + g_id * e_id)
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

        h_s = H_ent[q_s]
        e_r = self.rel_emb(q_r)
        q_vec = self.query_proj(torch.cat([h_s, e_r, h_s * e_r], dim=-1))
        scale = 1.0 / math.sqrt(self.dim)
        s_global = torch.matmul(q_vec, H_ent.t()) * scale

        act_t = self.ent_act[t_val]
        pop_w = self.pop_rel_proj(e_r)
        s_global = s_global + torch.matmul(pop_w, act_t.t()) + self.pop_bias(act_t).squeeze(-1).unsqueeze(0)

        valid_c = cids >= 0
        safe_cids = cids.clamp(min=0)

        has_rec = (pfeats[:, :, 4] > 0.5) | (pfeats[:, :, 10] > 0.5)
        if self.use_recur:
            er_rec = self.recur_rel_proj(e_r).unsqueeze(1).expand(B, C, -1)
            s_recur_c = self.recur_mlp(torch.cat([pfeats[:, :, :11], er_rec], dim=-1)).squeeze(-1)
            s_recur_c = torch.where(valid_c & has_rec, s_recur_c, torch.zeros_like(s_recur_c))
        else:
            s_recur_c = torch.zeros(B, C, device=device, dtype=s_global.dtype)

        has_pair_c = valid_c & (lrel < self.pad_rel)
        if self.use_pair_ctx:
            er_pair = self.pair_rel_proj(e_r).unsqueeze(1).expand(B, C, -1)
            el_pair = self.pair_rel_proj(self.rel_emb(lrel))
            s_pair_c = self.pair_ctx_mlp(torch.cat([er_pair, el_pair, pfeats[:, :, 11:]], dim=-1)).squeeze(-1)
            s_pair_c = torch.where(has_pair_c, s_pair_c, torch.zeros_like(s_pair_c))
        else:
            s_pair_c = torch.zeros(B, C, device=device, dtype=s_global.dtype)

        has_2h_c = valid_c & (r2_rels[:, :, 0] < self.pad_rel) & (r2_rels[:, :, 1] < self.pad_rel)
        if self.use_2hop:
            er_2h = self.hop2_rel_proj(e_r).unsqueeze(1).expand(B, C, -1)
            e1_2h = self.hop2_rel_proj(self.rel_emb(r2_rels[:, :, 0]))
            e2_2h = self.hop2_rel_proj(self.rel_emb(r2_rels[:, :, 1]))
            h2_in = torch.cat([er_2h, e1_2h, e2_2h, r2_feats], dim=-1)
            c_hat_2h = torch.sigmoid(self.hop2_conf(h2_in)).squeeze(-1)
            s_2h_c = c_hat_2h * self.hop2_score(h2_in).squeeze(-1)
            s_2h_c = torch.where(has_2h_c, s_2h_c, torch.zeros_like(s_2h_c))
        else:
            s_2h_c = torch.zeros(B, C, device=device, dtype=s_global.dtype)

        router_in = torch.cat([q_evid, e_r], dim=-1)
        has_any_pair_q = has_pair_c.any(dim=1) & self.use_pair_ctx
        has_any_2h_q = has_2h_c.any(dim=1) & self.use_2hop
        avail = torch.stack([
            torch.ones(B, dtype=torch.bool, device=device),
            has_any_pair_q,
            has_any_2h_q,
        ], dim=-1)

        if self.use_router:
            r_logits = self.rel_router(router_in).masked_fill(~avail, -1e9)
            w_src = F.softmax(r_logits, dim=-1)
            has_any_rec_q = (has_rec.any(dim=1) & self.use_recur).float()
            gamma_rec = F.softplus(self.recur_gate(router_in)).squeeze(-1) * has_any_rec_q
        else:
            w_src = avail.float() / avail.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            has_any_rec_q = (has_rec.any(dim=1) & self.use_recur).float()
            gamma_rec = has_any_rec_q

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
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite values (NaN or Inf) encountered in raw entity scores")
    s_np = q_s.detach().cpu().numpy()
    r_np = q_r.detach().cpu().numpy()
    t_np = targets.detach().cpu().numpy()
    masked = scores.clone()
    n_cols = masked.shape[1]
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
    max_snap_batch: int = 2048,
    collect_diag: bool = False,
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

    # Regime breakdown & diagnostics
    w_reg_sums = np.zeros((4, 3), dtype=np.float64)
    w_reg_cnts = np.zeros(4, dtype=np.int64)
    g_pos = []
    g_neg_max = 0.0
    cov_same = cov_recip = cov_any = cov_2hop = cov_union = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for t_val in sorted(by_t.keys()):
        idxs_full = np.array(by_t[t_val], dtype=np.int64)
        H_ent = model.encode_all_entities_at_t(t_val, device)
        for st in range(0, len(idxs_full), max_snap_batch):
            idxs = idxs_full[st:st + max_snap_batch]
            q = qs[idxs]
            q_s = torch.from_numpy(q[:, 0]).long().to(device, non_blocking=True)
            q_r = torch.from_numpy(q[:, 1]).long().to(device, non_blocking=True)
            tgt = torch.from_numpy(q[:, 2]).long().to(device, non_blocking=True)
            cids = torch.from_numpy(cids_all[idxs]).long().to(device, non_blocking=True)
            pf = torch.from_numpy(pf_all[idxs]).float().to(device, non_blocking=True)
            lr = torch.from_numpy(lr_all[idxs]).long().to(device, non_blocking=True)
            r2 = torch.from_numpy(r2_all[idxs]).long().to(device, non_blocking=True)
            f2 = torch.from_numpy(f2_all[idxs]).float().to(device, non_blocking=True)
            qe = torch.from_numpy(qe_all[idxs]).float().to(device, non_blocking=True)

            logits, aux = model.forward_snapshot(t_val, q_s, q_r, cids, pf, lr, r2, f2, qe, H_ent=H_ent)
            raw_ranks[idxs] = _compute_ranks(logits, tgt, tie_policy="average").cpu()
            flt_ranks[idxs] = _compute_entity_filtered_ranks(logits, tgt, q_s, q_r, t_val, fdict).cpu()

            if collect_diag:
                hit = (cids == tgt.unsqueeze(1))
                cov_union += int(hit.any(dim=1).sum().item())
                cov_same += int(((pf[:, :, 4] > 0.5) & hit).any(dim=1).sum().item())
                cov_recip += int(((pf[:, :, 10] > 0.5) & hit).any(dim=1).sum().item())
                cov_any += int(((pf[:, :, 14] > 0.0) & hit).any(dim=1).sum().item())
                cov_2hop += int(((r2[:, :, 0] < model.pad_rel) & hit).any(dim=1).sum().item())

                hr = aux["has_rec_q"] > 0.5
                hp = aux["has_pair_q"]
                h2 = aux["has_2h_q"]
                w_np = aux["w_src"].cpu().numpy()
                hr_np = hr.cpu().numpy()
                hp_np = hp.cpu().numpy()
                h2_np = h2.cpu().numpy()
                # 4 regimes: 0=Repeat+Pair, 1=CrossPair_Only, 2=2Hop_Only, 3=Cold_Start
                reg_masks = [
                    hr_np,
                    (~hr_np) & hp_np,
                    (~hr_np) & (~hp_np) & h2_np,
                    (~hr_np) & (~hp_np) & (~h2_np),
                ]
                for ri, rm in enumerate(reg_masks):
                    cnt = int(rm.sum())
                    if cnt > 0:
                        w_reg_sums[ri] += w_np[rm].sum(axis=0)
                        w_reg_cnts[ri] += cnt
                if hr.any():
                    g_pos.append(aux["gamma_rec"][hr].cpu().numpy())
                if (~hr).any():
                    g_neg_max = max(g_neg_max, float(aux["gamma_rec"][~hr].max().item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0

    res = {
        "raw": _rank_summary(raw_ranks),
        "filtered": _rank_summary(flt_ranks),
        "infer_sec": float(infer_sec),
    }
    if collect_diag:
        n_q = max(1, len(qs))
        g_all = np.concatenate(g_pos) if g_pos else np.array([0.0])
        res["causal_coverage"] = {
            "exact_sr": float(cov_same / n_q),
            "recip": float(cov_recip / n_q),
            "any_pair": float(cov_any / n_q),
            "l3_2hop": float(cov_2hop / n_q),
            "union_cand": float(cov_union / n_q),
        }
        res["diagnostics"] = {
            "w_src_regimes": {
                rname: {
                    "n": int(w_reg_cnts[ri]),
                    "weights": (w_reg_sums[ri] / max(1, w_reg_cnts[ri])).tolist(),
                }
                for ri, rname in enumerate(["Repeat+Pair", "CrossPair_Only", "2Hop_Only", "Cold_Start"])
            },
            "gamma_rec": {
                "present_mean": float(g_all.mean()),
                "present_std": float(g_all.std()),
                "present_min": float(g_all.min()),
                "present_max": float(g_all.max()),
                "absent_max": float(g_neg_max),
            },
        }
    if train_seen_entities is not None and len(qs) > 0:
        unseen_s = torch.tensor([int(x) not in train_seen_entities for x in qs[:, 0]], dtype=torch.bool)
        unseen_o = torch.tensor([int(x) not in train_seen_entities for x in qs[:, 2]], dtype=torch.bool)
        res["unseen_target_filtered"] = _rank_summary(flt_ranks[unseen_o])
        res["unseen_subj_filtered"] = _rank_summary(flt_ranks[unseen_s])
        res["unseen_any_filtered"] = _rank_summary(flt_ranks[unseen_s | unseen_o])
        res["unseen_any_raw"] = _rank_summary(raw_ranks[unseen_s | unseen_o])
    return res


def train_single_run(
    ds: str,
    tkg: dict,
    fdict: dict,
    train_seen: set,
    csr: dict,
    cm: dict,
    ef: dict,
    device: torch.device,
    seed: int = 42,
    dim: int = 192,
    epochs: int = 25,
    patience: int = 5,
    lr: float = 3e-3,
    weight_decay: float = 1e-5,
    dropout: float = 0.15,
    label_smoothing: float = 0.05,
    max_snap_batch: int = 2048,
    use_ent_emb: bool = False,
    use_recur: bool = True,
    use_pair_ctx: bool = True,
    use_2hop: bool = True,
    use_ent_long: bool = True,
    use_router: bool = True,
    save_ckpt: str = "",
    tag: str = "inductive",
):
    set_seed(seed)
    model = CRMEEntityModel(
        tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr, cm, ef["ent_act"],
        dim=dim, history_len=3, dropout=dropout,
        use_ent_emb=use_ent_emb, use_recur=use_recur, use_pair_ctx=use_pair_ctx,
        use_2hop=use_2hop, use_ent_long=use_ent_long, use_router=use_router,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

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

    print(f"\n--- [CRME-Entity] {ds} | {tag} | seed={seed} | params={n_params:,} | max_snap_batch={max_snap_batch} ---", flush=True)
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = list(train_ts)
        random.shuffle(order)
        tot_loss, n_steps = 0.0, 0

        for t_val in order:
            idxs_full = tr_idx_by_t[t_val]
            # Shuffle queries within large snapshots
            if len(idxs_full) > max_snap_batch:
                perm = np.random.permutation(len(idxs_full))
                idxs_full = idxs_full[perm]
            for st in range(0, len(idxs_full), max_snap_batch):
                idxs = idxs_full[st:st + max_snap_batch]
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
                loss = F.cross_entropy(logits, tgt, label_smoothing=label_smoothing)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tot_loss += float(loss.item())
                n_steps += 1

        val_res = evaluate_entity_split(model, ef, "valid", fdict, device, max_snap_batch=max_snap_batch)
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
        print(f"  Ep {ep:02d} | loss={tot_loss/max(1,n_steps):.4f} | "
              f"val Flt={val_mrr*100:.2f}% H@1={val_res['filtered']['hits1']*100:.2f}% H@10={val_res['filtered']['hits10']*100:.2f}% | "
              f"{time.time()-ep_t0:.1f}s {star}", flush=True)
        if no_imp >= patience:
            print(f"  Early stop at ep {ep} (best_ep={best_ep}, best_val={best_val*100:.2f}%)", flush=True)
            break

    train_sec = time.time() - t_train0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    model.load_state_dict(best_state)
    if save_ckpt:
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt)

    test_res = evaluate_entity_split(
        model, ef, "test", fdict, device,
        train_seen_entities=train_seen, max_snap_batch=max_snap_batch, collect_diag=True,
    )
    f = test_res["filtered"]
    r = test_res["raw"]
    print(f"  [TEST {ds} {tag} s={seed}] Flt MRR={f['mrr']*100:.2f}% H@1={f['hits1']*100:.2f}% H@3={f['hits3']*100:.2f}% H@10={f['hits10']*100:.2f}% | "
          f"Raw MRR={r['mrr']*100:.2f}% | train={train_sec:.1f}s peakVRAM={peak_mb/1024:.2f}GB", flush=True)

    return model, {
        "profile_version": ENTITY_PROFILE_VERSION,
        "dataset": ds,
        "tag": tag,
        "seed": int(seed),
        "n_params": int(n_params),
        "peak_gpu_mb": peak_mb,
        "best_epoch": int(best_ep),
        "best_val_filtered_mrr": float(best_val),
        "extract_sec": float(ef["extract_sec"]),
        "profile_extract_sec": float(cm["extract_sec"]),
        "train_sec": float(train_sec),
        "test": test_res,
    }


def _agg_3seed(run_list: list) -> dict:
    out = {}
    for mode in ("filtered", "raw"):
        out[mode] = {}
        for m in ("mrr", "hits1", "hits3", "hits10"):
            vals = [x["test"][mode][m] for x in run_list]
            out[mode][m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "per_seed": [float(v) for v in vals],
            }
    return out


def run_self_test():
    """Verify strict end-to-end causality (all-candidate logits invariance under isolated target mutation
    for Single-Step AND Frozen Multi-Step), query dedup parity, sub-batching, and all 7 ablation modes."""
    tkg = {
        "name": "SYNTH_ES", "num_e": 10, "num_r": 3, "num_r_total": 6, "pad_rel": 6, "num_t": 6,
        "train": np.array([
            [0, 0, 1, 0], [0, 0, 2, 0], [1, 1, 2, 0], [5, 2, 6, 0],
            [0, 0, 1, 1], [0, 2, 3, 2], [2, 1, 4, 2], [6, 0, 5, 2],
        ], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 3], [0, 0, 3, 3]], dtype=np.int32),
        # At t=4: entity 4 appears ONLY as target of row 0; entity 5 has train history and does NOT appear at t=4!
        "test": np.array([[0, 0, 4, 4], [1, 1, 2, 4], [0, 0, 1, 5], [7, 1, 8, 5]], dtype=np.int32),
    }
    # 1. Isolated target mutation at t=4: swap unique target 4 -> historical-but-absent-at-t4 entity 5
    tkg_mut = dict(tkg)
    te_mut = tkg["test"].copy()
    te_mut[0, 2] = 5
    tkg_mut["test"] = te_mut

    def _build_all(tk, frozen=False):
        kw_h = dict(history_cutoff_t=3, exclude_test_history=True) if frozen else {}
        csr = build_snapshot_csr(tk, unique_relations=False, max_shared_rels=0, remove_self_loops=True, **kw_h)
        prof = extract_all_entity_causal_profiles(tk, max_ent_rels=4, **kw_h)
        ef = extract_entity_causal_features(
            tk, max_cands=8, history_len=3,
            target_splits=("test",) if frozen else ("train", "valid", "test"), **kw_h,
        )
        return csr, prof, ef

    for frozen in (False, True):
        csr1, prof1, ef1 = _build_all(tkg, frozen=frozen)
        csr2, prof2, ef2 = _build_all(tkg_mut, frozen=frozen)
        dev = torch.device("cpu")
        set_seed(123)
        m1 = CRMEEntityModel(tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr1, prof1, ef1["ent_act"], dim=16, use_ent_long=True).to(dev)
        set_seed(123)
        m2 = CRMEEntityModel(tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr2, prof2, ef2["ent_act"], dim=16, use_ent_long=True).to(dev)
        m1.eval()
        m2.eval()
        with torch.no_grad():
            # Full all-entity embedding table at t=4 MUST be bitwise identical!
            H1_t4 = m1.encode_all_entities_at_t(4, dev)
            H2_t4 = m2.encode_all_entities_at_t(4, dev)
            assert torch.equal(H1_t4, H2_t4), f"LEAK! All-entity table at t=4 changed (frozen={frozen}): max_diff={(H1_t4-H2_t4).abs().max().item()}"

            # Forward query row 0 (mutated target) AND unrelated forward query row 1 at t=4 MUST have bitwise identical logits!
            for row_i in (0, 1):
                q1 = ef1["bi_queries"]["test"][row_i:row_i + 1]
                q2 = ef2["bi_queries"]["test"][row_i:row_i + 1]
                l1, _ = m1.forward_snapshot(
                    4, torch.from_numpy(q1[:, 0]).long(), torch.from_numpy(q1[:, 1]).long(),
                    torch.from_numpy(ef1["test_cids"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef1["test_pfeats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef1["test_lrel"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef1["test_2rels"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef1["test_2feats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef1["test_qevid"][row_i:row_i + 1]).float(),
                    H_ent=H1_t4,
                )
                l2, _ = m2.forward_snapshot(
                    4, torch.from_numpy(q2[:, 0]).long(), torch.from_numpy(q2[:, 1]).long(),
                    torch.from_numpy(ef2["test_cids"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef2["test_pfeats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef2["test_lrel"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef2["test_2rels"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef2["test_2feats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef2["test_qevid"][row_i:row_i + 1]).float(),
                    H_ent=H2_t4,
                )
                assert torch.equal(l1, l2), f"LEAK! Same-t logits changed at row={row_i} (frozen={frozen}): max_diff={(l1-l2).abs().max().item()}"

            # Under Frozen Multi-Step, next-timestamp t=5 MUST also be bitwise identical!
            if frozen:
                H1_t5 = m1.encode_all_entities_at_t(5, dev)
                H2_t5 = m2.encode_all_entities_at_t(5, dev)
                assert torch.equal(H1_t5, H2_t5), f"LEAK! Frozen MS t=5 entity table changed: max_diff={(H1_t5-H2_t5).abs().max().item()}"
                row_i = 2
                q1 = ef1["bi_queries"]["test"][row_i:row_i + 1]
                q2 = ef2["bi_queries"]["test"][row_i:row_i + 1]
                l1, _ = m1.forward_snapshot(
                    5, torch.from_numpy(q1[:, 0]).long(), torch.from_numpy(q1[:, 1]).long(),
                    torch.from_numpy(ef1["test_cids"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef1["test_pfeats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef1["test_lrel"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef1["test_2rels"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef1["test_2feats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef1["test_qevid"][row_i:row_i + 1]).float(),
                    H_ent=H1_t5,
                )
                l2, _ = m2.forward_snapshot(
                    5, torch.from_numpy(q2[:, 0]).long(), torch.from_numpy(q2[:, 1]).long(),
                    torch.from_numpy(ef2["test_cids"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef2["test_pfeats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef2["test_lrel"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef2["test_2rels"][row_i:row_i + 1]).long(),
                    torch.from_numpy(ef2["test_2feats"][row_i:row_i + 1]).float(),
                    torch.from_numpy(ef2["test_qevid"][row_i:row_i + 1]).float(),
                    H_ent=H2_t5,
                )
                assert torch.equal(l1, l2), f"LEAK! Frozen MS t=5 logits changed: max_diff={(l1-l2).abs().max().item()}"

    # 2. All 7 ablation modes + hot-swap multi-step + sub-batching
    csr_ss, prof_ss, ef_ss = _build_all(tkg, frozen=False)
    csr_ms, prof_ms, ef_ms1 = _build_all(tkg, frozen=True)
    fdict = build_entity_time_filter(tkg)
    for kw in [
        dict(use_ent_emb=False),
        dict(use_ent_emb=True),
        dict(use_recur=False),
        dict(use_pair_ctx=False),
        dict(use_2hop=False),
        dict(use_ent_long=False),
        dict(use_router=False),
    ]:
        m, res = train_single_run(
            "SYNTH_ES", tkg, fdict, {0, 1, 2, 3, 4, 5, 6}, csr_ss, prof_ss, ef_ss,
            torch.device("cpu"), seed=42, dim=16, epochs=2, patience=2, max_snap_batch=2, **kw,
        )
        assert math.isfinite(res["test"]["filtered"]["mrr"])
        m.swap_runtime_history(csr_ms, prof_ms, ef_ms1["ent_act"], torch.device("cpu"))
        ms_res = evaluate_entity_split(m, ef_ms1, "test", fdict, torch.device("cpu"), max_snap_batch=2, collect_diag=True)
        assert math.isfinite(ms_res["filtered"]["mrr"])
    print("[PASS] CRME-Entity Suite self-test (bitwise all-candidate target-mutation invariance SS+MS, sub-batching, all 7 modes)!")


def main():
    p = argparse.ArgumentParser(description="Complete 5-Benchmark CRME-Entity Prediction Suite")
    p.add_argument("--self_test", action="store_true")
    p.add_argument("--datasets", type=str, default="ICEWS14,YAGO,WIKI,ICEWS18,GDELT")
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--skip_ablations", action="store_true")
    p.add_argument("--out_dir", type=str, default="results/crme_v3/extended/entity_suite")
    p.add_argument("--cache_dir", type=str, default="cache")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    os.chdir(REPO_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = REPO_ROOT / "checkpoints/crme_v3/entity_suite"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "entity_suite_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {
        "profile_version": ENTITY_PROFILE_VERSION,
        "benchmarks": {},
        "icews14_ablations": {},
        "env": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        },
    }
    summary["profile_version"] = ENTITY_PROFILE_VERSION

    ds_recipes = {
        "ICEWS14": dict(max_cands=64, dim=192, epochs=25, patience=5, lr=3e-3, max_snap_batch=2048, max_hop1_expand=48),
        "YAGO":    dict(max_cands=64, dim=192, epochs=20, patience=5, lr=3e-3, max_snap_batch=2048, max_hop1_expand=48),
        "WIKI":    dict(max_cands=64, dim=192, epochs=15, patience=4, lr=3e-3, max_snap_batch=2048, max_hop1_expand=32),
        "ICEWS18": dict(max_cands=64, dim=192, epochs=18, patience=4, lr=3e-3, max_snap_batch=2048, max_hop1_expand=32),
        "GDELT":   dict(max_cands=48, dim=192, epochs=10, patience=3, lr=2e-3, max_snap_batch=2048, max_hop1_expand=24),
    }

    selected = [x.strip().upper() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    for ds in selected:
        dl = ds.lower()
        rc = ds_recipes[ds]
        print(f"\n========================================================================", flush=True)
        print(f"=== ENTITY SUITE DATASET: {ds} | seeds={seeds} | recipe={rc} ===", flush=True)
        print(f"========================================================================", flush=True)

        tkg = load_raw_tkg(ds)
        fdict = build_entity_time_filter(tkg)
        train_seen = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
        cutoff_t = int(tkg["valid"][:, 3].max())

        # Check if all needed jobs for this dataset already exist
        need_any = False
        for sd in seeds:
            if not (args.skip_existing and (out_dir / f"{dl}_inductive_s{sd}.json").is_file()):
                need_any = True
        if not (args.skip_existing and (out_dir / f"{dl}_multistep_s42.json").is_file()):
            need_any = True
        if ds == "ICEWS14" and not args.skip_ablations:
            for ab_name in ("no_recur", "no_pair_ctx", "no_2hop", "no_ent_long", "plain_sum", "hybrid_ent_emb"):
                if not (args.skip_existing and (out_dir / f"icews14_abl_{ab_name}.json").is_file()):
                    need_any = True

        if not need_any and ds in summary["benchmarks"]:
            print(f"[skip] {ds}: all seeds, multi-step, and ablations already present!", flush=True)
            continue

        csr_ss = build_snapshot_csr(tkg, unique_relations=False, max_shared_rels=0, remove_self_loops=True)
        cm_ss = extract_all_entity_causal_profiles(
            tkg, max_ent_rels=16, ent_gammas=(0.95, 0.995),
        )
        print(f"Extracted {ds} versioned all-entity causal profiles ({cm_ss['n_vers']:,} versions) in {cm_ss['extract_sec']:.1f}s", flush=True)
        print(f"Extracting single-step entity causal features for {ds}...", flush=True)
        ef_ss = extract_entity_causal_features(
            tkg, max_cands=rc["max_cands"], history_len=3, max_hop1_expand=rc["max_hop1_expand"],
        )
        print(f"Extracted {ds} single-step entity features in {ef_ss['extract_sec']:.1f}s "
              f"(bi_train={len(ef_ss['bi_queries']['train']):,}, bi_test={len(ef_ss['bi_queries']['test']):,})", flush=True)

        seed_results = []
        model_s42 = None
        for sd in seeds:
            jpath = out_dir / f"{dl}_inductive_s{sd}.json"
            cpath = ckpt_dir / f"{dl}_inductive_s{sd}.pt"
            if args.skip_existing and jpath.is_file() and (sd != 42 or cpath.is_file()):
                res = json.loads(jpath.read_text(encoding="utf-8"))
                print(f"[skip] loaded {jpath.name} (Flt MRR={res['test']['filtered']['mrr']*100:.2f}%)", flush=True)
                seed_results.append(res)
                continue
            model, res = train_single_run(
                ds, tkg, fdict, train_seen, csr_ss, cm_ss, ef_ss, device,
                seed=sd, dim=rc["dim"], epochs=rc["epochs"], patience=rc["patience"],
                lr=rc["lr"], max_snap_batch=rc["max_snap_batch"],
                save_ckpt=str(cpath) if sd == 42 else "", tag="inductive",
            )
            _atomic_json_dump(res, jpath)
            seed_results.append(res)
            if sd == 42:
                model_s42 = model
            else:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Frozen Multi-Step Evaluation on seed=42 checkpoint (strictly zero test history feedback!)
        ms_jpath = out_dir / f"{dl}_multistep_s42.json"
        if args.skip_existing and ms_jpath.is_file():
            ms_res = json.loads(ms_jpath.read_text(encoding="utf-8"))
            print(f"[skip] loaded {ms_jpath.name} (MS Flt MRR={ms_res['filtered']['mrr']*100:.2f}%)", flush=True)
        else:
            if model_s42 is None:
                model_s42 = CRMEEntityModel(
                    tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr_ss, cm_ss, ef_ss["ent_act"],
                    dim=rc["dim"], history_len=3,
                ).to(device)
                model_s42.load_state_dict(torch.load(ckpt_dir / f"{dl}_inductive_s42.pt", map_location=device, weights_only=True))
            csr_ms = build_snapshot_csr(
                tkg, unique_relations=False, max_shared_rels=0, remove_self_loops=True,
                history_cutoff_t=cutoff_t, exclude_test_history=True,
            )
            cm_ms = extract_all_entity_causal_profiles(
                tkg, max_ent_rels=16, ent_gammas=(0.95, 0.995),
                history_cutoff_t=cutoff_t, exclude_test_history=True,
            )
            ef_ms = extract_entity_causal_features(
                tkg, max_cands=rc["max_cands"], history_len=3,
                history_cutoff_t=cutoff_t, exclude_test_history=True,
                target_splits=("test",), max_hop1_expand=rc["max_hop1_expand"],
            )
            model_s42.swap_runtime_history(csr_ms, cm_ms, ef_ms["ent_act"], device)
            ms_res = evaluate_entity_split(
                model_s42, ef_ms, "test", fdict, device,
                train_seen_entities=train_seen, max_snap_batch=rc["max_snap_batch"], collect_diag=True,
            )
            ms_res["profile_version"] = ENTITY_PROFILE_VERSION
            ms_res["cutoff_t"] = cutoff_t
            _atomic_json_dump(ms_res, ms_jpath)
            print(f"  [FROZEN MS {ds} s=42] Flt MRR={ms_res['filtered']['mrr']*100:.2f}% "
                  f"H@1={ms_res['filtered']['hits1']*100:.2f}% H@10={ms_res['filtered']['hits10']*100:.2f}% | "
                  f"Raw MRR={ms_res['raw']['mrr']*100:.2f}%", flush=True)
            del ef_ms, csr_ms, cm_ms

        del model_s42
        if device.type == "cuda":
            torch.cuda.empty_cache()

        summary["benchmarks"][ds] = {
            "inductive_3seed": _agg_3seed(seed_results),
            "seed42_single_step": seed_results[0],
            "seed42_frozen_multistep": ms_res,
        }
        _atomic_json_dump(summary, summary_path)

        # ICEWS14 Component Ablations (reusing warm ef_ss in RAM!)
        if ds == "ICEWS14" and not args.skip_ablations:
            abl_specs = [
                ("no_recur", dict(use_recur=False)),
                ("no_pair_ctx", dict(use_pair_ctx=False)),
                ("no_2hop", dict(use_2hop=False)),
                ("no_ent_long", dict(use_ent_long=False)),
                ("plain_sum", dict(use_router=False)),
                ("hybrid_ent_emb", dict(use_ent_emb=True)),
            ]
            summary["icews14_ablations"]["full_inductive"] = seed_results[0]
            for ab_name, kw in abl_specs:
                aj = out_dir / f"icews14_abl_{ab_name}.json"
                if args.skip_existing and aj.is_file():
                    ares = json.loads(aj.read_text(encoding="utf-8"))
                    print(f"[skip] loaded {aj.name} (Flt MRR={ares['test']['filtered']['mrr']*100:.2f}%)", flush=True)
                else:
                    am, ares = train_single_run(
                        ds, tkg, fdict, train_seen, csr_ss, cm_ss, ef_ss, device,
                        seed=42, dim=rc["dim"], epochs=rc["epochs"], patience=rc["patience"],
                        lr=rc["lr"], max_snap_batch=rc["max_snap_batch"], tag=ab_name, **kw,
                    )
                    _atomic_json_dump(ares, aj)
                    del am
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                summary["icews14_ablations"][ab_name] = ares
                _atomic_json_dump(summary, summary_path)

        # Free dataset RAM cleanly before moving to next dataset (critical for GDELT!)
        del ef_ss, csr_ss, cm_ss, fdict, tkg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n================ COMPLETE 5-BENCHMARK CRME-ENTITY SUMMARY ================", flush=True)
    for ds in selected:
        b = summary["benchmarks"][ds]
        f3 = b["inductive_3seed"]["filtered"]
        r3 = b["inductive_3seed"]["raw"]
        ms = b["seed42_frozen_multistep"]["filtered"]
        print(f"  {ds:7s} | 3-seed Flt MRR={f3['mrr']['mean']*100:5.2f}+/-{f3['mrr']['std']*100:.2f}% "
              f"H@1={f3['hits1']['mean']*100:5.2f}% H@3={f3['hits3']['mean']*100:5.2f}% H@10={f3['hits10']['mean']*100:5.2f}% | "
              f"Raw={r3['mrr']['mean']*100:5.2f}% | Frozen MS Flt={ms['mrr']*100:5.2f}%", flush=True)


if __name__ == "__main__":
    main()
