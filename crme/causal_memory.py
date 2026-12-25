import os
import json
import time
import hashlib
import tempfile
from collections import defaultdict
import numpy as np

CAUSAL_CACHE_VERSION = "causal_v1"


def _extractor_source_sha256() -> str:
    """LF-normalized SHA-256 of this module recorded as provenance metadata in new caches."""
    with open(os.path.abspath(__file__), "rb") as source:
        raw = source.read().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _compute_causal_fingerprint(tkg: dict, params: dict) -> str:
    """Hash dataset splits, causal extraction parameters, and CAUSAL_CACHE_VERSION."""
    h = hashlib.sha256()
    meta = {
        "cache_version": CAUSAL_CACHE_VERSION,
        "name": str(tkg["name"]),
        "num_e": int(tkg["num_e"]),
        "num_r": int(tkg["num_r"]),
        "num_t": int(tkg["num_t"]),
        "params": params,
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for sp in ("train", "valid", "test"):
        arr = np.ascontiguousarray(tkg[sp], dtype=np.int32)
        h.update(f"|{sp}:{arr.shape[0]}x{arr.shape[1]}|".encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def compute_adaptive_gammas(num_t: int):
    """
    Horizon-normalized exponential decay factors adapting automatically to dataset time span T:
      - pair_gammas: half-lives at ~1%, 6%, and 35% of T
      - ent_gammas:  half-lives at ~4% and 35% of T
    """
    T = float(max(int(num_t), 10))
    pair_gammas = (
        float(0.5 ** (1.0 / max(1.0, 0.01 * T))),
        float(0.5 ** (1.0 / max(3.0, 0.06 * T))),
        float(0.5 ** (1.0 / max(10.0, 0.35 * T))),
    )
    ent_gammas = (
        float(0.5 ** (1.0 / max(3.0, 0.04 * T))),
        float(0.5 ** (1.0 / max(10.0, 0.35 * T))),
    )
    return pair_gammas, ent_gammas


def _validate_causal_cache(
    res: dict,
    tkg: dict,
    cache_path: str,
    expected_fp: str,
    max_pair_rels: int,
    max_ent_rels: int,
    extract_bridges: bool = False,
    max_bridges: int = 8,
):
    """Strict integrity verification for causal memory cache."""
    ver = str(res["cache_version"].item()) if "cache_version" in res else ""
    fp = str(res["cache_fingerprint"].item()) if "cache_fingerprint" in res else ""
    if ver != CAUSAL_CACHE_VERSION or fp != expected_fp:
        raise ValueError(
            f"Causal cache validation failed for {cache_path}: "
            f"version={ver!r} (expected {CAUSAL_CACHE_VERSION!r}), fp={fp!r} (expected {expected_fp!r})"
        )
    pad_rel = int(tkg["pad_rel"])
    num_slots = int(tkg["num_t"]) * int(tkg["num_e"])

    for sp in ("train", "valid", "test"):
        n_sp = len(tkg[sp])
        specs = [
            (f"{sp}_pair_rels", (n_sp, max_pair_rels), np.int16),
            (f"{sp}_pair_feats", (n_sp, max_pair_rels, 4), np.float16),
            (f"{sp}_pair_summary", (n_sp, 4), np.float16),
        ]
        for k, sh, dt in specs:
            if k not in res:
                raise ValueError(f"Causal cache {cache_path} missing required array {k!r}")
            a = res[k]
            if a.shape != sh or a.dtype != dt:
                raise ValueError(f"Causal cache {k}: got ({a.shape}, {a.dtype}), expected ({sh}, {dt})")
        if n_sp > 0:
            pr = res[f"{sp}_pair_rels"]
            pf = res[f"{sp}_pair_feats"]
            ps = res[f"{sp}_pair_summary"]
            if int(pr.min()) < 0 or int(pr.max()) > pad_rel:
                raise ValueError(f"Causal cache {sp}_pair_rels out of [0, {pad_rel}]")
            if not np.isfinite(pf).all() or not np.isfinite(ps).all():
                raise ValueError(f"Causal cache {sp} has non-finite pair features")
            pad_mask = (pr == pad_rel)
            if pad_mask.any() and np.any(pf[pad_mask] != 0):
                raise ValueError(f"Causal cache {sp}_pair_feats non-zero on padded slots")
        if extract_bridges:
            bspecs = [
                (f"{sp}_bridge_rels", (n_sp, max_bridges, 2), np.int16),
                (f"{sp}_bridge_feats", (n_sp, max_bridges, 3), np.float16),
                (f"{sp}_bridge_summary", (n_sp, 3), np.float16),
            ]
            for k, sh, dt in bspecs:
                if k not in res:
                    raise ValueError(f"Causal cache {cache_path} missing required array {k!r}")
                a = res[k]
                if a.shape != sh or a.dtype != dt:
                    raise ValueError(f"Causal cache {k}: got ({a.shape}, {a.dtype}), expected ({sh}, {dt})")
            if n_sp > 0:
                br = res[f"{sp}_bridge_rels"]
                bf = res[f"{sp}_bridge_feats"]
                bs = res[f"{sp}_bridge_summary"]
                if int(br.min()) < 0 or int(br.max()) > pad_rel:
                    raise ValueError(f"Causal cache {sp}_bridge_rels out of [0, {pad_rel}]")
                if not np.isfinite(bf).all() or not np.isfinite(bs).all():
                    raise ValueError(f"Causal cache {sp} has non-finite bridge features")
                bpad_mask = (br[:, :, 0] == pad_rel) | (br[:, :, 1] == pad_rel)
                if bpad_mask.any() and np.any(bf[bpad_mask] != 0):
                    raise ValueError(f"Causal cache {sp}_bridge_feats non-zero on padded slots")

    for prefix in ("ent_med", "ent_slow"):
        off_k, rel_k, w_k, act_k = f"{prefix}_offsets", f"{prefix}_rels", f"{prefix}_weights", f"{prefix}_activity"
        for k in (off_k, rel_k, w_k, act_k):
            if k not in res:
                raise ValueError(f"Causal cache {cache_path} missing {k!r}")
        off = res[off_k]
        rels = res[rel_k]
        w = res[w_k]
        act = res[act_k]
        if off.shape != (num_slots + 1,) or off.dtype != np.int64:
            raise ValueError(f"Causal cache {off_k}: bad shape/dtype {off.shape}/{off.dtype}")
        if int(off[0]) != 0 or bool(np.any(off[1:] < off[:-1])):
            raise ValueError(f"Causal cache {off_k}: must start at 0 and be monotonically non-decreasing")
        nnz = int(off[-1])
        if nnz < 0:
            raise ValueError(f"Causal cache {off_k}: negative nnz {nnz}")
        if rels.shape != (nnz,) or rels.dtype != np.int32:
            raise ValueError(f"Causal cache {rel_k}: bad shape/dtype {rels.shape}/{rels.dtype}")
        if w.shape != (nnz,) or w.dtype != np.float32:
            raise ValueError(f"Causal cache {w_k}: bad shape/dtype {w.shape}/{w.dtype}")
        if act.shape != (num_slots,) or act.dtype != np.float16:
            raise ValueError(f"Causal cache {act_k}: bad shape/dtype {act.shape}/{act.dtype}")
        if nnz > 0 and (int(rels.min()) < 0 or int(rels.max()) >= pad_rel or not np.isfinite(w).all() or float(w.min()) < 0.0):
            raise ValueError(f"Causal cache {prefix}: invalid rels or negative/non-finite weights")
        if not np.isfinite(act).all() or (len(act) > 0 and float(act.min()) < 0.0):
            raise ValueError(f"Causal cache {act_k}: negative or non-finite activity")


def extract_or_load_causal_memory(
    tkg: dict,
    max_pair_rels: int = 12,
    max_ent_rels: int = 16,
    pair_gammas=(0.85, 0.97, 0.995),
    ent_gammas=(0.95, 0.995),
    cache_dir: str = "cache",
    force_recompute: bool = False,
    cache_only: bool = False,
    cache_path_override: str = "",
    history_cutoff_t: int = -1,
    extract_bridges: bool = False,
    max_bridges: int = 8,
    adaptive_gammas: bool = False,
    exclude_test_history: bool = False,
):
    """
    Strictly causal (t' < t_q) single-pass extraction of:
      1. Multi-scale pairwise causal history per query (e_s, e_o, t_q):
         - Top-K_p augmented relations (forward r from (e_s,r,e_o,t') and inverse r+R from (e_o,r,e_s,t'))
         - Per-relation 4-dim features: [log1p(w_fast), log1p(w_med), log1p(w_slow), 1/(1 + dt_rel)]
         - Pair summary 4-dim features: [has_pair, log1p(total_cnt), 1/(1 + min_dt), log1p(n_distinct_rels)]
      2. Multi-scale causal entity role profiles indexed by slot = t * num_e + e:
         - Medium and Slow normalized top-K_e augmented relation CSR tables + log1p activity
      3. Optional strictly causal (t' < t_q) 2-hop common-neighbor bridges (s --r1--> w --r2--> o)
         when extract_bridges=True (pure relation pairs + recency, zero entity IDs).

    CAUSALITY GUARANTEE:
      At every chronological timestamp t = 0 .. T-1:
        Step 1 (READ ONLY): extract all query pair/bridge features & entity profile slots for timestamp t
                            using ONLY history accumulated from snapshots t' < t (and t' <= history_cutoff_t
                            in multi-step mode). Ground-truth query relation r_q is NEVER read in Step 1.
        Step 2 (WRITE):     ingest snapshot t edges (if history_cutoff_t < 0 or t <= history_cutoff_t).
    """
    if cache_only and force_recompute:
        raise ValueError("Cannot combine cache_only=True with force_recompute=True")
    if int(max_pair_rels) < 1 or int(max_ent_rels) < 1 or int(max_bridges) < 1:
        raise ValueError("max_pair_rels, max_ent_rels, and max_bridges must be >= 1")
    if adaptive_gammas:
        pair_gammas, ent_gammas = compute_adaptive_gammas(int(tkg["num_t"]))
    if len(pair_gammas) != 3 or len(ent_gammas) != 2:
        raise ValueError(f"Expected 3 pair_gammas and 2 ent_gammas, got {pair_gammas!r}, {ent_gammas!r}")

    g_p0, g_p1, g_p2 = (float(pair_gammas[0]), float(pair_gammas[1]), float(pair_gammas[2]))
    g_e0, g_e1 = (float(ent_gammas[0]), float(ent_gammas[1]))
    for gv in (g_p0, g_p1, g_p2, g_e0, g_e1):
        if not np.isfinite(gv) or not (0.0 < gv <= 1.0):
            raise ValueError(f"Decay gammas must be finite in (0, 1], got {gv!r}")

    params = {
        "max_pair_rels": int(max_pair_rels),
        "max_ent_rels": int(max_ent_rels),
        "pair_gammas": [repr(g_p0), repr(g_p1), repr(g_p2)],
        "ent_gammas": [repr(g_e0), repr(g_e1)],
    }
    if history_cutoff_t >= 0:
        params["history_cutoff_t"] = int(history_cutoff_t)
    if exclude_test_history:
        params["exclude_test_history"] = True
    if extract_bridges:
        params["extract_bridges"] = True
        params["max_bridges"] = int(max_bridges)
    expected_fp = _compute_causal_fingerprint(tkg, params)
    fp16 = expected_fp[:16]
    if cache_path_override:
        cache_path = cache_path_override
    else:
        br_tag = f"_KB{max_bridges}" if extract_bridges else ""
        hc_tag = f"_HC{history_cutoff_t}" if history_cutoff_t >= 0 else ""
        nt_tag = "_NOTEST" if exclude_test_history else ""
        cache_path = os.path.join(
            cache_dir,
            f"{tkg['name']}_CAUSALv1_KP{max_pair_rels}_KE{max_ent_rels}{br_tag}{hc_tag}{nt_tag}_{fp16}.npz",
        )

    if cache_only and not os.path.exists(cache_path):
        raise FileNotFoundError(f"Read-only causal cache missing: {cache_path}")

    if os.path.exists(cache_path) and not force_recompute:
        t0 = time.time()
        with np.load(cache_path, allow_pickle=False) as data:
            res = {k: data[k] for k in data.files}
        _validate_causal_cache(
            res, tkg, cache_path, expected_fp, max_pair_rels, max_ent_rels,
            extract_bridges=extract_bridges, max_bridges=max_bridges,
        )
        res["cache_path"] = cache_path
        res["cache_fingerprint"] = expected_fp
        res["loaded_from_cache"] = True
        res["load_time"] = time.time() - t0
        return res

    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()

    num_e = int(tkg["num_e"])
    num_r = int(tkg["num_r"])
    num_r_tot = int(tkg["num_r_total"])
    pad_rel = int(tkg["pad_rel"])
    num_t = int(tkg["num_t"])
    num_slots = num_t * num_e

    # Group all edges by timestamp (for Step 2 chronological ingestion)
    # and group query indices (s, o) by (split, timestamp) (NEVER passing r_gt into Step 1!)
    snap_edges = defaultdict(list)
    queries_by_t = defaultdict(list)  # t -> list of (sp_id, row_idx, s, o)
    split_names = ("train", "valid", "test")
    out_pair_rels = []
    out_pair_feats = []
    out_pair_summary = []
    out_bridge_rels = []
    out_bridge_feats = []
    out_bridge_summary = []

    for sp_id, sp in enumerate(split_names):
        arr = tkg[sp]
        n_sp = len(arr)
        out_pair_rels.append(np.full((n_sp, max_pair_rels), pad_rel, dtype=np.int16))
        out_pair_feats.append(np.zeros((n_sp, max_pair_rels, 4), dtype=np.float16))
        out_pair_summary.append(np.zeros((n_sp, 4), dtype=np.float16))
        if extract_bridges:
            out_bridge_rels.append(np.full((n_sp, max_bridges, 2), pad_rel, dtype=np.int16))
            out_bridge_feats.append(np.zeros((n_sp, max_bridges, 3), dtype=np.float16))
            out_bridge_summary.append(np.zeros((n_sp, 3), dtype=np.float16))
        for idx in range(n_sp):
            s = int(arr[idx, 0])
            r = int(arr[idx, 1])
            o = int(arr[idx, 2])
            t = int(arr[idx, 3])
            if not (exclude_test_history and sp == "test"):
                snap_edges[t].append((s, r, o))
            queries_by_t[t].append((sp_id, idx, s, o))

    # Pairwise lazy-decay state: (u, v) -> [last_t, total_cnt, {rel: [w0, w1, w2, last_r_t]}]
    pair_state = {}
    # Optional neighbor latest-interaction table for strictly causal 2-hop bridges: u -> {v: (rel_aug, last_t)}
    nbr_last = [{} for _ in range(num_e)] if extract_bridges else None

    # Entity lazy-decay dense matrices: (num_e, 2R) float32 (~14.7MB max on GDELT)
    ent_med = np.zeros((num_e, num_r_tot), dtype=np.float32)
    ent_slow = np.zeros((num_e, num_r_tot), dtype=np.float32)
    ent_last_t = np.full(num_e, -1, dtype=np.int32)

    # Accumulate CSR pieces only for active query (entity, t) slots
    med_slot_ids = []
    med_slot_rels = []
    med_slot_weights = []
    med_activity = np.zeros(num_slots, dtype=np.float16)

    slow_slot_ids = []
    slow_slot_rels = []
    slow_slot_weights = []
    slow_activity = np.zeros(num_slots, dtype=np.float16)

    def _decay_entities(ent_ids_arr: np.ndarray, cur_t: int):
        seen_mask = ent_last_t[ent_ids_arr] >= 0
        if not np.any(seen_mask):
            return
        active = ent_ids_arr[seen_mask]
        dts = (cur_t - ent_last_t[active]).astype(np.float32)
        need = dts > 0
        if np.any(need):
            upd = active[need]
            dt_u = dts[need][:, None]
            ent_med[upd] *= np.power(g_e0, dt_u, dtype=np.float32)
            ent_slow[upd] *= np.power(g_e1, dt_u, dtype=np.float32)
            ent_last_t[upd] = cur_t

    def _extract_topk_profile(mat_rows: np.ndarray, ent_ids_arr: np.ndarray, cur_t: int, act_out: np.ndarray,
                              s_ids_acc: list, rels_acc: list, w_acc: list):
        sums = mat_rows.sum(axis=1)
        nz_idx = np.nonzero(sums > 1e-7)[0]
        if len(nz_idx) == 0:
            return
        base_slot = cur_t * num_e
        for li in nz_idx:
            e = int(ent_ids_arr[li])
            slot = base_slot + e
            row = mat_rows[li]
            tot = float(sums[li])
            act_out[slot] = np.float16(min(65000.0, np.log1p(tot)))
            nz_r = np.nonzero(row > 1e-7)[0]
            if len(nz_r) > max_ent_rels:
                vals = row[nz_r]
                order_top = np.lexsort((nz_r, -vals))[:max_ent_rels]
                nz_r = nz_r[order_top]
                nz_r.sort()
            vals = row[nz_r].astype(np.float32)
            vsum = float(vals.sum())
            if vsum > 0.0:
                vals /= vsum
                s_ids_acc.append(np.full(len(nz_r), slot, dtype=np.int64))
                rels_acc.append(nz_r.astype(np.int32))
                w_acc.append(vals)

    # Precompute tiny cache of powers for pairwise lazy decay
    pow0_cache = {}
    pow1_cache = {}
    pow2_cache = {}

    for t in range(num_t):
        # =========================================================================
        # STEP 1 (STRICTLY CAUSAL READ): use ONLY history from t' < t
        # =========================================================================
        q_list = queries_by_t.get(t)
        if q_list:
            # 1a. Multi-scale entity role profiles for all entities queried at timestamp t
            q_ents = np.unique(np.array([x for (_, _, s, o) in q_list for x in (s, o)], dtype=np.int32))
            _decay_entities(q_ents, t)
            _extract_topk_profile(
                ent_med[q_ents], q_ents, t, med_activity, med_slot_ids, med_slot_rels, med_slot_weights
            )
            _extract_topk_profile(
                ent_slow[q_ents], q_ents, t, slow_activity, slow_slot_ids, slow_slot_rels, slow_slot_weights
            )

            # 1b. Multi-scale pairwise causal history for each query (s, o) at timestamp t
            # Cache per-timestamp (s, o) lookup so duplicate (s, o, t) multi-label rows are O(1) and identical!
            pair_cache_t = {}
            for sp_id, row_idx, s, o in q_list:
                key = (s, o)
                if key not in pair_cache_t:
                    st = pair_state.get(key)
                    if st is None:
                        pair_cache_t[key] = None
                    else:
                        last_t, total_cnt, rdict = st
                        dt_pair = t - last_t
                        if dt_pair > 0:
                            p0 = pow0_cache.get(dt_pair)
                            if p0 is None:
                                p0 = g_p0 ** dt_pair
                                p1 = g_p1 ** dt_pair
                                p2 = g_p2 ** dt_pair
                                pow0_cache[dt_pair] = p0
                                pow1_cache[dt_pair] = p1
                                pow2_cache[dt_pair] = p2
                            else:
                                p1 = pow1_cache[dt_pair]
                                p2 = pow2_cache[dt_pair]
                            for rv_entry in rdict.values():
                                rv_entry[0] *= p0
                                rv_entry[1] *= p1
                                rv_entry[2] *= p2
                            st[0] = t
                        # Rank historical relations by combined multi-scale score (tie-break by rel id)
                        items = sorted(
                            rdict.items(),
                            key=lambda kv: (-(kv[1][0] + kv[1][1] + kv[1][2]), kv[0]),
                        )[:max_pair_rels]
                        k_len = len(items)
                        p_r = np.full(max_pair_rels, pad_rel, dtype=np.int16)
                        p_f = np.zeros((max_pair_rels, 4), dtype=np.float16)
                        min_dt_any = 1e9
                        for j, (rel_id, entry) in enumerate(items):
                            dt_r = t - entry[3]
                            if dt_r < min_dt_any:
                                min_dt_any = dt_r
                            p_r[j] = rel_id
                            p_f[j, 0] = np.log1p(entry[0])
                            p_f[j, 1] = np.log1p(entry[1])
                            p_f[j, 2] = np.log1p(entry[2])
                            p_f[j, 3] = 1.0 / (1.0 + float(dt_r))
                        p_sum = np.array([
                            1.0,
                            np.log1p(float(total_cnt)),
                            1.0 / (1.0 + float(min_dt_any)),
                            np.log1p(float(len(rdict))),
                        ], dtype=np.float16)
                        pair_cache_t[key] = (p_r, p_f, p_sum)

                cached_pair = pair_cache_t[key]
                if cached_pair is not None:
                    p_r, p_f, p_sum = cached_pair
                    out_pair_rels[sp_id][row_idx] = p_r
                    out_pair_feats[sp_id][row_idx] = p_f
                    out_pair_summary[sp_id][row_idx] = p_sum

            # 1c. Optional strictly causal (t' < t) 2-hop common-neighbor bridges (s --r1--> w --r2--> o)
            if extract_bridges:
                bridge_cache_t = {}
                for sp_id, row_idx, s, o in q_list:
                    key = (s, o)
                    if key not in bridge_cache_t:
                        d_s = nbr_last[s]
                        d_o = nbr_last[o]
                        if not d_s or not d_o:
                            bridge_cache_t[key] = None
                        else:
                            if len(d_s) <= len(d_o):
                                small_d, other_d, small_is_s = d_s, d_o, True
                            else:
                                small_d, other_d, small_is_s = d_o, d_s, False
                            if len(small_d) > 128:
                                # Deterministic recency cap for hub-hub pairs
                                cand_items = sorted(small_d.items(), key=lambda kv: (-kv[1][1], kv[0]))[:128]
                            else:
                                cand_items = small_d.items()
                            best_by_relpair = {}
                            n_common = 0
                            for w, (r_sm, t_sm) in cand_items:
                                if w == s or w == o:
                                    continue
                                oth = other_d.get(w)
                                if oth is None:
                                    continue
                                n_common += 1
                                r_ot, t_ot = oth
                                if small_is_s:
                                    r1, t1 = r_sm, t_sm
                                    r2_from_o, t2 = r_ot, t_ot
                                else:
                                    r1, t1 = r_ot, t_ot
                                    r2_from_o, t2 = r_sm, t_sm
                                # Flip o -> w relation to w -> o
                                r2 = (r2_from_o + num_r) if r2_from_o < num_r else (r2_from_o - num_r)
                                dt1 = t - t1
                                dt2 = t - t2
                                sc = (1.0 / (1.0 + float(max(dt1, dt2)))) + 0.5 / (1.0 + float(min(dt1, dt2)))
                                rp = (r1, r2)
                                prev = best_by_relpair.get(rp)
                                if prev is None or sc > prev[0]:
                                    best_by_relpair[rp] = (sc, dt1, dt2, abs(t1 - t2))
                            if not best_by_relpair:
                                bridge_cache_t[key] = None
                            else:
                                top_br = sorted(
                                    best_by_relpair.items(),
                                    key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]),
                                )[:max_bridges]
                                b_r = np.full((max_bridges, 2), pad_rel, dtype=np.int16)
                                b_f = np.zeros((max_bridges, 3), dtype=np.float16)
                                for j, ((r1, r2), (sc, dt1, dt2, ddiff)) in enumerate(top_br):
                                    b_r[j, 0] = r1
                                    b_r[j, 1] = r2
                                    b_f[j, 0] = 1.0 / (1.0 + float(dt1))
                                    b_f[j, 1] = 1.0 / (1.0 + float(dt2))
                                    b_f[j, 2] = 1.0 / (1.0 + float(ddiff))
                                b_sum = np.array([
                                    1.0,
                                    np.log1p(float(n_common)),
                                    float(top_br[0][1][0]),
                                ], dtype=np.float16)
                                bridge_cache_t[key] = (b_r, b_f, b_sum)
                    cached_br = bridge_cache_t[key]
                    if cached_br is not None:
                        b_r, b_f, b_sum = cached_br
                        out_bridge_rels[sp_id][row_idx] = b_r
                        out_bridge_feats[sp_id][row_idx] = b_f
                        out_bridge_summary[sp_id][row_idx] = b_sum

        # =========================================================================
        # STEP 2 (STRICTLY AFTER READ): ingest snapshot t edges into history
        # =========================================================================
        e_list = snap_edges.get(t) if (history_cutoff_t < 0 or t <= history_cutoff_t) else None
        if e_list:
            # 2a. Update entity matrices (decay touched entities to t, then increment)
            e_arr = np.array(e_list, dtype=np.int32)
            s_col, r_col, o_col = e_arr[:, 0], e_arr[:, 1], e_arr[:, 2]
            touched_ents = np.unique(np.concatenate([s_col, o_col]))
            _decay_entities(touched_ents, t)
            ent_last_t[touched_ents] = t

            np.add.at(ent_med, (s_col, r_col), 1.0)
            np.add.at(ent_med, (o_col, r_col + num_r), 1.0)
            np.add.at(ent_slow, (s_col, r_col), 1.0)
            np.add.at(ent_slow, (o_col, r_col + num_r), 1.0)

            # 2b. Update pairwise state for both (s, o) with r and (o, s) with r + num_r
            for s, r, o in e_list:
                for u, v, rel_aug in ((s, o, r), (o, s, r + num_r)):
                    key = (u, v)
                    st = pair_state.get(key)
                    if st is None:
                        pair_state[key] = [t, 1, {rel_aug: [1.0, 1.0, 1.0, t]}]
                    else:
                        dt_p = t - st[0]
                        if dt_p > 0:
                            p0 = pow0_cache.get(dt_p)
                            if p0 is None:
                                p0 = g_p0 ** dt_p
                                p1 = g_p1 ** dt_p
                                p2 = g_p2 ** dt_p
                                pow0_cache[dt_p] = p0
                                pow1_cache[dt_p] = p1
                                pow2_cache[dt_p] = p2
                            else:
                                p1 = pow1_cache[dt_p]
                                p2 = pow2_cache[dt_p]
                            for rv_entry in st[2].values():
                                rv_entry[0] *= p0
                                rv_entry[1] *= p1
                                rv_entry[2] *= p2
                            st[0] = t
                        st[1] += 1
                        rdict = st[2]
                        ent = rdict.get(rel_aug)
                        if ent is None:
                            rdict[rel_aug] = [1.0, 1.0, 1.0, t]
                        else:
                            ent[0] += 1.0
                            ent[1] += 1.0
                            ent[2] += 1.0
                            ent[3] = t
                if extract_bridges and s != o:
                    # Deterministic latest-rel update (for same-timestamp multi-edges, keep smallest rel_aug)
                    prev_so = nbr_last[s].get(o)
                    if prev_so is None or t > prev_so[1] or (t == prev_so[1] and r < prev_so[0]):
                        nbr_last[s][o] = (r, t)
                    r_inv = r + num_r
                    prev_os = nbr_last[o].get(s)
                    if prev_os is None or t > prev_os[1] or (t == prev_os[1] and r_inv < prev_os[0]):
                        nbr_last[o][s] = (r_inv, t)

    def _pack_csr(s_ids_acc, rels_acc, w_acc):
        offsets = np.zeros(num_slots + 1, dtype=np.int64)
        if not s_ids_acc:
            return offsets, np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)
        all_slots = np.concatenate(s_ids_acc)
        all_rels = np.concatenate(rels_acc)
        all_w = np.concatenate(w_acc)
        # Slots were appended in ascending t order; sort stably by (slot, rel) for clean CSR
        order = np.lexsort((all_rels, all_slots))
        all_slots = all_slots[order]
        all_rels = all_rels[order]
        all_w = all_w[order]
        counts = np.bincount(all_slots, minlength=num_slots)
        np.cumsum(counts, out=offsets[1:])
        return offsets, all_rels, all_w

    med_off, med_rels, med_w = _pack_csr(med_slot_ids, med_slot_rels, med_slot_weights)
    slow_off, slow_rels, slow_w = _pack_csr(slow_slot_ids, slow_slot_rels, slow_slot_weights)

    extract_time = time.time() - t0
    result = {
        "cache_version": np.array(CAUSAL_CACHE_VERSION),
        "cache_fingerprint": np.array(expected_fp),
        "extractor_source_sha256": np.array(_extractor_source_sha256()),
        "extract_time": np.array([extract_time], dtype=np.float64),
        "ent_med_offsets": med_off,
        "ent_med_rels": med_rels,
        "ent_med_weights": med_w,
        "ent_med_activity": med_activity,
        "ent_slow_offsets": slow_off,
        "ent_slow_rels": slow_rels,
        "ent_slow_weights": slow_w,
        "ent_slow_activity": slow_activity,
    }
    for sp_id, sp in enumerate(split_names):
        result[f"{sp}_pair_rels"] = out_pair_rels[sp_id]
        result[f"{sp}_pair_feats"] = out_pair_feats[sp_id]
        result[f"{sp}_pair_summary"] = out_pair_summary[sp_id]
        if extract_bridges:
            result[f"{sp}_bridge_rels"] = out_bridge_rels[sp_id]
            result[f"{sp}_bridge_feats"] = out_bridge_feats[sp_id]
            result[f"{sp}_bridge_summary"] = out_bridge_summary[sp_id]

    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix=".tmp_causal_", suffix=".npz")
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **result)
        os.replace(tmp_path, cache_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    result["cache_path"] = cache_path
    result["cache_fingerprint"] = expected_fp
    result["loaded_from_cache"] = False
    result["load_time"] = extract_time
    return result


def reverse_pair_batch(pair_rels, pair_feats, pair_summary, num_r: int):
    """
    Flip forward causal pair history (e_s -> e_o) to exact inverse causal pair history (e_o -> e_s)
    by swapping r <-> r + num_r on valid relation entries (leaving pad_rel = 2 * num_r unchanged).
    """
    import torch
    pad_rel = 2 * num_r
    valid = pair_rels < pad_rel
    flipped = torch.where(pair_rels < num_r, pair_rels + num_r, pair_rels - num_r)
    inv_rels = torch.where(valid, flipped, torch.full_like(pair_rels, pad_rel))
    return inv_rels, pair_feats, pair_summary


def reverse_bridge_batch(bridge_rels, bridge_feats, bridge_summary, num_r: int):
    """
    Flip forward 2-hop causal bridges (s --r1--> w --r2--> o) to exact inverse bridges
    (o --inv(r2)--> w --inv(r1)--> s) by reversing hop order and inverting each relation.
    """
    import torch
    pad_rel = 2 * num_r
    r1 = bridge_rels[:, :, 0]
    r2 = bridge_rels[:, :, 1]
    valid = (r1 < pad_rel) & (r2 < pad_rel)
    inv_r1 = torch.where(r1 < num_r, r1 + num_r, r1 - num_r)
    inv_r2 = torch.where(r2 < num_r, r2 + num_r, r2 - num_r)
    out_r0 = torch.where(valid, inv_r2, torch.full_like(r1, pad_rel))
    out_r1 = torch.where(valid, inv_r1, torch.full_like(r2, pad_rel))
    inv_br_rels = torch.stack([out_r0, out_r1], dim=-1)
    inv_br_feats = torch.stack([bridge_feats[:, :, 1], bridge_feats[:, :, 0], bridge_feats[:, :, 2]], dim=-1)
    return inv_br_rels, inv_br_feats, bridge_summary
