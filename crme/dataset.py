import os
import json
import time
import random
import hashlib
import tempfile
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

CACHE_VERSION = "v3"
REPO_ROOT = Path(__file__).resolve().parents[1]


DATASET_DIRS = {
    "YAGO": "data/YAGO",
    "ICEWS14": "data/ICEWS14",
    "ICEWS18": "data/ICEWS18",
    "WIKI": "data/WIKI",
    "GDELT": "data/GDELT_REGCN",
    "GDELT_REGCN": "data/GDELT_REGCN",
    "GDELT_500": "data/GDELT",
}


def _dedup_cross_split_quads(splits: dict, dataset_name: str = ""):
    """
    Detect and remove exact cross-split duplicate (s, r, o, t) quadruples without modifying
    raw dataset files on disk:
      - Remove from valid any quadruple already present in train.
      - Remove from test any quadruple already present in train or valid.
    Returns (cleaned_splits, stats_dict).
    """
    def _row_keys(arr: np.ndarray):
        if len(arr) == 0:
            return []
        a = np.ascontiguousarray(arr, dtype=np.int32)
        return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel().tolist()

    tr = splits["train"]
    va = splits["valid"]
    te = splits["test"]

    seen = set(_row_keys(tr))
    va_removed = 0
    if len(va) > 0:
        va_keys = _row_keys(va)
        keep_va = np.array([k not in seen for k in va_keys], dtype=bool)
        va_removed = int((~keep_va).sum())
        if va_removed > 0:
            va = va[keep_va]
        seen.update(_row_keys(va))

    te_removed = 0
    if len(te) > 0:
        te_keys = _row_keys(te)
        keep_te = np.array([k not in seen for k in te_keys], dtype=bool)
        te_removed = int((~keep_te).sum())
        if te_removed > 0:
            te = te[keep_te]

    if va_removed > 0 or te_removed > 0:
        print(
            f"[load_raw_tkg] {dataset_name}: removed cross-split duplicate quadruples in memory "
            f"(valid_removed={va_removed}, test_removed={te_removed}; raw files unchanged)",
            flush=True,
        )

    cleaned = {"train": tr, "valid": va, "test": te}
    # Final post-condition assertion: zero exact cross-split overlaps
    s_tr = set(_row_keys(tr))
    s_va = set(_row_keys(va))
    s_te = set(_row_keys(te))
    assert not (s_tr & s_va) and not (s_va & s_te) and not (s_tr & s_te), (
        f"Dataset {dataset_name}: cross-split duplicate quadruples remain after deduplication!"
    )
    return cleaned, {"valid_removed": va_removed, "test_removed": te_removed}


def load_raw_tkg(dataset_name: str, dedup_cross_split: bool = True, data_root: str = ""):
    """Load dataset splits with consecutive timestamp indices 0..T-1."""
    if data_root:
        rel_dir = DATASET_DIRS.get(dataset_name, f"data/{dataset_name}")
        sub = rel_dir[len("data/"):] if rel_dir.startswith("data/") else dataset_name
        data_dir = os.path.join(data_root, sub)
    else:
        rel_dir = DATASET_DIRS.get(dataset_name, f"data/{dataset_name}")
        data_dir = rel_dir
        # Keep current-working-directory resolution first for custom layouts, then fall back
        # to the repository root so imports and runners work from any launch directory.
        if not os.path.isdir(data_dir):
            repo_candidate = REPO_ROOT / rel_dir
            if repo_candidate.is_dir():
                data_dir = str(repo_candidate)
    with open(os.path.join(data_dir, "stat.txt")) as f:
        stat = f.read().strip().split()
    if len(stat) < 2:
        raise ValueError(f"Invalid stat.txt in {data_dir}: expected at least 2 integers")
    num_e, num_r = int(stat[0]), int(stat[1])
    if num_e <= 0 or num_r <= 0:
        raise ValueError(f"Invalid num_e={num_e}, num_r={num_r} in {data_dir}")
    if 2 * num_r > 32767:
        raise ValueError(f"pad_rel=2*num_r={2 * num_r} exceeds int16 max (32767)")

    splits = {}
    all_ts = set()
    for sp in ("train", "valid", "test"):
        rows = []
        with open(os.path.join(data_dir, f"{sp}.txt")) as f:
            for line_no, line in enumerate(f, start=1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) < 4:
                    raise ValueError(f"Malformed row in {data_dir}/{sp}.txt:{line_no}: {line!r}")
                s, r, o, t = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                if not (0 <= s < num_e and 0 <= o < num_e and 0 <= r < num_r):
                    raise ValueError(
                        f"Out-of-range ID in {data_dir}/{sp}.txt:{line_no}: "
                        f"(s={s}, r={r}, o={o}) vs num_e={num_e}, num_r={num_r}"
                    )
                rows.append((s, r, o, t))
                all_ts.add(t)
        splits[sp] = rows

    sorted_ts = sorted(all_ts)
    ts_map = {t: i for i, t in enumerate(sorted_ts)}
    for sp in ("train", "valid", "test"):
        if splits[sp]:
            splits[sp] = np.array(
                [(s, r, o, ts_map[t]) for s, r, o, t in splits[sp]], dtype=np.int32
            )
        else:
            splits[sp] = np.empty((0, 4), dtype=np.int32)

    dedup_stats = {"valid_removed": 0, "test_removed": 0}
    if dedup_cross_split:
        splits, dedup_stats = _dedup_cross_split_quads(splits, dataset_name=dataset_name)

    return {
        "name": dataset_name,
        "num_e": num_e,
        "num_r": num_r,            # original relations
        "num_r_total": 2 * num_r,  # forward + inverse
        "pad_rel": 2 * num_r,
        "num_t": len(sorted_ts),
        "train": splits["train"],
        "valid": splits["valid"],
        "test": splits["test"],
        "split_dedup_removed": dedup_stats,
    }


def build_snapshot_csr(
    tkg: dict,
    unique_relations: bool = False,
    max_shared_rels: int = 0,
    remove_self_loops: bool = False,
    history_cutoff_t: int = -1,
    exclude_test_history: bool = False,
):
    """
    Build CSR tables indexed by slot = t * num_e + e for exact GPU EmbeddingBag
    computation of P_hh(e, t) (outgoing rels) and P_tt(e, t) (incoming rels).

    CRME Rule R8 support:
      - unique_relations=True: deduplicate relation types per (entity, timestamp)
      - remove_self_loops=True: filter self-referencing edges (s == o)
      - max_shared_rels > 0: retain at most top-K most frequent relations per slot
      - history_cutoff_t >= 0: restrict snapshot edges to t <= history_cutoff_t (multi-step mode)
      - exclude_test_history=True: exclude test split entirely at source level (strict frozen history)
    """
    num_e = tkg["num_e"]
    num_r = tkg["num_r"]
    num_t = tkg["num_t"]
    num_slots = num_t * num_e

    hist_splits = ("train", "valid") if exclude_test_history else ("train", "valid", "test")
    non_empty = [tkg[sp] for sp in hist_splits if len(tkg[sp]) > 0]
    all_quads = np.concatenate(non_empty, axis=0) if non_empty else np.empty((0, 4), dtype=np.int32)
    if history_cutoff_t >= 0 and len(all_quads) > 0:
        all_quads = all_quads[all_quads[:, 3] <= history_cutoff_t]
    if remove_self_loops and len(all_quads) > 0:
        all_quads = all_quads[all_quads[:, 0] != all_quads[:, 2]]

    s = all_quads[:, 0].astype(np.int64)
    r = all_quads[:, 1].astype(np.int64)
    o = all_quads[:, 2].astype(np.int64)
    t = all_quads[:, 3].astype(np.int64)

    # Augmented edges: (src, rel, dst, t)
    src = np.concatenate([s, o])
    dst = np.concatenate([o, s])
    rel = np.concatenate([r, r + num_r])
    ts = np.concatenate([t, t])

    def _build_one(entity_arr, rel_arr, ts_arr):
        slots = ts_arr * num_e + entity_arr
        num_r_tot = 2 * num_r
        keys = slots * num_r_tot + rel_arr
        uniq_keys, counts = np.unique(keys, return_counts=True)
        u_slots = uniq_keys // num_r_tot
        u_rels = (uniq_keys % num_r_tot).astype(np.int32)

        # CRME Rule R8: cap maximum number of distinct relations per (entity, timestamp) slot
        if max_shared_rels > 0:
            slot_cnts_raw = np.bincount(u_slots, minlength=num_slots)
            if slot_cnts_raw.max() > max_shared_rels:
                # Sort within each slot by count descending, keep top max_shared_rels
                order = np.lexsort((-counts, u_slots))
                u_slots = u_slots[order]
                u_rels = u_rels[order]
                counts = counts[order]
                # Compute rank within each slot cleanly via group start indices
                change = np.empty(len(u_slots), dtype=bool)
                change[0] = True
                change[1:] = u_slots[1:] != u_slots[:-1]
                group_starts = np.nonzero(change)[0]
                idx = np.arange(len(u_slots))
                rank_in_slot = idx - np.repeat(group_starts, np.diff(np.append(group_starts, len(u_slots))))
                keep = rank_in_slot < max_shared_rels
                u_slots = u_slots[keep]
                u_rels = u_rels[keep]
                counts = counts[keep]

        if unique_relations:
            weights = np.ones_like(counts, dtype=np.float32)
        else:
            weights = counts.astype(np.float32)

        slot_counts = np.bincount(u_slots, minlength=num_slots)
        offsets = np.zeros(num_slots + 1, dtype=np.int64)
        np.cumsum(slot_counts, out=offsets[1:])

        slot_weight_sums = np.bincount(u_slots, weights=weights, minlength=num_slots)
        norm_weights = (weights / slot_weight_sums[u_slots]).astype(np.float32)

        return offsets, u_rels, norm_weights

    hh_offsets, hh_rels, hh_weights = _build_one(src, rel, ts)
    tt_offsets, tt_rels, tt_weights = _build_one(dst, rel, ts)

    return {
        "hh_offsets": hh_offsets,
        "hh_rels": hh_rels,
        "hh_weights": hh_weights,
        "tt_offsets": tt_offsets,
        "tt_rels": tt_rels,
        "tt_weights": tt_weights,
    }


def _inv_rel(r: int, num_r: int) -> int:
    return r + num_r if r < num_r else r - num_r


def _extract_chunk_worker(args):
    """
    Worker function that processes a subset of target timestamps t_q.
    Supports both RME (Section 3.3) and CRME (Section 4.2, Rules R1-R10):
      - R1: Local temporal window [t_q - L, t_q - 1]
      - R2: Max hop length max_path_len
      - R3: Strict target-edge / anti-shortcut filtering
      - R4: Forbid adjacent inverse-relation backtracking (r_{k+1} == inv(r_k)) & node ping-pong
      - R5/R6: Per-query H-T path budget with early termination once saturated
      - R9: Retain & mark unreached weak-evidence paths (path_reached = 0) alongside reached H-T paths (1)
      - R10: Unified truncation & padding to fixed tensor shape
    """
    (
        t_list,
        snap_edges_slice,  # dict: t -> list of (s, r, o) original quadruples
        queries_by_t,      # dict: t -> list of (global_idx, s, r_or_neg1, o, per_query_ht_cap)
        num_r,
        history_len,
        max_paths,
        max_weak_paths,
        max_path_len,
        rho,
        num_walks,
        max_neg,
        crme_rules,
        r3_drop_shortcut,
        is_train,
        split_seed_offset,
    ) = args

    pad_rel = 2 * num_r
    total_slots = max_paths + (max_weak_paths if crme_rules else 0)
    total_q = sum(len(queries_by_t[t_q]) for t_q in t_list)

    out_idx = np.empty((total_q,), dtype=np.int32)
    out_pr = np.full((total_q, total_slots, max_path_len), pad_rel, dtype=np.int16)
    out_pd = np.zeros((total_q, total_slots, max_path_len), dtype=np.uint8)
    out_pl = np.zeros((total_q, total_slots), dtype=np.uint8)
    out_reached = np.zeros((total_q, total_slots), dtype=np.uint8)
    out_nf = np.full((total_q, max_neg), pad_rel, dtype=np.int16)
    out_ni = np.full((total_q, max_neg), pad_rel, dtype=np.int16)
    cursor = 0

    for t_q in t_list:
        q_list = queries_by_t[t_q]
        if not q_list:
            continue

        # For training only: collect ALL augmented true relations for each directed (u, v) pair at t_q
        # (including inverse edges from opposite-direction facts (o, u, s, t_q) -> (s, inv(u), o, t_q))
        # so neither forward nor inverse negative sampling ever penalizes a known true relation.
        true_by_pair = defaultdict(set)
        if is_train:
            for _g_idx, _es, _rgt, _eo, _cap in q_list:
                true_by_pair[(_es, _eo)].add(_rgt)
                true_by_pair[(_eo, _es)].add(_rgt + num_r)

        # R1: Build historical graph strictly within local window [t_q - L, t_q - 1]
        out_adj = defaultdict(list)
        out_map = defaultdict(lambda: defaultdict(list))
        in_map = defaultdict(lambda: defaultdict(list))

        for dt in range(1, history_len + 1):
            tt = t_q - dt
            if tt < 0 or tt not in snap_edges_slice:
                continue
            for s, r, o in snap_edges_slice[tt]:
                if crme_rules and s == o:
                    continue
                r_inv = r + num_r
                out_adj[s].append((o, r, dt))
                out_adj[o].append((s, r_inv, dt))
                out_map[s][o].append((r, dt))
                out_map[o][s].append((r_inv, dt))
                in_map[o][s].append((r, dt))
                in_map[s][o].append((r_inv, dt))

        for g_idx, e_s, r_gt, e_o, ht_cap in q_list:
            # Per-query deterministic RNG: completely isolates each query from other queries
            # and makes extraction 100% invariant to num_workers partitioning.
            # For eval (valid/test), seed strictly by (split_seed_offset, e_s, e_o, t_q) so
            # identical multi-label (s, o, t) queries always extract identical candidate paths,
            # independent of row order and ground-truth labels.
            if is_train:
                q_seed = split_seed_offset + g_idx * 1000003
            else:
                h_bytes = hashlib.blake2b(
                    f"{split_seed_offset}:{e_s}:{e_o}:{t_q}".encode("ascii"),
                    digest_size=8,
                ).digest()
                q_seed = int.from_bytes(h_bytes, "little")
            rng = random.Random(q_seed)

            paths = []       # Reached H-T paths: list of [(rel, dt), ...]
            weak_paths = []  # R9: Unreached weak/hard-negative paths
            seen_sigs = set()
            seen_weak_sigs = set()

            # Step 1a: 1-hop H-T paths (most recent dt first)
            if ht_cap > 0 and e_s in out_map and e_o in out_map[e_s]:
                for r1, dt1 in out_map[e_s][e_o]:
                    # R3 optional training anti-shortcut (only if explicitly requested)
                    if crme_rules and r3_drop_shortcut and is_train and r1 == r_gt:
                        continue
                    sig = ((r1, dt1),)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        paths.append([(r1, dt1)])
                        if len(paths) >= ht_cap:
                            break

            # Step 1b: 2-hop H-T paths (meet-in-the-middle: e_s -> mid -> e_o)
            if len(paths) < ht_cap and max_path_len >= 2 and (e_s in out_map) and (e_o in in_map):
                s_nbrs = out_map[e_s]
                o_in = in_map[e_o]
                if len(s_nbrs) <= len(o_in):
                    common = [m for m in s_nbrs if m in o_in and m != e_s and m != e_o]
                else:
                    common = [m for m in o_in if m in s_nbrs and m != e_s and m != e_o]
                if len(common) > ht_cap * 2:
                    common = rng.sample(common, ht_cap * 2)
                for mid in common:
                    r1, dt1 = s_nbrs[mid][0]
                    r2, dt2 = o_in[mid][0]
                    # R4: forbid adjacent inverse-relation backtracking & node ping-pong (e_s -> mid -> e_s)
                    if crme_rules and (r2 == _inv_rel(r1, num_r) or e_o == e_s):
                        continue
                    sig = ((r1, dt1), (r2, dt2))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        paths.append([(r1, dt1), (r2, dt2)])
                        if len(paths) >= ht_cap:
                            break

            # Step 1c: Controlled Random Walk (termination prob rho)
            # Extracts 3..max_path_len H-T paths, and (ONLY during training) R9 weak paths & hard negatives.
            neg_fwd = []
            neg_fwd_set = set(true_by_pair[(e_s, e_o)]) if is_train else set()
            s_edges = out_adj.get(e_s)
            o_in = in_map.get(e_o)
            need_weak = (max_weak_paths if (crme_rules and is_train) else 0)
            need_neg = (max_neg if is_train else 0)

            if s_edges:
                for _ in range(num_walks):
                    # R5/R6: early stop once H-T cap, weak-path quota, and training negative quota are met
                    if len(paths) >= ht_cap and len(weak_paths) >= need_weak and len(neg_fwd) >= need_neg:
                        break
                    cur = e_s
                    prev_node = -1
                    prev_rel = -1
                    cur_path = []
                    reached = False
                    for step in range(max_path_len):  # R2: bounded hop count
                        if step > 0 and rng.random() < rho:
                            break
                        nbrs = out_adj.get(cur)
                        if not nbrs:
                            break
                        # Sample transition; under R4 retry up to 3 times to avoid inverse backtracking
                        nxt, rel_step, dt_step = nbrs[rng.randrange(len(nbrs))]
                        if crme_rules and step > 0:
                            inv_prev = _inv_rel(prev_rel, num_r)
                            if rel_step == inv_prev or nxt == prev_node:
                                found_clean = False
                                for _retry in range(3):
                                    cand_nxt, cand_rel, cand_dt = nbrs[rng.randrange(len(nbrs))]
                                    if cand_rel != inv_prev and cand_nxt != prev_node:
                                        nxt, rel_step, dt_step = cand_nxt, cand_rel, cand_dt
                                        found_clean = True
                                        break
                                if not found_clean:
                                    break

                        cur_path.append((rel_step, dt_step))
                        prev_node = cur
                        prev_rel = rel_step
                        cur = nxt

                        if cur == e_o:
                            reached = True
                            if len(paths) < ht_cap:
                                if not (crme_rules and r3_drop_shortcut and is_train and len(cur_path) == 1 and cur_path[0][0] == r_gt):
                                    sig = tuple(cur_path)
                                    if sig not in seen_sigs:
                                        seen_sigs.add(sig)
                                        paths.append(list(cur_path))
                            break

                        # Guided closure for 3/4-hop paths if cur directly connects to e_o
                        if (
                            len(paths) < ht_cap
                            and o_in is not None
                            and len(cur_path) < max_path_len
                            and cur in o_in
                        ):
                            r_end, dt_end = o_in[cur][0]
                            # R4 check on closing hop: forbid inverse backtracking and node ping-pong
                            if not (crme_rules and (r_end == _inv_rel(prev_rel, num_r) or e_o == prev_node)):
                                full_p = cur_path + [(r_end, dt_end)]
                                sig = tuple(full_p)
                                if sig not in seen_sigs:
                                    seen_sigs.add(sig)
                                    paths.append(full_p)

                    if is_train and not reached and cur_path:
                        # R9: retain unreached trajectory as weak/negative evidence
                        if len(weak_paths) < need_weak:
                            wsig = tuple(cur_path)
                            if wsig not in seen_weak_sigs and wsig not in seen_sigs:
                                seen_weak_sigs.add(wsig)
                                weak_paths.append(list(cur_path))
                        # Hard negative relation for Eq. (20) (excluding ALL augmented true rels of (e_s, e_o, t_q))
                        if len(neg_fwd) < need_neg:
                            cand_r = cur_path[0][0] if rng.random() < 0.7 else cur_path[-1][0]
                            if cand_r not in neg_fwd_set:
                                neg_fwd_set.add(cand_r)
                                neg_fwd.append(cand_r)

            # R9 post-loop cleanup: remove any weak path whose signature was subsequently
            # discovered as a reached H-T path so identical encoded inputs never occupy two BCE slots.
            if weak_paths and seen_sigs:
                weak_paths = [wp for wp in weak_paths if tuple(wp) not in seen_sigs]

            # Negative samples for inverse query (e_o, ?, e_s, t_q) - training only
            neg_inv = []
            if is_train and max_neg > 0:
                neg_inv_set = set(true_by_pair[(e_o, e_s)])
                o_edges = out_adj.get(e_o)
                if o_edges:
                    for _ in range(max_neg * 2):
                        nxt, rel_step, _ = o_edges[rng.randrange(len(o_edges))]
                        if nxt != e_s and rel_step not in neg_inv_set:
                            neg_inv_set.add(rel_step)
                            neg_inv.append(rel_step)
                            if len(neg_inv) >= max_neg:
                                break

            # R10: Pack unified fixed-shape arrays
            # Slots [0 .. len(paths)-1]: reached H-T paths (out_reached = 1)
            # Subsequent slots: R9 weak unreached paths (out_reached = 0)
            out_idx[cursor] = g_idx
            paths.sort(key=len)
            slot_i = 0
            for p in paths[:max_paths]:
                plen = len(p)
                out_pl[cursor, slot_i] = plen
                out_reached[cursor, slot_i] = 1
                for k_i, (rv, dv) in enumerate(p):
                    out_pr[cursor, slot_i, k_i] = rv
                    out_pd[cursor, slot_i, k_i] = dv
                slot_i += 1

            if crme_rules and max_weak_paths > 0:
                for wp in weak_paths[:max_weak_paths]:
                    if slot_i >= total_slots:
                        break
                    plen = len(wp)
                    out_pl[cursor, slot_i] = plen
                    out_reached[cursor, slot_i] = 0
                    for k_i, (rv, dv) in enumerate(wp):
                        out_pr[cursor, slot_i, k_i] = rv
                        out_pd[cursor, slot_i, k_i] = dv
                    slot_i += 1

            for i_n, rv in enumerate(neg_fwd[:max_neg]):
                out_nf[cursor, i_n] = rv
            for i_n, rv in enumerate(neg_inv[:max_neg]):
                out_ni[cursor, i_n] = rv
            cursor += 1

    return out_idx, out_pr, out_pd, out_pl, out_reached, out_nf, out_ni


def _compute_r7_per_query_caps(train_arr: np.ndarray, max_paths: int, rel_path_cap: int):
    """
    Legacy pre-allocation helper for CRME Rule R7 (kept for backwards compatibility).
    Note: extract_or_load_paths uses post-extraction water-filling `_enforce_r7_budget`
    over ALL candidate paths (reached + weak) so zero budget is wasted on 0-path queries
    and sum(reached + weak) <= rel_path_cap strictly holds on the final training tensor.
    """
    n = len(train_arr)
    if rel_path_cap <= 0:
        return np.full(n, max_paths, dtype=np.int32)

    caps = np.zeros(n, dtype=np.int32)
    by_rel = defaultdict(list)
    for idx in range(n):
        by_rel[int(train_arr[idx, 1])].append(idx)

    rng = np.random.default_rng(42)
    for r in sorted(by_rel.keys()):
        idxs = np.array(by_rel[r], dtype=np.int32)
        m = len(idxs)
        if m * max_paths <= rel_path_cap:
            caps[idxs] = max_paths
        elif m <= rel_path_cap:
            base = rel_path_cap // m
            rem = rel_path_cap % m
            caps[idxs] = base
            if rem > 0:
                chosen = rng.choice(idxs, size=rem, replace=False)
                caps[chosen] += 1
        else:
            chosen = rng.choice(idxs, size=rel_path_cap, replace=False)
            caps[chosen] = 1
    return caps


def _enforce_r7_budget(
    train_arr: np.ndarray,
    path_rels: np.ndarray,
    path_dts: np.ndarray,
    path_lens: np.ndarray,
    path_reached: np.ndarray,
    pad_rel: int,
    rel_path_cap: int,
):
    """
    CRME Rule R7: Strict post-extraction water-filling per-relation cumulative budget over
    ALL training candidate paths (reached + weak).
    - Guarantees sum_{q: r_q = r} (n_reached_q + n_weak_q) <= rel_path_cap for every relation r.
    - Distributes budget evenly only across queries that actually have >= 1 extracted path,
      so zero budget is wasted on 0-path queries.
    - Keeps prefix slots 0..k-1 per query, strictly prioritizing reached H-T paths (packed first,
      sorted by ascending hop length) before weak paths.
    - 100% deterministic and invariant to worker partitioning.
    """
    if rel_path_cap <= 0 or len(train_arr) == 0:
        return

    by_rel = defaultdict(list)
    for idx in range(len(train_arr)):
        by_rel[int(train_arr[idx, 1])].append(idx)

    rng = np.random.default_rng(42)
    for r in sorted(by_rel.keys()):
        idxs = np.array(by_rel[r], dtype=np.int32)
        avail = (path_lens[idxs] > 0).sum(axis=1).astype(np.int32)
        total_avail = int(avail.sum())
        if total_avail <= rel_path_cap:
            continue

        keep = np.zeros(len(idxs), dtype=np.int32)
        rem = int(rel_path_cap)
        perm = rng.permutation(len(idxs))
        while rem > 0:
            active = np.nonzero(keep < avail)[0]
            if len(active) == 0:
                break
            if rem >= len(active):
                step = min(int((avail[active] - keep[active]).min()), rem // len(active))
                keep[active] += step
                rem -= step * len(active)
            else:
                active_mask = np.zeros(len(idxs), dtype=bool)
                active_mask[active] = True
                chosen = [p for p in perm if active_mask[p]][:rem]
                keep[chosen] += 1
                rem = 0

        for local_i, q_idx in enumerate(idxs):
            k = int(keep[local_i])
            if k < int(avail[local_i]):
                path_rels[q_idx, k:, :] = pad_rel
                path_dts[q_idx, k:, :] = 0
                path_lens[q_idx, k:] = 0
                path_reached[q_idx, k:] = 0

        final_total = int((path_lens[idxs] > 0).sum())
        assert final_total <= rel_path_cap, (
            f"R7 budget violation for rel {r}: {final_total} > {rel_path_cap}"
        )


def _extractor_source_sha256() -> str:
    """LF-normalized SHA-256 of this module recorded as provenance metadata in new caches."""
    with open(os.path.abspath(__file__), "rb") as source:
        raw = source.read().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _compute_cache_fingerprint(tkg: dict, params: dict) -> str:
    """
    Compute a full SHA-256 fingerprint over dataset metadata, exact split contents & row order,
    canonical extraction parameters, and CACHE_VERSION (OS/line-ending invariant and
    backward-compatible with existing v3 caches).
    """
    h = hashlib.sha256()
    meta = {
        "cache_version": CACHE_VERSION,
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


def _validate_extraction_params(
    history_len: int,
    max_paths: int,
    max_path_len: int,
    rho: float,
    num_walks: int,
    max_neg: int,
    max_weak_paths: int,
    rel_path_cap: int,
):
    """Validate path-extraction hyperparameters against tensor dtype and indexing bounds."""
    if not isinstance(history_len, (int, np.integer)) or not (1 <= int(history_len) <= 255):
        raise ValueError(
            f"history_len must be an integer in [1, 255] (uint8 path_dts bound), got {history_len!r}"
        )
    if not isinstance(max_path_len, (int, np.integer)) or int(max_path_len) < 1 or int(max_path_len) > 255:
        raise ValueError(
            f"max_path_len must be an integer in [1, 255], got {max_path_len!r}"
        )
    if int(max_paths) < 0 or int(max_weak_paths) < 0 or int(max_neg) < 0 or int(num_walks) < 0 or int(rel_path_cap) < 0:
        raise ValueError(
            "max_paths, max_weak_paths, max_neg, num_walks, and rel_path_cap must be >= 0"
        )
    rho_f = float(rho)
    if not np.isfinite(rho_f) or not (0.0 <= rho_f <= 1.0):
        raise ValueError(f"rho must be finite and in [0.0, 1.0], got {rho!r}")


def _validate_loaded_cache(
    res: dict,
    tkg: dict,
    cache_path: str,
    expected_fp: str,
    history_len: int,
    max_paths: int,
    eff_weak: int,
    max_path_len: int,
    max_neg: int,
    crme_rules: bool,
):
    """
    Strictly validate a loaded v3 path cache for metadata, required keys, exact shapes,
    exact dtypes, value ranges, and hop/padding/reached mask consistency.
    Raises ValueError on any missing or malformed array.
    """
    cached_ver = str(res["cache_version"].item()) if "cache_version" in res else ""
    cached_fp = str(res["cache_fingerprint"].item()) if "cache_fingerprint" in res else ""
    if cached_ver != CACHE_VERSION or cached_fp != expected_fp:
        raise ValueError(
            f"Cache validation failed for {cache_path}: "
            f"version={cached_ver!r} (expected {CACHE_VERSION!r}), "
            f"fingerprint={cached_fp!r} (expected {expected_fp!r})"
        )

    if "extract_time" not in res:
        raise ValueError(f"Cache {cache_path} missing required array 'extract_time'")
    et = res["extract_time"]
    if et.shape != (1,) or not np.issubdtype(et.dtype, np.floating) or not np.isfinite(et).all() or float(et[0]) < 0.0:
        raise ValueError(f"Cache {cache_path} has invalid 'extract_time': shape={et.shape}, dtype={et.dtype}, val={et}")

    total_slots = max_paths + eff_weak
    pad_rel = int(tkg["pad_rel"])
    pos = np.arange(max_path_len, dtype=np.uint8).reshape(1, 1, max_path_len)
    chunk_rows = 200000

    for sp in ("train", "valid", "test"):
        n_sp = len(tkg[sp])
        expected_specs = [
            (f"{sp}_path_rels", (n_sp, total_slots, max_path_len), np.int16),
            (f"{sp}_path_dts", (n_sp, total_slots, max_path_len), np.uint8),
            (f"{sp}_path_lens", (n_sp, total_slots), np.uint8),
            (f"{sp}_path_reached", (n_sp, total_slots), np.uint8),
        ]
        for key, exp_shape, exp_dtype in expected_specs:
            if key not in res:
                raise ValueError(f"Cache {cache_path} missing required array {key!r}")
            arr = res[key]
            if arr.shape != exp_shape:
                raise ValueError(
                    f"Cache shape mismatch for {key}: {arr.shape} != {exp_shape}"
                )
            if arr.dtype != exp_dtype:
                raise ValueError(
                    f"Cache dtype mismatch for {key}: {arr.dtype} != {np.dtype(exp_dtype)}"
                )

        if n_sp == 0:
            continue

        pr = res[f"{sp}_path_rels"]
        pd = res[f"{sp}_path_dts"]
        pl = res[f"{sp}_path_lens"]
        rc = res[f"{sp}_path_reached"]

        for start in range(0, n_sp, chunk_rows):
            end = min(n_sp, start + chunk_rows)
            pr_c = pr[start:end]
            pd_c = pd[start:end]
            pl_c = pl[start:end]
            rc_c = rc[start:end]

            if int(pl_c.max()) > max_path_len:
                raise ValueError(
                    f"Cache {cache_path}: {sp}_path_lens exceeds max_path_len={max_path_len} "
                    f"(found max={int(pl_c.max())})"
                )
            if not np.all((rc_c == 0) | (rc_c == 1)):
                raise ValueError(f"Cache {cache_path}: {sp}_path_reached must be binary {{0, 1}}")
            if np.any(rc_c[pl_c == 0] != 0):
                raise ValueError(f"Cache {cache_path}: {sp}_path_reached has reached=1 on empty slot (len==0)")
            if int(rc_c.sum(axis=1).max()) > max_paths:
                raise ValueError(
                    f"Cache {cache_path}: {sp}_path_reached count exceeds max_paths={max_paths}"
                )
            if (not crme_rules) or (sp != "train"):
                if not np.array_equal(rc_c, (pl_c > 0).astype(np.uint8)):
                    raise ValueError(
                        f"Cache {cache_path}: {sp}_path_reached inconsistent with non-empty path_lens"
                    )

            valid_hop = pos < pl_c[:, :, None]
            if np.any(valid_hop):
                pr_v = pr_c[valid_hop]
                pd_v = pd_c[valid_hop]
                if int(pr_v.min()) < 0 or int(pr_v.max()) >= pad_rel:
                    raise ValueError(
                        f"Cache {cache_path}: {sp}_path_rels valid hop out of [0, {pad_rel - 1}]"
                    )
                if int(pd_v.min()) < 1 or int(pd_v.max()) > history_len:
                    raise ValueError(
                        f"Cache {cache_path}: {sp}_path_dts valid hop out of [1, {history_len}]"
                    )
            if np.any(~valid_hop):
                if np.any(pr_c[~valid_hop] != pad_rel):
                    raise ValueError(
                        f"Cache {cache_path}: {sp}_path_rels padding position != pad_rel ({pad_rel})"
                    )
                if np.any(pd_c[~valid_hop] != 0):
                    raise ValueError(
                        f"Cache {cache_path}: {sp}_path_dts padding position != 0"
                    )

    # Required training negative arrays
    n_tr = len(tkg["train"])
    for neg_key in ("train_neg_fwd", "train_neg_inv"):
        if neg_key not in res:
            raise ValueError(f"Cache {cache_path} missing required array {neg_key!r}")
        neg_arr = res[neg_key]
        exp_neg_shape = (n_tr, max_neg)
        if neg_arr.shape != exp_neg_shape:
            raise ValueError(
                f"Cache shape mismatch for {neg_key}: {neg_arr.shape} != {exp_neg_shape}"
            )
        if neg_arr.dtype != np.int16:
            raise ValueError(
                f"Cache dtype mismatch for {neg_key}: {neg_arr.dtype} != int16"
            )
        if n_tr > 0 and max_neg > 0:
            if int(neg_arr.min()) < 0 or int(neg_arr.max()) > pad_rel:
                raise ValueError(
                    f"Cache {cache_path}: {neg_key} values out of [0, {pad_rel}]"
                )


def extract_or_load_paths(
    tkg: dict,
    history_len: int = 3,
    max_paths: int = 8,
    max_path_len: int = 4,
    rho: float = 0.05,
    num_walks: int = 16,
    max_neg: int = 5,
    num_workers: int = 10,
    cache_dir: str = "cache",
    force_recompute: bool = False,
    crme_rules: bool = False,
    max_weak_paths: int = 2,
    rel_path_cap: int = 0,
    r3_drop_shortcut: bool = False,
    cache_only: bool = False,
    cache_path_override: str = "",
    history_cutoff_t: int = -1,
    exclude_test_history: bool = False,
):
    """
    Extract (or load cached) H-T paths (plus R9 weak unreached paths in CRME mode)
    and controlled-random-walk hard negatives for all train/valid/test quadruples.

    If `cache_only=True`, strictly loads and validates an existing cache without
    creating directories or triggering extraction/disk writes (raises FileNotFoundError
    if missing).
    """
    _validate_extraction_params(
        history_len=history_len,
        max_paths=max_paths,
        max_path_len=max_path_len,
        rho=rho,
        num_walks=num_walks,
        max_neg=max_neg,
        max_weak_paths=max_weak_paths,
        rel_path_cap=rel_path_cap,
    )
    if cache_only and force_recompute:
        raise ValueError("Cannot combine cache_only=True with force_recompute=True")

    eff_weak = max_weak_paths if crme_rules else 0
    eff_cap = rel_path_cap if crme_rules else 0
    eff_r3 = bool(r3_drop_shortcut) if crme_rules else False
    total_slots = max_paths + eff_weak

    params = {
        "history_len": int(history_len),
        "max_paths": int(max_paths),
        "max_path_len": int(max_path_len),
        "rho_repr": repr(float(rho)),
        "num_walks": int(num_walks),
        "max_neg": int(max_neg),
        "crme_rules": bool(crme_rules),
        "max_weak_paths": int(eff_weak),
        "rel_path_cap": int(eff_cap),
        "r3_drop_shortcut": bool(eff_r3),
    }
    if history_cutoff_t >= 0:
        params["history_cutoff_t"] = int(history_cutoff_t)
    if exclude_test_history:
        params["exclude_test_history"] = True
    expected_fp = _compute_cache_fingerprint(tkg, params)
    fp16 = expected_fp[:16]
    mode_tag = f"CRME{CACHE_VERSION}" if crme_rules else f"RME{CACHE_VERSION}"
    hc_tag = f"_HC{history_cutoff_t}" if history_cutoff_t >= 0 else ""
    nt_tag = "_NOTEST" if exclude_test_history else ""
    tag = (
        f"{mode_tag}_L{history_len}_M{max_paths}_W{eff_weak}_"
        f"K{max_path_len}_NW{num_walks}_N{max_neg}_RC{eff_cap}_R3{int(eff_r3)}{hc_tag}{nt_tag}_{fp16}"
    )
    if cache_path_override:
        cache_path = cache_path_override
    else:
        cache_path = os.path.join(cache_dir, f"{tkg['name']}_{tag}.npz")

    if cache_only and not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Read-only cache load failed (cache file missing, refusing to extract): {cache_path}"
        )

    if os.path.exists(cache_path) and not force_recompute:
        t0 = time.time()
        with np.load(cache_path, allow_pickle=False) as data:
            res = {k: data[k] for k in data.files}
        _validate_loaded_cache(
            res=res,
            tkg=tkg,
            cache_path=cache_path,
            expected_fp=expected_fp,
            history_len=history_len,
            max_paths=max_paths,
            eff_weak=eff_weak,
            max_path_len=max_path_len,
            max_neg=max_neg,
            crme_rules=crme_rules,
        )
        res["cache_path"] = cache_path
        res["cache_fingerprint"] = expected_fp
        res["loaded_from_cache"] = True
        res["load_time"] = time.time() - t0
        return res

    os.makedirs(cache_dir, exist_ok=True)

    t0 = time.time()
    num_r = tkg["num_r"]
    pad_rel = tkg["pad_rel"]

    snap_edges = defaultdict(list)
    hist_splits = ("train", "valid") if exclude_test_history else ("train", "valid", "test")
    for sp in hist_splits:
        arr = tkg[sp]
        for row in arr:
            rt = int(row[3])
            if history_cutoff_t >= 0 and rt > history_cutoff_t:
                continue
            snap_edges[rt].append((int(row[0]), int(row[1]), int(row[2])))

    result = {}
    split_offsets = {"train": 1000000007, "valid": 2000000011, "test": 3000000019}
    for sp in ("train", "valid", "test"):
        arr = tkg[sp]
        n = len(arr)
        is_train = (sp == "train")
        path_rels = np.full((n, total_slots, max_path_len), pad_rel, dtype=np.int16)
        path_dts = np.zeros((n, total_slots, max_path_len), dtype=np.uint8)
        path_lens = np.zeros((n, total_slots), dtype=np.uint8)
        path_reached = np.zeros((n, total_slots), dtype=np.uint8)
        neg_fwd = np.full((n, max_neg), pad_rel, dtype=np.int16)
        neg_inv = np.full((n, max_neg), pad_rel, dtype=np.int16)

        queries_by_t = defaultdict(list)
        for idx, row in enumerate(arr):
            # Never pass ground-truth relation label r_gt into valid/test path extraction!
            r_label = int(row[1]) if is_train else -1
            queries_by_t[int(row[3])].append((idx, int(row[0]), r_label, int(row[2]), max_paths))

        ts_keys = sorted(queries_by_t.keys())
        n_workers = min(num_workers, max(1, len(ts_keys)))
        buckets = [[] for _ in range(n_workers)]
        loads = [0] * n_workers
        for t_q in sorted(ts_keys, key=lambda x: len(queries_by_t[x]), reverse=True):
            b = int(np.argmin(loads))
            buckets[b].append(t_q)
            loads[b] += len(queries_by_t[t_q])

        tasks = []
        for b_idx, t_chunk in enumerate(buckets):
            if not t_chunk:
                continue
            needed_ts = set()
            q_slice = {}
            for t_q in t_chunk:
                q_slice[t_q] = queries_by_t[t_q]
                for dt in range(1, history_len + 1):
                    if t_q - dt >= 0:
                        needed_ts.add(t_q - dt)
            s_slice = {tt: snap_edges[tt] for tt in needed_ts if tt in snap_edges}
            sp_walks = num_walks if is_train else max(8, num_walks // 2)
            tasks.append((
                t_chunk,
                s_slice,
                q_slice,
                num_r,
                history_len,
                max_paths,
                eff_weak,
                max_path_len,
                rho,
                sp_walks,
                max_neg if is_train else 0,
                crme_rules,
                eff_r3,
                is_train,
                split_offsets[sp],
            ))

        def _store_chunk_output(output):
            out_idx, out_pr, out_pd, out_pl, out_rc, out_nf, out_ni = output
            path_rels[out_idx] = out_pr
            path_dts[out_idx] = out_pd
            path_lens[out_idx] = out_pl
            path_reached[out_idx] = out_rc
            if is_train:
                neg_fwd[out_idx] = out_nf
                neg_inv[out_idx] = out_ni

        if not tasks:
            pass
        elif len(tasks) == 1:
            _store_chunk_output(_extract_chunk_worker(tasks[0]))
        else:
            # Consume worker results in map order and write each chunk immediately. Keeping a
            # list of all outputs duplicates the large split arrays in host RAM, especially GDELT.
            with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
                for output in ex.map(_extract_chunk_worker, tasks):
                    _store_chunk_output(output)

        # R7: Strict hard per-relation budget over ALL training candidate paths (reached + weak)
        if is_train and crme_rules and eff_cap > 0:
            _enforce_r7_budget(arr, path_rels, path_dts, path_lens, path_reached, pad_rel, eff_cap)

        result[f"{sp}_path_rels"] = path_rels
        result[f"{sp}_path_dts"] = path_dts
        result[f"{sp}_path_lens"] = path_lens
        result[f"{sp}_path_reached"] = path_reached
        if is_train:
            result["train_neg_fwd"] = neg_fwd
            result["train_neg_inv"] = neg_inv

    extract_time = time.time() - t0
    result["extract_time"] = np.array([extract_time], dtype=np.float64)
    result["cache_version"] = np.array(CACHE_VERSION)
    result["cache_fingerprint"] = np.array(expected_fp)
    result["extractor_source_sha256"] = np.array(_extractor_source_sha256())

    # Atomic save: write temp file in cache_dir, close, then os.replace
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix=".tmp_cache_", suffix=".npz")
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


def reverse_paths_batch(
    path_rels: torch.Tensor,
    path_dts: torch.Tensor,
    path_lens: torch.Tensor,
    num_r: int,
    path_reached: torch.Tensor = None,
):
    """
    Given forward H-T paths (B, M, K) for (e_s -> e_o), compute the exact inverse H-T paths
    for (e_o -> e_s) on GPU in O(1) vectorized ops.

    If `path_reached` is provided, unreached weak paths (path_reached == 0) are masked out
    (zeroed/padded) rather than reversed, because a forward unreached walk e_s -> ... -> x
    does not start at e_o when reversed.
    """
    B, M, K = path_rels.shape
    pad_rel = 2 * num_r
    device = path_rels.device

    eff_lens = path_lens.long()
    if path_reached is not None:
        eff_lens = torch.where(path_reached > 0, eff_lens, torch.zeros_like(eff_lens))

    pos = torch.arange(K, device=device).view(1, 1, K)
    lens = eff_lens.unsqueeze(-1)
    valid = pos < lens

    rev_idx = torch.where(valid, (lens - 1 - pos).clamp(min=0), pos)
    inv_rels = torch.gather(path_rels.long(), 2, rev_idx)
    inv_dts = torch.gather(path_dts.long(), 2, rev_idx)

    flipped_rels = torch.where(inv_rels < num_r, inv_rels + num_r, inv_rels - num_r)
    inv_rels = torch.where(valid, flipped_rels, torch.full_like(inv_rels, pad_rel))
    inv_dts = torch.where(valid, inv_dts, torch.zeros_like(inv_dts))
    return inv_rels, inv_dts, eff_lens.to(path_lens.dtype)
