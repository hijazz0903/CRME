import json
import os
import time
import numpy as np
import torch

from crme.dataset import load_raw_tkg
from crme.causal_memory import extract_or_load_causal_memory
from crme.evaluate import _compute_ranks, build_time_filter_dict, _compute_filtered_ranks


def eval_scores_detailed(scores_np: np.ndarray, tkg: dict, fdict: dict, batch_size: int = 10000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_all = tkg["test"]
    n = len(q_all)
    raw_ranks, flt_ranks = [], []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        q = q_all[start:end]
        sc = torch.from_numpy(scores_np[start:end]).float().to(device)
        es = torch.from_numpy(q[:, 0]).long().to(device)
        rg = torch.from_numpy(q[:, 1]).long().to(device)
        eo = torch.from_numpy(q[:, 2]).long().to(device)
        tq = torch.from_numpy(q[:, 3]).long().to(device)
        raw_ranks.append(_compute_ranks(sc, rg, tie_policy="average").cpu())
        flt_ranks.append(_compute_filtered_ranks(sc, rg, es, eo, tq, fdict, tie_policy="average").cpu())

    rr = torch.cat(raw_ranks).float()
    fr = torch.cat(flt_ranks).float()

    tr_e = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
    u_any = torch.tensor([(int(s) not in tr_e) or (int(o) not in tr_e) for s, o in zip(q_all[:, 0], q_all[:, 2])])
    u_both = torch.tensor([(int(s) not in tr_e) and (int(o) not in tr_e) for s, o in zip(q_all[:, 0], q_all[:, 2])])

    def _agg(rk):
        if rk.numel() == 0:
            return {"n": 0, "mrr": None, "hits1": None, "hits3": None, "hits10": None}
        return {
            "n": int(rk.numel()),
            "mrr": float((1.0 / rk).mean().item()),
            "hits1": float((rk <= 1).float().mean().item()),
            "hits3": float((rk <= 3).float().mean().item()),
            "hits10": float((rk <= 10).float().mean().item()),
        }

    return {
        "raw": _agg(rr),
        "filtered": _agg(fr),
        "unseen_any_raw": _agg(rr[u_any]),
        "unseen_both_raw": _agg(rr[u_both]),
    }


def score_heuristics(tkg: dict, cm: dict, batch_size: int = 20000):
    """
    Three strictly causal (t' < t_q) non-neural statistical baselines over 2*R candidates:
      1. Global-Freq: training relation frequency log-prior (identical for all queries)
      2. Pair-Recency: strictly causal (t' < t_q) decayed pairwise recurrence + reciprocal symmetry + tiny global tie-breaker
      3. Pair+Entity-Freq: Pair-Recency + causal entity outgoing/incoming multi-scale relation distributions
    """
    q_all = tkg["test"]
    n = len(q_all)
    num_r = int(tkg["num_r"])
    num_r_tot = int(tkg["num_r_total"])
    num_e = int(tkg["num_e"])
    pad_rel = int(tkg["pad_rel"])

    # 1. Global training relation frequency (only train forward relations have positive counts)
    tr_counts = np.bincount(tkg["train"][:, 1], minlength=num_r_tot).astype(np.float32)
    global_prior = np.log1p(tr_counts) / (np.log1p(tr_counts).max() + 1e-8)

    # Pre-allocate compact score arrays
    sc_global = np.broadcast_to(global_prior[None, :], (n, num_r_tot)).copy()
    sc_pair = np.broadcast_to((1e-3 * global_prior)[None, :], (n, num_r_tot)).copy()
    sc_pair_ent = np.broadcast_to((1e-3 * global_prior)[None, :], (n, num_r_tot)).copy()

    # Vectorized pairwise recurrence + reciprocal score
    pr = cm["test_pair_rels"].astype(np.int64)      # (N, Kp)
    pf = cm["test_pair_feats"].astype(np.float32)   # (N, Kp, 4): [log1p(w0), log1p(w1), log1p(w2), 1/(1+dt)]
    # Combine multi-scale decayed counts + recency
    w_dir = 0.5 * pf[:, :, 0] + 0.35 * pf[:, :, 1] + 0.15 * pf[:, :, 2] + 0.5 * pf[:, :, 3]
    w_rcp = 0.25 * w_dir
    valid = pr < pad_rel
    rows, cols = np.nonzero(valid)
    r_idx = pr[rows, cols]
    inv_idx = np.where(r_idx < num_r, r_idx + num_r, r_idx - num_r)
    np.add.at(sc_pair, (rows, r_idx), w_dir[rows, cols])
    np.add.at(sc_pair, (rows, inv_idx), w_rcp[rows, cols])
    sc_pair_ent[:] = sc_pair

    # Add strictly causal entity outgoing (head s -> r) & incoming (tail o -> r+R mapped back to forward r) frequencies
    med_off = cm["ent_med_offsets"]
    med_rels = cm["ent_med_rels"]
    med_w = cm["ent_med_weights"]
    slow_off = cm["ent_slow_offsets"]
    slow_rels = cm["ent_slow_rels"]
    slow_w = cm["ent_slow_weights"]

    s_slots = q_all[:, 3].astype(np.int64) * num_e + q_all[:, 0].astype(np.int64)
    o_slots = q_all[:, 3].astype(np.int64) * num_e + q_all[:, 2].astype(np.int64)

    for off, rels, weights, alpha in ((med_off, med_rels, med_w, 0.35), (slow_off, slow_rels, slow_w, 0.25)):
        # Head outgoing r < num_r -> boosts forward r
        starts = off[s_slots]
        lens = off[s_slots + 1] - starts
        nz = np.nonzero(lens > 0)[0]
        if len(nz) > 0:
            q_rep = np.repeat(nz, lens[nz])
            base = np.repeat(starts[nz], lens[nz])
            intra = np.arange(len(q_rep), dtype=np.int64) - np.repeat(np.cumsum(lens[nz]) - lens[nz], lens[nz])
            r_h = rels[base + intra]
            w_h = weights[base + intra]
            fwd_m = r_h < num_r
            np.add.at(sc_pair_ent, (q_rep[fwd_m], r_h[fwd_m]), alpha * w_h[fwd_m])

        # Tail incoming r_aug >= num_r (stored as r + num_r when o was object) -> boosts forward r = r_aug - num_r
        starts_o = off[o_slots]
        lens_o = off[o_slots + 1] - starts_o
        nz_o = np.nonzero(lens_o > 0)[0]
        if len(nz_o) > 0:
            q_rep = np.repeat(nz_o, lens_o[nz_o])
            base = np.repeat(starts_o[nz_o], lens_o[nz_o])
            intra = np.arange(len(q_rep), dtype=np.int64) - np.repeat(np.cumsum(lens_o[nz_o]) - lens_o[nz_o], lens_o[nz_o])
            r_o = rels[base + intra]
            w_o = weights[base + intra]
            inc_m = r_o >= num_r
            np.add.at(sc_pair_ent, (q_rep[inc_m], r_o[inc_m] - num_r), alpha * w_o[inc_m])

    return {
        "Global-Freq": sc_global,
        "Pair-Recency": sc_pair,
        "Pair+Entity-Freq": sc_pair_ent,
    }


def main():
    out = {"single_step": {}, "multi_step": {}}
    os.makedirs("results/baselines", exist_ok=True)

    for ds in ("ICEWS14", "YAGO", "WIKI", "GDELT"):
        t0 = time.time()
        tkg = load_raw_tkg(ds)
        fdict = build_time_filter_dict(tkg)
        cutoff_t = int(tkg["valid"][:, 3].max())

        # Single-Step Rolling (reuse existing CAUSALv1 cache strictly read-only)
        cm_ss = extract_or_load_causal_memory(tkg, max_pair_rels=12, max_ent_rels=16, cache_dir="cache", cache_only=True)
        sc_ss = score_heuristics(tkg, cm_ss)
        out["single_step"][ds] = {k: eval_scores_detailed(v, tkg, fdict) for k, v in sc_ss.items()}

        # Frozen Multi-Step (train+valid only, exclude_test_history=True)
        cm_ms = extract_or_load_causal_memory(
            tkg, max_pair_rels=12, max_ent_rels=16, cache_dir="cache",
            history_cutoff_t=cutoff_t, exclude_test_history=True,
        )
        sc_ms = score_heuristics(tkg, cm_ms)
        out["multi_step"][ds] = {k: eval_scores_detailed(v, tkg, fdict) for k, v in sc_ms.items()}

        print(f"\n=== HEURISTIC BASELINES: {ds} ({time.time()-t0:.1f}s) ===", flush=True)
        for name in ("Global-Freq", "Pair-Recency", "Pair+Entity-Freq"):
            s_r = out["single_step"][ds][name]["raw"]
            s_f = out["single_step"][ds][name]["filtered"]
            m_r = out["multi_step"][ds][name]["raw"]
            print(
                f"  {name:18s} | SS Raw={s_r['mrr']:.4f} (H@1={s_r['hits1']:.4f}) "
                f"| SS Filt={s_f['mrr']:.4f} | MS Raw={m_r['mrr']:.4f}",
                flush=True,
            )

    out_p = "results/baselines/heuristic_baselines.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
