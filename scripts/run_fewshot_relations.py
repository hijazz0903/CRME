"""Few-shot Relations Benchmark following HEDRA (ICLR 2026) Appendix C.5 / Table 11.

Exact protocol (HEDRA Appendix C.5, p. 18):
  - Datasets: ICEWS14 (R=230 -> 46 few-shot rels) and ICEWS18 (R=256 -> 51 few-shot rels).
  - For each random seed in {42, 43, 44}:
      * Randomly select 20% of relations (R_few).
      * Retain ONLY 20% of training quadruples belonging to R_few; the dropped 80% are removed
        completely BEFORE constructing CSR, path walks, or causal memory (zero leakage!).
      * Train RME (Clean v3) and CRME v3 on the subsampled training set (standard early stopping
        on validation set, same hyperparameters as full benchmarks).
      * Evaluate SOLELY on test quadruples whose ground-truth relation r in R_few.
  - Reports:
      1. Standard Single-Step Rolling C.5 (matching HEDRA Table 11): 2R-way & R-way, Raw & Filtered
      2. Strict Frozen Multi-Step C.5 (zero test history feedback): 2R-way & R-way, Raw & Filtered
      3. Per-seed metrics + 3-seed mean +/- std vs. HEDRA Table 11.
"""
import os
import sys
from pathlib import Path
import json
import time
import random
import tempfile
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crme.dataset import load_raw_tkg, build_snapshot_csr, extract_or_load_paths
from crme.causal_memory import extract_or_load_causal_memory
from crme.model import RME, CRME
from crme.evaluate import _compute_ranks, _compute_filtered_ranks, build_time_filter_dict


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rank_summary(ranks: torch.Tensor) -> dict:
    r = ranks.float()
    return {
        "n": int(r.numel()),
        "mrr": float((1.0 / r).mean().item()) if r.numel() > 0 else 0.0,
        "hits1": float((r <= 1).float().mean().item()) if r.numel() > 0 else 0.0,
        "hits3": float((r <= 3).float().mean().item()) if r.numel() > 0 else 0.0,
        "hits10": float((r <= 10).float().mean().item()) if r.numel() > 0 else 0.0,
    }


def make_fewshot_tkg(tkg_full: dict, seed: int, rel_frac: float = 0.20, keep_frac: float = 0.20):
    """Construct exact HEDRA C.5 few-shot relation split with zero leaked dropped edges."""
    rng = np.random.RandomState(seed)
    num_r = int(tkg_full["num_r"])
    n_few = int(round(num_r * rel_frac))
    few_rels = sorted(rng.choice(num_r, size=n_few, replace=False).tolist())
    few_set = set(few_rels)

    tr = tkg_full["train"]
    keep_mask = np.ones(len(tr), dtype=bool)
    orig_few_train = 0
    kept_few_train = 0

    for r in few_rels:
        idxs = np.nonzero(tr[:, 1] == r)[0]
        cnt = len(idxs)
        if cnt == 0:
            continue
        orig_few_train += cnt
        k = max(1, int(round(cnt * keep_frac)))
        chosen = set(rng.choice(idxs, size=k, replace=False).tolist())
        kept_few_train += len(chosen)
        for i in idxs:
            if int(i) not in chosen:
                keep_mask[i] = False

    tr_sub = tr[keep_mask]
    te = tkg_full["test"]
    test_few_mask = np.isin(te[:, 1], few_rels)

    tkg_few = {
        "name": f"{tkg_full['name']}_FEWSHOT_s{seed}",
        "num_e": tkg_full["num_e"],
        "num_r": tkg_full["num_r"],
        "num_r_total": tkg_full["num_r_total"],
        "pad_rel": tkg_full["pad_rel"],
        "num_t": tkg_full["num_t"],
        "train": tr_sub,
        "valid": tkg_full["valid"],
        "test": tkg_full["test"],
        "split_dedup_removed": tkg_full.get("split_dedup_removed", {"valid_removed": 0, "test_removed": 0}),
    }
    stats = {
        "seed": seed,
        "num_r": num_r,
        "n_few_rels": n_few,
        "few_rels": few_rels,
        "train_total_orig": int(len(tr)),
        "train_total_kept": int(len(tr_sub)),
        "few_train_orig": int(orig_few_train),
        "few_train_kept": int(kept_few_train),
        "few_train_keep_ratio": float(kept_few_train / max(1, orig_few_train)),
        "few_test_queries": int(test_few_mask.sum()),
        "test_total_queries": int(len(te)),
    }
    return tkg_few, test_few_mask, stats


@torch.no_grad()
def eval_subset_metrics(
    model,
    quads: np.ndarray,
    subset_mask: np.ndarray,
    pd: dict,
    cm: dict,
    num_r: int,
    fdict: dict,
    device: torch.device,
    is_crme: bool,
    batch_size: int = 5000,
) -> dict:
    model.eval()
    idxs = np.nonzero(subset_mask)[0]
    q_sub = quads[idxs]
    pr_sub = pd["test_path_rels"][idxs]
    pdt_sub = pd["test_path_dts"][idxs]
    pl_sub = pd["test_path_lens"][idxs]
    rc_sub = pd["test_path_reached"][idxs]
    if is_crme and cm is not None:
        p_r_sub = cm["test_pair_rels"][idxs]
        p_f_sub = cm["test_pair_feats"][idxs]
        p_s_sub = cm["test_pair_summary"][idxs]

    r2_raw, r2_flt, r1_raw, r1_flt = [], [], [], []
    n = len(q_sub)
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        q = q_sub[st:ed]
        es = torch.from_numpy(q[:, 0]).long().to(device)
        rg = torch.from_numpy(q[:, 1]).long().to(device)
        eo = torch.from_numpy(q[:, 2]).long().to(device)
        tq = torch.from_numpy(q[:, 3]).long().to(device)
        pr = torch.from_numpy(pr_sub[st:ed]).long().to(device)
        pdt = torch.from_numpy(pdt_sub[st:ed]).long().to(device)
        pl = torch.from_numpy(pl_sub[st:ed]).long().to(device)
        prc = torch.from_numpy(rc_sub[st:ed]).long().to(device)
        kw = {}
        if is_crme and cm is not None:
            kw["pair_rels"] = torch.from_numpy(p_r_sub[st:ed]).long().to(device)
            kw["pair_feats"] = torch.from_numpy(p_f_sub[st:ed]).float().to(device)
            kw["pair_summary"] = torch.from_numpy(p_s_sub[st:ed]).float().to(device)
        sc = model(es, eo, tq, pr, pdt, pl, path_reached=prc, **kw)
        r2_raw.append(_compute_ranks(sc, rg, tie_policy="average").cpu())
        r2_flt.append(_compute_filtered_ranks(sc, rg, es, eo, tq, fdict, tie_policy="average").cpu())
        sc_r = sc[:, :num_r]
        r1_raw.append(_compute_ranks(sc_r, rg, tie_policy="average").cpu())
        r1_flt.append(_compute_filtered_ranks(sc_r, rg, es, eo, tq, fdict, tie_policy="average").cpu())

    return {
        "2R_raw": _rank_summary(torch.cat(r2_raw)),
        "2R_filtered": _rank_summary(torch.cat(r2_flt)),
        "R_raw": _rank_summary(torch.cat(r1_raw)),
        "R_filtered": _rank_summary(torch.cat(r1_flt)),
    }


def train_and_eval_fewshot_model(
    tkg_few: dict,
    test_few_mask: np.ndarray,
    fdict_few: dict,
    is_crme: bool,
    seed: int,
    epochs: int,
    patience: int,
    num_workers: int,
    cache_dir: str,
    device: torch.device,
    save_ckpt_path: str = "",
) -> dict:
    set_seed(seed)
    num_r = tkg_few["num_r"]
    bs = 5000

    # Single-step CSR, paths, and causal memory built strictly on subsampled train + valid + rolling test
    csr = build_snapshot_csr(tkg_few, unique_relations=False, max_shared_rels=0, remove_self_loops=is_crme)
    pd = extract_or_load_paths(
        tkg_few, history_len=3, max_paths=8, max_path_len=4, rho=0.05, num_walks=16, max_neg=5,
        num_workers=num_workers, cache_dir=cache_dir, crme_rules=is_crme, max_weak_paths=2, rel_path_cap=0,
    )
    cm = None
    if is_crme:
        cm = extract_or_load_causal_memory(
            tkg_few, max_pair_rels=12, max_ent_rels=16, cache_dir=cache_dir,
        )

    total_slots = pd["train_path_lens"].shape[1]
    if is_crme:
        model = CRME(
            tkg_few["num_r_total"], tkg_few["num_e"], tkg_few["num_t"], csr,
            dim=256, history_len=3, decay_lambda=0.9, max_paths=total_slots,
            fusion_mode="gate", dropout=0.1, conf_tau=1.0, conf_lambda=0.1,
            crme_version="v3", causal_mem=cm,
        ).to(device)
    else:
        model = RME(
            tkg_few["num_r_total"], tkg_few["num_e"], tkg_few["num_t"], csr,
            dim=256, history_len=3, decay_lambda=0.9, max_paths=total_slots,
            fusion_mode="gate", ht_agg="len-weight", dropout=0.1,
        ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    tr = tkg_few["train"]
    va = tkg_few["valid"]
    tr_pr, tr_pd, tr_pl, tr_rc, tr_nf = (
        pd["train_path_rels"], pd["train_path_dts"], pd["train_path_lens"],
        pd["train_path_reached"], pd["train_neg_fwd"],
    )
    va_pr, va_pd, va_pl, va_rc = (
        pd["valid_path_rels"], pd["valid_path_dts"], pd["valid_path_lens"], pd["valid_path_reached"],
    )

    best_vmrr, best_ep, best_st, no_imp = -1.0, 0, None, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr))
        for st in range(0, len(tr), bs):
            idx = perm[st:st + bs]
            q = tr[idx]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            pr = torch.from_numpy(tr_pr[idx]).long().to(device)
            pdt = torch.from_numpy(tr_pd[idx]).long().to(device)
            pl = torch.from_numpy(tr_pl[idx]).long().to(device)
            prc = torch.from_numpy(tr_rc[idx]).long().to(device)
            nf = torch.from_numpy(tr_nf[idx]).long().to(device)
            kw = {}
            if is_crme:
                kw["pair_rels"] = torch.from_numpy(cm["train_pair_rels"][idx]).long().to(device)
                kw["pair_feats"] = torch.from_numpy(cm["train_pair_feats"][idx]).float().to(device)
                kw["pair_summary"] = torch.from_numpy(cm["train_pair_summary"][idx]).float().to(device)
            opt.zero_grad(set_to_none=True)
            sc, aux = model(es, eo, tq, pr, pdt, pl, path_reached=prc, return_aux=True, **kw)
            loss = model.compute_loss(sc, rg, nf, neg_weight=1.0, aux=aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        rks = []
        with torch.no_grad():
            for st in range(0, len(va), bs):
                ed = min(len(va), st + bs)
                q = va[st:ed]
                es = torch.from_numpy(q[:, 0]).long().to(device)
                rg = torch.from_numpy(q[:, 1]).long().to(device)
                eo = torch.from_numpy(q[:, 2]).long().to(device)
                tq = torch.from_numpy(q[:, 3]).long().to(device)
                pr = torch.from_numpy(va_pr[st:ed]).long().to(device)
                pdt = torch.from_numpy(va_pd[st:ed]).long().to(device)
                pl = torch.from_numpy(va_pl[st:ed]).long().to(device)
                prc = torch.from_numpy(va_rc[st:ed]).long().to(device)
                kw = {}
                if is_crme:
                    kw["pair_rels"] = torch.from_numpy(cm["valid_pair_rels"][st:ed]).long().to(device)
                    kw["pair_feats"] = torch.from_numpy(cm["valid_pair_feats"][st:ed]).float().to(device)
                    kw["pair_summary"] = torch.from_numpy(cm["valid_pair_summary"][st:ed]).float().to(device)
                sc = model(es, eo, tq, pr, pdt, pl, path_reached=prc, **kw)
                rks.append(_compute_ranks(sc, rg, tie_policy="average").cpu())
        vmrr = float((1.0 / torch.cat(rks)).mean().item())
        if vmrr > best_vmrr + 1e-5:
            best_vmrr, best_ep, no_imp = vmrr, ep, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    train_sec = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    if save_ckpt_path:
        target = Path(save_ckpt_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        try:
            torch.save(best_st, tmp_path)
            os.replace(tmp_path, target)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # 1. Standard single-step rolling evaluation on few-shot test subset (HEDRA C.5)
    ss_res = eval_subset_metrics(
        model, tkg_few["test"], test_few_mask, pd, cm, num_r, fdict_few, device, is_crme=is_crme, batch_size=bs
    )

    # 2. Strict frozen multi-step evaluation (zero test feedback) on few-shot test subset
    cutoff_t = int(tkg_few["valid"][:, 3].max())
    csr_ms = build_snapshot_csr(
        tkg_few, unique_relations=False, max_shared_rels=0, remove_self_loops=is_crme,
        history_cutoff_t=cutoff_t, exclude_test_history=True,
    )
    pd_ms = extract_or_load_paths(
        tkg_few, history_len=3, max_paths=8, max_path_len=4, rho=0.05, num_walks=16, max_neg=5,
        num_workers=num_workers, cache_dir=cache_dir, crme_rules=is_crme, max_weak_paths=2, rel_path_cap=0,
        history_cutoff_t=cutoff_t, exclude_test_history=True,
    )
    cm_ms = None
    if is_crme:
        cm_ms = extract_or_load_causal_memory(
            tkg_few, max_pair_rels=12, max_ent_rels=16, cache_dir=cache_dir,
            history_cutoff_t=cutoff_t, exclude_test_history=True,
        )
        model_ms = CRME(
            tkg_few["num_r_total"], tkg_few["num_e"], tkg_few["num_t"], csr_ms,
            dim=256, history_len=3, decay_lambda=0.9, max_paths=total_slots,
            fusion_mode="gate", dropout=0.1, conf_tau=1.0, conf_lambda=0.1,
            crme_version="v3", causal_mem=cm_ms,
        ).to(device)
    else:
        model_ms = RME(
            tkg_few["num_r_total"], tkg_few["num_e"], tkg_few["num_t"], csr_ms,
            dim=256, history_len=3, decay_lambda=0.9, max_paths=total_slots,
            fusion_mode="gate", ht_agg="len-weight", dropout=0.1,
        ).to(device)
    model_ms.load_state_dict({k: v.to(device) for k, v in best_st.items()}, strict=True)
    ms_res = eval_subset_metrics(
        model_ms, tkg_few["test"], test_few_mask, pd_ms, cm_ms, num_r, fdict_few, device, is_crme=is_crme, batch_size=bs
    )

    tag = "CRME v3" if is_crme else "RME v3 "
    print(f"  [{tag} s={seed}] ep={best_ep:2d} ({train_sec:.1f}s) | "
          f"SS 2R Raw={ss_res['2R_raw']['mrr']*100:.2f}% (H@1={ss_res['2R_raw']['hits1']*100:.2f}%, "
          f"H@3={ss_res['2R_raw']['hits3']*100:.2f}%, H@10={ss_res['2R_raw']['hits10']*100:.2f}%) | "
          f"SS R-way Raw={ss_res['R_raw']['mrr']*100:.2f}% | MS 2R Raw={ms_res['2R_raw']['mrr']*100:.2f}%", flush=True)

    return {
        "best_epoch": best_ep,
        "valid_mrr_all": best_vmrr,
        "train_sec": train_sec,
        "single_step": ss_res,
        "multi_step": ms_res,
    }


def _agg_seeds(per_seed_list: list) -> dict:
    agg = {}
    for proto in ("single_step", "multi_step"):
        agg[proto] = {}
        for mode in ("2R_raw", "2R_filtered", "R_raw", "R_filtered"):
            agg[proto][mode] = {}
            for m in ("mrr", "hits1", "hits3", "hits10"):
                vals = [d[proto][mode][m] for d in per_seed_list]
                agg[proto][mode][m] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "per_seed": vals,
                }
    return agg


def main():
    os.chdir(REPO_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "results/crme_v3/extended/fewshot"
    cache_dir = "cache/fewshot"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    hedra_ref = {
        "ICEWS14": {"mrr": 0.2668, "hits1": 0.1196, "hits3": 0.2979, "hits10": 0.6263},
        "ICEWS18": {"mrr": 0.1744, "hits1": 0.0853, "hits3": 0.1464, "hits10": 0.3844},
    }

    summary = {"protocol": "HEDRA Appendix C.5 (20% rels, retain 20% train quads, eval solely on selected rels)", "hedra_table11": hedra_ref, "datasets": {}}

    for ds, ep, pat, nw in [("ICEWS14", 35, 8, 10), ("ICEWS18", 25, 6, 12)]:
        print(f"\n================ FEW-SHOT RELATIONS BENCHMARK: {ds} ================", flush=True)
        tkg_full = load_raw_tkg(ds)
        # Filter dict built from full splits so filtered ranking masks all true concurrent test relations
        fdict_full = build_time_filter_dict(tkg_full)
        ds_out = {"per_seed": {}, "crme_agg": {}, "rme_agg": {}}
        crme_list, rme_list = [], []

        for seed in (42, 43, 44):
            tkg_few, test_few_mask, stats = make_fewshot_tkg(tkg_full, seed=seed)
            print(f"\n--- {ds} Few-Shot Seed {seed}: {stats['n_few_rels']}/{stats['num_r']} rels | "
                  f"few train {stats['few_train_kept']}/{stats['few_train_orig']} ({stats['few_train_keep_ratio']*100:.1f}%) | "
                  f"few test queries={stats['few_test_queries']}/{stats['test_total_queries']} ---", flush=True)

            rme_res = train_and_eval_fewshot_model(
                tkg_few, test_few_mask, fdict_full, is_crme=False, seed=seed,
                epochs=ep, patience=pat, num_workers=nw, cache_dir=cache_dir, device=device,
            )
            crme_res = train_and_eval_fewshot_model(
                tkg_few, test_few_mask, fdict_full, is_crme=True, seed=seed,
                epochs=ep, patience=pat, num_workers=nw, cache_dir=cache_dir, device=device,
            )
            ds_out["per_seed"][str(seed)] = {"split_stats": stats, "rme": rme_res, "crme": crme_res}
            rme_list.append(rme_res)
            crme_list.append(crme_res)

        ds_out["rme_agg"] = _agg_seeds(rme_list)
        ds_out["crme_agg"] = _agg_seeds(crme_list)
        summary["datasets"][ds] = ds_out

        # Incremental save after each dataset
        with open(os.path.join(out_dir, "fewshot_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n>>> {ds} 3-Seed Few-Shot Summary (vs HEDRA Table 11 MRR={hedra_ref[ds]['mrr']*100:.2f}%):")
        for tag, agg in (("RME v3 ", ds_out["rme_agg"]), ("CRME v3", ds_out["crme_agg"])):
            ss2 = agg["single_step"]["2R_raw"]
            ssr = agg["single_step"]["R_raw"]
            ms2 = agg["multi_step"]["2R_raw"]
            print(f"  {tag} | SS 2R Raw: MRR={ss2['mrr']['mean']*100:.2f}+/-{ss2['mrr']['std']*100:.2f}% "
                  f"H@1={ss2['hits1']['mean']*100:.2f}% H@3={ss2['hits3']['mean']*100:.2f}% H@10={ss2['hits10']['mean']*100:.2f}% | "
                  f"SS R Raw={ssr['mrr']['mean']*100:.2f}% | MS 2R Raw={ms2['mrr']['mean']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
