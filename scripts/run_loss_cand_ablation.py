"""Controlled Loss Function (Softmax vs. HEDRA Eq. 16 BCE) & Candidate-Space (2R vs. R) Ablations.

Addresses two potential methodological confounds when comparing CRME against HEDRA (ICLR 2026):
  1. Candidate relation ranking space: CRME default ranks over 2R (forward + inverse) relations,
     whereas HEDRA Eq. (16) ranks over R forward relations only.
  2. Training objective: CRME/RME use Softmax CE (+ negative term), whereas HEDRA Eq. (16) uses
     unweighted independent multi-label Sigmoid BCE summed over all R relations.

Experiments executed:
  Part A: Zero-retrain 2R-way vs R-way evaluation of existing CRME v3 (seed=42) checkpoints
          across all 5 benchmarks (ICEWS14, ICEWS18, YAGO, WIKI, GDELT).
  Part B: 2x2 controlled retraining ablation of CRME v3 on ICEWS14 (and Softmax-R / BCE-R on ICEWS18):
          {Softmax, BCE} x {2R-way, R-way}, evaluating each checkpoint on both its native space and R-way.
  Part C: Mechanism proof on ICEWS14 — Single-task ConvTransE and RE-GCN trained under:
          Softmax (2R), Softmax (R), and HEDRA Eq. (16) Independent Sigmoid BCE (R).
"""
import os
import sys
from pathlib import Path
import json
import time
import subprocess
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crme.dataset import load_raw_tkg, build_snapshot_csr, extract_or_load_paths
from crme.causal_memory import extract_or_load_causal_memory
from crme.model import CRME
from crme.evaluate import _compute_ranks, _compute_filtered_ranks, build_time_filter_dict
from scripts.run_icews18_suite import ConvTransERel, REGCNRel, _rank_summary


def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env={**os.environ, "PYTHONPATH": str(REPO_ROOT) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")})


@torch.no_grad()
def eval_crme_2r_and_r(ds: str, meta_json: str, ckpt_path: str, device: torch.device, batch_size: int = 5000) -> dict:
    tkg = load_raw_tkg(ds)
    fdict = build_time_filter_dict(tkg)
    meta = json.load(open(meta_json))
    cfg = meta["config"]
    use_rules = bool(cfg.get("effective_use_crme_rules", True))

    csr = build_snapshot_csr(
        tkg,
        unique_relations=cfg["unique_shared"],
        max_shared_rels=cfg["effective_max_shared_rels"],
        remove_self_loops=cfg["effective_remove_self_loops"],
    )
    pd = extract_or_load_paths(
        tkg,
        history_len=cfg["history_len"], max_paths=cfg["max_paths"], max_path_len=cfg["max_path_len"],
        rho=cfg["rho"], num_walks=cfg["num_walks"], max_neg=cfg["max_neg"],
        cache_dir=cfg.get("cache_dir", "cache"), crme_rules=use_rules,
        max_weak_paths=cfg.get("max_weak_paths", 2), rel_path_cap=cfg.get("rel_path_cap", 0),
        r3_drop_shortcut=cfg.get("r3_drop_shortcut", False),
        cache_only=True, cache_path_override=cfg["cache_path"],
    )
    pair_gammas = tuple(float(x) for x in cfg.get("pair_gammas", "0.85,0.97,0.995").split(","))
    ent_gammas = tuple(float(x) for x in cfg.get("ent_gammas", "0.95,0.995").split(","))
    cm = extract_or_load_causal_memory(
        tkg,
        max_pair_rels=cfg["v3_max_pair_rels"], max_ent_rels=cfg["v3_max_ent_rels"],
        pair_gammas=pair_gammas, ent_gammas=ent_gammas,
        cache_dir=cfg.get("cache_dir", "cache"),
        cache_only=True, cache_path_override=cfg["causal_cache_path"],
    )
    model = CRME(
        tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr,
        dim=cfg["dim"], history_len=cfg["history_len"], decay_lambda=cfg["decay"],
        max_paths=pd["train_path_lens"].shape[1], fusion_mode=cfg.get("requested_fusion", "gate"),
        dropout=cfg["dropout"], tie_decoder=cfg["tie_decoder"],
        conf_tau=cfg["conf_tau"], conf_lambda=cfg["conf_lambda"],
        crme_version="v3", causal_mem=cm,
        v3_use_pair=(not cfg["v3_no_pair"]), v3_use_recur=(not cfg["v3_no_recur"]),
        v3_use_ent_long=(not cfg["v3_no_ent_long"]), v3_use_inter=(not cfg["v3_no_inter"]),
        v3_use_ht_conf=(not cfg["v3_no_ht_conf"]),
        v3_stage2_fusion=cfg.get("v3_stage2_fusion", "conf_gate"),
        v3_use_bridge=cfg.get("v3_use_bridge", False),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    model.eval()

    q_all = tkg["test"]
    n = len(q_all)
    num_r = tkg["num_r"]
    r2_raw, r2_flt, r1_raw, r1_flt = [], [], [], []
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        q = q_all[st:ed]
        es = torch.from_numpy(q[:, 0]).long().to(device)
        rg = torch.from_numpy(q[:, 1]).long().to(device)
        eo = torch.from_numpy(q[:, 2]).long().to(device)
        tq = torch.from_numpy(q[:, 3]).long().to(device)
        pr = torch.from_numpy(pd["test_path_rels"][st:ed]).long().to(device)
        pdt = torch.from_numpy(pd["test_path_dts"][st:ed]).long().to(device)
        pl = torch.from_numpy(pd["test_path_lens"][st:ed]).long().to(device)
        prc = torch.from_numpy(pd["test_path_reached"][st:ed]).long().to(device)
        p_r = torch.from_numpy(cm["test_pair_rels"][st:ed]).long().to(device)
        p_f = torch.from_numpy(cm["test_pair_feats"][st:ed]).float().to(device)
        p_s = torch.from_numpy(cm["test_pair_summary"][st:ed]).float().to(device)
        sc = model(es, eo, tq, pr, pdt, pl, path_reached=prc, pair_rels=p_r, pair_feats=p_f, pair_summary=p_s)
        r2_raw.append(_compute_ranks(sc, rg, tie_policy="average").cpu())
        r2_flt.append(_compute_filtered_ranks(sc, rg, es, eo, tq, fdict, tie_policy="average").cpu())
        sc_r = sc[:, :num_r]
        r1_raw.append(_compute_ranks(sc_r, rg, tie_policy="average").cpu())
        r1_flt.append(_compute_filtered_ranks(sc_r, rg, es, eo, tq, fdict, tie_policy="average").cpu())

    return {
        "num_r": int(num_r),
        "num_r_total": int(tkg["num_r_total"]),
        "2R_raw": _rank_summary(torch.cat(r2_raw)),
        "2R_filtered": _rank_summary(torch.cat(r2_flt)),
        "R_raw": _rank_summary(torch.cat(r1_raw)),
        "R_filtered": _rank_summary(torch.cat(r1_flt)),
    }


def _baseline_loss(scores: torch.Tensor, target: torch.Tensor, loss_type: str, cand_space: str, num_r: int) -> torch.Tensor:
    sc = scores[:, :num_r] if cand_space == "R" else scores
    if loss_type == "softmax":
        return F.cross_entropy(sc, target)
    elif loss_type == "bce":
        y = torch.zeros_like(sc)
        y.scatter_(1, target.unsqueeze(1), 1.0)
        # Exact HEDRA Eq. (16): sum over relations, mean over batch
        return F.binary_cross_entropy_with_logits(sc, y, reduction="none").sum(dim=-1).mean()
    else:
        raise ValueError(loss_type)


def run_convtranse_ablation(tkg: dict, fdict: dict, device: torch.device, loss_type: str, cand_space: str, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_r = tkg["num_r"]
    model = ConvTransERel(tkg["num_e"], tkg["num_r_total"], dim=200, dropout=0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tr, va, te = tkg["train"], tkg["valid"], tkg["test"]
    bs = 2048
    best_mrr, best_ep, best_st, no_imp = -1.0, 0, None, 0
    t0 = time.time()
    for ep in range(1, 31):
        model.train()
        perm = np.random.permutation(len(tr))
        for st in range(0, len(tr), bs):
            q = tr[perm[st:st + bs]]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = _baseline_loss(model(es, eo), rg, loss_type, cand_space, num_r)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            rks = []
            for st in range(0, len(va), bs):
                q = va[st:st + bs]
                sc = model(torch.from_numpy(q[:, 0]).long().to(device), torch.from_numpy(q[:, 2]).long().to(device))
                if cand_space == "R":
                    sc = sc[:, :num_r]
                rks.append(_compute_ranks(sc, torch.from_numpy(q[:, 1]).long().to(device), tie_policy="average").cpu())
            vmrr = float((1.0 / torch.cat(rks)).mean().item())
        if vmrr > best_mrr + 1e-4:
            best_mrr, best_ep, no_imp = vmrr, ep, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 5:
                break
    train_sec = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    r_raw, r_flt, r_r_raw, r_r_flt = [], [], [], []
    with torch.no_grad():
        for st in range(0, len(te), bs):
            q = te[st:st + bs]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            sc = model(es, eo)
            sc_nat = sc[:, :num_r] if cand_space == "R" else sc
            r_raw.append(_compute_ranks(sc_nat, rg, tie_policy="average").cpu())
            r_flt.append(_compute_filtered_ranks(sc_nat, rg, es, eo, tq, fdict, tie_policy="average").cpu())
            sc_r = sc[:, :num_r]
            r_r_raw.append(_compute_ranks(sc_r, rg, tie_policy="average").cpu())
            r_r_flt.append(_compute_filtered_ranks(sc_r, rg, es, eo, tq, fdict, tie_policy="average").cpu())
    out = {
        "model": "ConvTransE", "loss_type": loss_type, "cand_space": cand_space,
        "best_epoch": best_ep, "valid_mrr": best_mrr, "train_sec": train_sec,
        "native_raw": _rank_summary(torch.cat(r_raw)),
        "native_filtered": _rank_summary(torch.cat(r_flt)),
        "R_raw": _rank_summary(torch.cat(r_r_raw)),
        "R_filtered": _rank_summary(torch.cat(r_r_flt)),
    }
    print(f"  [ConvTransE {loss_type:7s} {cand_space:2s}] ep={best_ep:2d} | raw MRR={out['native_raw']['mrr']*100:.2f}% "
          f"(R-way={out['R_raw']['mrr']*100:.2f}%) | filt={out['native_filtered']['mrr']*100:.2f}%", flush=True)
    return out


def run_regcn_ablation(tkg: dict, fdict: dict, device: torch.device, loss_type: str, cand_space: str, seed: int = 42, history_len: int = 3) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_r = tkg["num_r"]
    model = REGCNRel(tkg["num_e"], tkg["num_r_total"], dim=200, dropout=0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    all_snap = {}
    for sp in ("train", "valid", "test"):
        arr = tkg[sp]
        for t in np.unique(arr[:, 3]):
            m = arr[arr[:, 3] == t]
            s = np.concatenate([m[:, 0], m[:, 2]])
            r = np.concatenate([m[:, 1], m[:, 1] + num_r])
            o = np.concatenate([m[:, 2], m[:, 0]])
            if int(t) in all_snap:
                ps, pr, po = all_snap[int(t)]
                all_snap[int(t)] = (np.concatenate([ps, s]), np.concatenate([pr, r]), np.concatenate([po, o]))
            else:
                all_snap[int(t)] = (s, r, o)

    tr_by_t = {int(t): tkg["train"][tkg["train"][:, 3] == t] for t in np.unique(tkg["train"][:, 3])}
    va_by_t = {int(t): tkg["valid"][tkg["valid"][:, 3] == t] for t in np.unique(tkg["valid"][:, 3])}
    te = tkg["test"]
    te_idx_by_t = defaultdict(list)
    for idx, t in enumerate(te[:, 3]):
        te_idx_by_t[int(t)].append(idx)

    def get_window(t):
        return [all_snap[tt] for tt in range(max(0, t - history_len), t) if tt in all_snap]

    best_mrr, best_ep, best_st, no_imp = -1.0, 0, None, 0
    tr_ts = sorted(tr_by_t.keys())
    t0 = time.time()
    for ep in range(1, 21):
        model.train()
        for t in np.random.permutation(tr_ts):
            q = tr_by_t[int(t)]
            opt.zero_grad(set_to_none=True)
            h_e = model.evolve_window(get_window(int(t)), device)
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            loss = _baseline_loss(model.decoder.decode(h_e[es], h_e[eo]), rg, loss_type, cand_space, num_r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            rks = []
            for t, q in sorted(va_by_t.items()):
                h_e = model.evolve_window(get_window(t), device)
                sc = model.decoder.decode(
                    h_e[torch.from_numpy(q[:, 0]).long().to(device)],
                    h_e[torch.from_numpy(q[:, 2]).long().to(device)],
                )
                if cand_space == "R":
                    sc = sc[:, :num_r]
                rks.append(_compute_ranks(sc, torch.from_numpy(q[:, 1]).long().to(device), tie_policy="average").cpu())
            vmrr = float((1.0 / torch.cat(rks)).mean().item())
        if vmrr > best_mrr + 1e-4:
            best_mrr, best_ep, no_imp = vmrr, ep, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    train_sec = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    rk_raw = torch.zeros(len(te), dtype=torch.float32)
    rk_flt = torch.zeros(len(te), dtype=torch.float32)
    rk_r_raw = torch.zeros(len(te), dtype=torch.float32)
    rk_r_flt = torch.zeros(len(te), dtype=torch.float32)
    with torch.no_grad():
        for t, idxs in sorted(te_idx_by_t.items()):
            idx_arr = np.array(idxs, dtype=np.int64)
            q = te[idx_arr]
            h_e = model.evolve_window(get_window(t), device)
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            sc = model.decoder.decode(h_e[es], h_e[eo])
            sc_nat = sc[:, :num_r] if cand_space == "R" else sc
            rk_raw[idx_arr] = _compute_ranks(sc_nat, rg, tie_policy="average").cpu()
            rk_flt[idx_arr] = _compute_filtered_ranks(sc_nat, rg, es, eo, tq, fdict, tie_policy="average").cpu()
            sc_r = sc[:, :num_r]
            rk_r_raw[idx_arr] = _compute_ranks(sc_r, rg, tie_policy="average").cpu()
            rk_r_flt[idx_arr] = _compute_filtered_ranks(sc_r, rg, es, eo, tq, fdict, tie_policy="average").cpu()
    out = {
        "model": "RE-GCN", "loss_type": loss_type, "cand_space": cand_space,
        "best_epoch": best_ep, "valid_mrr": best_mrr, "train_sec": train_sec,
        "native_raw": _rank_summary(rk_raw),
        "native_filtered": _rank_summary(rk_flt),
        "R_raw": _rank_summary(rk_r_raw),
        "R_filtered": _rank_summary(rk_r_flt),
    }
    print(f"  [RE-GCN     {loss_type:7s} {cand_space:2s}] ep={best_ep:2d} | raw MRR={out['native_raw']['mrr']*100:.2f}% "
          f"(R-way={out['R_raw']['mrr']*100:.2f}%) | filt={out['native_filtered']['mrr']*100:.2f}%", flush=True)
    return out


def main():
    os.chdir(REPO_ROOT)
    py = sys.executable
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "results/crme_v3/extended/loss_cand_ablation"
    os.makedirs(out_dir, exist_ok=True)
    summary = {"part_a_zero_retrain_2r_vs_r": {}, "part_b_crme_retrain": {}, "part_c_baselines_icews14": {}}

    # ---- PART A: Zero-retrain 2R-way vs R-way eval across all 5 benchmarks ----
    print("\n================ PART A: Zero-Retrain 2R-way vs R-way Evaluation ================", flush=True)
    specs = [
        ("ICEWS14", "results/crme_v3/crme_v3_icews14.json", "checkpoints/crme_v3/crme_v3_icews14.pt"),
        ("ICEWS18", "results/crme_v3/crme_v3_icews18.json", "checkpoints/crme_v3/crme_v3_icews18.pt"),
        ("YAGO", "results/crme_v3/crme_v3_yago.json", "checkpoints/crme_v3/crme_v3_yago.pt"),
        ("WIKI", "results/crme_v3/crme_v3_wiki.json", "checkpoints/crme_v3/crme_v3_wiki.pt"),
        ("GDELT", "results/crme_v3/crme_v3_gdelt.json", "checkpoints/crme_v3/crme_v3_gdelt.pt"),
    ]
    for ds, jpath, cpath in specs:
        res = eval_crme_2r_and_r(ds, jpath, cpath, device)
        summary["part_a_zero_retrain_2r_vs_r"][ds] = res
        print(f"  {ds:7s} (R={res['num_r']:3d}, 2R={res['num_r_total']:3d}) | "
              f"2R Raw={res['2R_raw']['mrr']*100:.2f}% -> R Raw={res['R_raw']['mrr']*100:.2f}% "
              f"(Delta={(res['R_raw']['mrr'] - res['2R_raw']['mrr'])*100:+.3f}%) | "
              f"2R Flt={res['2R_filtered']['mrr']*100:.2f}% -> R Flt={res['R_filtered']['mrr']*100:.2f}%", flush=True)

    # ---- PART B: 2x2 Retraining Ablation for CRME v3 ----
    print("\n================ PART B: CRME v3 Loss x Candidate-Space Retraining ================", flush=True)
    retrain_specs = [
        ("ICEWS14", "softmax", "R", 35, 8, 10),
        ("ICEWS14", "bce", "2R", 35, 8, 10),
        ("ICEWS14", "bce", "R", 35, 8, 10),
        ("ICEWS18", "softmax", "R", 25, 6, 12),
        ("ICEWS18", "bce", "R", 25, 6, 12),
    ]
    # Include existing Softmax+2R baselines in summary
    for ds in ("ICEWS14", "ICEWS18"):
        base_j = json.load(open(f"results/crme_v3/crme_v3_{ds.lower()}.json"))
        pa = summary["part_a_zero_retrain_2r_vs_r"][ds]
        summary["part_b_crme_retrain"][f"{ds}_softmax_2R"] = {
            "dataset": ds, "loss_type": "softmax", "cand_space": "2R",
            "best_epoch": base_j["best_epoch"],
            "raw": pa["2R_raw"], "filtered": pa["2R_filtered"],
            "R_raw": pa["R_raw"], "R_filtered": pa["R_filtered"],
        }

    for ds, lt, cs, ep, pat, nw in retrain_specs:
        key = f"{ds}_{lt}_{cs}"
        jpath = os.path.join(out_dir, f"crme_{key.lower()}.json")
        if not os.path.exists(jpath):
            run_cmd([
                py, "train.py", "--model", "crme", "--crme_version", "v3",
                "--dataset", ds, "--query_dir", "forward",
                "--rel_path_cap", "0", "--epochs", str(ep), "--patience", str(pat),
                "--num_workers", str(nw), "--seed", "42", "--eval_filtered",
                "--loss_type", lt, "--cand_space", cs,
                "--save_json", jpath,
            ])
        d = json.load(open(jpath))
        t = d["test"]
        summary["part_b_crme_retrain"][key] = {
            "dataset": ds, "loss_type": lt, "cand_space": cs,
            "best_epoch": d["best_epoch"],
            "raw": {"mrr": t["mrr"], "hits1": t["hits1"], "hits3": t["hits3"], "hits10": t["hits10"]},
            "filtered": {
                "mrr": t["filtered_mrr"], "hits1": t["filtered_hits1"],
                "hits3": t["filtered_hits3"], "hits10": t["filtered_hits10"],
            },
            "train_sec": d["timing"]["train_sec"],
        }
        print(f"  CRME {key:20s} | ep={d['best_epoch']:2d} | raw MRR={t['mrr']*100:.2f}% "
              f"H@1={t['hits1']*100:.2f}% H@3={t['hits3']*100:.2f}% H@10={t['hits10']*100:.2f}% | "
              f"filt MRR={t['filtered_mrr']*100:.2f}%", flush=True)

    # ---- PART C: Mechanism Proof on ICEWS14 (ConvTransE & RE-GCN: Softmax vs HEDRA BCE) ----
    print("\n================ PART C: ConvTransE & RE-GCN Loss Ablation on ICEWS14 ================", flush=True)
    tkg14 = load_raw_tkg("ICEWS14")
    fdict14 = build_time_filter_dict(tkg14)
    for lt, cs in [("softmax", "2R"), ("softmax", "R"), ("bce", "R")]:
        summary["part_c_baselines_icews14"][f"ConvTransE_{lt}_{cs}"] = run_convtranse_ablation(tkg14, fdict14, device, lt, cs)
        summary["part_c_baselines_icews14"][f"RE-GCN_{lt}_{cs}"] = run_regcn_ablation(tkg14, fdict14, device, lt, cs)

    out_json = os.path.join(out_dir, "loss_cand_ablation_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete loss & candidate-space ablation summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
