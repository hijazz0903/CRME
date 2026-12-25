"""Full re-run suite for Fixed CRME v3 with configurable phases, dataset recipes, bridge-aware evaluation, and per-job resume checkpoints.

Executes cleanly in phases:
  Phase 1: All 5 benchmarks x 3 seeds (42, 43, 44) -> canonical results/crme_v3/ & multiseed/ & checkpoints/
  Phase 2: Unified 5-dataset comprehensive evaluation (Single-Step + Frozen Multi-Step, Raw + Filtered,
           2R-way + R-way, Unseen-entity breakdown, Efficiency, AND Full Internal Diagnostics:
           Pearson(z, Delta_cf), c_hat path hierarchy, w_src 4-regime arbitration, gamma_rec non-saturation)
           -> results/crme_v3/extended/comprehensive_eval_5ds_fixed.json
           -> results/crme_v3/extended/interpretability_summary.json (refreshed with w_src & diagnostics!)
  Phase 3: Refreshed core ablations on ICEWS14 & YAGO + Loss x Candidate-Space (BCE+R) on ICEWS14 & ICEWS18
  Phase 4: Refreshed Few-Shot Relations (HEDRA Appendix C.5, ICEWS14 & ICEWS18, 3 seeds, CRME updated alongside existing RME)
"""
import os
import sys
import json
import argparse
import tempfile
from pathlib import Path
import time
import shutil
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crme.dataset import load_raw_tkg, build_snapshot_csr, extract_or_load_paths, reverse_paths_batch
from crme.causal_memory import extract_or_load_causal_memory, reverse_bridge_batch, reverse_pair_batch
from crme.model import RME, CRME
from crme.evaluate import _compute_ranks, _compute_filtered_ranks, build_time_filter_dict
from scripts.run_fewshot_relations import make_fewshot_tkg, train_and_eval_fewshot_model, _agg_seeds

RUN_OPTIONS = {"resume": False, "skip_existing": False}


def _atomic_json_dump(payload, path):
    target = REPO_ROOT / path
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


def _child_env():
    env = os.environ.copy()
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + old if old else "")
    return env


def _job_from_command(cmd):
    values = {}
    flags = set()
    i = 0
    while i < len(cmd):
        token = cmd[i]
        if token.startswith("--"):
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                values[token[2:]] = cmd[i + 1]
                i += 1
            else:
                flags.add(token[2:])
        i += 1
    json_path = values.get("save_json")
    ckpt_path = values.get("save_ckpt")
    if not json_path or not ckpt_path:
        return None
    expected = {
        "model": values.get("model", "rme"), "dataset": values.get("dataset"),
        "crme_version": values.get("crme_version", "v1"), "query_dir": values.get("query_dir", "forward"),
        "seed": int(values.get("seed", 42)), "epochs": int(values.get("epochs", 40)),
        "patience": int(values.get("patience", 8)), "num_workers": int(values.get("num_workers", 10)),
        "rel_path_cap": int(values.get("rel_path_cap", 0)), "num_walks": int(values.get("num_walks", 16)),
        "lr": float(values.get("lr", 0.005)), "dropout": float(values.get("dropout", 0.1)),
        "neg_weight": float(values.get("neg_weight", 1.0)), "loss_type": values.get("loss_type", "softmax"),
        "cand_space": values.get("cand_space", "2R"), "v3_stage2_fusion": values.get("v3_stage2_fusion", "conf_gate"),
        "history_len": int(values.get("history_len", 3)), "max_paths": int(values.get("max_paths", 8)),
        "max_path_len": int(values.get("max_path_len", 4)), "dim": int(values.get("dim", 256)),
        "decay": float(values.get("decay", 0.9)), "eval_filtered": "eval_filtered" in flags,
    }
    for key in ("model", "dataset", "crme_version", "query_dir", "seed", "epochs", "patience", "num_workers", "rel_path_cap", "num_walks", "lr", "dropout", "neg_weight", "loss_type", "cand_space", "v3_stage2_fusion", "history_len", "max_paths", "max_path_len", "dim", "decay"):
        if key in values:
            expected[key] = float(values[key]) if key in ("lr", "dropout", "neg_weight") else (int(values[key]) if key in ("seed", "epochs", "patience", "num_workers", "rel_path_cap", "num_walks") else values[key])
    expected["eval_filtered"] = "eval_filtered" in flags
    for key in ("v3_no_ent_long", "v3_no_pair", "v3_no_recur", "v3_no_inter", "v3_no_ht_conf", "v3_use_bridge"):
        expected[key] = key in flags
    return {"json": json_path, "ckpt": ckpt_path, "expected": expected}


def run_cmd(cmd):
    cmd = list(cmd)
    is_train = "train.py" in cmd
    job = _job_from_command(cmd) if is_train else None
    if job is None and is_train and "--save_json" in cmd:
        result_path = cmd[cmd.index("--save_json") + 1]
        ckpt_path = str(Path(result_path).with_suffix(".pt")).replace("results/crme_v3", "checkpoints/crme_v3")
        cmd += ["--save_ckpt", ckpt_path]
        job = _job_from_command(cmd)
    if job is not None:
        job_id = Path(job["json"]).stem
        if RUN_OPTIONS["skip_existing"] and _job_matches(job):
            print(f"[skip] {job_id}: JSON config and checkpoint match", flush=True)
            return
        cmd = _attach_resume(cmd, job_id, RUN_OPTIONS["resume"])
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=_child_env())


def _checkpoint_for_result(result_path):
    relative = Path(result_path).relative_to(Path("results/crme_v3"))
    return str(Path("checkpoints/crme_v3") / relative.with_suffix(".pt"))


def _job_matches(job):
    json_path = REPO_ROOT / job["json"]
    ckpt_path = REPO_ROOT / job["ckpt"]
    if not json_path.is_file() or not ckpt_path.is_file():
        return False
    try:
        config = json.loads(json_path.read_text(encoding="utf-8"))["config"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return all(config.get(key) == value for key, value in job["expected"].items())


def _attach_resume(cmd, job_id, enabled):
    if not enabled:
        return cmd
    resume_path = f"checkpoints/crme_v3/resume/{job_id}.resume.pt"
    updated = list(cmd)
    if "--resume_ckpt" in updated:
        updated[updated.index("--resume_ckpt") + 1] = resume_path
        return updated
    return [*updated, "--resume_ckpt", resume_path]


def _fewshot_job(ds, seed, model, epochs, patience, num_workers):
    recipe = {
        "dataset": ds, "seed": seed, "epochs": epochs, "patience": patience,
        "num_workers": num_workers, "rel_frac": 0.20, "keep_frac": 0.20,
        "model": model, "crme_version": "v3" if model == "crme" else "",
    }
    if model == "rme":
        ckpt = f"checkpoints/crme_v3/fewshot/rme/{ds.lower()}_s{seed}.pt"
    else:
        # Preserve the existing CRME few-shot checkpoint naming convention.
        ckpt = f"checkpoints/crme_v3/fewshot/{ds.lower()}_s{seed}.pt"
    return {"dataset": ds, "seed": seed, "model": model, "epochs": epochs,
            "patience": patience, "num_workers": num_workers, "recipe": recipe, "ckpt": ckpt}


def _fewshot_job_matches(fs_data, job):
    try:
        entry = fs_data["datasets"][job["dataset"]]["per_seed"][str(job["seed"])]
        return (job["model"] in entry and Path(REPO_ROOT / job["ckpt"]).is_file()
                and entry.get(f"{job['model']}_recipe") == job["recipe"])
    except (KeyError, TypeError):
        return False


def _make_job(py, dataset, seed, recipe, result_path, ckpt_path, model="crme", crme_version="v3"):
    cmd = [py, "train.py", "--model", model, "--dataset", dataset, "--query_dir", "forward", "--seed", str(seed)]
    if model == "crme":
        cmd += ["--crme_version", crme_version, "--eval_filtered"]
    cmd += list(recipe)
    cmd += ["--save_json", result_path, "--save_ckpt", ckpt_path]
    expected = {
        "model": model, "dataset": dataset, "seed": seed, "query_dir": "forward",
        "crme_version": crme_version or "v1", "epochs": 40, "patience": 8,
        "num_workers": 10, "rel_path_cap": 0, "num_walks": 16,
        "lr": 0.005, "dropout": 0.1, "neg_weight": 1.0,
        "loss_type": "softmax", "cand_space": "2R", "v3_stage2_fusion": "conf_gate",
        "history_len": 3, "max_paths": 8, "max_path_len": 4, "dim": 256, "decay": 0.9,
    }
    for key in ("epochs", "patience", "num_workers", "rel_path_cap", "num_walks", "lr", "dropout", "neg_weight", "loss_type", "cand_space", "v3_stage2_fusion"):
        flag = "--" + key
        if flag in cmd:
            raw_value = cmd[cmd.index(flag) + 1]
            if key in ("lr", "dropout", "neg_weight"):
                expected[key] = float(raw_value)
            elif key in ("epochs", "patience", "num_workers", "rel_path_cap", "num_walks"):
                expected[key] = int(raw_value)
            else:
                expected[key] = raw_value
    for flag in ("eval_filtered", "v3_no_ent_long", "v3_no_pair", "v3_no_recur", "v3_no_inter", "v3_no_ht_conf", "v3_use_bridge"):
        expected[flag] = ("--" + flag) in cmd
    return {"cmd": cmd, "json": result_path, "ckpt": ckpt_path, "expected": expected}


def _bridge_batch_kwargs(causal_mem, split, start, end, device, num_r, inverse=False):
    rels = torch.from_numpy(causal_mem[f"{split}_bridge_rels"][start:end]).long().to(device)
    feats = torch.from_numpy(causal_mem[f"{split}_bridge_feats"][start:end]).float().to(device)
    summary = torch.from_numpy(causal_mem[f"{split}_bridge_summary"][start:end]).float().to(device)
    if inverse:
        rels, feats, summary = reverse_bridge_batch(rels, feats, summary, num_r)
    return {"bridge_rels": rels, "bridge_feats": feats, "bridge_summary": summary}


def _rank_summary(ranks: torch.Tensor) -> dict:
    r = ranks.float()
    return {
        "n": int(r.numel()),
        "mrr": float((1.0 / r).mean().item()) if r.numel() > 0 else 0.0,
        "hits1": float((r <= 1).float().mean().item()) if r.numel() > 0 else 0.0,
        "hits3": float((r <= 3).float().mean().item()) if r.numel() > 0 else 0.0,
        "hits10": float((r <= 10).float().mean().item()) if r.numel() > 0 else 0.0,
    }


def _unseen_masks(tkg: dict):
    seen = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
    te = tkg["test"]
    s_in = np.array([int(x) in seen for x in te[:, 0]], dtype=bool)
    o_in = np.array([int(x) in seen for x in te[:, 2]], dtype=bool)
    return {
        "seen_both": torch.from_numpy(s_in & o_in),
        "unseen_any": torch.from_numpy(~(s_in & o_in)),
        "unseen_both": torch.from_numpy((~s_in) & (~o_in)),
    }


@torch.no_grad()
def eval_model_full(
    ds: str,
    tkg: dict,
    meta_json: str,
    ckpt_path: str,
    is_crme: bool,
    eval_protocol: str,
    device: torch.device,
    fdict: dict,
    batch_size: int = 5000,
):
    meta = json.load(open(meta_json))
    cfg = meta["config"]
    use_rules = bool(cfg.get("effective_use_crme_rules", False)) if is_crme else False

    history_cutoff_t = -1
    exclude_test_history = False
    if eval_protocol == "multi_step":
        exclude_test_history = True
        history_cutoff_t = int(tkg["valid"][:, 3].max())
    else:
        history_cutoff_t = int(cfg.get("history_cutoff_t", -1))
        exclude_test_history = bool(cfg.get("exclude_test_history", False))

    csr = build_snapshot_csr(
        tkg,
        unique_relations=cfg["unique_shared"],
        max_shared_rels=cfg["effective_max_shared_rels"] if is_crme else 0,
        remove_self_loops=cfg["effective_remove_self_loops"] if is_crme else False,
        history_cutoff_t=history_cutoff_t,
        exclude_test_history=exclude_test_history,
    )
    pd = extract_or_load_paths(
        tkg,
        history_len=cfg["history_len"], max_paths=cfg["max_paths"], max_path_len=cfg["max_path_len"],
        rho=cfg["rho"], num_walks=cfg["num_walks"], max_neg=cfg["max_neg"], num_workers=12,
        cache_dir=cfg.get("cache_dir", "cache"), crme_rules=use_rules,
        max_weak_paths=cfg.get("max_weak_paths", 2), rel_path_cap=cfg.get("rel_path_cap", 0),
        r3_drop_shortcut=cfg.get("r3_drop_shortcut", False),
        history_cutoff_t=history_cutoff_t, exclude_test_history=exclude_test_history,
    )
    cm = None
    if is_crme:
        pair_gammas = tuple(float(x) for x in cfg.get("pair_gammas", "0.85,0.97,0.995").split(","))
        ent_gammas = tuple(float(x) for x in cfg.get("ent_gammas", "0.95,0.995").split(","))
        cm = extract_or_load_causal_memory(
            tkg, max_pair_rels=cfg["v3_max_pair_rels"], max_ent_rels=cfg["v3_max_ent_rels"],
            pair_gammas=pair_gammas, ent_gammas=ent_gammas, cache_dir=cfg.get("cache_dir", "cache"),
            history_cutoff_t=history_cutoff_t,
            extract_bridges=cfg.get("v3_use_bridge", False),
            max_bridges=cfg.get("v3_max_bridges", 8),
            adaptive_gammas=cfg.get("adaptive_gammas", False),
            exclude_test_history=exclude_test_history,
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if is_crme:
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
    else:
        model = RME(
            tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr,
            dim=cfg["dim"], history_len=cfg["history_len"], decay_lambda=cfg["decay"],
            max_paths=pd["train_path_lens"].shape[1], fusion_mode=cfg["fusion"],
            ht_agg=cfg["ht_agg"], dropout=cfg["dropout"], tie_decoder=cfg["tie_decoder"],
        ).to(device)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    q_all = tkg["test"]
    n = len(q_all)
    num_r = tkg["num_r"]
    raw_2r, flt_2r, raw_r, flt_r = [], [], [], []
    raw_2r_inv, flt_2r_inv = [], []
    bidirectional = cfg.get("query_dir", "forward") == "both"

    # Diagnostic accumulators (for single_step CRME)
    collect_diag = is_crme and (eval_protocol == "single_step")
    z_list, d_list, c_list, len_list, rc_list = [], [], [], [], []
    n_src = 6 if cfg.get("v3_use_bridge", False) else 5
    w_src_sums = np.zeros((4, n_src), dtype=np.float64)
    w_src_cnts = np.zeros(4, dtype=np.int64)
    grec_pos, grec_neg_max = [], 0.0

    R_mat = model.get_decoder_R() if collect_diag else None
    scale = (1.0 / (model.dim ** 0.5)) if collect_diag else 1.0
    h_null = model.path_aux_proj(torch.zeros((1, model.dim), device=device)) if (collect_diag and model.path_aux_proj is not None) else None
    null_logits_1 = (torch.matmul(h_null, R_mat.t()) * scale) if h_null is not None else None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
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
        kw = {}
        if is_crme and cm is not None:
            kw["pair_rels"] = torch.from_numpy(cm["test_pair_rels"][st:ed]).long().to(device)
            kw["pair_feats"] = torch.from_numpy(cm["test_pair_feats"][st:ed]).float().to(device)
            kw["pair_summary"] = torch.from_numpy(cm["test_pair_summary"][st:ed]).float().to(device)
            if cfg.get("v3_use_bridge", False):
                kw.update(_bridge_batch_kwargs(cm, "test", st, ed, device, num_r))
        if collect_diag:
            sc, aux = model(es, eo, tq, pr, pdt, pl, path_reached=prc, return_aux=True, **kw)
        else:
            sc = model(es, eo, tq, pr, pdt, pl, path_reached=prc, **kw)

        raw_2r.append(_compute_ranks(sc, rg, tie_policy="average").cpu())
        flt_2r.append(_compute_filtered_ranks(sc, rg, es, eo, tq, fdict, tie_policy="average").cpu())
        if bidirectional:
            pr_i, pd_i, pl_i = reverse_paths_batch(pr, pdt, pl, num_r, path_reached=prc)
            rc_i = torch.where(prc > 0, prc, torch.zeros_like(prc))
            inv_kw = {}
            if is_crme and cm is not None:
                p_ri, p_fi, p_si = reverse_pair_batch(kw["pair_rels"], kw["pair_feats"], kw["pair_summary"], num_r)
                inv_kw.update({"pair_rels": p_ri, "pair_feats": p_fi, "pair_summary": p_si})
                if cfg.get("v3_use_bridge", False):
                    inv_kw.update(_bridge_batch_kwargs(cm, "test", st, ed, device, num_r, inverse=True))
            sc_i = model(eo, es, tq, pr_i, pd_i, pl_i, path_reached=rc_i, **inv_kw)
            rg_i = rg + num_r
            raw_2r_inv.append(_compute_ranks(sc_i, rg_i, tie_policy="average").cpu())
            flt_2r_inv.append(_compute_filtered_ranks(sc_i, rg_i, eo, es, tq, fdict, tie_policy="average").cpu())
        sc_r = sc[:, :num_r]
        raw_r.append(_compute_ranks(sc_r, rg, tie_policy="average").cpu())
        flt_r.append(_compute_filtered_ranks(sc_r, rg, es, eo, tq, fdict, tie_policy="average").cpu())

        if collect_diag:
            # 4-regime source reliability weights w_src
            has_ht = aux["reached_mask"].any(dim=1)
            has_pr = kw["pair_summary"][:, 0] > 0.5
            ws = aux["v3_src_weights"]
            for ri, mk in enumerate([has_ht & has_pr, has_ht & (~has_pr), (~has_ht) & has_pr, (~has_ht) & (~has_pr)]):
                cmk = int(mk.sum().item())
                if cmk > 0:
                    w_src_sums[ri] += ws[mk].sum(dim=0).cpu().numpy()
                    w_src_cnts[ri] += cmk
            gr = aux["gamma_rec"].squeeze(-1)
            if has_pr.any():
                grec_pos.append(gr[has_pr].cpu().numpy())
            if (~has_pr).any():
                grec_neg_max = max(grec_neg_max, float(gr[~has_pr].max().item()))
            # Sample up to 30k valid paths for Pearson(z, delta_cf) and hierarchy
            if null_logits_1 is not None and len(z_list) < 8:
                pv = aux["path_valid"]
                if pv.any():
                    B_b, M_b, D_b = aux["h_paths"].shape
                    flat_v = pv.view(-1)
                    q_idx = torch.arange(B_b, device=device).unsqueeze(1).expand(B_b, M_b).reshape(-1)[flat_v]
                    hp_v = aux["h_paths"].reshape(B_b * M_b, D_b)[flat_v]
                    lp0 = F.log_softmax(null_logits_1.expand(B_b, -1), dim=-1).gather(1, rg.unsqueeze(1)).squeeze(1)
                    lpp = F.log_softmax(torch.matmul(model.path_aux_proj(hp_v), R_mat.t()) * scale, dim=-1).gather(1, rg[q_idx].unsqueeze(1)).squeeze(1)
                    dcf = (lpp - lp0[q_idx]).cpu().numpy()
                    z_v = aux["conf_logits_detached"].reshape(-1)[flat_v].cpu().numpy()
                    z_list.append(z_v)
                    d_list.append(dcf)
                    c_list.append(1.0 / (1.0 + np.exp(-z_v)))
                    len_list.append(pl.reshape(-1)[flat_v].cpu().numpy())
                    rc_list.append(prc.reshape(-1)[flat_v].cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    r_raw_2r_fwd = torch.cat(raw_2r)
    r_flt_2r_fwd = torch.cat(flt_2r)
    r_raw_2r = torch.cat([r_raw_2r_fwd, torch.cat(raw_2r_inv)]) if bidirectional else r_raw_2r_fwd
    r_flt_2r = torch.cat([r_flt_2r_fwd, torch.cat(flt_2r_inv)]) if bidirectional else r_flt_2r_fwd
    r_raw_r = torch.cat(raw_r)
    r_flt_r = torch.cat(flt_r)
    umasks = _unseen_masks(tkg)
    if bidirectional:
        umasks = {key: torch.cat([mask, mask]) for key, mask in umasks.items()}

    res = {
        "raw": _rank_summary(r_raw_2r),
        "filtered": _rank_summary(r_flt_2r),
        "raw_rway": _rank_summary(r_raw_r),
        "filtered_rway": _rank_summary(r_flt_r),
        "unseen_breakdown_raw": {k: _rank_summary(r_raw_2r[m]) for k, m in umasks.items()},
        "unseen_breakdown_filtered": {k: _rank_summary(r_flt_2r[m]) for k, m in umasks.items()},
        "efficiency": {
            "n_params": int(n_params),
            "infer_sec": infer_sec,
            "ms_per_1k_queries": infer_sec * 1000.0 / max(1, n) * 1000.0,
            "peak_gpu_mb_infer": peak_mb,
            "peak_gpu_mb_train": float(meta.get("peak_gpu_mb", 0.0)),
            "train_sec": float(meta["timing"]["train_sec"]) if eval_protocol == "single_step" else 0.0,
            "extract_sec": float(meta["timing"]["extract_sec"]) if eval_protocol == "single_step" else 0.0,
            "causal_extract_sec": float(meta["timing"].get("causal_extract_sec", 0.0)) if eval_protocol == "single_step" else 0.0,
            "total_with_extract_sec": float(meta["timing"]["total_with_extract_sec"]) if eval_protocol == "single_step" else 0.0,
        },
    }

    diag = None
    if collect_diag:
        g_all = np.concatenate(grec_pos) if grec_pos else np.array([0.0])
        diag = {
            "alphas": {
                "alpha_conf": float(F.softplus(model.ht_encoder.alpha_conf).item()),
                "alpha_len": float(F.softplus(model.ht_encoder.alpha_len).item()),
                "alpha_dt": float(F.softplus(model.ht_encoder.alpha_dt).item()),
            },
            "gamma_rec": {
                "pair_present_mean": float(g_all.mean()),
                "pair_present_std": float(g_all.std()),
                "pair_present_min": float(g_all.min()),
                "pair_present_p10": float(np.percentile(g_all, 10)),
                "pair_present_p50": float(np.percentile(g_all, 50)),
                "pair_present_p90": float(np.percentile(g_all, 90)),
                "pair_present_max": float(g_all.max()),
                "pair_absent_max": float(grec_neg_max),
            },
            "w_src_regimes": {
                rname: {
                    "n": int(w_src_cnts[ri]),
                    "weights": (w_src_sums[ri] / max(1, w_src_cnts[ri])).tolist(),
                }
                for ri, rname in enumerate(["HT+Pair", "HT_only", "NoHT+Pair", "Cold_Start"])
            },
        }
        if z_list:
            za = np.concatenate(z_list)
            da = np.concatenate(d_list)
            ca = np.concatenate(c_list)
            la = np.concatenate(len_list)
            ra = np.concatenate(rc_list)
            corr = float(np.corrcoef(za, da)[0, 1]) if za.std() > 1e-8 and da.std() > 1e-8 else 0.0
            hier = {}
            for hn, hm in [("1-hop", (la == 1) & (ra > 0)), ("2-hop", (la == 2) & (ra > 0)), ("3-4hop", (la >= 3) & (ra > 0))]:
                if hm.any():
                    hier[hn] = {"n": int(hm.sum()), "c_hat_mean": float(ca[hm].mean()), "c_hat_std": float(ca[hm].std()), "delta_cf_mean": float(da[hm].mean())}
            diag["stage1_confidence"] = {
                "pearson_z_delta": corr,
                "c_hat_mean": float(ca.mean()),
                "c_hat_std": float(ca.std()),
                "c_hat_min": float(ca.min()),
                "c_hat_max": float(ca.max()),
                "hierarchy": hier,
            }
        # Also return raw_2r tensor for subset breakdown vs RME
        res["diagnostics"] = diag

    return res, r_raw_2r_fwd, pd, cm


def main():
    parser = argparse.ArgumentParser(description="Resumable full CRME-v3 reproduction suite")
    parser.add_argument("--phases", default="1,2,3,4", help="Comma-separated phase numbers")
    parser.add_argument("--datasets", default="ICEWS14,ICEWS18,GDELT,YAGO,WIKI", help="Comma-separated dataset names")
    parser.add_argument("--skip_existing", action="store_true", help="Skip only jobs with matching JSON config and checkpoint")
    parser.add_argument("--resume", action="store_true", help="Attach per-job full-state resume checkpoints")
    parser.add_argument("--train_missing_rme", action=argparse.BooleanOptionalAction, default=True,
                        help="Train missing clean RME anchor checkpoints before Phase 2")
    parser.add_argument("--dry_run", action="store_true", help="Run read-only preflight and print the planned jobs")
    args = parser.parse_args()
    RUN_OPTIONS["resume"] = args.resume
    RUN_OPTIONS["skip_existing"] = args.skip_existing
    phases = {x.strip() for x in args.phases.split(",") if x.strip()}
    if "3" in phases:
        phases.update({"1", "2"})
    selected_datasets = [x.strip().upper() for x in args.datasets.split(",") if x.strip()]
    valid_ds = {"ICEWS14", "ICEWS18", "GDELT", "YAGO", "WIKI"}
    if not phases <= {"1", "2", "3", "4"}:
        parser.error("--phases may contain only 1,2,3,4")
    unknown = set(selected_datasets) - valid_ds
    if unknown:
        parser.error("Unknown datasets: " + ", ".join(sorted(unknown)))
    os.chdir(REPO_ROOT)
    for ds in selected_datasets:
        data_dir = REPO_ROOT / "data" / ("GDELT_REGCN" if ds == "GDELT" else ds)
        missing = [name for name in ("train.txt", "valid.txt", "test.txt", "stat.txt") if not (data_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Dataset {ds} is missing in {data_dir}: {missing}")

    py = sys.executable
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comp_all = {"single_step": {}, "multi_step": {}, "crme_3seed": {}}
    interp_summary = {}
    ds_recipes = {
        "ICEWS14": ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--num_workers", "10"],
        "ICEWS18": ["--rel_path_cap", "0", "--epochs", "25", "--patience", "6", "--num_workers", "12"],
        "GDELT": ["--rel_path_cap", "0", "--num_walks", "10", "--num_workers", "12", "--lr", "0.002", "--dropout", "0.0", "--neg_weight", "0.2", "--epochs", "12", "--patience", "4"],
        "YAGO": ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7"],
        "WIKI": ["--rel_path_cap", "80000", "--epochs", "20", "--patience", "6", "--num_workers", "12"],
    }
    phase1_jobs = []
    for ds in selected_datasets:
        dl = ds.lower()
        for sd in (42, 43, 44):
            out_json = f"results/crme_v3/crme_v3_{dl}.json" if sd == 42 else f"results/crme_v3/multiseed/{dl}_crme_v3_s{sd}.json"
            out_ckpt = f"checkpoints/crme_v3/crme_v3_{dl}.pt" if sd == 42 else f"checkpoints/crme_v3/multiseed/{dl}_crme_v3_s{sd}.pt"
            phase1_jobs.append((f"crme_{dl}_s{sd}", _make_job(py, ds, sd, ds_recipes[ds], out_json, out_ckpt)))

    rme_paths = {
        "ICEWS14": ("results/icews14_main.json", "checkpoints/icews14_main.pt", ["--epochs", "35", "--patience", "8"]),
        "ICEWS18": ("results/icews18_main.json", "checkpoints/icews18_main.pt", ["--epochs", "25", "--patience", "6", "--num_workers", "12"]),
        "GDELT": ("results/gdelt_tuned.json", "checkpoints/gdelt_tuned.pt", ["--num_walks", "10", "--num_workers", "12", "--lr", "0.002", "--dropout", "0.0", "--neg_weight", "0.2", "--epochs", "12", "--patience", "4"]),
        "YAGO": ("results/yago_main.json", "checkpoints/yago_main.pt", ["--epochs", "25", "--patience", "7"]),
        "WIKI": ("results/wiki_main.json", "checkpoints/wiki_main.pt", ["--epochs", "20", "--patience", "6", "--num_workers", "12"]),
    }
    rme_jobs = []
    for ds in selected_datasets:
        rj, rc, recipe = rme_paths[ds]
        rme_jobs.append((f"rme_{ds.lower()}_s42", _make_job(py, ds, 42, recipe, rj, rc, model="rme", crme_version="")))

    phase3_jobs = []
    phase3_plan = [
        ("ICEWS14", "results/crme_v3/ablations/icews14_V3_no_ent_long.json", ["--v3_no_ent_long"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/ablations/icews14_V3_no_pair.json", ["--v3_no_pair"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/ablations/icews14_V3_no_recur.json", ["--v3_no_recur"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/ablations/icews14_V3_no_inter.json", ["--v3_no_inter"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/ablations/icews14_V3_no_ht_conf.json", ["--v3_no_ht_conf"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/extended/icews14/s2_plain_gate.json", ["--v3_stage2_fusion", "plain_gate"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/extended/icews14/s2_mean.json", ["--v3_stage2_fusion", "mean"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/extended/icews14/s2_concat.json", ["--v3_stage2_fusion", "concat"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/extended/loss_cand_ablation/crme_icews14_softmax_r.json", ["--loss_type", "softmax", "--cand_space", "R"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/extended/loss_cand_ablation/crme_icews14_bce_2r.json", ["--loss_type", "bce", "--cand_space", "2R"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("ICEWS14", "results/crme_v3/extended/loss_cand_ablation/crme_icews14_bce_r.json", ["--loss_type", "bce", "--cand_space", "R"], ["--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--seed", "42"]),
        ("YAGO", "results/crme_v3/extended/yago/yago_no_ent_long.json", ["--v3_no_ent_long"], ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--seed", "42"]),
        ("YAGO", "results/crme_v3/extended/yago/yago_no_pair.json", ["--v3_no_pair"], ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--seed", "42"]),
        ("YAGO", "results/crme_v3/extended/yago/yago_no_recur.json", ["--v3_no_recur"], ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--seed", "42"]),
        ("YAGO", "results/crme_v3/extended/yago/yago_no_inter.json", ["--v3_no_inter"], ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--seed", "42"]),
        ("YAGO", "results/crme_v3/extended/yago/yago_no_ht_conf.json", ["--v3_no_ht_conf"], ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--seed", "42"]),
        ("YAGO", "results/crme_v3/extended/yago/yago_s2_mean.json", ["--v3_stage2_fusion", "mean"], ["--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--seed", "42"]),
        ("ICEWS18", "results/crme_v3/extended/loss_cand_ablation/crme_icews18_softmax_r.json", ["--loss_type", "softmax", "--cand_space", "R"], ["--rel_path_cap", "0", "--epochs", "25", "--patience", "6", "--num_workers", "12", "--seed", "42"]),
        ("ICEWS18", "results/crme_v3/extended/loss_cand_ablation/crme_icews18_bce_r.json", ["--loss_type", "bce", "--cand_space", "R"], ["--rel_path_cap", "0", "--epochs", "25", "--patience", "6", "--num_workers", "12", "--seed", "42"]),
    ]
    for ds, out_json, flags, recipe in phase3_plan:
        if ds not in selected_datasets:
            continue
        out_ckpt = _checkpoint_for_result(out_json)
        job = _make_job(py, ds, 42, recipe + flags, out_json, out_ckpt)
        job["expected"]["eval_filtered"] = True
        phase3_jobs.append((Path(out_json).stem, job))

    fewshot_jobs = []
    fewshot_specs = {"ICEWS14": (35, 8, 10), "ICEWS18": (25, 6, 12)}
    if "4" in phases:
        for ds, (ep, pat, nw) in fewshot_specs.items():
            if ds in selected_datasets:
                for seed in (42, 43, 44):
                    for model_kind in ("rme", "crme"):
                        fewshot_jobs.append(_fewshot_job(ds, seed, model_kind, ep, pat, nw))

    if args.dry_run:
        print("Cloud preflight passed. Planned subprocess commands follow.")
        planned = []
        if "1" in phases:
            planned += [(jid, job) for jid, job in phase1_jobs if not (args.skip_existing and _job_matches(job))]
        elif "2" in phases:
            # A direct Phase 2 launch also trains missing CRME anchors before evaluation.
            planned += [(jid, job) for jid, job in phase1_jobs if not _job_matches(job)]
        if "2" in phases and args.train_missing_rme:
            planned += [(jid, job) for jid, job in rme_jobs if not _job_matches(job)]
        if "3" in phases:
            planned += [(jid, job) for jid, job in phase3_jobs if not (args.skip_existing and _job_matches(job))]
        for jid, job in planned:
            print(f"[{jid}] {' '.join(_attach_resume(job['cmd'], jid, args.resume))}")
        fewshot_planned = []
        if fewshot_jobs:
            fs_path = REPO_ROOT / "results/crme_v3/extended/fewshot/fewshot_summary.json"
            try:
                fs_data = json.loads(fs_path.read_text(encoding="utf-8")) if fs_path.is_file() else {"datasets": {}}
            except (OSError, ValueError):
                fs_data = {"datasets": {}}
            for job in fewshot_jobs:
                if not (args.skip_existing and _fewshot_job_matches(fs_data, job)):
                    fewshot_planned.append(job)
                    print(f"[fewshot_{job['model']}] in-process dataset={job['dataset']} seed={job['seed']} "
                          f"epochs={job['epochs']} patience={job['patience']} num_workers={job['num_workers']} "
                          f"save_ckpt={job['ckpt']}")
        print(f"Planned subprocess count: {len(planned)}")
        print(f"Planned in-process few-shot count: {len(fewshot_planned)}")
        return

    os.makedirs("results/crme_v3/multiseed", exist_ok=True)
    os.makedirs("results/crme_v3/ablations", exist_ok=True)
    os.makedirs("results/crme_v3/extended/icews14", exist_ok=True)
    os.makedirs("results/crme_v3/extended/yago", exist_ok=True)
    os.makedirs("results/crme_v3/extended/loss_cand_ablation", exist_ok=True)
    os.makedirs("results/crme_v3/extended/fewshot", exist_ok=True)
    os.makedirs("checkpoints/crme_v3", exist_ok=True)

    # Run generated jobs only after read-only preflight has completed.
    if "1" in phases:
        print("\n================ PHASE 1: SELECTED BENCHMARKS x 3 SEEDS ================", flush=True)
        for jid, job in phase1_jobs:
            if args.skip_existing and _job_matches(job):
                print(f"[skip] {jid}: JSON config and checkpoint match", flush=True)
                continue
            run_cmd(_attach_resume(job["cmd"], jid, args.resume))

    # ==================== PHASE 2: UNIFIED COMPREHENSIVE EVAL & DIAGNOSTICS ====================
    if "2" in phases:
        # A direct Phase 2 launch is safe from an empty workspace. Fill missing CRME anchors
        # and RME baselines using the repository's clean v3 recipes before evaluating.
        for jid, job in phase1_jobs:
            if not _job_matches(job):
                run_cmd(_attach_resume(job["cmd"], jid, args.resume))
        if args.train_missing_rme:
            for jid, job in rme_jobs:
                if not _job_matches(job):
                    run_cmd(_attach_resume(job["cmd"], jid, args.resume))
        print("\n================ PHASE 2: 5-DATASET COMPREHENSIVE EVAL & DIAGNOSTICS ================", flush=True)
        comp_all = {"single_step": {}, "multi_step": {}, "crme_3seed": {}}
        interp_summary = {}

        rme_paths = {
            "ICEWS14": ("results/icews14_main.json", "checkpoints/icews14_main.pt"),
            "ICEWS18": ("results/icews18_main.json", "checkpoints/icews18_main.pt"),
            "GDELT": ("results/gdelt_tuned.json", "checkpoints/gdelt_tuned.pt"),
            "YAGO": ("results/yago_main.json", "checkpoints/yago_main.pt"),
            "WIKI": ("results/wiki_main.json", "checkpoints/wiki_main.pt"),
        }

        for ds in selected_datasets:
            dl = ds.lower()
            tkg = load_raw_tkg(ds)
            fdict = build_time_filter_dict(tkg)
            comp_all["single_step"][ds] = {}
            comp_all["multi_step"][ds] = {"cutoff_t": int(tkg["valid"][:, 3].max())}

            rme_j, rme_c = rme_paths[ds]
            crme_j = f"results/crme_v3/crme_v3_{dl}.json"
            crme_c = f"checkpoints/crme_v3/crme_v3_{dl}.pt"

            for proto in ("single_step", "multi_step"):
                r_res, r_rks, pd_r, _ = eval_model_full(ds, tkg, rme_j, rme_c, False, proto, device, fdict)
                c_res, c_rks, pd_c, cm_c = eval_model_full(ds, tkg, crme_j, crme_c, True, proto, device, fdict)
                comp_all[proto][ds]["rme"] = r_res
                comp_all[proto][ds]["crme"] = c_res

                if proto == "single_step":
                    # Path-regime breakdown (1-hop, multi-hop, no-HT+pair, cold-start) + diagnostics
                    pl_r = torch.from_numpy(pd_r["test_path_lens"])
                    rc_r = torch.from_numpy(pd_r["test_path_reached"])
                    has_ht = ((pl_r > 0) & (rc_r > 0)).any(dim=1)
                    has_1h = ((pl_r == 1) & (rc_r > 0)).any(dim=1)
                    has_mh = has_ht & (~has_1h)
                    no_ht = ~has_ht
                    has_lp = torch.from_numpy(cm_c["test_pair_summary"][:, 0] > 0.5)
                    n_te = len(tkg["test"])
                    subs = {}
                    for sk, sm in [("1hop", has_1h), ("multihop", has_mh), ("no_ht_pair", no_ht & has_lp), ("cold_start", no_ht & (~has_lp))]:
                        cnt = int(sm.sum().item())
                        if cnt > 0:
                            subs[sk] = {
                                "n": cnt, "pct": float(cnt / n_te * 100.0),
                                "rme_mrr": float((1.0 / r_rks[sm]).mean().item()),
                                "crme_mrr": float((1.0 / c_rks[sm]).mean().item()),
                            }
                    interp_summary[ds] = {
                        "subsets": subs,
                        "diagnostics": c_res["diagnostics"],
                    }
                    dg = c_res["diagnostics"]
                    st1 = dg.get("stage1_confidence", {})
                    gr = dg["gamma_rec"]
                    print(f"  [DIAG {ds:7s}] Raw={c_res['raw']['mrr']*100:.2f}% Flt={c_res['filtered']['mrr']*100:.2f}% | "
                          f"Pearson(z,d)={st1.get('pearson_z_delta',0):.3f} c_hat={st1.get('c_hat_mean',0):.3f}+/-{st1.get('c_hat_std',0):.3f} | "
                          f"g_rec={gr['pair_present_mean']:.2f}+/-{gr['pair_present_std']:.2f} [{gr['pair_present_min']:.2f},{gr['pair_present_max']:.2f}] (abs={gr['pair_absent_max']:.4f})", flush=True)

            # 3-seed aggregation
            s_js = [json.load(open(crme_j))["test"]]
            for sd in (43, 44):
                s_js.append(json.load(open(f"results/crme_v3/multiseed/{dl}_crme_v3_s{sd}.json"))["test"])
            comp_all["crme_3seed"][ds] = {
                m: {"mean": float(np.mean([x[m] for x in s_js])), "std": float(np.std([x[m] for x in s_js])), "per_seed": [float(x[m]) for x in s_js]}
                for m in ("mrr", "hits1", "hits3", "hits10", "filtered_mrr", "filtered_hits1", "filtered_hits3", "filtered_hits10")
            }

        _atomic_json_dump(comp_all, "results/crme_v3/extended/comprehensive_eval_summary.json")
        _atomic_json_dump(interp_summary, "results/crme_v3/extended/interpretability_summary.json")
        if "ICEWS18" in comp_all["single_step"]:
            _atomic_json_dump({
                "single_step": comp_all["single_step"]["ICEWS18"],
                "multi_step": comp_all["multi_step"]["ICEWS18"],
                "crme_3seed": comp_all["crme_3seed"]["ICEWS18"],
            }, "results/crme_v3/extended/icews18_comprehensive_eval.json")

    # ==================== PHASE 3: CORE ABLATIONS & BCE+R CHECK ====================
    if "3" in phases:
        print("\n================ PHASE 3: ABLATIONS & LOSS/SPACE CHECK (FIXED CRME) ================", flush=True)
        full_json = REPO_ROOT / "results/crme_v3/crme_v3_icews14.json"
        full_copy = REPO_ROOT / "results/crme_v3/ablations/icews14_V3_full.json"
        if full_json.is_file() and not full_copy.is_file():
            shutil.copy2(full_json, full_copy)
        for jid, job in phase3_jobs:
            run_cmd(job["cmd"])

        lc_path = "results/crme_v3/extended/loss_cand_ablation/loss_cand_ablation_summary.json"
        lc_old = json.load(open(lc_path, encoding="utf-8")) if os.path.isfile(lc_path) else {}
        lc_new = {
            "part_a_zero_retrain_2r_vs_r": {},
            "part_b_crme_retrain": {},
            "part_c_baselines_icews14": lc_old.get("part_c_baselines_icews14", {}),
        }
        for ds in selected_datasets:
            if ds not in comp_all.get("single_step", {}):
                continue
            ds_tkg = load_raw_tkg(ds)
            scores = comp_all["single_step"][ds]["crme"]
            lc_new["part_a_zero_retrain_2r_vs_r"][ds] = {
                "num_r": int(ds_tkg["num_r"]),
                "num_r_total": int(ds_tkg["num_r_total"]),
                "2R_raw": scores["raw"],
                "2R_filtered": scores["filtered"],
                "R_raw": scores["raw_rway"],
                "R_filtered": scores["filtered_rway"],
            }
        for ds in ("ICEWS14", "ICEWS18"):
            base_path = REPO_ROOT / f"results/crme_v3/crme_v3_{ds.lower()}.json"
            if ds in comp_all.get("single_step", {}) and base_path.is_file():
                bj = json.loads(base_path.read_text(encoding="utf-8"))
                lc_new["part_b_crme_retrain"][f"{ds}_softmax_2R"] = {
                    "dataset": ds, "loss_type": "softmax", "cand_space": "2R", "best_epoch": bj["best_epoch"],
                    "raw": comp_all["single_step"][ds]["crme"]["raw"],
                    "filtered": comp_all["single_step"][ds]["crme"]["filtered"],
                    "train_sec": bj["timing"]["train_sec"],
                }
        for key, filename in [
            ("ICEWS14_softmax_R", "crme_icews14_softmax_r.json"),
            ("ICEWS14_bce_2R", "crme_icews14_bce_2r.json"),
            ("ICEWS14_bce_R", "crme_icews14_bce_r.json"),
            ("ICEWS18_softmax_R", "crme_icews18_softmax_r.json"),
            ("ICEWS18_bce_R", "crme_icews18_bce_r.json"),
        ]:
            ds = "ICEWS14" if key.startswith("ICEWS14") else "ICEWS18"
            result_path = REPO_ROOT / f"results/crme_v3/extended/loss_cand_ablation/{filename}"
            if not result_path.is_file():
                continue
            result = json.loads(result_path.read_text(encoding="utf-8"))
            test = result["test"]
            _, loss_type, cand_space = key.split("_")
            lc_new["part_b_crme_retrain"][key] = {
                "dataset": ds, "loss_type": loss_type, "cand_space": cand_space,
                "best_epoch": result["best_epoch"],
                "raw": {m: test[m] for m in ("mrr", "hits1", "hits3", "hits10")},
                "filtered": {m: test[f"filtered_{m}"] for m in ("mrr", "hits1", "hits3", "hits10")},
                "train_sec": result["timing"]["train_sec"],
            }
        _atomic_json_dump(lc_new, lc_path)

    # ==================== PHASE 4: FEW-SHOT RELATIONS ====================
    if "4" in phases:
        print("\n================ PHASE 4: FEW-SHOT RELATIONS (RME + FIXED CRME, 3 SEEDS) ================", flush=True)
        fs_path = "results/crme_v3/extended/fewshot/fewshot_summary.json"
        fs_data = json.load(open(fs_path, encoding="utf-8")) if os.path.isfile(fs_path) else {
            "protocol": "HEDRA Appendix C.5 (20% relations, retain 20% few-relation train quadruples)",
            "datasets": {},
        }
        fs_data.setdefault("datasets", {})
        for ds, (ep, pat, nw) in fewshot_specs.items():
            if ds not in selected_datasets:
                continue
            tkg_full = load_raw_tkg(ds)
            fdict_full = build_time_filter_dict(tkg_full)
            ds_entry = fs_data["datasets"].setdefault(ds, {"per_seed": {}, "crme_agg": {}, "rme_agg": {}})
            ds_entry.setdefault("per_seed", {})
            crme_list, rme_list = [], []
            for seed in (42, 43, 44):
                tkg_few, test_few_mask, stats = make_fewshot_tkg(tkg_full, seed=seed)
                seed_entry = ds_entry["per_seed"].setdefault(str(seed), {"split_stats": stats})
                seed_entry.setdefault("split_stats", stats)
                for model_kind in ("rme", "crme"):
                    job = next(j for j in fewshot_jobs if j["dataset"] == ds and j["seed"] == seed and j["model"] == model_kind)
                    if args.skip_existing and _fewshot_job_matches(fs_data, job):
                        result = seed_entry[model_kind]
                    else:
                        result = train_and_eval_fewshot_model(
                            tkg_few, test_few_mask, fdict_full,
                            is_crme=(model_kind == "crme"), seed=seed,
                            epochs=ep, patience=pat, num_workers=nw, cache_dir="cache/fewshot", device=device,
                            save_ckpt_path=str(REPO_ROOT / job["ckpt"]),
                        )
                        seed_entry[model_kind] = result
                        seed_entry[f"{model_kind}_recipe"] = job["recipe"]
                    (rme_list if model_kind == "rme" else crme_list).append(result)
                    ds_entry[f"{model_kind}_agg"] = _agg_seeds(rme_list if model_kind == "rme" else crme_list)
                    _atomic_json_dump(fs_data, fs_path)
            if rme_list:
                ds_entry["rme_agg"] = _agg_seeds(rme_list)
            if crme_list:
                ds_entry["crme_agg"] = _agg_seeds(crme_list)
            _atomic_json_dump(fs_data, fs_path)

    print("\n================ SELECTED FIXED CRME PHASES COMPLETE ================", flush=True)
    if "2" in phases:
        for ds in selected_datasets:
            if ds not in comp_all.get("crme_3seed", {}):
                continue
            summary = comp_all["crme_3seed"][ds]
            print(f"  {ds:7s} | 3-seed Raw MRR={summary['mrr']['mean']*100:.2f}+/-{summary['mrr']['std']*100:.2f}% | "
                  f"Flt MRR={summary['filtered_mrr']['mean']*100:.2f}+/-{summary['filtered_mrr']['std']*100:.2f}% | "
                  f"MS Raw={comp_all['multi_step'][ds]['crme']['raw']['mrr']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
