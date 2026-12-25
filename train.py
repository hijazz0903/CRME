import os
import json
import time
import argparse
import random
import signal
import hashlib
import platform
import subprocess
import tempfile
import numpy as np
import torch

from crme.dataset import (
    CACHE_VERSION,
    DATASET_DIRS,
    load_raw_tkg,
    build_snapshot_csr,
    extract_or_load_paths,
    reverse_paths_batch,
)
from crme.causal_memory import (
    CAUSAL_CACHE_VERSION,
    extract_or_load_causal_memory,
    reverse_pair_batch,
    reverse_bridge_batch,
)
from crme.model import RME
from crme.evaluate import evaluate_split, build_time_filter_dict



def _atomic_json_dump(payload, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _atomic_torch_save(payload, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    os.close(fd)
    try:
        with open(tmp_path, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_fingerprint(args, paths_data, causal_mem):
    rel_dir = DATASET_DIRS.get(args.dataset, f"data/{args.dataset}")
    cwd_candidate = os.path.abspath(rel_dir)
    repo_candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_dir)
    data_dir = cwd_candidate if os.path.isdir(cwd_candidate) else repo_candidate
    data_hashes = {}
    for name in ("train.txt", "valid.txt", "test.txt", "stat.txt"):
        file_path = os.path.join(data_dir, name)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Cannot fingerprint dataset file: {file_path}")
        data_hashes[name] = _sha256_file(file_path)

    config = dict(vars(args))
    for key in ("save_json", "save_ckpt", "resume_ckpt", "resume_save_every"):
        config.pop(key, None)
    source_files = {
        name: _sha256_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), relpath))
        for name, relpath in {
            "train.py": "train.py", "dataset.py": "crme/dataset.py", "model.py": "crme/model.py",
            "causal_memory.py": "crme/causal_memory.py", "evaluate.py": "crme/evaluate.py",
        }.items()
    }
    payload = {
        "config": config,
        "dataset_sha256": data_hashes,
        "source_sha256": source_files,
        "path_cache_fingerprint": paths_data.get("cache_fingerprint", ""),
        "causal_cache_fingerprint": causal_mem.get("cache_fingerprint", "") if causal_mem is not None else "",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), payload


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _runtime_env(deterministic):
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            check=True, cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()
    except Exception:
        git_commit = "unknown"
    cuda_name = torch.version.cuda or ""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": cuda_name,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": gpu_name,
        "platform": platform.platform(),
        "deterministic": bool(deterministic),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "git_commit": git_commit or "unknown",
    }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval(args):
    if not (1 <= args.history_len <= 255):
        raise ValueError(f"--history_len must be in [1, 255] (uint8 path_dts bound), got {args.history_len}")
    if not (1 <= args.max_path_len <= 255):
        raise ValueError(f"--max_path_len must be in [1, 255], got {args.max_path_len}")
    if getattr(args, "batch_size", 1) < 1:
        raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}")
    if getattr(args, "eval_every", 1) < 1:
        raise ValueError(f"--eval_every must be >= 1, got {args.eval_every}")
    if getattr(args, "epochs", 1) < 1 or getattr(args, "patience", 1) < 1:
        raise ValueError("--epochs and --patience must be >= 1")
    if getattr(args, "resume_save_every", 1) < 1:
        raise ValueError("--resume_save_every must be >= 1")

    loss_type = getattr(args, "loss_type", "softmax")
    cand_space = getattr(args, "cand_space", "2R")
    if cand_space == "R" and args.query_dir == "both":
        raise ValueError("--cand_space R cannot be combined with --query_dir both")

    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("[Determinism] deterministic algorithms enabled with warn_only=True; CUDA atomic scatter/index operations may remain nondeterministic.", flush=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_total_start = time.time()

    is_crme = (args.model == "crme")
    is_crme_v2 = is_crme and (args.crme_version == "v2")
    is_crme_v3 = is_crme and (args.crme_version == "v3")
    use_crme_rules = (is_crme and (not args.no_crme_rules)) or args.use_crme_rules
    effective_ht_agg = ("confidence_v2" if (is_crme_v2 or is_crme_v3) else "confidence") if is_crme else args.ht_agg
    if is_crme_v3:
        effective_fusion = "multisource_v3"
    elif is_crme_v2 and args.fusion == "gate" and args.v2_stage2_gate in ("conf_3way", "conf_2way"):
        effective_fusion = args.v2_stage2_gate
    else:
        effective_fusion = args.fusion
    # Default max_shared_rels: 16 for CRME v1 (thesis R8), 0 (non-truncated) for CRME v2/v3 unless overridden
    if args.max_shared_rels is None:
        resolved_max_shared_rels = 0 if (is_crme_v2 or is_crme_v3) else 16
    else:
        resolved_max_shared_rels = args.max_shared_rels
    effective_max_shared_rels = resolved_max_shared_rels if use_crme_rules else 0

    print(f"\n{'='*76}")
    print(f"{args.model.upper()} ({args.crme_version if is_crme else 'base'}) | dataset={args.dataset} L={args.history_len} lambda={args.decay} "
          f"fusion={effective_fusion} ht_agg={effective_ht_agg} d={args.dim} bs={args.batch_size} lr={args.lr}")
    if is_crme:
        print(f"CRME opts | ver={args.crme_version} rules={use_crme_rules} tau={args.conf_tau} conf_lambda={args.conf_lambda} "
              f"baseline_sub={not args.no_baseline_sub} weak={args.max_weak_paths} "
              f"rel_cap={args.rel_path_cap} max_shared={effective_max_shared_rels} r3_drop={args.r3_drop_shortcut}")
        if is_crme_v2:
            print(f"CRME v2   | stage1={args.v2_stage1_mode} ctx={not args.no_v2_conf_ctx} "
                  f"conf_loss={args.v2_conf_loss} stage2={args.v2_stage2_gate}")
        elif is_crme_v3:
            print(f"CRME v3   | pair={not args.v3_no_pair} recur={not args.v3_no_recur} "
                  f"ent_long={not args.v3_no_ent_long} inter={not args.v3_no_inter} "
                  f"ht_conf={not args.v3_no_ht_conf} s2={args.v3_stage2_fusion} "
                  f"bridge={args.v3_use_bridge} adapt_gamma={args.adaptive_gammas} "
                  f"proto={args.eval_protocol} conf_loss={args.v2_conf_loss}")
    print(f"{'='*76}")

    # 1. Load dataset & build CSR for shared-head / shared-tail paths (CRME Rule R8 when enabled)
    tkg = load_raw_tkg(args.dataset)
    if len(tkg["train"]) == 0 or len(tkg["valid"]) == 0 or len(tkg["test"]) == 0:
        raise ValueError(
            f"Dataset {args.dataset} has an empty split: "
            f"train={len(tkg['train'])}, valid={len(tkg['valid'])}, test={len(tkg['test'])}"
        )
    history_cutoff_t = -1
    exclude_test_history = False
    if args.eval_protocol == "multi_step":
        # Strict multi-step forecasting: exclude test split at source level AND freeze at end of valid split
        exclude_test_history = True
        if len(tkg["valid"]) > 0:
            history_cutoff_t = int(tkg["valid"][:, 3].max())
        elif len(tkg["train"]) > 0:
            history_cutoff_t = int(tkg["train"][:, 3].max())
        else:
            history_cutoff_t = -1
        print(f"[Multi-Step Protocol] Source-excluding test split & freezing history at t <= {history_cutoff_t}")

    csr = build_snapshot_csr(
        tkg,
        unique_relations=args.unique_shared,
        max_shared_rels=effective_max_shared_rels,
        remove_self_loops=use_crme_rules,
        history_cutoff_t=history_cutoff_t,
        exclude_test_history=exclude_test_history,
    )

    # 2. Extract (or load cached) Controlled Random Walk H-T paths (+ CRME Rules R1-R10)
    paths_data = extract_or_load_paths(
        tkg,
        history_len=args.history_len,
        max_paths=args.max_paths,
        max_path_len=args.max_path_len,
        rho=args.rho,
        num_walks=args.num_walks,
        max_neg=args.max_neg,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
        force_recompute=args.recompute_paths,
        crme_rules=use_crme_rules,
        max_weak_paths=args.max_weak_paths,
        rel_path_cap=args.rel_path_cap,
        r3_drop_shortcut=args.r3_drop_shortcut,
        history_cutoff_t=history_cutoff_t,
        exclude_test_history=exclude_test_history,
    )
    extract_sec = float(paths_data["extract_time"][0])
    print(f"Data loaded: E={tkg['num_e']}, R={tkg['num_r']} (2R={tkg['num_r_total']}), T={tkg['num_t']} | "
          f"train={len(tkg['train']):,}, valid={len(tkg['valid']):,}, test={len(tkg['test']):,} | "
          f"path_extract={extract_sec:.1f}s (cached={paths_data['loaded_from_cache']})")

    tr_rc = paths_data["train_path_reached"]
    te_rc = paths_data["test_path_reached"]
    tr_pl = paths_data["train_path_lens"]
    weak_cnt = ((tr_pl > 0) & (tr_rc == 0)).sum(1).mean()
    print(f"H-T reached coverage: train={(tr_rc.sum(1)>0).mean():.3f} (avg reached={tr_rc.sum(1).mean():.2f}, avg weak={weak_cnt:.2f}), "
          f"test={(te_rc.sum(1)>0).mean():.3f} (avg reached={te_rc.sum(1).mean():.2f})")

    total_slots = tr_pl.shape[1]

    # 2b. For CRME-v3: extract or load strictly causal (t' < t_q) multi-scale pair & entity memory
    causal_mem = None
    causal_extract_sec = 0.0
    if is_crme_v3:
        pair_gammas = tuple(float(x) for x in args.pair_gammas.split(","))
        ent_gammas = tuple(float(x) for x in args.ent_gammas.split(","))
        causal_mem = extract_or_load_causal_memory(
            tkg,
            max_pair_rels=args.v3_max_pair_rels,
            max_ent_rels=args.v3_max_ent_rels,
            pair_gammas=pair_gammas,
            ent_gammas=ent_gammas,
            cache_dir=args.cache_dir,
            force_recompute=args.recompute_paths,
            history_cutoff_t=history_cutoff_t,
            extract_bridges=args.v3_use_bridge,
            max_bridges=args.v3_max_bridges,
            adaptive_gammas=args.adaptive_gammas,
            exclude_test_history=exclude_test_history,
        )
        causal_extract_sec = float(causal_mem["extract_time"][0])
        pair_cov_tr = float((causal_mem["train_pair_summary"][:, 0] > 0).mean())
        pair_cov_te = float((causal_mem["test_pair_summary"][:, 0] > 0).mean())
        br_msg = ""
        if args.v3_use_bridge:
            br_cov_te = float((causal_mem["test_bridge_summary"][:, 0] > 0).mean())
            br_msg = f", bridge_test={br_cov_te:.3f}"
        print(f"Causal memory loaded (cached={causal_mem['loaded_from_cache']}, extract={causal_extract_sec:.1f}s) | "
              f"pair coverage: train={pair_cov_tr:.3f}, test={pair_cov_te:.3f}{br_msg}")

    # 3. Build model
    model = RME(
        num_r_total=tkg["num_r_total"],
        num_e=tkg["num_e"],
        num_t=tkg["num_t"],
        csr=csr,
        dim=args.dim,
        history_len=args.history_len,
        decay_lambda=args.decay,
        max_paths=total_slots,
        fusion_mode=args.fusion,
        ht_agg=effective_ht_agg,
        dropout=args.dropout,
        tie_decoder=args.tie_decoder,
        model_type=args.model,
        conf_tau=args.conf_tau,
        conf_lambda=args.conf_lambda,
        use_baseline_sub=(not args.no_baseline_sub),
        crme_version=args.crme_version,
        v2_stage1_mode=args.v2_stage1_mode,
        v2_conf_ctx=(not args.no_v2_conf_ctx),
        v2_conf_loss=args.v2_conf_loss,
        v2_stage2_gate=args.v2_stage2_gate,
        causal_mem=causal_mem,
        v3_use_pair=(not args.v3_no_pair),
        v3_use_recur=(not args.v3_no_recur),
        v3_use_ent_long=(not args.v3_no_ent_long),
        v3_use_inter=(not args.v3_no_inter),
        v3_use_ht_conf=(not args.v3_no_ht_conf),
        v3_stage2_fusion=args.v3_stage2_fusion,
        v3_use_bridge=args.v3_use_bridge,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,} | device={device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config_fingerprint, fingerprint_payload = _training_fingerprint(args, paths_data, causal_mem)
    start_epoch = 1
    train_sec_accum = 0.0
    if args.resume_ckpt and os.path.isfile(args.resume_ckpt):
        # Full resume checkpoints are trusted local training artifacts. This is the only load path
        # using weights_only=False. Inference --save_ckpt files remain pure state_dict payloads.
        resume_state = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        if resume_state.get("config_fingerprint") != config_fingerprint:
            raise ValueError(
                "Resume checkpoint config_fingerprint mismatch. The dataset, path/causal cache, or "
                "training configuration differs from the checkpoint. Start a fresh resume file or "
                "restore the matching configuration."
            )
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        best_val_mrr = float(resume_state["best_val"])
        best_epoch = int(resume_state["best_epoch"])
        best_state = resume_state["best_state"]
        no_improve = int(resume_state["no_improve"])
        start_epoch = int(resume_state["epoch"]) + 1
        train_sec_accum = float(resume_state.get("train_sec_accum", 0.0))
        _restore_rng_state(resume_state["rng_state"])
        print(f"[Resume] restored epoch {start_epoch - 1}; continuing at epoch {start_epoch}", flush=True)
    elif args.resume_ckpt:
        print(f"[Resume] no checkpoint at {args.resume_ckpt}; starting a new run", flush=True)

    train_quads = tkg["train"]
    tr_pr = paths_data["train_path_rels"]
    tr_pd = paths_data["train_path_dts"]
    tr_nf = paths_data["train_neg_fwd"]
    tr_ni = paths_data["train_neg_inv"]
    n_train = len(train_quads)
    num_r = tkg["num_r"]

    bidirectional_queries = (args.query_dir == "both")
    quad_bs = max(1, args.batch_size // 2) if bidirectional_queries else args.batch_size

    if start_epoch == 1:
        best_val_mrr = -1.0
        best_epoch = 0
        best_state = None
        no_improve = 0

    stop_signal = {"signum": None}
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    def _request_graceful_stop(signum, _frame):
        if stop_signal["signum"] is None:
            stop_signal["signum"] = signum
            print(f"[Signal] received {signum}; finishing the current epoch before checkpointing", flush=True)
    signal.signal(signal.SIGINT, _request_graceful_stop)
    signal.signal(signal.SIGTERM, _request_graceful_stop)

    train_session_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        perm = np.random.permutation(n_train)
        total_loss = 0.0
        total_conf_loss = 0.0
        total_samples = 0
        ep_t0 = time.time()

        for start in range(0, n_train, quad_bs):
            idx = perm[start:start + quad_bs]
            q = train_quads[idx]

            e_s = torch.from_numpy(q[:, 0]).long().to(device, non_blocking=True)
            r_gt = torch.from_numpy(q[:, 1]).long().to(device, non_blocking=True)
            e_o = torch.from_numpy(q[:, 2]).long().to(device, non_blocking=True)
            t_q = torch.from_numpy(q[:, 3]).long().to(device, non_blocking=True)

            pr_f = torch.from_numpy(tr_pr[idx]).long().to(device, non_blocking=True)
            pd_f = torch.from_numpy(tr_pd[idx]).long().to(device, non_blocking=True)
            pl_f = torch.from_numpy(tr_pl[idx]).long().to(device, non_blocking=True)
            rc_f = torch.from_numpy(tr_rc[idx]).long().to(device, non_blocking=True)
            nf = torch.from_numpy(tr_nf[idx]).long().to(device, non_blocking=True)

            if bidirectional_queries:
                ni = torch.from_numpy(tr_ni[idx]).long().to(device, non_blocking=True)
                # Only reverse reached H-T closed paths; mask out unreached forward weak paths
                # so reversed inverse queries never receive walks that do not start at e_o.
                pr_i, pd_i, pl_i = reverse_paths_batch(pr_f, pd_f, pl_f, num_r, path_reached=rc_f)
                rc_i = torch.where(rc_f > 0, rc_f, torch.zeros_like(rc_f))
                b_es = torch.cat([e_s, e_o], dim=0)
                b_eo = torch.cat([e_o, e_s], dim=0)
                b_tq = torch.cat([t_q, t_q], dim=0)
                b_r = torch.cat([r_gt, r_gt + num_r], dim=0)
                b_pr = torch.cat([pr_f, pr_i], dim=0)
                b_pd = torch.cat([pd_f, pd_i], dim=0)
                b_pl = torch.cat([pl_f, pl_i], dim=0)
                b_rc = torch.cat([rc_f, rc_i], dim=0)
                b_neg = torch.cat([nf, ni], dim=0)
            else:
                b_es, b_eo, b_tq, b_r = e_s, e_o, t_q, r_gt
                b_pr, b_pd, b_pl, b_rc, b_neg = pr_f, pd_f, pl_f, rc_f, nf

            kw_pair = {}
            if causal_mem is not None and not args.v3_no_pair:
                p_rf = torch.from_numpy(causal_mem["train_pair_rels"][idx]).long().to(device, non_blocking=True)
                p_ff = torch.from_numpy(causal_mem["train_pair_feats"][idx]).float().to(device, non_blocking=True)
                p_sf = torch.from_numpy(causal_mem["train_pair_summary"][idx]).float().to(device, non_blocking=True)
                if bidirectional_queries:
                    p_ri, p_fi, p_si = reverse_pair_batch(p_rf, p_ff, p_sf, num_r)
                    kw_pair.update({
                        "pair_rels": torch.cat([p_rf, p_ri], dim=0),
                        "pair_feats": torch.cat([p_ff, p_fi], dim=0),
                        "pair_summary": torch.cat([p_sf, p_si], dim=0),
                    })
                else:
                    kw_pair.update({"pair_rels": p_rf, "pair_feats": p_ff, "pair_summary": p_sf})
            if causal_mem is not None and args.v3_use_bridge:
                b_rf = torch.from_numpy(causal_mem["train_bridge_rels"][idx]).long().to(device, non_blocking=True)
                b_ff = torch.from_numpy(causal_mem["train_bridge_feats"][idx]).float().to(device, non_blocking=True)
                b_sf = torch.from_numpy(causal_mem["train_bridge_summary"][idx]).float().to(device, non_blocking=True)
                if bidirectional_queries:
                    b_ri, b_fi, b_si = reverse_bridge_batch(b_rf, b_ff, b_sf, num_r)
                    kw_pair.update({
                        "bridge_rels": torch.cat([b_rf, b_ri], dim=0),
                        "bridge_feats": torch.cat([b_ff, b_fi], dim=0),
                        "bridge_summary": torch.cat([b_sf, b_si], dim=0),
                    })
                else:
                    kw_pair.update({"bridge_rels": b_rf, "bridge_feats": b_ff, "bridge_summary": b_sf})

            optimizer.zero_grad(set_to_none=True)
            scores, aux = model(b_es, b_eo, b_tq, b_pr, b_pd, b_pl, path_reached=b_rc, return_aux=True, **kw_pair)
            loss, _, conf_loss_step = model.compute_loss(
                scores, b_r, b_neg, neg_weight=args.neg_weight, aux=aux, return_components=True,
                loss_type=loss_type, cand_space=cand_space,
            )
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            bs_cur = b_r.numel()
            total_loss += loss.item() * bs_cur
            if is_crme and args.conf_lambda > 0:
                total_conf_loss += conf_loss_step.detach().item() * bs_cur
            total_samples += bs_cur

        avg_loss = total_loss / max(1, total_samples)
        avg_conf = total_conf_loss / max(1, total_samples)
        ep_time = time.time() - ep_t0

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_pair_kw = {}
            if causal_mem is not None and not args.v3_no_pair:
                val_pair_kw.update({
                    "pair_rels": causal_mem["valid_pair_rels"],
                    "pair_feats": causal_mem["valid_pair_feats"],
                    "pair_summary": causal_mem["valid_pair_summary"],
                })
            if causal_mem is not None and args.v3_use_bridge:
                val_pair_kw.update({
                    "bridge_rels": causal_mem["valid_bridge_rels"],
                    "bridge_feats": causal_mem["valid_bridge_feats"],
                    "bridge_summary": causal_mem["valid_bridge_summary"],
                })
            val_metrics = evaluate_split(
                model,
                tkg["valid"],
                paths_data["valid_path_rels"],
                paths_data["valid_path_dts"],
                paths_data["valid_path_lens"],
                num_r,
                device,
                batch_size=args.batch_size,
                bidirectional=bidirectional_queries,
                path_reached=paths_data["valid_path_reached"],
                cand_space=cand_space,
                **val_pair_kw,
            )
            val_mrr = val_metrics["mrr"]
            improved = ""
            if val_mrr > best_val_mrr + 1e-5:
                best_val_mrr = val_mrr
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
                improved = " *"
            else:
                no_improve += 1

            conf_str = f" conf_bce={avg_conf:.4f}" if is_crme else ""
            print(
                f"Epoch {epoch:03d} | loss={avg_loss:.4f}{conf_str} | "
                f"val MRR={val_mrr:.4f} H@1={val_metrics['hits1']:.4f} "
                f"H@3={val_metrics['hits3']:.4f} H@10={val_metrics['hits10']:.4f} | "
                f"{ep_time:.1f}s{improved}",
                flush=True,
            )
            stop_early = no_improve >= args.patience
            if stop_early:
                print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, best val MRR={best_val_mrr:.4f})")
        else:
            stop_early = False

        train_sec_accum += time.time() - ep_t0
        should_save_resume = bool(args.resume_ckpt) and (
            epoch % args.resume_save_every == 0 or stop_signal["signum"] is not None or stop_early
        )
        if should_save_resume:
            _atomic_torch_save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val": best_val_mrr,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "no_improve": no_improve,
                "train_sec_accum": train_sec_accum,
                "rng_state": _capture_rng_state(),
                "config_fingerprint": config_fingerprint,
                "config_fingerprint_payload": fingerprint_payload,
            }, args.resume_ckpt)
        if stop_signal["signum"] is not None:
            signum = stop_signal["signum"]
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
            print(f"[Signal] epoch {epoch} safely checkpointed; exiting with status {128 + signum}", flush=True)
            raise SystemExit(128 + signum)
        if stop_early:
            break

    signal.signal(signal.SIGINT, old_sigint)
    signal.signal(signal.SIGTERM, old_sigterm)
    train_sec = train_sec_accum

    # 4. Load best checkpoint and evaluate on test set
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    t_eval_start = time.time()
    val_pair_kw = {}
    test_pair_kw = {}
    if causal_mem is not None and not args.v3_no_pair:
        val_pair_kw.update({
            "pair_rels": causal_mem["valid_pair_rels"],
            "pair_feats": causal_mem["valid_pair_feats"],
            "pair_summary": causal_mem["valid_pair_summary"],
        })
        test_pair_kw.update({
            "pair_rels": causal_mem["test_pair_rels"],
            "pair_feats": causal_mem["test_pair_feats"],
            "pair_summary": causal_mem["test_pair_summary"],
        })
    if causal_mem is not None and args.v3_use_bridge:
        val_pair_kw.update({
            "bridge_rels": causal_mem["valid_bridge_rels"],
            "bridge_feats": causal_mem["valid_bridge_feats"],
            "bridge_summary": causal_mem["valid_bridge_summary"],
        })
        test_pair_kw.update({
            "bridge_rels": causal_mem["test_bridge_rels"],
            "bridge_feats": causal_mem["test_bridge_feats"],
            "bridge_summary": causal_mem["test_bridge_summary"],
        })
    fdict = build_time_filter_dict(tkg) if args.eval_filtered else None
    val_final = evaluate_split(
        model,
        tkg["valid"],
        paths_data["valid_path_rels"],
        paths_data["valid_path_dts"],
        paths_data["valid_path_lens"],
        num_r,
        device,
        batch_size=args.batch_size,
        bidirectional=bidirectional_queries,
        path_reached=paths_data["valid_path_reached"],
        filter_dict=fdict,
        cand_space=cand_space,
        **val_pair_kw,
    )
    test_final = evaluate_split(
        model,
        tkg["test"],
        paths_data["test_path_rels"],
        paths_data["test_path_dts"],
        paths_data["test_path_lens"],
        num_r,
        device,
        batch_size=args.batch_size,
        bidirectional=bidirectional_queries,
        path_reached=paths_data["test_path_reached"],
        filter_dict=fdict,
        cand_space=cand_space,
        **test_pair_kw,
    )
    eval_sec = time.time() - t_eval_start
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    print(f"\n[TEST RESULT] {args.model.upper()} {args.dataset} "
          f"(L={args.history_len}, lambda={args.decay}, fusion={effective_fusion}, ht_agg={effective_ht_agg}, "
          f"loss={loss_type}, cand={cand_space})")
    print(f"  Raw Eval : MRR={test_final['mrr']:.4f}  Hits@1={test_final['hits1']:.4f}  "
          f"Hits@3={test_final['hits3']:.4f}  Hits@10={test_final['hits10']:.4f}")
    if fdict is not None:
        print(f"  Filt Eval: MRR={test_final['filtered_mrr']:.4f}  Hits@1={test_final['filtered_hits1']:.4f}  "
              f"Hits@3={test_final['filtered_hits3']:.4f}  Hits@10={test_final['filtered_hits10']:.4f}")
    print(f"  Timing   : extract={extract_sec:.1f}s, causal_extract={causal_extract_sec:.1f}s, "
          f"train={train_sec:.1f}s, eval={eval_sec:.1f}s, "
          f"total_with_extract={extract_sec + causal_extract_sec + train_sec + eval_sec:.1f}s | peak_vram={peak_gpu_mb:.1f}MB")

    saved_cfg = dict(vars(args))
    saved_cfg["requested_ht_agg"] = args.ht_agg
    saved_cfg["ht_agg"] = effective_ht_agg
    saved_cfg["requested_fusion"] = args.fusion
    saved_cfg["fusion"] = effective_fusion
    saved_cfg["max_shared_rels"] = resolved_max_shared_rels
    saved_cfg["effective_use_crme_rules"] = use_crme_rules
    saved_cfg["effective_max_weak_paths"] = args.max_weak_paths if use_crme_rules else 0
    saved_cfg["effective_rel_path_cap"] = args.rel_path_cap if use_crme_rules else 0
    saved_cfg["effective_max_shared_rels"] = effective_max_shared_rels
    saved_cfg["effective_remove_self_loops"] = use_crme_rules
    saved_cfg["effective_r3_drop_shortcut"] = bool(args.r3_drop_shortcut) if use_crme_rules else False
    saved_cfg["tie_policy"] = "average"
    saved_cfg["history_cutoff_t"] = int(history_cutoff_t)
    saved_cfg["exclude_test_history"] = bool(exclude_test_history)
    saved_cfg["cache_version"] = CACHE_VERSION
    saved_cfg["cache_path"] = paths_data.get("cache_path", "")
    saved_cfg["cache_fingerprint"] = paths_data.get("cache_fingerprint", "")
    if causal_mem is not None:
        saved_cfg["causal_cache_version"] = CAUSAL_CACHE_VERSION
        saved_cfg["causal_cache_path"] = causal_mem.get("cache_path", "")
        saved_cfg["causal_cache_fingerprint"] = causal_mem.get("cache_fingerprint", "")
    saved_cfg["split_dedup_removed"] = tkg.get("split_dedup_removed", {"valid_removed": 0, "test_removed": 0})

    out = {
        "config": saved_cfg,
        "env": _runtime_env(args.deterministic),
        "n_params": int(n_params),
        "peak_gpu_mb": peak_gpu_mb,
        "best_epoch": best_epoch,
        "valid": val_final,
        "test": test_final,
        "timing": {
            "extract_sec": extract_sec,
            "causal_extract_sec": causal_extract_sec,
            "train_sec": train_sec,
            "eval_sec": eval_sec,
            "total_with_extract_sec": extract_sec + causal_extract_sec + train_sec + eval_sec,
            "wall_sec": time.time() - t_total_start,
        },
    }

    if args.save_json:
        _atomic_json_dump(out, args.save_json)

    if args.save_ckpt and best_state is not None:
        # Preserve the weights_only=True-compatible inference checkpoint format.
        _atomic_torch_save(best_state, args.save_ckpt)

    return out


def parse_args():
    p = argparse.ArgumentParser(description="RME & CRME for Extrapolative TKG Relation Reasoning")
    p.add_argument("--model", type=str, default="rme", choices=["rme", "crme"])
    p.add_argument("--dataset", type=str, default="YAGO", choices=["YAGO", "ICEWS14", "ICEWS18", "WIKI", "GDELT", "GDELT_REGCN", "GDELT_500"])
    p.add_argument("--history_len", type=int, default=3)
    p.add_argument("--decay", type=float, default=0.9)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--max_paths", type=int, default=8)
    p.add_argument("--max_path_len", type=int, default=4)
    p.add_argument("--num_walks", type=int, default=16)
    p.add_argument("--max_neg", type=int, default=5)
    p.add_argument("--fusion", type=str, default="gate", choices=["gate", "main", "mean", "concat"])
    p.add_argument("--ht_agg", type=str, default="len-weight", choices=["len-weight", "mean", "concat", "self-attn", "w-mean", "attn", "confidence"])
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=5000)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--neg_weight", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--recompute_paths", action="store_true")
    p.add_argument("--unique_shared", action="store_true")
    p.add_argument("--tie_decoder", action="store_true")
    p.add_argument("--query_dir", type=str, default="forward", choices=["forward", "both"])

    # CRME-specific options (Chapter 4: Rules R1-R10, Pseudo-labels, Confidence Head, Stage-1 Agg)
    p.add_argument("--crme_version", type=str, default="v1", choices=["v1", "v2", "v3"], help="CRME formulation: v1 (thesis), v2 (Stage-1/2), or v3 (multi-scale causal)")
    p.add_argument("--v2_stage1_mode", type=str, default="prior_logit", choices=["prior_logit", "logit_only", "len_weight"], help="CRME v2 Stage-1 logit aggregation mode")
    p.add_argument("--no_v2_conf_ctx", action="store_true", help="CRME v2 ablation: disable query-context & structural features in ConfidenceHead")
    p.add_argument("--v2_conf_loss", type=str, default="counterfactual", choices=["counterfactual", "mean_sub", "none"], help="CRME v2/v3 confidence supervision loss")
    p.add_argument("--v2_stage2_gate", type=str, default="conf_3way", choices=["conf_3way", "conf_2way", "orig_gate"], help="CRME v2 Stage-2 gating mode")
    # CRME-v3 ablation & extension switches
    p.add_argument("--v3_max_pair_rels", type=int, default=12, help="CRME v3: top-K causal pair historical relations per query")
    p.add_argument("--v3_max_ent_rels", type=int, default=16, help="CRME v3: top-K causal entity role profile relations per (entity, t)")
    p.add_argument("--v3_no_pair", action="store_true", help="CRME v3 ablation: disable long-range causal pair history branch")
    p.add_argument("--v3_no_recur", action="store_true", help="CRME v3 ablation: disable direct/reciprocal causal recurrence residual")
    p.add_argument("--v3_no_ent_long", action="store_true", help="CRME v3 ablation: disable multi-scale long-range causal entity role profile")
    p.add_argument("--v3_no_inter", action="store_true", help="CRME v3 ablation: disable head-tail role interaction & residual refinement")
    p.add_argument("--v3_no_ht_conf", action="store_true", help="CRME v3 ablation: replace CRME Stage-1 confidence with plain len-weight")
    p.add_argument("--v3_stage2_fusion", type=str, default="conf_gate", choices=["conf_gate", "plain_gate", "mean", "concat"], help="CRME v3 Stage-2 multi-source fusion mode")
    p.add_argument("--v3_use_bridge", action="store_true", help="CRME v3: enable strictly causal long-range 2-hop common-neighbor bridge branch")
    p.add_argument("--v3_max_bridges", type=int, default=8, help="CRME v3: max causal 2-hop bridges per query")
    p.add_argument("--pair_gammas", type=str, default="0.85,0.97,0.995", help="CRME v3: 3 comma-separated pairwise exponential decay factors")
    p.add_argument("--ent_gammas", type=str, default="0.95,0.995", help="CRME v3: 2 comma-separated entity profile exponential decay factors")
    p.add_argument("--adaptive_gammas", action="store_true", help="CRME v3: automatically compute horizon-normalized pair/entity decay factors from T")
    p.add_argument("--eval_protocol", type=str, default="single_step", choices=["single_step", "multi_step"], help="Evaluation protocol: single_step rolling or multi_step frozen history")
    p.add_argument("--eval_filtered", action="store_true", help="Also compute and save time-aware filtered ranking metrics")
    p.add_argument("--loss_type", type=str, default="softmax", choices=["softmax", "bce"], help="Prediction loss: softmax (RME/CRME default) or bce (HEDRA Eq. 16 independent sigmoid BCE)")
    p.add_argument("--cand_space", type=str, default="2R", choices=["2R", "R"], help="Candidate relation space: 2R (forward+inverse, default) or R (forward-only)")
    p.add_argument("--conf_tau", type=float, default=1.0, help="Temperature tau for CRME confidence pseudo-labels (Eq. 4.5)")
    p.add_argument("--conf_lambda", type=float, default=0.1, help="Multi-task loss weight lambda for L_conf (Eq. 4.13)")
    p.add_argument("--no_baseline_sub", action="store_true", help="Ablation: disable mean-baseline subtraction in Delta_p")
    p.add_argument("--no_crme_rules", action="store_true", help="Ablation: disable CRME R1-R10 path quality control rules")
    p.add_argument("--use_crme_rules", action="store_true", help="Ablation: enable CRME R1-R10 path quality control rules for RME")
    p.add_argument("--max_weak_paths", type=int, default=2, help="CRME Rule R9: unreached weak-evidence path slots per training query")
    p.add_argument("--rel_path_cap", type=int, default=0, help="CRME Rule R7: per-relation cumulative training path budget (0=unlimited)")
    p.add_argument("--max_shared_rels", type=int, default=None, help="CRME Rule R8: max distinct relations per (entity, t) shared slot (default: 16 for v1, 0 for v2)")
    p.add_argument("--r3_drop_shortcut", action="store_true", help="CRME Rule R3: drop exact-match 1-hop target edge during training")

    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save_json", type=str, default="")
    p.add_argument("--save_ckpt", type=str, default="")
    p.add_argument("--resume_ckpt", type=str, default="", help="Optional atomic full-state checkpoint path for epoch-level resume")
    p.add_argument("--resume_save_every", type=int, default=1, help="Save full resume state every N completed epochs")
    p.add_argument("--deterministic", action="store_true", help="Enable deterministic PyTorch algorithms where supported (warn only for CUDA atomics)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_eval(args)
