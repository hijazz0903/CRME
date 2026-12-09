import os
import json
import time
import argparse
import random
import numpy as np
import torch

from crme.dataset import (
    CACHE_VERSION,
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
from crme.model import CRME
from crme.evaluate import evaluate_split, build_time_filter_dict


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

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    t_total_start = time.time()

    use_rules = not args.no_rules
    eff_max_shared = args.max_shared_rels if use_rules else 0

    print(f"\n{'='*78}")
    print(
        f"CRME | dataset={args.dataset} L={args.history_len} lambda={args.decay} "
        f"d={args.dim} bs={args.batch_size} lr={args.lr} proto={args.eval_protocol}"
    )
    print(
        f"Opts | pair={not args.no_pair} recur={not args.no_recur} ent_long={not args.no_ent_long} "
        f"inter={not args.no_inter} ht_conf={not args.no_ht_conf} s2={args.stage2_fusion} "
        f"bridge={args.use_bridge} adapt_gamma={args.adaptive_gammas} rel_cap={args.rel_path_cap}"
    )
    print(f"{'='*78}")

    tkg = load_raw_tkg(args.dataset, data_root=getattr(args, "data_dir", ""))
    history_cutoff_t = -1
    exclude_test_history = False
    if args.eval_protocol == "multi_step":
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
        max_shared_rels=eff_max_shared,
        remove_self_loops=use_rules,
        history_cutoff_t=history_cutoff_t,
        exclude_test_history=exclude_test_history,
    )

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
        crme_rules=use_rules,
        max_weak_paths=args.max_weak_paths,
        rel_path_cap=args.rel_path_cap,
        r3_drop_shortcut=args.r3_drop_shortcut,
        history_cutoff_t=history_cutoff_t,
        exclude_test_history=exclude_test_history,
    )
    extract_sec = float(paths_data["extract_time"][0])

    pair_gammas = tuple(float(x) for x in args.pair_gammas.split(","))
    ent_gammas = tuple(float(x) for x in args.ent_gammas.split(","))
    causal_mem = extract_or_load_causal_memory(
        tkg,
        max_pair_rels=args.max_pair_rels,
        max_ent_rels=args.max_ent_rels,
        pair_gammas=pair_gammas,
        ent_gammas=ent_gammas,
        cache_dir=args.cache_dir,
        force_recompute=args.recompute_paths,
        history_cutoff_t=history_cutoff_t,
        extract_bridges=args.use_bridge,
        max_bridges=args.max_bridges,
        adaptive_gammas=args.adaptive_gammas,
        exclude_test_history=exclude_test_history,
    )

    tr_rc = paths_data["train_path_reached"]
    tr_pl = paths_data["train_path_lens"]
    total_slots = tr_pl.shape[1]
    print(
        f"Data: E={tkg['num_e']}, R={tkg['num_r']} (2R={tkg['num_r_total']}), T={tkg['num_t']} | "
        f"train={len(tkg['train']):,}, valid={len(tkg['valid']):,}, test={len(tkg['test']):,}"
    )

    model = CRME(
        num_r_total=tkg["num_r_total"],
        num_e=tkg["num_e"],
        num_t=tkg["num_t"],
        csr=csr,
        causal_mem=causal_mem,
        dim=args.dim,
        history_len=args.history_len,
        decay_lambda=args.decay,
        max_paths=total_slots,
        dropout=args.dropout,
        tie_decoder=args.tie_decoder,
        conf_tau=args.conf_tau,
        conf_lambda=args.conf_lambda,
        use_pair=(not args.no_pair),
        use_recur=(not args.no_recur),
        use_ent_long=(not args.no_ent_long),
        use_inter=(not args.no_inter),
        use_ht_conf=(not args.no_ht_conf),
        stage2_fusion=args.stage2_fusion,
        use_bridge=args.use_bridge,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,} | device={device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_quads = tkg["train"]
    tr_pr, tr_pd = paths_data["train_path_rels"], paths_data["train_path_dts"]
    tr_nf, tr_ni = paths_data["train_neg_fwd"], paths_data["train_neg_inv"]
    n_train = len(train_quads)
    num_r = tkg["num_r"]
    bidirectional_queries = (args.query_dir == "both")
    quad_bs = max(1, args.batch_size // 2) if bidirectional_queries else args.batch_size

    best_val_mrr, best_epoch, best_state, no_improve = -1.0, 0, None, 0
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(n_train)
        total_loss, total_conf, total_samples = 0.0, 0.0, 0
        ep_t0 = time.time()

        for start in range(0, n_train, quad_bs):
            idx = perm[start:start + quad_bs]
            q = train_quads[idx]

            e_s = torch.from_numpy(q[:, 0]).long().to(device)
            r_gt = torch.from_numpy(q[:, 1]).long().to(device)
            e_o = torch.from_numpy(q[:, 2]).long().to(device)
            t_q = torch.from_numpy(q[:, 3]).long().to(device)

            pr_f = torch.from_numpy(tr_pr[idx]).long().to(device)
            pd_f = torch.from_numpy(tr_pd[idx]).long().to(device)
            pl_f = torch.from_numpy(tr_pl[idx]).long().to(device)
            rc_f = torch.from_numpy(tr_rc[idx]).long().to(device)
            nf = torch.from_numpy(tr_nf[idx]).long().to(device)

            if bidirectional_queries:
                ni = torch.from_numpy(tr_ni[idx]).long().to(device)
                pr_i, pd_i, pl_i = reverse_paths_batch(pr_f, pd_f, pl_f, num_r, path_reached=rc_f)
                rc_i = torch.where(rc_f > 0, rc_f, torch.zeros_like(rc_f))
                b_es, b_eo = torch.cat([e_s, e_o]), torch.cat([e_o, e_s])
                b_tq, b_r = torch.cat([t_q, t_q]), torch.cat([r_gt, r_gt + num_r])
                b_pr, b_pd = torch.cat([pr_f, pr_i]), torch.cat([pd_f, pd_i])
                b_pl, b_rc = torch.cat([pl_f, pl_i]), torch.cat([rc_f, rc_i])
                b_neg = torch.cat([nf, ni])
            else:
                b_es, b_eo, b_tq, b_r = e_s, e_o, t_q, r_gt
                b_pr, b_pd, b_pl, b_rc, b_neg = pr_f, pd_f, pl_f, rc_f, nf

            kw = {}
            if not args.no_pair:
                p_rf = torch.from_numpy(causal_mem["train_pair_rels"][idx]).long().to(device)
                p_ff = torch.from_numpy(causal_mem["train_pair_feats"][idx]).float().to(device)
                p_sf = torch.from_numpy(causal_mem["train_pair_summary"][idx]).float().to(device)
                if bidirectional_queries:
                    p_ri, p_fi, p_si = reverse_pair_batch(p_rf, p_ff, p_sf, num_r)
                    kw.update({
                        "pair_rels": torch.cat([p_rf, p_ri]),
                        "pair_feats": torch.cat([p_ff, p_fi]),
                        "pair_summary": torch.cat([p_sf, p_si]),
                    })
                else:
                    kw.update({"pair_rels": p_rf, "pair_feats": p_ff, "pair_summary": p_sf})
            if args.use_bridge:
                b_rf = torch.from_numpy(causal_mem["train_bridge_rels"][idx]).long().to(device)
                b_ff = torch.from_numpy(causal_mem["train_bridge_feats"][idx]).float().to(device)
                b_sf = torch.from_numpy(causal_mem["train_bridge_summary"][idx]).float().to(device)
                if bidirectional_queries:
                    b_ri, b_fi, b_si = reverse_bridge_batch(b_rf, b_ff, b_sf, num_r)
                    kw.update({
                        "bridge_rels": torch.cat([b_rf, b_ri]),
                        "bridge_feats": torch.cat([b_ff, b_fi]),
                        "bridge_summary": torch.cat([b_sf, b_si]),
                    })
                else:
                    kw.update({"bridge_rels": b_rf, "bridge_feats": b_ff, "bridge_summary": b_sf})

            optimizer.zero_grad(set_to_none=True)
            scores, aux = model(b_es, b_eo, b_tq, b_pr, b_pd, b_pl, path_reached=b_rc, return_aux=True, **kw)
            loss, _, conf_step = model.compute_loss(
                scores, b_r, b_neg, neg_weight=args.neg_weight, aux=aux, return_components=True
            )
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            bs_cur = b_r.numel()
            total_loss += loss.item() * bs_cur
            total_conf += conf_step.detach().item() * bs_cur
            total_samples += bs_cur

        avg_loss = total_loss / max(1, total_samples)
        avg_conf = total_conf / max(1, total_samples)
        ep_time = time.time() - ep_t0

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_kw = {}
            if not args.no_pair:
                val_kw.update({
                    "pair_rels": causal_mem["valid_pair_rels"],
                    "pair_feats": causal_mem["valid_pair_feats"],
                    "pair_summary": causal_mem["valid_pair_summary"],
                })
            if args.use_bridge:
                val_kw.update({
                    "bridge_rels": causal_mem["valid_bridge_rels"],
                    "bridge_feats": causal_mem["valid_bridge_feats"],
                    "bridge_summary": causal_mem["valid_bridge_summary"],
                })
            val_metrics = evaluate_split(
                model, tkg["valid"], paths_data["valid_path_rels"], paths_data["valid_path_dts"],
                paths_data["valid_path_lens"], num_r, device, batch_size=args.batch_size,
                bidirectional=bidirectional_queries, path_reached=paths_data["valid_path_reached"], **val_kw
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

            print(
                f"Epoch {epoch:03d} | loss={avg_loss:.4f} conf_bce={avg_conf:.4f} | "
                f"val MRR={val_mrr:.4f} H@1={val_metrics['hits1']:.4f} "
                f"H@3={val_metrics['hits3']:.4f} H@10={val_metrics['hits10']:.4f} | {ep_time:.1f}s{improved}",
                flush=True,
            )
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, best val MRR={best_val_mrr:.4f})")
                break

    train_sec = time.time() - t_train_start
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    t_eval_start = time.time()
    val_kw, test_kw = {}, {}
    if not args.no_pair:
        val_kw.update({
            "pair_rels": causal_mem["valid_pair_rels"],
            "pair_feats": causal_mem["valid_pair_feats"],
            "pair_summary": causal_mem["valid_pair_summary"],
        })
        test_kw.update({
            "pair_rels": causal_mem["test_pair_rels"],
            "pair_feats": causal_mem["test_pair_feats"],
            "pair_summary": causal_mem["test_pair_summary"],
        })
    if args.use_bridge:
        val_kw.update({
            "bridge_rels": causal_mem["valid_bridge_rels"],
            "bridge_feats": causal_mem["valid_bridge_feats"],
            "bridge_summary": causal_mem["valid_bridge_summary"],
        })
        test_kw.update({
            "bridge_rels": causal_mem["test_bridge_rels"],
            "bridge_feats": causal_mem["test_bridge_feats"],
            "bridge_summary": causal_mem["test_bridge_summary"],
        })
    fdict = build_time_filter_dict(tkg) if args.eval_filtered else None
    val_final = evaluate_split(
        model, tkg["valid"], paths_data["valid_path_rels"], paths_data["valid_path_dts"],
        paths_data["valid_path_lens"], num_r, device, batch_size=args.batch_size,
        bidirectional=bidirectional_queries, path_reached=paths_data["valid_path_reached"],
        filter_dict=fdict, **val_kw
    )
    test_final = evaluate_split(
        model, tkg["test"], paths_data["test_path_rels"], paths_data["test_path_dts"],
        paths_data["test_path_lens"], num_r, device, batch_size=args.batch_size,
        bidirectional=bidirectional_queries, path_reached=paths_data["test_path_reached"],
        filter_dict=fdict, **test_kw
    )
    eval_sec = time.time() - t_eval_start

    print(f"\n[TEST RESULT] CRME {args.dataset} (proto={args.eval_protocol})")
    print(
        f"  Raw Eval : MRR={test_final['mrr']:.4f}  Hits@1={test_final['hits1']:.4f}  "
        f"Hits@3={test_final['hits3']:.4f}  Hits@10={test_final['hits10']:.4f}"
    )
    if fdict is not None:
        print(
            f"  Filt Eval: MRR={test_final['filtered_mrr']:.4f}  Hits@1={test_final['filtered_hits1']:.4f}  "
            f"Hits@3={test_final['filtered_hits3']:.4f}  Hits@10={test_final['filtered_hits10']:.4f}"
        )

    saved_cfg = dict(vars(args))
    saved_cfg.update({
        "tie_policy": "average",
        "exclude_test_history": exclude_test_history,
        "history_cutoff_t": history_cutoff_t,
        "cache_version": CACHE_VERSION,
        "cache_path": paths_data.get("cache_path", "").replace("\\", "/"),
        "cache_fingerprint": paths_data.get("cache_fingerprint", ""),
        "causal_cache_version": CAUSAL_CACHE_VERSION,
        "causal_cache_path": causal_mem.get("cache_path", "").replace("\\", "/"),
        "causal_cache_fingerprint": causal_mem.get("cache_fingerprint", ""),
        "split_dedup_removed": tkg.get("split_dedup_removed", {"valid_removed": 0, "test_removed": 0}),
    })
    out = {
        "config": saved_cfg,
        "best_epoch": best_epoch,
        "valid": val_final,
        "test": test_final,
        "timing": {
            "extract_sec": extract_sec,
            "train_sec": train_sec,
            "eval_sec": eval_sec,
            "total_with_extract_sec": extract_sec + train_sec + eval_sec,
            "wall_sec": time.time() - t_total_start,
        },
    }
    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2)
    if args.save_ckpt and best_state is not None:
        os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
        torch.save(best_state, args.save_ckpt)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="CRME: Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement")
    p.add_argument("--dataset", type=str, default="ICEWS14", choices=["YAGO", "ICEWS14", "WIKI", "GDELT", "GDELT_REGCN", "GDELT_500"])
    p.add_argument("--history_len", type=int, default=3)
    p.add_argument("--decay", type=float, default=0.9)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--max_paths", type=int, default=8)
    p.add_argument("--max_path_len", type=int, default=4)
    p.add_argument("--num_walks", type=int, default=16)
    p.add_argument("--max_neg", type=int, default=5)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=5000)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--neg_weight", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--data_dir", type=str, default="", help="Optional root directory containing dataset folders")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--recompute_paths", action="store_true")
    p.add_argument("--unique_shared", action="store_true")
    p.add_argument("--tie_decoder", action="store_true")
    p.add_argument("--query_dir", type=str, default="forward", choices=["forward", "both"])

    # CRME Path Quality Control & Multi-Scale Causal Memory
    p.add_argument("--conf_tau", type=float, default=1.0)
    p.add_argument("--conf_lambda", type=float, default=0.1)
    p.add_argument("--no_rules", action="store_true")
    p.add_argument("--max_weak_paths", type=int, default=2)
    p.add_argument("--rel_path_cap", type=int, default=0)
    p.add_argument("--max_shared_rels", type=int, default=0)
    p.add_argument("--r3_drop_shortcut", action="store_true")
    p.add_argument("--max_pair_rels", type=int, default=12)
    p.add_argument("--max_ent_rels", type=int, default=16)
    p.add_argument("--pair_gammas", type=str, default="0.85,0.97,0.995")
    p.add_argument("--ent_gammas", type=str, default="0.95,0.995")
    p.add_argument("--adaptive_gammas", action="store_true")
    p.add_argument("--stage2_fusion", type=str, default="conf_gate", choices=["conf_gate", "plain_gate", "mean", "concat"])
    p.add_argument("--use_bridge", action="store_true")
    p.add_argument("--max_bridges", type=int, default=8)
    p.add_argument("--no_pair", action="store_true")
    p.add_argument("--no_recur", action="store_true")
    p.add_argument("--no_ent_long", action="store_true")
    p.add_argument("--no_inter", action="store_true")
    p.add_argument("--no_ht_conf", action="store_true")

    # Evaluation protocol
    p.add_argument("--eval_protocol", type=str, default="single_step", choices=["single_step", "multi_step"])
    p.add_argument("--eval_filtered", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save_json", type=str, default="")
    p.add_argument("--save_ckpt", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    train_and_eval(parse_args())
