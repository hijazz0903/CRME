import argparse
import json
import os
import torch
import numpy as np

from crme.dataset import load_raw_tkg, build_snapshot_csr, extract_or_load_paths
from crme.causal_memory import extract_or_load_causal_memory
from crme.model import CRME
from crme.evaluate import evaluate_split, build_time_filter_dict, _compute_ranks, _compute_filtered_ranks


DATASET_ALIAS_TO_CANONICAL = {
    "ICEWS14": ("ICEWS14", "icews14", "ICEWS14"),
    "YAGO": ("YAGO", "yago", "YAGO"),
    "WIKI": ("WIKI", "wiki", "WIKI"),
    "GDELT": ("GDELT", "gdelt", "GDELT"),
    "GDELT_REGCN": ("GDELT", "gdelt", "GDELT"),
    "GDELT_500": ("GDELT_500", "gdelt500", "GDELT_500"),
}


def normalize_dataset_alias(name: str):
    """Map dataset aliases (e.g. GDELT_REGCN -> GDELT) to (loader_name, file_slug, summary_key)."""
    key = name.strip().upper()
    if key in DATASET_ALIAS_TO_CANONICAL:
        return DATASET_ALIAS_TO_CANONICAL[key]
    return name, name.lower(), name


def resolve_portable_cache_path(serialized_path: str, cache_dir: str) -> str:
    """Resolve Windows/POSIX serialized cache paths portably under cache_dir."""
    if not serialized_path:
        return ""
    norm = serialized_path.replace("\\", "/")
    if os.path.exists(norm):
        return norm
    base = os.path.basename(norm)
    cand = os.path.join(cache_dir, base)
    if os.path.exists(cand):
        return cand
    return cand


def parse_saved_config(cfg: dict) -> dict:
    """Normalize both legacy v3_* and simplified CRME config schemas into a single contract."""
    use_rules = bool(cfg.get("effective_use_crme_rules", not cfg.get("no_rules", False)))
    pair_gammas_raw = cfg.get("pair_gammas", "0.85,0.97,0.995")
    ent_gammas_raw = cfg.get("ent_gammas", "0.95,0.995")
    pair_gammas = tuple(float(x) for x in pair_gammas_raw.split(",")) if isinstance(pair_gammas_raw, str) else tuple(float(x) for x in pair_gammas_raw)
    ent_gammas = tuple(float(x) for x in ent_gammas_raw.split(",")) if isinstance(ent_gammas_raw, str) else tuple(float(x) for x in ent_gammas_raw)
    return {
        "history_len": int(cfg["history_len"]),
        "decay": float(cfg["decay"]),
        "rho": float(cfg["rho"]),
        "max_paths": int(cfg["max_paths"]),
        "max_path_len": int(cfg["max_path_len"]),
        "num_walks": int(cfg["num_walks"]),
        "max_neg": int(cfg["max_neg"]),
        "dim": int(cfg["dim"]),
        "dropout": float(cfg["dropout"]),
        "tie_decoder": bool(cfg["tie_decoder"]),
        "unique_shared": bool(cfg["unique_shared"]),
        "query_dir": str(cfg.get("query_dir", "forward")),
        "tie_policy": str(cfg.get("tie_policy", "average")),
        "conf_tau": float(cfg.get("conf_tau", 1.0)),
        "conf_lambda": float(cfg.get("conf_lambda", 0.1)),
        "use_rules": use_rules,
        "max_shared_rels": int(cfg.get("effective_max_shared_rels", cfg.get("max_shared_rels", 0))),
        "remove_self_loops": bool(cfg.get("effective_remove_self_loops", use_rules)),
        "max_weak_paths": int(cfg.get("max_weak_paths", 2)),
        "rel_path_cap": int(cfg.get("rel_path_cap", 0)),
        "r3_drop_shortcut": bool(cfg.get("r3_drop_shortcut", False)),
        "max_pair_rels": int(cfg.get("max_pair_rels", cfg.get("v3_max_pair_rels", 12))),
        "max_ent_rels": int(cfg.get("max_ent_rels", cfg.get("v3_max_ent_rels", 16))),
        "pair_gammas": pair_gammas,
        "ent_gammas": ent_gammas,
        "adaptive_gammas": bool(cfg.get("adaptive_gammas", False)),
        "use_pair": not bool(cfg.get("no_pair", cfg.get("v3_no_pair", False))),
        "use_recur": not bool(cfg.get("no_recur", cfg.get("v3_no_recur", False))),
        "use_ent_long": not bool(cfg.get("no_ent_long", cfg.get("v3_no_ent_long", False))),
        "use_inter": not bool(cfg.get("no_inter", cfg.get("v3_no_inter", False))),
        "use_ht_conf": not bool(cfg.get("no_ht_conf", cfg.get("v3_no_ht_conf", False))),
        "stage2_fusion": str(cfg.get("stage2_fusion", cfg.get("v3_stage2_fusion", "conf_gate"))),
        "use_bridge": bool(cfg.get("use_bridge", cfg.get("v3_use_bridge", False))),
        "max_bridges": int(cfg.get("max_bridges", cfg.get("v3_max_bridges", 8))),
        "cache_path": str(cfg.get("cache_path", "")),
        "cache_fingerprint": str(cfg.get("cache_fingerprint", "")),
        "causal_cache_path": str(cfg.get("causal_cache_path", "")),
        "causal_cache_fingerprint": str(cfg.get("causal_cache_fingerprint", "")),
    }


@torch.no_grad()
def analyze_crme(
    datasets,
    results_dir="results",
    ckpt_dir="checkpoints",
    data_dir="",
    cache_dir="cache",
    batch_size=10000,
    multi_step=False,
    build_cache=False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comp_path = os.path.join(results_dir, "comprehensive_eval_summary.json")
    comp_summary = json.load(open(comp_path)) if os.path.exists(comp_path) else None

    for ds_raw in datasets:
        loader_name, slug, summary_key = normalize_dataset_alias(ds_raw)
        json_path = os.path.join(results_dir, f"crme_{slug}.json")
        ckpt_path = os.path.join(ckpt_dir, f"crme_{slug}.pt")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Missing result JSON: {json_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        tkg = load_raw_tkg(loader_name, data_root=data_dir)
        fdict = build_time_filter_dict(tkg)
        q_all = tkg["test"]
        n = len(q_all)

        meta = json.load(open(json_path))
        cfg = parse_saved_config(meta["config"])
        eff_cache_dir = cache_dir if cache_dir else meta["config"].get("cache_dir", "cache")
        cache_only = not build_cache

        if multi_step:
            exclude_test_history = True
            if len(tkg["valid"]) > 0:
                cutoff_t = int(tkg["valid"][:, 3].max())
            elif len(tkg["train"]) > 0:
                cutoff_t = int(tkg["train"][:, 3].max())
            else:
                cutoff_t = -1
            path_override = ""
            causal_override = ""
        else:
            exclude_test_history = False
            cutoff_t = -1
            path_override = resolve_portable_cache_path(cfg["cache_path"], eff_cache_dir)
            causal_override = resolve_portable_cache_path(cfg["causal_cache_path"], eff_cache_dir)

        csr = build_snapshot_csr(
            tkg,
            unique_relations=cfg["unique_shared"],
            max_shared_rels=cfg["max_shared_rels"],
            remove_self_loops=cfg["remove_self_loops"],
            history_cutoff_t=cutoff_t,
            exclude_test_history=exclude_test_history,
        )
        pd = extract_or_load_paths(
            tkg,
            history_len=cfg["history_len"],
            max_paths=cfg["max_paths"],
            max_path_len=cfg["max_path_len"],
            rho=cfg["rho"],
            num_walks=cfg["num_walks"],
            max_neg=cfg["max_neg"],
            cache_dir=eff_cache_dir,
            crme_rules=cfg["use_rules"],
            max_weak_paths=cfg["max_weak_paths"],
            rel_path_cap=cfg["rel_path_cap"],
            r3_drop_shortcut=cfg["r3_drop_shortcut"],
            cache_only=cache_only,
            cache_path_override=path_override,
            history_cutoff_t=cutoff_t,
            exclude_test_history=exclude_test_history,
        )
        if not multi_step and cfg["cache_fingerprint"]:
            assert pd["cache_fingerprint"] == cfg["cache_fingerprint"]

        cm = extract_or_load_causal_memory(
            tkg,
            max_pair_rels=cfg["max_pair_rels"],
            max_ent_rels=cfg["max_ent_rels"],
            pair_gammas=cfg["pair_gammas"],
            ent_gammas=cfg["ent_gammas"],
            cache_dir=eff_cache_dir,
            cache_only=cache_only,
            cache_path_override=causal_override,
            history_cutoff_t=cutoff_t,
            extract_bridges=cfg["use_bridge"],
            max_bridges=cfg["max_bridges"],
            adaptive_gammas=cfg["adaptive_gammas"],
            exclude_test_history=exclude_test_history,
        )
        if not multi_step and cfg["causal_cache_fingerprint"]:
            assert cm["cache_fingerprint"] == cfg["causal_cache_fingerprint"]

        model = CRME(
            tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr, causal_mem=cm,
            dim=cfg["dim"], history_len=cfg["history_len"], decay_lambda=cfg["decay"],
            max_paths=pd["train_path_lens"].shape[1], dropout=cfg["dropout"], tie_decoder=cfg["tie_decoder"],
            conf_tau=cfg["conf_tau"], conf_lambda=cfg["conf_lambda"],
            use_pair=cfg["use_pair"], use_recur=cfg["use_recur"],
            use_ent_long=cfg["use_ent_long"], use_inter=cfg["use_inter"],
            use_ht_conf=cfg["use_ht_conf"], stage2_fusion=cfg["stage2_fusion"],
            use_bridge=cfg["use_bridge"],
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
        model.eval()

        bidirectional = (cfg["query_dir"] == "both")
        eval_kw = {}
        if cfg["use_pair"]:
            eval_kw.update({
                "pair_rels": cm["test_pair_rels"],
                "pair_feats": cm["test_pair_feats"],
                "pair_summary": cm["test_pair_summary"],
            })
        if cfg["use_bridge"]:
            eval_kw.update({
                "bridge_rels": cm["test_bridge_rels"],
                "bridge_feats": cm["test_bridge_feats"],
                "bridge_summary": cm["test_bridge_summary"],
            })
        metrics = evaluate_split(
            model, q_all, pd["test_path_rels"], pd["test_path_dts"], pd["test_path_lens"],
            tkg["num_r"], device, batch_size=batch_size, bidirectional=bidirectional,
            path_reached=pd["test_path_reached"], tie_policy=cfg["tie_policy"],
            filter_dict=fdict, **eval_kw,
        )

        if not multi_step:
            assert abs(metrics["mrr"] - meta["test"]["mrr"]) <= 1e-4, (
                f"{loader_name}: verified MRR {metrics['mrr']:.6f} != JSON {meta['test']['mrr']:.6f}"
            )
        elif comp_summary is not None and summary_key in comp_summary.get("multi_step", {}):
            exp_ms = comp_summary["multi_step"][summary_key]["crme"]
            assert abs(metrics["mrr"] - exp_ms["raw"]["mrr"]) <= 1e-4, (
                f"{loader_name}: verified frozen MRR {metrics['mrr']:.6f} != summary {exp_ms['raw']['mrr']:.6f}"
            )
            assert abs(metrics["filtered_mrr"] - exp_ms["filtered"]["mrr"]) <= 1e-4, (
                f"{loader_name}: verified frozen Filtered MRR {metrics['filtered_mrr']:.6f} != summary {exp_ms['filtered']['mrr']:.6f}"
            )

        # Forward-pass gate & train-unseen diagnostics
        raw_ranks = []
        g_sums = np.zeros((3, 5), dtype=np.float64)
        g_cnts = np.zeros(3, dtype=np.int64)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            q = q_all[start:end]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            pr = torch.from_numpy(pd["test_path_rels"][start:end]).long().to(device)
            pdt = torch.from_numpy(pd["test_path_dts"][start:end]).long().to(device)
            pl = torch.from_numpy(pd["test_path_lens"][start:end]).long().to(device)
            prc = torch.from_numpy(pd["test_path_reached"][start:end]).long().to(device)
            kw_b = {}
            if cfg["use_pair"]:
                p_s = torch.from_numpy(cm["test_pair_summary"][start:end]).float().to(device)
                kw_b.update({
                    "pair_rels": torch.from_numpy(cm["test_pair_rels"][start:end]).long().to(device),
                    "pair_feats": torch.from_numpy(cm["test_pair_feats"][start:end]).float().to(device),
                    "pair_summary": p_s,
                })
            else:
                p_s = torch.zeros((end - start, 4), device=device)
            if cfg["use_bridge"]:
                kw_b.update({
                    "bridge_rels": torch.from_numpy(cm["test_bridge_rels"][start:end]).long().to(device),
                    "bridge_feats": torch.from_numpy(cm["test_bridge_feats"][start:end]).float().to(device),
                    "bridge_summary": torch.from_numpy(cm["test_bridge_summary"][start:end]).float().to(device),
                })
            sc, aux = model(es, eo, tq, pr, pdt, pl, path_reached=prc, return_aux=True, **kw_b)
            raw_ranks.append(_compute_ranks(sc, rg, tie_policy=cfg["tie_policy"]).cpu())
            g_ht, g_pair, g_h, g_t, g_inter = aux["gates"][:5]
            g_vec = torch.stack([g_ht.mean(-1), g_pair.mean(-1), g_h.mean(-1), g_t.mean(-1), g_inter.mean(-1)], dim=-1)
            has_ht_b = ((pl > 0) & (prc > 0)).any(dim=1)
            has_pair_b = p_s[:, 0] > 0.5
            for mi, mk in enumerate([has_ht_b, (~has_ht_b) & has_pair_b, (~has_ht_b) & (~has_pair_b)]):
                c_m = int(mk.sum().item())
                if c_m > 0:
                    g_sums[mi] += g_vec[mk].sum(0).cpu().numpy()
                    g_cnts[mi] += c_m

        rr = torch.cat(raw_ranks).float()
        tr_e = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
        u_any = torch.tensor([(int(s) not in tr_e) or (int(o) not in tr_e) for s, o in zip(q_all[:, 0], q_all[:, 2])])
        proto = f"Frozen Multi-Step (train+valid only, t<={cutoff_t})" if multi_step else "Single-Step Rolling"
        print(f"\n================ CRME VERIFICATION: {loader_name} [{proto}] (N={n:,}) ================")
        print(f"  Raw Test     : MRR={metrics['mrr']:.4f} H@1={metrics['hits1']:.4f} H@3={metrics['hits3']:.4f} H@10={metrics['hits10']:.4f}")
        print(f"  Filtered Test: MRR={metrics['filtered_mrr']:.4f} H@1={metrics['filtered_hits1']:.4f} H@3={metrics['filtered_hits3']:.4f} H@10={metrics['filtered_hits10']:.4f}")
        if u_any.any():
            print(f"  Train-Unseen : (n={int(u_any.sum()):6d}, {u_any.float().mean()*100:.2f}%) Fwd Raw MRR={(1.0/rr[u_any]).mean():.4f}")
        print("  Stage-2 5-Way Sigmoid Gate Activation [g_ht, g_pair, g_h, g_t, g_inter]:")
        for mi, rname in enumerate(["Has CRME L=3 H-T", "No CRME H-T + Pair", "No CRME H-T & No Pair"]):
            if g_cnts[mi] > 0:
                avg = g_sums[mi] / g_cnts[mi]
                print(f"    {rname:24s} (n={g_cnts[mi]:6d}): [{avg[0]:.3f}, {avg[1]:.3f}, {avg[2]:.3f}, {avg[3]:.3f}, {avg[4]:.3f}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Strict read-only CRME checkpoint verification & interpretability analysis")
    p.add_argument("--datasets", nargs="+", default=["ICEWS14", "YAGO", "WIKI", "GDELT"])
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    p.add_argument("--data_dir", type=str, default="")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--batch_size", type=int, default=10000)
    p.add_argument("--multi_step", action="store_true", help="Verify trained checkpoint under strict frozen multi-step history (train+valid only)")
    p.add_argument("--build_cache", action="store_true", help="Allow building missing caches (disabled by default for strict read-only verification)")
    args = p.parse_args()
    analyze_crme(
        args.datasets, args.results_dir, args.ckpt_dir, args.data_dir,
        args.cache_dir, args.batch_size, args.multi_step, args.build_cache,
    )
