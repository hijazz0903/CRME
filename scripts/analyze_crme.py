import json
import os
import sys
from pathlib import Path
import torch
import numpy as np
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crme.dataset import load_raw_tkg, build_snapshot_csr, extract_or_load_paths, reverse_paths_batch
from crme.causal_memory import extract_or_load_causal_memory, reverse_bridge_batch, reverse_pair_batch
from crme.model import RME, CRME
from crme.evaluate import _compute_ranks


@torch.no_grad()
def analyze_crme_v3():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("ICEWS14", "results/icews14_main.json", "checkpoints/icews14_main.pt",
         "results/crme_v3/crme_v3_icews14.json", "checkpoints/crme_v3/crme_v3_icews14.pt"),
        ("YAGO", "results/yago_main.json", "checkpoints/yago_main.pt",
         "results/crme_v3/crme_v3_yago.json", "checkpoints/crme_v3/crme_v3_yago.pt"),
        ("WIKI", "results/wiki_main.json", "checkpoints/wiki_main.pt",
         "results/crme_v3/crme_v3_wiki.json", "checkpoints/crme_v3/crme_v3_wiki.pt"),
        ("GDELT", "results/gdelt_tuned.json", "checkpoints/gdelt_tuned.pt",
         "results/crme_v3/crme_v3_gdelt.json", "checkpoints/crme_v3/crme_v3_gdelt.pt"),
    ]
    batch_size = 10000

    for ds, rme_json, rme_ckpt, v3_json, v3_ckpt in specs:
        tkg = load_raw_tkg(ds)
        q_all = tkg["test"]
        n = len(q_all)

        # --- Load & verify RME v3 baseline ---
        meta_r = json.load(open(rme_json))
        cfg_r = meta_r["config"]
        csr_r = build_snapshot_csr(tkg, unique_relations=cfg_r["unique_shared"], max_shared_rels=0, remove_self_loops=False)
        pd_r = extract_or_load_paths(
            tkg, history_len=cfg_r["history_len"], max_paths=cfg_r["max_paths"], max_path_len=cfg_r["max_path_len"],
            rho=cfg_r["rho"], num_walks=cfg_r["num_walks"], max_neg=cfg_r["max_neg"],
            cache_dir=cfg_r.get("cache_dir", "cache"), crme_rules=False,
            cache_only=True, cache_path_override=cfg_r["cache_path"],
        )
        assert pd_r["cache_fingerprint"] == cfg_r["cache_fingerprint"]
        m_r = RME(
            tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr_r,
            dim=cfg_r["dim"], history_len=cfg_r["history_len"], decay_lambda=cfg_r["decay"],
            max_paths=pd_r["train_path_lens"].shape[1], fusion_mode=cfg_r["fusion"],
            ht_agg=cfg_r["ht_agg"], dropout=cfg_r["dropout"], tie_decoder=cfg_r["tie_decoder"],
        ).to(device)
        m_r.load_state_dict(torch.load(rme_ckpt, map_location=device, weights_only=True), strict=True)
        m_r.eval()

        ranks_r = []
        ranks_r_inv = []
        rme_bidirectional = cfg_r.get("query_dir", "forward") == "both"
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            q = q_all[start:end]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            pr = torch.from_numpy(pd_r["test_path_rels"][start:end]).long().to(device)
            pdt = torch.from_numpy(pd_r["test_path_dts"][start:end]).long().to(device)
            pl = torch.from_numpy(pd_r["test_path_lens"][start:end]).long().to(device)
            prc = torch.from_numpy(pd_r["test_path_reached"][start:end]).long().to(device)
            sc = m_r(es, eo, tq, pr, pdt, pl, path_reached=prc)
            ranks_r.append(_compute_ranks(sc, rg, tie_policy=cfg_r.get("tie_policy", "average")).cpu())
            if rme_bidirectional:
                pr_i, pd_i, pl_i = reverse_paths_batch(pr, pdt, pl, tkg["num_r"], path_reached=prc)
                rc_i = torch.where(prc > 0, prc, torch.zeros_like(prc))
                sc_i = m_r(eo, es, tq, pr_i, pd_i, pl_i, path_reached=rc_i)
                ranks_r_inv.append(_compute_ranks(sc_i, rg + tkg["num_r"], tie_policy=cfg_r.get("tie_policy", "average")).cpu())
        ranks_r_forward = torch.cat(ranks_r)
        ranks_r_all = torch.cat([ranks_r_forward, torch.cat(ranks_r_inv)]) if rme_bidirectional else ranks_r_forward
        mrr_r = float((1.0 / ranks_r_all).mean().item())
        assert abs(mrr_r - meta_r["test"]["mrr"]) <= 1e-4

        # --- Load & verify CRME-v3 ---
        meta_3 = json.load(open(v3_json))
        cfg_3 = meta_3["config"]
        use_rules = bool(cfg_3["effective_use_crme_rules"])
        csr_3 = build_snapshot_csr(
            tkg, unique_relations=cfg_3["unique_shared"],
            max_shared_rels=cfg_3["effective_max_shared_rels"],
            remove_self_loops=cfg_3["effective_remove_self_loops"],
        )
        pd_3 = extract_or_load_paths(
            tkg, history_len=cfg_3["history_len"], max_paths=cfg_3["max_paths"], max_path_len=cfg_3["max_path_len"],
            rho=cfg_3["rho"], num_walks=cfg_3["num_walks"], max_neg=cfg_3["max_neg"],
            cache_dir=cfg_3.get("cache_dir", "cache"), crme_rules=use_rules,
            max_weak_paths=cfg_3["max_weak_paths"], rel_path_cap=cfg_3["rel_path_cap"],
            r3_drop_shortcut=cfg_3["r3_drop_shortcut"],
            history_cutoff_t=int(cfg_3.get("history_cutoff_t", -1)),
            exclude_test_history=bool(cfg_3.get("exclude_test_history", False)),
            cache_only=True, cache_path_override=cfg_3["cache_path"],
        )
        assert pd_3["cache_fingerprint"] == cfg_3["cache_fingerprint"]
        history_cutoff_t = int(cfg_3.get("history_cutoff_t", -1))
        exclude_test_history = bool(cfg_3.get("exclude_test_history", False))
        cm_3 = extract_or_load_causal_memory(
            tkg, max_pair_rels=cfg_3["v3_max_pair_rels"], max_ent_rels=cfg_3["v3_max_ent_rels"],
            pair_gammas=tuple(float(x) for x in cfg_3.get("pair_gammas", "0.85,0.97,0.995").split(",")),
            ent_gammas=tuple(float(x) for x in cfg_3.get("ent_gammas", "0.95,0.995").split(",")),
            cache_dir=cfg_3.get("cache_dir", "cache"),
            history_cutoff_t=history_cutoff_t,
            extract_bridges=cfg_3.get("v3_use_bridge", False),
            max_bridges=cfg_3.get("v3_max_bridges", 8),
            adaptive_gammas=cfg_3.get("adaptive_gammas", False),
            exclude_test_history=exclude_test_history,
            cache_only=True, cache_path_override=cfg_3["causal_cache_path"],
        )
        assert cm_3["cache_fingerprint"] == cfg_3["causal_cache_fingerprint"]

        m_3 = CRME(
            tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr_3,
            dim=cfg_3["dim"], history_len=cfg_3["history_len"], decay_lambda=cfg_3["decay"],
            max_paths=pd_3["train_path_lens"].shape[1], fusion_mode=cfg_3.get("requested_fusion", "gate"),
            dropout=cfg_3["dropout"], tie_decoder=cfg_3["tie_decoder"],
            conf_tau=cfg_3["conf_tau"], conf_lambda=cfg_3["conf_lambda"],
            crme_version="v3", causal_mem=cm_3,
            v3_use_pair=(not cfg_3["v3_no_pair"]),
            v3_use_recur=(not cfg_3["v3_no_recur"]),
            v3_use_ent_long=(not cfg_3["v3_no_ent_long"]),
            v3_use_inter=(not cfg_3["v3_no_inter"]),
            v3_use_ht_conf=(not cfg_3["v3_no_ht_conf"]),
            v3_stage2_fusion=cfg_3.get("v3_stage2_fusion", "conf_gate"),
            v3_use_bridge=cfg_3.get("v3_use_bridge", False),
        ).to(device)
        m_3.load_state_dict(torch.load(v3_ckpt, map_location=device, weights_only=True), strict=True)
        m_3.eval()
        crme_bidirectional = cfg_3.get("query_dir", "forward") == "both"

        ranks_3 = []
        ranks_3_inv = []
        gate_count = 6 if cfg_3.get("v3_use_bridge", False) else 5
        g_sums = np.zeros((3, gate_count + 1), dtype=np.float64)
        g_cnts = np.zeros(3, dtype=np.int64)
        ent_sum, mm_sum, n_ge2 = 0.0, 0.0, 0

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            q = q_all[start:end]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            pr = torch.from_numpy(pd_3["test_path_rels"][start:end]).long().to(device)
            pdt = torch.from_numpy(pd_3["test_path_dts"][start:end]).long().to(device)
            pl = torch.from_numpy(pd_3["test_path_lens"][start:end]).long().to(device)
            prc = torch.from_numpy(pd_3["test_path_reached"][start:end]).long().to(device)
            p_r = torch.from_numpy(cm_3["test_pair_rels"][start:end]).long().to(device)
            p_f = torch.from_numpy(cm_3["test_pair_feats"][start:end]).float().to(device)
            p_s = torch.from_numpy(cm_3["test_pair_summary"][start:end]).float().to(device)
            model_kw = {"pair_rels": p_r, "pair_feats": p_f, "pair_summary": p_s}
            if cfg_3.get("v3_use_bridge", False):
                b_r = torch.from_numpy(cm_3["test_bridge_rels"][start:end]).long().to(device)
                b_f = torch.from_numpy(cm_3["test_bridge_feats"][start:end]).float().to(device)
                b_s = torch.from_numpy(cm_3["test_bridge_summary"][start:end]).float().to(device)
                model_kw.update({"bridge_rels": b_r, "bridge_feats": b_f, "bridge_summary": b_s})

            sc, aux = m_3(es, eo, tq, pr, pdt, pl, path_reached=prc, return_aux=True,
                          **model_kw)
            ranks_3.append(_compute_ranks(sc, rg, tie_policy=cfg_3.get("tie_policy", "average")).cpu())
            if crme_bidirectional:
                pr_i, pd_i, pl_i = reverse_paths_batch(pr, pdt, pl, tkg["num_r"], path_reached=prc)
                rc_i = torch.where(prc > 0, prc, torch.zeros_like(prc))
                p_ri, p_fi, p_si = reverse_pair_batch(p_r, p_f, p_s, tkg["num_r"])
                inv_kw = {"pair_rels": p_ri, "pair_feats": p_fi, "pair_summary": p_si}
                if cfg_3.get("v3_use_bridge", False):
                    b_ri, b_fi, b_si = reverse_bridge_batch(
                        model_kw["bridge_rels"], model_kw["bridge_feats"], model_kw["bridge_summary"], tkg["num_r"]
                    )
                    inv_kw.update({"bridge_rels": b_ri, "bridge_feats": b_fi, "bridge_summary": b_si})
                sc_i = m_3(eo, es, tq, pr_i, pd_i, pl_i, path_reached=rc_i, **inv_kw)
                ranks_3_inv.append(_compute_ranks(sc_i, rg + tkg["num_r"], tie_policy=cfg_3.get("tie_policy", "average")).cpu())

            rc = (pl > 0) & (prc > 0)
            cnt_q = rc.sum(dim=1)
            ge2 = cnt_q >= 2
            if ge2.any():
                b2 = aux["beta"][ge2]
                rc2 = rc[ge2]
                cnt2 = cnt_q[ge2].float()
                H = -(b2 * torch.log(b2.clamp(min=1e-12)) * rc2.float()).sum(dim=1)
                ent_sum += float((H / torch.log(cnt2)).sum().item())
                b_max = b2.masked_fill(~rc2, -1.0).max(dim=1).values
                b_min = b2.masked_fill(~rc2, 1e9).min(dim=1).values.clamp(min=1e-12)
                mm_sum += float((b_max / b_min).sum().item())
                n_ge2 += int(ge2.sum().item())

            # Gate summary across 3 regimes: (0) has L=3 H-T, (1) no L=3 H-T but has long-range pair, (2) neither
            gates = aux["v3_gates"]
            g_vec = torch.stack(
                [g.mean(dim=-1) for g in gates] + [aux["gamma_rec"].squeeze(-1)], dim=-1
            )
            has_ht_b = cnt_q > 0
            has_pair_b = p_s[:, 0] > 0.5
            masks = [has_ht_b, (~has_ht_b) & has_pair_b, (~has_ht_b) & (~has_pair_b)]
            for mi, mk in enumerate(masks):
                c_m = int(mk.sum().item())
                if c_m > 0:
                    g_sums[mi] += g_vec[mk].sum(dim=0).cpu().numpy()
                    g_cnts[mi] += c_m

        ranks_3_forward = torch.cat(ranks_3)
        ranks_3_all = torch.cat([ranks_3_forward, torch.cat(ranks_3_inv)]) if crme_bidirectional else ranks_3_forward
        mrr_3 = float((1.0 / ranks_3_all).mean().item())
        assert abs(mrr_3 - meta_3["test"]["mrr"]) <= 1e-4

        # Subset breakdown aligned on RME's L=3 H-T categories + long-range causal pair
        pl_r_t = torch.from_numpy(pd_r["test_path_lens"])
        rc_r_t = torch.from_numpy(pd_r["test_path_reached"])
        has_l3_ht = ((pl_r_t > 0) & (rc_r_t > 0)).any(dim=1)
        has_1hop = ((pl_r_t == 1) & (rc_r_t > 0)).any(dim=1)
        has_multi_only = has_l3_ht & (~has_1hop)
        no_l3_ht = ~has_l3_ht
        has_long_pair = torch.from_numpy(cm_3["test_pair_summary"][:, 0] > 0.5)

        print(f"\n================ PATH-SUBSET BREAKDOWN: {ds} (N={n:,}) ================")
        print(f"  Overall verified MRR: RME={mrr_r:.5f} -> CRME-v3={mrr_3:.5f} (Delta={mrr_3 - mrr_r:+.5f})")
        print(f"  Stage-1 (ge2 n={n_ge2:,}): H/H_max={ent_sum/n_ge2:.4f}, mean(max/min beta)={mm_sum/n_ge2:.3f} | "
              f"priors=({m_3.ht_encoder.alpha_conf.item():.3f}, {m_3.ht_encoder.alpha_len.item():.3f}, {m_3.ht_encoder.alpha_dt.item():.3f})")
        subsets = [
            ("1-hop H-T present (L=3)", has_1hop),
            ("Multi-hop H-T only (L=3)", has_multi_only),
            ("No L=3 H-T (ALL)", no_l3_ht),
            ("  -> No L=3 H-T, WITH causal pair", no_l3_ht & has_long_pair),
            ("  -> No L=3 H-T, NO causal pair", no_l3_ht & (~has_long_pair)),
        ]
        for label, mk in subsets:
            cnt = int(mk.sum().item())
            if cnt == 0:
                continue
            r_mrr = float((1.0 / ranks_r_forward[mk]).mean().item())
            r_h1 = float((ranks_r_forward[mk] <= 1).float().mean().item())
            v_mrr = float((1.0 / ranks_3_forward[mk]).mean().item())
            v_h1 = float((ranks_3_forward[mk] <= 1).float().mean().item())
            print(
                f"  {label:35s} (n={cnt:6d}, {cnt/n*100:5.1f}%): "
                f"RME MRR={r_mrr:.4f} (H@1={r_h1:.4f}) -> CRME-v3 MRR={v_mrr:.4f} (H@1={v_h1:.4f}) | Delta={v_mrr - r_mrr:+.4f}"
            )
        regime_names = ["Has L=3 H-T", "No L=3 H-T + Long Pair", "Pure Entity Role (Neither)"]
        gate_labels = ["g_ht", "g_pair", "g_h", "g_t", "g_inter"]
        if cfg_3.get("v3_use_bridge", False):
            gate_labels.append("g_bridge")
        gate_labels.append("gamma_rec")
        print("  Stage-2 Multi-Source Gate Arbitration [" + ", ".join(gate_labels) + "]:")
        for mi, rname in enumerate(regime_names):
            if g_cnts[mi] > 0:
                gv = g_sums[mi] / g_cnts[mi]
                print(
                    f"    {rname:28s} (n={g_cnts[mi]:6d}): "
                    f"[{gv[0]:.3f}, {gv[1]:.3f}, {gv[2]:.3f}, {gv[3]:.3f}, {gv[4]:.3f} | {gv[5]:.3f}]"
                )


if __name__ == "__main__":
    os.chdir(REPO_ROOT)
    analyze_crme_v3()
