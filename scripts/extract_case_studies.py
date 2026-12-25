"""Extract verifiable ICEWS14 qualitative Case Studies comparing RME vs CRME.

Strictly read-only against trained checkpoints and SHA-256 verified caches.
Outputs detailed structured candidates and saves results/crme_v3/extended/icews14_case_studies.json.
"""
import json
import os
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np
import torch

from crme.causal_memory import extract_or_load_causal_memory
from crme.dataset import build_snapshot_csr, extract_or_load_paths, load_raw_tkg
from crme.evaluate import _compute_ranks
from crme.model import CRME, RME


def load_id_maps(data_dir: str, num_r: int):
    id2e = {}
    with open(os.path.join(data_dir, "entity2id.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.rsplit("\t", 1)
            if len(parts) == 2:
                name, idx = parts[0], int(parts[1])
                id2e[idx] = name

    id2r = {}
    with open(os.path.join(data_dir, "relation2id.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.rsplit("\t", 1)
            if len(parts) == 2:
                name, idx = parts[0], int(parts[1])
                id2r[idx] = name

    def rel_name(rid: int) -> str:
        if rid < num_r:
            return id2r.get(rid, f"rel_{rid}")
        return f"[INV] {id2r.get(rid - num_r, f'rel_{rid - num_r}')}"

    return id2e, id2r, rel_name


def ts_to_date(t_idx: int) -> str:
    # t_idx is 0-based day index in 2014 (0 -> 2014-01-01, 364 -> 2014-12-31)
    return (date(2014, 1, 1) + timedelta(days=int(t_idx))).isoformat()


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg = load_raw_tkg("ICEWS14")
    q_all = tkg["test"]
    n = len(q_all)
    num_r = tkg["num_r"]
    id2e, id2r, rel_name = load_id_maps("data/ICEWS14", num_r)

    # Verify RME
    meta_r = json.load(open("results/icews14_main.json"))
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
    m_r.load_state_dict(torch.load("checkpoints/icews14_main.pt", map_location=device, weights_only=True), strict=True)
    m_r.eval()

    # Verify CRME
    meta_3 = json.load(open("results/crme_v3/crme_v3_icews14.json"))
    cfg_3 = meta_3["config"]
    csr_3 = build_snapshot_csr(
        tkg, unique_relations=cfg_3["unique_shared"],
        max_shared_rels=cfg_3["effective_max_shared_rels"],
        remove_self_loops=cfg_3["effective_remove_self_loops"],
    )
    pd_3 = extract_or_load_paths(
        tkg, history_len=cfg_3["history_len"], max_paths=cfg_3["max_paths"], max_path_len=cfg_3["max_path_len"],
        rho=cfg_3["rho"], num_walks=cfg_3["num_walks"], max_neg=cfg_3["max_neg"],
        cache_dir=cfg_3.get("cache_dir", "cache"), crme_rules=bool(cfg_3["effective_use_crme_rules"]),
        max_weak_paths=cfg_3["max_weak_paths"], rel_path_cap=cfg_3["rel_path_cap"],
        r3_drop_shortcut=cfg_3["r3_drop_shortcut"],
        cache_only=True, cache_path_override=cfg_3["cache_path"],
    )
    assert pd_3["cache_fingerprint"] == cfg_3["cache_fingerprint"]
    cm_3 = extract_or_load_causal_memory(
        tkg, max_pair_rels=cfg_3["v3_max_pair_rels"], max_ent_rels=cfg_3["v3_max_ent_rels"],
        cache_dir=cfg_3.get("cache_dir", "cache"),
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
    ).to(device)
    m_3.load_state_dict(torch.load("checkpoints/crme_v3/crme_v3_icews14.pt", map_location=device, weights_only=True), strict=True)
    m_3.eval()

    es = torch.from_numpy(q_all[:, 0]).long().to(device)
    rg = torch.from_numpy(q_all[:, 1]).long().to(device)
    eo = torch.from_numpy(q_all[:, 2]).long().to(device)
    tq = torch.from_numpy(q_all[:, 3]).long().to(device)

    sc_r = m_r(
        es, eo, tq,
        torch.from_numpy(pd_r["test_path_rels"]).long().to(device),
        torch.from_numpy(pd_r["test_path_dts"]).long().to(device),
        torch.from_numpy(pd_r["test_path_lens"]).long().to(device),
        path_reached=torch.from_numpy(pd_r["test_path_reached"]).long().to(device),
    )
    ranks_r = _compute_ranks(sc_r, rg, tie_policy="average").cpu().numpy()
    top3_r = torch.topk(sc_r, 3, dim=-1).indices.cpu().numpy()

    sc_3, aux = m_3(
        es, eo, tq,
        torch.from_numpy(pd_3["test_path_rels"]).long().to(device),
        torch.from_numpy(pd_3["test_path_dts"]).long().to(device),
        torch.from_numpy(pd_3["test_path_lens"]).long().to(device),
        path_reached=torch.from_numpy(pd_3["test_path_reached"]).long().to(device),
        return_aux=True,
        pair_rels=torch.from_numpy(cm_3["test_pair_rels"]).long().to(device),
        pair_feats=torch.from_numpy(cm_3["test_pair_feats"]).float().to(device),
        pair_summary=torch.from_numpy(cm_3["test_pair_summary"]).float().to(device),
    )
    ranks_3 = _compute_ranks(sc_3, rg, tie_policy="average").cpu().numpy()
    top3_3 = torch.topk(sc_3, 3, dim=-1).indices.cpu().numpy()
    probs_r = torch.softmax(sc_r, dim=-1).cpu().numpy()
    probs_3 = torch.softmax(sc_3, dim=-1).cpu().numpy()

    mrr_r = float(np.mean(1.0 / ranks_r))
    mrr_3 = float(np.mean(1.0 / ranks_3))
    assert abs(mrr_r - meta_r["test"]["mrr"]) <= 1e-4
    assert abs(mrr_3 - meta_3["test"]["mrr"]) <= 1e-4
    print(f"[VERIFIED] ICEWS14 Test Raw MRR: RME={mrr_r:.4f}, CRME={mrr_3:.4f}")

    g_ht, g_pair, g_h, g_t, g_inter = aux["v3_gates"]
    gates = torch.stack([
        g_ht.mean(-1), g_pair.mean(-1), g_h.mean(-1), g_t.mean(-1), g_inter.mean(-1), aux["gamma_rec"].squeeze(-1)
    ], dim=-1).cpu().numpy()
    beta = aux["beta"].cpu().numpy()

    # Build strictly causal (t' < t_q) history lookups
    all_quads = np.concatenate([tkg["train"], tkg["valid"], tkg["test"]], axis=0)
    train_ents = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
    pair_hist = defaultdict(list)
    head_hist = defaultdict(list)
    tail_hist = defaultdict(list)
    for s, r, o, t in all_quads:
        s, r, o, t = int(s), int(r), int(o), int(t)
        pair_hist[(s, o)].append((t, r, "fwd"))
        pair_hist[(o, s)].append((t, r, "rev"))
        head_hist[s].append((t, r, o))
        tail_hist[o].append((t, r, s))

    pl_r, rc_r = pd_r["test_path_lens"], pd_r["test_path_reached"]
    has_l3_r = ((pl_r > 0) & (rc_r > 0)).any(axis=1)
    pl_3, rc_3 = pd_3["test_path_lens"], pd_3["test_path_reached"]
    has_l3_3 = ((pl_3 > 0) & (rc_3 > 0)).any(axis=1)
    has_pair = cm_3["test_pair_summary"][:, 0] > 0.5

    def describe_idx(i: int):
        s, r, o, t = [int(x) for x in q_all[i]]
        ph = sorted([x for x in pair_hist[(s, o)] if x[0] < t], key=lambda x: -x[0])
        hh = [x for x in head_hist[s] if x[0] < t]
        th = [x for x in tail_hist[o] if x[0] < t]
        hh_top = [(rel_name(rid), cnt) for rid, cnt in Counter(x[1] for x in hh).most_common(4)]
        th_top = [(rel_name(rid), cnt) for rid, cnt in Counter(x[1] for x in th).most_common(4)]

        paths = []
        for k in range(pl_3.shape[1]):
            L = int(pl_3[i, k])
            if L > 0 and rc_3[i, k] > 0:
                rids = pd_3["test_path_rels"][i, k, :L].tolist()
                dts = pd_3["test_path_dts"][i, k, :L].tolist()
                paths.append({
                    "len": L,
                    "rels": [rel_name(x) for x in rids],
                    "dts": dts,
                    "beta": round(float(beta[i, k]), 4),
                })
        paths.sort(key=lambda x: -x["beta"])

        g = gates[i]
        return {
            "test_idx": int(i),
            "query": {
                "head_id": s, "head": id2e[s],
                "rel_id": r, "rel": rel_name(r),
                "tail_id": o, "tail": id2e[o],
                "t_idx": t, "date": ts_to_date(t),
                "unseen_head_in_train": s not in train_ents,
                "unseen_tail_in_train": o not in train_ents,
            },
            "rme": {
                "rank": float(ranks_r[i]),
                "gold_prob": round(float(probs_r[i, r]), 4),
                "top3": [{"rel": rel_name(int(x)), "prob": round(float(probs_r[i, int(x)]), 4)} for x in top3_r[i]],
            },
            "crme": {
                "rank": float(ranks_3[i]),
                "gold_prob": round(float(probs_3[i, r]), 4),
                "top3": [{"rel": rel_name(int(x)), "prob": round(float(probs_3[i, int(x)]), 4)} for x in top3_3[i]],
            },
            "gates": {
                "g_ht": round(float(g[0]), 4),
                "g_pair": round(float(g[1]), 4),
                "g_h": round(float(g[2]), 4),
                "g_t": round(float(g[3]), 4),
                "g_inter": round(float(g[4]), 4),
                "gamma_rec": round(float(g[5]), 4),
            },
            "l3_paths_crme": paths,
            "causal_pair_history_count": len(ph),
            "causal_pair_history_latest6": [
                {"date": ts_to_date(pt), "dt": t - pt, "dir": pdir, "rel": rel_name(prid)}
                for pt, prid, pdir in ph[:6]
            ],
            "head_role_history_total": len(hh),
            "head_role_top4": hh_top,
            "tail_role_history_total": len(th),
            "tail_role_top4": th_top,
        }

    rel_counts = np.bincount(tkg["train"][:, 1], minlength=num_r)

    # Cat 1: Long-range pair history breaks L=3 blindness
    c1 = [i for i in range(n) if (not has_l3_r[i]) and (not has_l3_3[i]) and has_pair[i]
          and ranks_3[i] == 1.0 and 10 <= ranks_r[i] <= 60 and rel_counts[q_all[i, 1]] < 3000]
    c1.sort(key=lambda i: -ranks_r[i])

    # Cat 2: Multi-path L=3 confidence disambiguation
    c2 = []
    for i in range(n):
        rc_i = (pl_3[i] > 0) & (rc_3[i] > 0)
        if rc_i.sum() >= 3 and ranks_3[i] == 1.0 and 5 <= ranks_r[i] <= 50:
            b_i = beta[i][rc_i]
            if b_i.max() / max(b_i.min(), 1e-6) >= 2.0:
                c2.append(i)
    c2.sort(key=lambda i: -ranks_r[i])

    # Cat 3: Pure inductive (Train-Unseen entity + no L=3 path + no pair history)
    c3 = [i for i in range(n) if ((q_all[i, 0] not in train_ents) or (q_all[i, 2] not in train_ents))
          and (not has_l3_r[i]) and (not has_pair[i]) and ranks_3[i] == 1.0 and ranks_r[i] >= 5]
    c3.sort(key=lambda i: -ranks_r[i])

    # Cat 4: Cold-start (seen entities, no L=3 path, no pair history)
    c4 = [i for i in range(n) if (not has_l3_r[i]) and (not has_pair[i])
          and ranks_3[i] == 1.0 and 10 <= ranks_r[i] <= 60 and rel_counts[q_all[i, 1]] < 2000]
    c4.sort(key=lambda i: -ranks_r[i])

    out = {}
    for cat_name, idxs in [
        ("cat1_long_range_pair", c1[:8]),
        ("cat2_multipath_conf", c2[:8]),
        ("cat3_unseen_inductive", c3[:6]),
        ("cat4_cold_start_role", c4[:8]),
    ]:
        out[cat_name] = [describe_idx(i) for i in idxs]
        print(f"\n================ {cat_name} ================")
        for item in out[cat_name]:
            q = item["query"]
            print(f"[idx={item['test_idx']}] ({q['head']}, ?, {q['tail']}, {q['date']}) | Gold: {q['rel']} | Unseen=({q['unseen_head_in_train']},{q['unseen_tail_in_train']})")
            print(f"   RME  rank={item['rme']['rank']:.0f} (p={item['rme']['gold_prob']}) top3={[x['rel'] for x in item['rme']['top3']]}")
            print(f"   CRME rank={item['crme']['rank']:.0f} (p={item['crme']['gold_prob']}) top3={[x['rel'] for x in item['crme']['top3']]}")
            print(f"   Gates: {item['gates']}")
            if item["l3_paths_crme"]:
                print(f"   L=3 Paths ({len(item['l3_paths_crme'])}): {item['l3_paths_crme'][:4]}")
            if item["causal_pair_history_latest6"]:
                print(f"   Pair Hist ({item['causal_pair_history_count']}): {item['causal_pair_history_latest6'][:4]}")
            print(f"   Head Role ({item['head_role_history_total']}): {item['head_role_top4'][:3]} | Tail Role ({item['tail_role_history_total']}): {item['tail_role_top4'][:3]}")

    out_path = "results/crme_v3/extended/icews14_case_studies_pool.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full candidate pool to {out_path}")


if __name__ == "__main__":
    main()
