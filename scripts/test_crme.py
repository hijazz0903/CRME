import argparse
import os
import tempfile
import numpy as np
import torch

from crme.dataset import (
    build_snapshot_csr,
    extract_or_load_paths,
    reverse_paths_batch,
    _extract_chunk_worker,
    _dedup_cross_split_quads,
)
from crme.causal_memory import (
    extract_or_load_causal_memory,
    compute_adaptive_gammas,
    reverse_pair_batch,
    reverse_bridge_batch,
)
from crme.model import CRME, SharedPathEncoder
from crme.evaluate import _compute_ranks, build_time_filter_dict, _compute_filtered_ranks
from train import train_and_eval


def test_pool_slots():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [0.0, 0.0]], device=device)
    offsets = torch.tensor([0, 2, 2, 3], dtype=torch.long, device=device)
    rels = torch.tensor([0, 2, 1], dtype=torch.long, device=device)
    weights = torch.tensor([2.0, 1.0, 3.0], dtype=torch.float32, device=device)
    slots = torch.tensor([-1, 0, 1, 2, -1], dtype=torch.long, device=device)
    out = SharedPathEncoder._pool_slots(slots, offsets, rels, weights, emb)
    expected = torch.tensor([[0.0, 0.0], [7.0, 10.0], [0.0, 0.0], [9.0, 12.0], [0.0, 0.0]], device=device)
    assert torch.allclose(out, expected)
    print("[PASS] test_pool_slots")


def test_r8_csr_dedup_and_cap():
    tkg = {
        "num_e": 4, "num_r": 3, "num_r_total": 6, "pad_rel": 6, "num_t": 2,
        "train": np.array([[0, 0, 1, 0], [0, 0, 1, 0], [0, 1, 2, 0], [0, 2, 3, 0], [0, 0, 0, 0]], dtype=np.int32),
        "valid": np.zeros((0, 4), dtype=np.int32),
        "test": np.zeros((0, 4), dtype=np.int32),
    }
    csr = build_snapshot_csr(tkg, unique_relations=True, max_shared_rels=2, remove_self_loops=True)
    s, e = csr["hh_offsets"][0], csr["hh_offsets"][1]
    assert (e - s) == 2 and np.allclose(csr["hh_weights"][s:e], np.array([0.5, 0.5], dtype=np.float32))
    print("[PASS] test_r8_csr_dedup_and_cap")


def test_r4_backtracking_and_r9_dedup():
    snap_edges = {0: [(0, 0, 1), (1, 1, 2)], 1: [(0, 2, 3)]}
    _, out_pr, _, out_pl, out_rc, _, _ = _extract_chunk_worker((
        [2], snap_edges, {2: [(0, 0, 3, 2, 8)]},
        4, 3, 8, 2, 4, 0.05, 16, 4, True, False, True, 1000000007,
    ))
    pr, pl, rc = out_pr[0], out_pl[0], out_rc[0]
    for m in range(len(pl)):
        L = int(pl[m])
        for h in range(L - 1):
            r_a, r_b = int(pr[m, h]), int(pr[m, h + 1])
            assert r_b != (r_a + 4 if r_a < 4 else r_a - 4), "R4 inverse backtracking detected"
    reached_sigs = {tuple(pr[m, :pl[m]].tolist()) for m in range(len(pl)) if pl[m] > 0 and rc[m] == 1}
    weak_sigs = {tuple(pr[m, :pl[m]].tolist()) for m in range(len(pl)) if pl[m] > 0 and rc[m] == 0}
    assert reached_sigs.isdisjoint(weak_sigs), "R9 weak path overlaps reached path"
    print("[PASS] test_r4_backtracking_and_r9_dedup")


def test_reverse_paths_pairs_and_bridges():
    pr = torch.tensor([[[0, 4, 6], [1, 6, 6]]], dtype=torch.long)
    pd = torch.tensor([[[2, 1, 0], [3, 0, 0]]], dtype=torch.long)
    pl = torch.tensor([[2, 1]], dtype=torch.long)
    rc = torch.tensor([[1, 0]], dtype=torch.long)
    r_pr, r_pd, r_pl = reverse_paths_batch(pr, pd, pl, num_r=3, path_reached=rc)
    assert tuple(r_pr[0, 0].tolist()) == (1, 3, 6) and r_pl[0, 1].item() == 0

    pair_r = torch.tensor([[0, 4, 6]], dtype=torch.long)
    pair_f = torch.ones((1, 3, 4))
    pair_s = torch.ones((1, 4))
    ipr, _, _ = reverse_pair_batch(pair_r, pair_f, pair_s, num_r=3)
    assert tuple(ipr[0].tolist()) == (3, 1, 6)

    br_r = torch.tensor([[[0, 1], [6, 6]]], dtype=torch.long)
    br_f = torch.tensor([[[0.5, 0.25, 0.8], [0.0, 0.0, 0.0]]])
    br_s = torch.ones((1, 3))
    ibr, ibf, _ = reverse_bridge_batch(br_r, br_f, br_s, num_r=3)
    assert tuple(ibr[0, 0].tolist()) == (4, 3) and torch.allclose(ibf[0, 0, 0], br_f[0, 0, 1])
    print("[PASS] test_reverse_paths_pairs_and_bridges")


def test_zero_eval_leakage_and_multilabel_consistency():
    tkg_a = {
        "name": "LEAK_A", "num_e": 6, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 5,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 1], [0, 2, 3, 1], [3, 3, 2, 2]], dtype=np.int32),
        "valid": np.array([[0, 0, 2, 3], [0, 3, 2, 3]], dtype=np.int32),
        "test": np.array([[0, 1, 2, 4], [0, 2, 2, 4]], dtype=np.int32),
    }
    tkg_b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tkg_a.items()}
    tkg_b["test"] = np.array([[0, 3, 2, 4], [0, 0, 2, 4]], dtype=np.int32)
    with tempfile.TemporaryDirectory() as tmp:
        pa = extract_or_load_paths(tkg_a, cache_dir=tmp, num_workers=1, crme_rules=True)
        pb = extract_or_load_paths(tkg_b, cache_dir=tmp, num_workers=2, crme_rules=True)
        assert np.array_equal(pa["test_path_rels"][0], pa["test_path_rels"][1])
        assert np.array_equal(pa["test_path_rels"], pb["test_path_rels"])
        assert np.array_equal(pa["test_path_dts"], pb["test_path_dts"])
    print("[PASS] test_zero_eval_leakage_and_multilabel_consistency")


def test_r7_total_cap_and_augmented_neg_filter():
    tkg = {
        "name": "R7_SYNTH", "num_e": 4, "num_r": 2, "num_r_total": 4, "pad_rel": 4, "num_t": 3,
        "train": np.array([[0, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 2]], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 2]], dtype=np.int32),
        "test": np.array([[0, 0, 1, 2]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        pd = extract_or_load_paths(tkg, cache_dir=tmp, num_workers=1, crme_rules=True, max_weak_paths=2, rel_path_cap=3)
        r0_mask = tkg["train"][:, 1] == 0
        assert int((pd["train_path_lens"][r0_mask] > 0).sum()) <= 3
    print("[PASS] test_r7_total_cap_and_augmented_neg_filter")


def test_cache_integrity_and_malformed_rejection():
    tkg = {
        "name": "CACHE_SYNTH", "num_e": 4, "num_r": 2, "num_r_total": 4, "pad_rel": 4, "num_t": 3,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 1]], dtype=np.int32),
        "valid": np.array([[0, 0, 2, 2]], dtype=np.int32),
        "test": np.array([[0, 1, 2, 2]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        pd = extract_or_load_paths(tkg, cache_dir=tmp, num_workers=1, crme_rules=True)
        cp = pd["cache_path"]
        assert extract_or_load_paths(tkg, cache_dir=tmp, num_workers=1, crme_rules=True, cache_only=True)["loaded_from_cache"]

        with np.load(cp, allow_pickle=False) as d:
            raw = {k: d[k].copy() for k in d.files}

        mutations = [
            lambda x: x.__setitem__("valid_path_dts", np.zeros((1, 1, 1), dtype=np.uint8)),
            lambda x: x.pop("train_neg_inv"),
            lambda x: x.__setitem__("train_path_rels", x["train_path_rels"].astype(np.float32)),
            lambda x: x["train_path_lens"].__setitem__((0, 0), 5),
        ]
        for mut in mutations:
            bad = {k: v.copy() for k, v in raw.items()}
            mut(bad)
            bad_p = os.path.join(tmp, "bad.npz")
            np.savez(bad_p, **bad)
            raised = False
            try:
                extract_or_load_paths(tkg, cache_dir=tmp, num_workers=1, crme_rules=True, cache_only=True, cache_path_override=bad_p)
            except ValueError:
                raised = True
            assert raised, "Malformed NPZ cache was not rejected!"
    print("[PASS] test_cache_integrity_and_malformed_rejection")


def test_eval_tie_nan_and_filtered():
    sc = torch.tensor([[1.0, 5.0, 5.0, 0.0]])
    assert _compute_ranks(sc, torch.tensor([1]), tie_policy="average").item() == 1.5
    raised = False
    try:
        _compute_ranks(torch.tensor([[1.0, float("nan"), 0.0, 0.0]]), torch.tensor([0]))
    except ValueError:
        raised = True
    assert raised

    tkg = {
        "num_r": 2,
        "train": np.zeros((0, 4), dtype=np.int32),
        "valid": np.zeros((0, 4), dtype=np.int32),
        "test": np.array([[0, 0, 1, 2], [0, 1, 1, 2]], dtype=np.int32),
    }
    fdict = build_time_filter_dict(tkg)
    rk = _compute_filtered_ranks(torch.tensor([[1.0, 9.0, 0.0, 0.0]]), torch.tensor([0]), torch.tensor([0]), torch.tensor([1]), torch.tensor([2]), fdict)
    assert rk.item() == 1.0
    print("[PASS] test_eval_tie_nan_and_filtered")


def test_param_bounds():
    for hl, mpl in ((0, 4), (256, 4), (3, 0)):
        raised = False
        try:
            train_and_eval(argparse.Namespace(history_len=hl, max_path_len=mpl))
        except ValueError:
            raised = True
        assert raised
    print("[PASS] test_param_bounds")


def test_strict_causality_inductive_multistep_and_grad_isolation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg_a = {
        "name": "CAUSAL_A", "num_e": 12, "num_r": 5, "num_r_total": 10, "pad_rel": 10, "num_t": 7,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 1], [0, 2, 2, 2], [3, 3, 4, 3]], dtype=np.int32),
        "valid": np.array([[0, 0, 2, 4], [1, 2, 3, 4]], dtype=np.int32),
        "test": np.array([[0, 1, 2, 5], [9, 0, 10, 5], [3, 4, 4, 6]], dtype=np.int32),  # 9,10 unseen entities!
    }
    tkg_b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tkg_a.items()}
    tkg_b["test"] = np.array([[0, 4, 2, 5], [9, 3, 10, 5], [0, 2, 1, 5], [1, 0, 2, 5], [3, 4, 4, 6]], dtype=np.int32)

    with tempfile.TemporaryDirectory() as tmp:
        cm_a = extract_or_load_causal_memory(tkg_a, max_pair_rels=6, max_ent_rels=6, cache_dir=tmp, extract_bridges=True, max_bridges=4)
        cm_b = extract_or_load_causal_memory(tkg_b, max_pair_rels=6, max_ent_rels=6, cache_dir=tmp, extract_bridges=True, max_bridges=4)
        # Same-timestamp t=5 extra edges & label flips MUST NOT change t=5 features!
        assert np.array_equal(cm_a["test_pair_rels"][:2], cm_b["test_pair_rels"][:2])
        assert np.array_equal(cm_a["test_pair_feats"][:2], cm_b["test_pair_feats"][:2])
        assert np.array_equal(cm_a["test_bridge_rels"][:2], cm_b["test_bridge_rels"][:2])

        # Multi-step cutoff at t <= 4: t=5 edges MUST NOT leak into t=6 query!
        cm_ms_a = extract_or_load_causal_memory(tkg_a, max_pair_rels=6, max_ent_rels=6, cache_dir=tmp, history_cutoff_t=4, extract_bridges=True, max_bridges=4)
        cm_ms_b = extract_or_load_causal_memory(tkg_b, max_pair_rels=6, max_ent_rels=6, cache_dir=tmp, history_cutoff_t=4, extract_bridges=True, max_bridges=4)
        assert np.array_equal(cm_ms_a["test_pair_rels"][2], cm_ms_b["test_pair_rels"][4])

        # Adaptive gammas check
        pg, eg = compute_adaptive_gammas(365)
        assert 0.0 < pg[0] < pg[1] < pg[2] < 1.0 and 0.0 < eg[0] < eg[1] < 1.0

        csr = build_snapshot_csr(tkg_a, remove_self_loops=True)
        pd = extract_or_load_paths(tkg_a, history_len=3, max_paths=4, max_path_len=3, num_walks=4, max_neg=2, num_workers=1, cache_dir=tmp, crme_rules=True)
        M = pd["test_path_lens"].shape[1]
        q = tkg_a["test"]
        es = torch.from_numpy(q[:, 0]).long().to(device)
        eo = torch.from_numpy(q[:, 2]).long().to(device)
        tq = torch.from_numpy(q[:, 3]).long().to(device)
        rg = torch.from_numpy(q[:, 1]).long().to(device)
        pr = torch.from_numpy(pd["test_path_rels"]).long().to(device)
        pdt = torch.from_numpy(pd["test_path_dts"]).long().to(device)
        pl = torch.from_numpy(pd["test_path_lens"]).long().to(device)
        rc = torch.from_numpy(pd["test_path_reached"]).long().to(device)
        p_r = torch.from_numpy(cm_a["test_pair_rels"]).long().to(device)
        p_f = torch.from_numpy(cm_a["test_pair_feats"]).float().to(device)
        p_s = torch.from_numpy(cm_a["test_pair_summary"]).float().to(device)
        b_r = torch.from_numpy(cm_a["test_bridge_rels"]).long().to(device)
        b_f = torch.from_numpy(cm_a["test_bridge_feats"]).float().to(device)
        b_s = torch.from_numpy(cm_a["test_bridge_summary"]).float().to(device)

        for s2 in ("conf_gate", "plain_gate", "mean", "concat"):
            for use_br in (False, True):
                m = CRME(10, 12, 7, csr, causal_mem=cm_a, dim=32, history_len=3, max_paths=M, stage2_fusion=s2, use_bridge=use_br).to(device)
                kw = {"pair_rels": p_r, "pair_feats": p_f, "pair_summary": p_s}
                if use_br:
                    kw.update({"bridge_rels": b_r, "bridge_feats": b_f, "bridge_summary": b_s})
                sc, aux = m(es, eo, tq, pr, pdt, pl, path_reached=rc, return_aux=True, **kw)
                tot_l, _, c_l = m.compute_loss(sc, rg, aux=aux, return_components=True)
                assert torch.isfinite(sc).all() and torch.isfinite(tot_l) and torch.isfinite(c_l)
                tot_l.backward()

        # Verify L_conf gradient isolation (ONLY conf_head receives gradients)
        m_iso = CRME(10, 12, 7, csr, causal_mem=cm_a, dim=32, history_len=3, max_paths=M).to(device)
        m_iso.zero_grad()
        _, aux_iso = m_iso(es, eo, tq, pr, pdt, pl, path_reached=rc, return_aux=True, pair_rels=p_r, pair_feats=p_f, pair_summary=p_s)
        m_iso.compute_confidence_loss(aux_iso, rg).backward()
        for name, p in m_iso.named_parameters():
            gn = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
            if "conf_head" in name:
                assert gn > 0.0, f"Expected non-zero L_conf grad for {name}"
            else:
                assert gn == 0.0, f"L_conf leaked gradient into {name}: {gn}"

        # Unseen entity safety (entities 9 and 10 had zero training history)
        m_iso.eval()
        with torch.no_grad():
            sc_u = m_iso(es, eo, tq, pr, pdt, pl, path_reached=rc, pair_rels=p_r, pair_feats=p_f, pair_summary=p_s)
            assert torch.isfinite(sc_u[1]).all()

    print("[PASS] test_strict_causality_inductive_multistep_and_grad_isolation")


def test_cross_split_dedup():
    splits = {
        "train": np.array([[0, 1, 2, 0], [1, 0, 2, 1]], dtype=np.int32),
        "valid": np.array([[1, 0, 2, 1], [2, 1, 3, 2]], dtype=np.int32),
        "test": np.array([[2, 1, 3, 2], [0, 1, 2, 0], [3, 0, 1, 3]], dtype=np.int32),
    }
    cleaned, stats = _dedup_cross_split_quads(splits, dataset_name="SYNTH_DEDUP")
    assert stats["valid_removed"] == 1 and stats["test_removed"] == 2
    assert len(cleaned["valid"]) == 1 and len(cleaned["test"]) == 1
    print("[PASS] test_cross_split_dedup")


def test_audit_m2_m4_n1_n6_regressions():
    from crme.dataset import load_raw_tkg
    from scripts.analyze_crme import normalize_dataset_alias, resolve_portable_cache_path, parse_saved_config

    # M2: Source-level test exclusion even when test timestamps are interleaved or on the boundary (t <= cutoff)
    tkg_interleaved = {
        "name": "M2_INTERLEAVED", "num_e": 6, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 4,
        "train": np.array([[3, 0, 4, 0]], dtype=np.int32),
        "valid": np.array([[4, 0, 5, 2]], dtype=np.int32),
        "test": np.array([
            [0, 1, 2, 1],  # interleaved t=1 < valid_max=2!
            [0, 2, 2, 2],  # boundary t=2 == valid_max=2!
            [0, 3, 2, 3],  # future query at t=3
        ], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csr_nt = build_snapshot_csr(tkg_interleaved, history_cutoff_t=2, exclude_test_history=True)
        # Slot (t=1, e=0) and (t=2, e=0) must be completely empty!
        assert csr_nt["hh_offsets"][1 * 6 + 0] == csr_nt["hh_offsets"][1 * 6 + 1]
        assert csr_nt["hh_offsets"][2 * 6 + 0] == csr_nt["hh_offsets"][2 * 6 + 1]

        pd_nt = extract_or_load_paths(
            tkg_interleaved, history_len=3, max_paths=4, max_path_len=3, num_walks=8, max_neg=2,
            num_workers=1, cache_dir=tmp, crme_rules=True, history_cutoff_t=2, exclude_test_history=True,
        )
        assert pd_nt["test_path_lens"][2].sum() == 0, "M2 violation: test edges leaked into frozen H-T paths!"

        cm_nt = extract_or_load_causal_memory(
            tkg_interleaved, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
            history_cutoff_t=2, extract_bridges=True, max_bridges=4, exclude_test_history=True,
        )
        assert cm_nt["test_pair_summary"][2, 0] == 0.0, "M2 violation: test edges leaked into frozen pair history!"
        assert cm_nt["test_bridge_summary"][2, 0] == 0.0, "M2 violation: test edges leaked into frozen bridges!"
        assert cm_nt["ent_med_activity"][3 * 6 + 0] == 0.0, "M2 violation: test edges leaked into frozen entity profile!"

        # N1: cache_only=True + force_recompute=True must raise ValueError; corrupted CSR offsets & pad feats rejected
        raised_conflict = False
        try:
            extract_or_load_causal_memory(
                tkg_interleaved, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
                history_cutoff_t=2, extract_bridges=True, max_bridges=4, exclude_test_history=True,
                cache_only=True, force_recompute=True,
            )
        except ValueError:
            raised_conflict = True
        assert raised_conflict, "N1 violation: cache_only + force_recompute was not rejected!"

        with np.load(cm_nt["cache_path"], allow_pickle=False) as d:
            raw_cm = {k: d[k].copy() for k in d.files}

        for desc, mut in (
            ("non_monotonic_offsets", lambda x: x["ent_med_offsets"].__setitem__(1, 999999999)),
            ("nonzero_first_offset", lambda x: x["ent_med_offsets"].__setitem__(0, 1)),
            ("nonzero_padded_pair_feat", lambda x: x["test_pair_feats"].__setitem__((2, 0, 0), np.float16(1.0))),
        ):
            bad = {k: v.copy() for k, v in raw_cm.items()}
            mut(bad)
            bp = os.path.join(tmp, f"bad_{desc}.npz")
            np.savez(bp, **bad)
            raised_bad = False
            try:
                extract_or_load_causal_memory(
                    tkg_interleaved, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
                    history_cutoff_t=2, extract_bridges=True, max_bridges=4, exclude_test_history=True,
                    cache_only=True, cache_path_override=bp,
                )
            except ValueError:
                raised_bad = True
            assert raised_bad, f"N1 violation: malformed CAUSALv1 ({desc}) was not rejected!"

        # N6: Empty valid split loads as (0, 4) and works in CSR; bad batch_size/eval_every/gammas rejected
        ds_dir = os.path.join(tmp, "EMPTY_VAL")
        os.makedirs(ds_dir, exist_ok=True)
        open(os.path.join(ds_dir, "stat.txt"), "w").write("4\t2\n")
        open(os.path.join(ds_dir, "train.txt"), "w").write("0\t0\t1\t0\n")
        open(os.path.join(ds_dir, "valid.txt"), "w").write("")
        open(os.path.join(ds_dir, "test.txt"), "w").write("0\t1\t1\t1\n")
        tkg_ev = load_raw_tkg("EMPTY_VAL", data_root=tmp)
        assert tkg_ev["valid"].shape == (0, 4)
        build_snapshot_csr(tkg_ev, exclude_test_history=True)

        for bad_ns in (
            argparse.Namespace(history_len=3, max_path_len=4, batch_size=0, eval_every=1, epochs=1, patience=1),
            argparse.Namespace(history_len=3, max_path_len=4, batch_size=10, eval_every=0, epochs=1, patience=1),
        ):
            raised_b = False
            try:
                train_and_eval(bad_ns)
            except ValueError:
                raised_b = True
            assert raised_b

        for bad_kw in ({"pair_gammas": (0.9,)}, {"ent_gammas": (1.5, 0.9)}):
            raised_g = False
            try:
                extract_or_load_causal_memory(tkg_ev, cache_dir=tmp, **bad_kw)
            except ValueError:
                raised_g = True
            assert raised_g

        # M4: Alias normalization, portable Windows->POSIX cache path resolution, unified config parser
        assert normalize_dataset_alias("GDELT_REGCN") == ("GDELT", "gdelt", "GDELT")
        dummy_npz = os.path.join(tmp, "ICEWS14_demo.npz")
        open(dummy_npz, "wb").write(b"x")
        assert resolve_portable_cache_path(r"cache\ICEWS14_demo.npz", tmp) == dummy_npz
        pc = parse_saved_config({
            "history_len": 3, "decay": 0.9, "rho": 0.05, "max_paths": 8, "max_path_len": 4,
            "num_walks": 16, "max_neg": 5, "dim": 256, "dropout": 0.1, "tie_decoder": False,
            "unique_shared": False, "v3_use_bridge": True, "v3_max_bridges": 8,
            "pair_gammas": "0.8,0.95,0.99", "ent_gammas": "0.9,0.99", "adaptive_gammas": True,
            "query_dir": "both",
        })
        assert pc["use_bridge"] is True and pc["max_bridges"] == 8 and pc["adaptive_gammas"] is True
        assert pc["pair_gammas"] == (0.8, 0.95, 0.99) and pc["query_dir"] == "both"

    print("[PASS] test_audit_m2_m4_n1_n6_regressions")


if __name__ == "__main__":
    test_pool_slots()
    test_r8_csr_dedup_and_cap()
    test_r4_backtracking_and_r9_dedup()
    test_reverse_paths_pairs_and_bridges()
    test_zero_eval_leakage_and_multilabel_consistency()
    test_r7_total_cap_and_augmented_neg_filter()
    test_cache_integrity_and_malformed_rejection()
    test_eval_tie_nan_and_filtered()
    test_param_bounds()
    test_strict_causality_inductive_multistep_and_grad_isolation()
    test_cross_split_dedup()
    test_audit_m2_m4_n1_n6_regressions()
    print("\nALL 12 CRME UNIT & REGRESSION TESTS PASSED!")
