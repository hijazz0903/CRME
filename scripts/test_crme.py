import os
import sys
import signal
import tempfile
import numpy as np
import torch
from crme.dataset import (
    CACHE_VERSION,
    _dedup_cross_split_quads,
    reverse_paths_batch,
    build_snapshot_csr,
    extract_or_load_paths,
    _extract_chunk_worker,
    _compute_r7_per_query_caps,
    _enforce_r7_budget,
    _inv_rel,
)
from crme.model import RME, CRME, SharedPathEncoder
from crme.evaluate import _compute_ranks, build_time_filter_dict, _compute_filtered_ranks


def _tiny_train_fixture():
    tkg = {
        "name": "TINY_RESUME", "num_e": 4, "num_r": 2, "num_r_total": 4,
        "pad_rel": 4, "num_t": 4,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 0], [2, 0, 3, 1],
                            [3, 1, 0, 1], [0, 1, 2, 2], [2, 0, 1, 2]], dtype=np.int32),
        "valid": np.array([[0, 1, 1, 3], [1, 0, 3, 3]], dtype=np.int32),
        "test": np.array([[0, 0, 2, 3], [1, 1, 3, 3]], dtype=np.int32),
        "split_dedup_removed": {"valid_removed": 0, "test_removed": 0},
    }
    offsets = np.zeros(tkg["num_t"] * tkg["num_e"] + 1, dtype=np.int64)
    csr = {"hh_offsets": offsets, "hh_rels": np.empty(0, dtype=np.int32),
           "hh_weights": np.empty(0, dtype=np.float32), "tt_offsets": offsets.copy(),
           "tt_rels": np.empty(0, dtype=np.int32), "tt_weights": np.empty(0, dtype=np.float32)}
    path_data = {"loaded_from_cache": True, "extract_time": np.array([0.0]),
                 "cache_path": "synthetic.npz", "cache_fingerprint": "tiny-cache-v1"}
    for split, rows in (("train", tkg["train"]), ("valid", tkg["valid"]), ("test", tkg["test"])):
        n = len(rows)
        path_data[f"{split}_path_rels"] = np.full((n, 2, 2), 4, dtype=np.int16)
        path_data[f"{split}_path_dts"] = np.zeros((n, 2, 2), dtype=np.uint8)
        path_data[f"{split}_path_lens"] = np.zeros((n, 2), dtype=np.uint8)
        path_data[f"{split}_path_reached"] = np.zeros((n, 2), dtype=np.uint8)
    path_data["train_neg_fwd"] = np.array([[1], [0], [1], [0], [0], [1]], dtype=np.int16)
    path_data["train_neg_inv"] = np.array([[3], [2], [3], [2], [2], [3]], dtype=np.int16)
    return tkg, csr, path_data


def _run_tiny_train(args, on_first_eval=None):
    import train as train_module
    from unittest.mock import patch
    from crme.evaluate import evaluate_split as real_evaluate_split
    tkg, csr, path_data = _tiny_train_fixture()
    calls = {"eval": 0}
    def eval_hook(*ev_args, **ev_kwargs):
        calls["eval"] += 1
        result = real_evaluate_split(*ev_args, **ev_kwargs)
        if on_first_eval is not None and calls["eval"] == 1:
            on_first_eval()
        return result
    ddir = os.path.join(os.path.dirname(os.path.abspath(args.save_ckpt)), "dummy_icews14")
    os.makedirs(ddir, exist_ok=True)
    for sp in ("train.txt", "valid.txt", "test.txt", "stat.txt"):
        fp = os.path.join(ddir, sp)
        if not os.path.exists(fp):
            with open(fp, "w", encoding="utf-8") as f:
                f.write("4\t2\t0\n" if sp == "stat.txt" else "0\t0\t1\t0\n")
    patched_dirs = dict(train_module.DATASET_DIRS)
    patched_dirs["ICEWS14"] = ddir
    with patch.object(train_module, "DATASET_DIRS", patched_dirs), \
         patch.object(train_module, "load_raw_tkg", return_value=tkg), \
         patch.object(train_module, "build_snapshot_csr", return_value=csr), \
         patch.object(train_module, "extract_or_load_paths", return_value=path_data), \
         patch.object(train_module, "evaluate_split", side_effect=eval_hook):
        return train_module.train_and_eval(args)


def _tiny_args(tmp, extra=()):
    import train as train_module
    from unittest.mock import patch
    argv = ["train.py", "--dataset", "ICEWS14", "--cpu", "--epochs", "2", "--patience", "5",
            "--batch_size", "2", "--dim", "16", "--max_paths", "2", "--max_path_len", "2",
            "--history_len", "2", "--max_neg", "1", "--num_walks", "1", "--dropout", "0.0",
            "--save_json", os.path.join(tmp, "result.json"), "--save_ckpt", os.path.join(tmp, "best.pt"), *extra]
    with patch.object(sys, "argv", argv):
        return train_module.parse_args()


def test_pool_slots():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    offsets = torch.tensor([0, 0, 2, 3, 3], dtype=torch.long, device=device)
    rels = torch.tensor([0, 2, 1], dtype=torch.long, device=device)
    weights = torch.tensor([0.25, 0.75, 1.0], dtype=torch.float32, device=device)
    emb = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 4.0],
        [0.0, 0.0, 0.0],
    ], device=device)
    slots = torch.tensor([0, 1, -1, 2, 3], dtype=torch.long, device=device)
    out = SharedPathEncoder._pool_slots(slots, offsets, rels, weights, emb)
    expected = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 3.0],
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
    ], device=device)
    assert torch.allclose(out, expected, atol=1e-6), f"Mismatch:\n{out}\nvs\n{expected}"
    print("[PASS] test_pool_slots")


def test_r8_csr_dedup_and_cap():
    tkg = {
        "num_e": 5, "num_r": 4, "num_t": 1,
        "train": np.array([
            [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0],
            [0, 1, 1, 0], [0, 1, 2, 0],
            [0, 2, 4, 0],
            [0, 3, 0, 0],  # self-loop
        ], dtype=np.int32),
        "valid": np.empty((0, 4), dtype=np.int32),
        "test": np.empty((0, 4), dtype=np.int32),
    }
    csr = build_snapshot_csr(tkg, unique_relations=True, max_shared_rels=2, remove_self_loops=True)
    s0, e0 = csr["hh_offsets"][0], csr["hh_offsets"][1]
    rels_0 = set(csr["hh_rels"][s0:e0].tolist())
    w_0 = csr["hh_weights"][s0:e0]
    assert rels_0 == {0, 1}, f"Expected {{0, 1}}, got {rels_0}"
    assert np.allclose(w_0, [0.5, 0.5]), f"Expected [0.5, 0.5], got {w_0}"
    print("[PASS] test_r8_csr_dedup_and_cap")


def test_r4_no_inverse_backtracking_node_pingpong_and_r9_dedup():
    # 1) Normal graph: verify R4 (no adjacent inverse relations) & R9 weak paths
    snap_edges = {0: [(0, 0, 1), (1, 1, 2), (0, 2, 3)]}
    queries_by_t = {1: [(0, 0, 0, 2, 4)]}
    out_idx, out_pr, out_pd, out_pl, out_rc, out_nf, out_ni = _extract_chunk_worker((
        [1], snap_edges, queries_by_t,
        3, 1, 4, 2, 4, 0.05, 16, 3,
        True, False, True, 42,
    ))
    for m in range(out_pr.shape[1]):
        plen = int(out_pl[0, m])
        for k in range(plen - 1):
            r_cur = int(out_pr[0, m, k])
            r_nxt = int(out_pr[0, m, k + 1])
            assert r_nxt != _inv_rel(r_cur, 3), f"R4 violated: {out_pr[0, m]}"
    assert (out_rc[0] == 1).sum() >= 1, "Expected at least 1 reached H-T path"
    assert ((out_pl[0] > 0) & (out_rc[0] == 0)).sum() >= 1, "Expected at least 1 R9 weak path"

    # 2) R4 node ping-pong on 2-hop & guided closure:
    # History at t=0: 0 -r0-> 1 and 1 -r1-> 0 (different relations, same endpoints).
    # Query at t=1: (0, ?, 0, 1). Path 0 -> 1 -> 0 is node ping-pong and MUST NOT be closed as reached under R4!
    snap_pp = {0: [(0, 0, 1), (1, 1, 0)]}
    q_pp = {1: [(0, 0, 0, 0, 4)]}
    _, pr_pp, _, pl_pp, rc_pp, _, _ = _extract_chunk_worker((
        [1], snap_pp, q_pp,
        3, 1, 4, 2, 4, 0.05, 32, 3,
        True, False, True, 42,
    ))
    assert (rc_pp[0] == 1).sum() == 0, f"R4 ping-pong leaked into reached paths: {pr_pp[0]}, lens={pl_pp[0]}, rc={rc_pp[0]}"

    # 3) R9 weak-path vs reached-path signature overlap check:
    # Construct a graph where a random walk can produce [r0, r1] as unreached (0->1->3)
    # AND ALSO as reached (0->1->2) -> after post-loop cleanup, reached & weak signatures MUST be disjoint!
    snap_ov = {0: [(0, 0, 1), (1, 1, 2), (1, 1, 3), (0, 2, 4)]}
    q_ov = {1: [(0, 0, 0, 2, 8)]}
    _, pr_ov, pd_ov, pl_ov, rc_ov, _, _ = _extract_chunk_worker((
        [1], snap_ov, q_ov,
        4, 1, 8, 4, 4, 0.05, 64, 3,
        True, False, True, 7,
    ))
    reached_sigs = set()
    weak_sigs = set()
    for m in range(pr_ov.shape[1]):
        L = int(pl_ov[0, m])
        if L == 0:
            continue
        sig = tuple((int(pr_ov[0, m, k]), int(pd_ov[0, m, k])) for k in range(L))
        if rc_ov[0, m] == 1:
            reached_sigs.add(sig)
        else:
            weak_sigs.add(sig)
    assert reached_sigs.isdisjoint(weak_sigs), f"R9 overlap between reached and weak sigs: {reached_sigs & weak_sigs}"
    print("[PASS] test_r4_no_inverse_backtracking_node_pingpong_and_r9_dedup")


def test_reverse_paths():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_r, pad = 10, 20
    pr = torch.tensor([[[2, 13, 5, pad], [3, 4, pad, pad], [pad, pad, pad, pad]]], device=device)
    pd = torch.tensor([[[1, 2, 3, 0], [1, 1, 0, 0], [0, 0, 0, 0]]], device=device)
    pl = torch.tensor([[3, 2, 0]], device=device)
    rc = torch.tensor([[1, 0, 0]], device=device)  # slot 0 reached, slot 1 weak

    ir, idt, il = reverse_paths_batch(pr, pd, pl, num_r)
    assert ir[0, 0].tolist() == [15, 3, 12, pad]
    assert idt[0, 0].tolist() == [3, 2, 1, 0]
    assert ir[0, 2].tolist() == [pad, pad, pad, pad]

    # With path_reached provided, weak path slot 1 must be masked out (not reversed)
    ir_m, idt_m, il_m = reverse_paths_batch(pr, pd, pl, num_r, path_reached=rc)
    assert ir_m[0, 0].tolist() == [15, 3, 12, pad]
    assert il_m[0, 0].item() == 3
    assert il_m[0, 1].item() == 0, f"Weak path must be zeroed on reverse, got len={il_m[0, 1].item()}"
    assert ir_m[0, 1].tolist() == [pad, pad, pad, pad]
    assert idt_m[0, 1].tolist() == [0, 0, 0, 0]
    print("[PASS] test_reverse_paths (including weak-path masking for bidirectional mode)")


def test_all_rme_and_crme_modes_and_fp16():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csr = {
        "hh_offsets": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "hh_rels": np.array([0, 3], dtype=np.int32),
        "hh_weights": np.array([1.0, 1.0], dtype=np.float32),
        "tt_offsets": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "tt_rels": np.array([2, 1], dtype=np.int32),
        "tt_weights": np.array([1.0, 1.0], dtype=np.float32),
    }
    M, K = 4, 3
    e_s = torch.tensor([0, 1, 0, 1], device=device)
    e_o = torch.tensor([1, 0, 1, 0], device=device)
    t_q = torch.tensor([1, 1, 0, 1], device=device)
    pr = torch.tensor([
        [[0, 4, 4], [1, 2, 4], [3, 4, 4], [4, 4, 4]],
        [[4, 4, 4], [4, 4, 4], [4, 4, 4], [4, 4, 4]],
        [[3, 1, 0], [2, 4, 4], [4, 4, 4], [4, 4, 4]],
        [[2, 4, 4], [4, 4, 4], [4, 4, 4], [4, 4, 4]],
    ], device=device)
    pd = torch.tensor([
        [[1, 0, 0], [1, 2, 0], [1, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[1, 1, 2], [2, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[2, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ], device=device)
    pl = torch.tensor([[1, 2, 1, 0], [0, 0, 0, 0], [3, 1, 0, 0], [1, 0, 0, 0]], device=device)
    rc = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], device=device)
    target = torch.tensor([0, 1, 2, 3], device=device)
    neg = torch.tensor([[1, 2], [4, 4], [0, 3], [1, 4]], device=device)

    for fusion in ["gate", "main", "mean", "concat"]:
        for ht_agg in ["len-weight", "mean", "concat", "self-attn", "w-mean", "attn"]:
            m = RME(4, 2, 2, csr, dim=32, history_len=3, max_paths=M, fusion_mode=fusion, ht_agg=ht_agg).to(device)
            sc, aux = m(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True)
            loss = m.compute_loss(sc, target, neg, aux=aux)
            loss.backward()
            assert torch.isfinite(loss), f"Non-finite RME loss for {fusion}/{ht_agg}"

    for use_base in (True, False):
        m = CRME(4, 2, 2, csr, dim=32, history_len=3, max_paths=M, use_baseline_sub=use_base).to(device)
        sc, aux = m(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True)
        beta = aux["beta"]
        assert torch.allclose(beta[0].sum(), torch.tensor(1.0, device=device), atol=1e-5)
        assert beta[0, 2].item() == 0.0
        assert beta[1].sum().item() == 0.0
        assert torch.allclose(beta[2].sum(), torch.tensor(1.0, device=device), atol=1e-5)
        assert beta[3].sum().item() == 0.0

        total_l, pred_l, conf_l = m.compute_loss(sc, target, neg, aux=aux, return_components=True)
        assert torch.allclose(total_l, pred_l + m.conf_lambda * conf_l, atol=1e-6)
        total_l.backward()
        assert torch.isfinite(total_l)
        assert m.ht_encoder.conf_head.W_c.weight.grad.abs().sum() > 0
        assert m.ht_encoder.conf_head.w.weight.grad.abs().sum() > 0
        sd_keys = set(m.state_dict().keys())
        for buf_name in ("hh_offsets", "hh_rels", "hh_weights", "tt_offsets", "tt_rels", "tt_weights"):
            assert f"shared_encoder.{buf_name}" not in sd_keys

    # FP16 mask stability check (no overflow / NaN under float16)
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for ht_agg in ("confidence", "attn", "self-attn"):
                m16 = RME(
                    4, 2, 2, csr, dim=32, history_len=3, max_paths=M,
                    model_type=("crme" if ht_agg == "confidence" else "rme"),
                    ht_agg=ht_agg,
                ).to(device)
                sc16, aux16 = m16(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True)
                assert torch.isfinite(sc16).all(), f"FP16 non-finite scores for {ht_agg}"
                if aux16["beta"] is not None:
                    assert torch.isfinite(aux16["beta"]).all(), f"FP16 non-finite beta for {ht_agg}"

    print("[PASS] test_all_rme_and_crme_modes_and_fp16")


def test_zero_eval_label_leakage_worker_and_multilabel_consistency():
    rng = np.random.default_rng(7)
    train_rows = []
    for t in range(5):
        for _ in range(80):
            s = int(rng.integers(0, 15))
            o = int(rng.integers(0, 15))
            if s != o:
                r = int(rng.integers(0, 6))
                train_rows.append((s, r, o, t))
    valid_rows = [(int(rng.integers(0, 15)), int(rng.integers(0, 6)), int(rng.integers(0, 15)), 5) for _ in range(30)]
    test_rows_a = [(int(rng.integers(0, 15)), int(rng.integers(0, 6)), int(rng.integers(0, 15)), 6) for _ in range(40)]
    # Add two identical (s, o, t) multi-label rows at different row positions (index 0 and index 40)
    s0, r0, o0, t0 = test_rows_a[0]
    test_rows_a.append((s0, (r0 + 2) % 6, o0, t0))
    test_rows_b = [(s, (r + 1) % 6, o, t) for (s, r, o, t) in test_rows_a]

    def _make_tkg(te_rows):
        return {
            "name": "SYNTH",
            "num_e": 15, "num_r": 6, "num_r_total": 12, "pad_rel": 12, "num_t": 7,
            "train": np.array(train_rows, dtype=np.int32),
            "valid": np.array(valid_rows, dtype=np.int32),
            "test": np.array(te_rows, dtype=np.int32),
        }

    with tempfile.TemporaryDirectory() as tmp:
        res_a = extract_or_load_paths(_make_tkg(test_rows_a), history_len=3, crme_rules=True, num_workers=1, cache_dir=tmp, force_recompute=True)
        res_b = extract_or_load_paths(_make_tkg(test_rows_b), history_len=3, crme_rules=True, num_workers=1, cache_dir=tmp, force_recompute=True)
        res_w4 = extract_or_load_paths(_make_tkg(test_rows_a), history_len=3, crme_rules=True, num_workers=4, cache_dir=tmp, force_recompute=True)

        for key in ("test_path_rels", "test_path_dts", "test_path_lens", "test_path_reached"):
            assert np.array_equal(res_a[key], res_b[key]), f"Test label leakage detected in {key}!"
            # Multi-label rows with identical (s, o, t) at indices 0 and -1 must extract identical paths
            assert np.array_equal(res_a[key][0], res_a[key][-1]), f"Multi-label (s,o,t) path mismatch in {key}!"
        for key in ("train_path_rels", "train_path_lens", "train_neg_fwd", "test_path_rels", "test_path_lens"):
            assert np.array_equal(res_a[key], res_w4[key]), f"Worker-count dependence detected in {key}!"

    print("[PASS] test_zero_eval_label_leakage_worker_and_multilabel_consistency")


def test_r7_final_tensor_cap_and_augmented_neg_filter():
    # 1) R7 post-extraction water-filling over ALL candidate paths (reached + weak):
    # Rel 0 has 10 queries: 5 with 0 paths, 5 with 6 paths (4 reached + 2 weak) = 30 total.
    # Cap = 12 -> 0-path queries waste 0 budget; the 5 active queries get [3, 3, 2, 2, 2] -> total == 12 <= 12,
    # and reached paths (slots 0..3) are strictly prioritized over weak paths (slots 4..5)!
    n, total_slots, K, pad = 10, 6, 2, 8
    train_arr = np.zeros((n, 4), dtype=np.int32)
    train_arr[:, 1] = 0
    pr = np.full((n, total_slots, K), pad, dtype=np.int16)
    pd = np.zeros((n, total_slots, K), dtype=np.uint8)
    pl = np.zeros((n, total_slots), dtype=np.uint8)
    rc = np.zeros((n, total_slots), dtype=np.uint8)
    for i in range(5, 10):
        pr[i, :, 0] = 1
        pd[i, :, 0] = 1
        pl[i, :] = 1
        rc[i, :4] = 1  # first 4 reached, last 2 weak
    _enforce_r7_budget(train_arr, pr, pd, pl, rc, pad_rel=pad, rel_path_cap=12)
    total_kept = int((pl > 0).sum())
    assert total_kept == 12, f"Expected exact water-filling total 12 (no wasted budget on 0-path queries), got {total_kept}"
    assert int(((pl > 0) & (rc == 0)).sum()) == 0, "Reached paths must be prioritized before weak paths under R7"
    assert int((pl[:5] > 0).sum()) == 0

    # 2) Augmented opposite-direction true-relation negative filter:
    # At t=1: BOTH (0, r0, 1) AND (1, r1, 0) are true!
    # Therefore for forward query (0, ?, 1): BOTH r0 AND inv(r1) = r1 + num_r (= 5) are TRUE relations!
    # For inverse query (1, ?, 0): BOTH inv(r0) = 4 AND r1 = 1 are TRUE relations!
    # History at t=0 gives walks from 0 with edges r0, inv(r1)=5, r2=2 and from 1 with edges r1=1, inv(r0)=4, r3=3.
    # Forward negatives for (0, ?, 1) must exclude {0, 5} (only 2 allowed);
    # Inverse negatives for (1, ?, 0) must exclude {1, 4} (only 3 allowed)!
    num_r = 4
    snap_edges = {0: [(0, 0, 2), (3, 1, 0), (0, 2, 4), (1, 1, 2), (3, 0, 1), (1, 3, 4)]}
    queries_by_t = {1: [(0, 0, 0, 1, 4), (1, 1, 1, 0, 4)]}
    _, _, _, _, _, out_nf, out_ni = _extract_chunk_worker((
        [1], snap_edges, queries_by_t,
        num_r, 1, 4, 2, 3, 0.05, 64, 5,
        True, False, True, 1000000007,
    ))
    fwd_negs_q0 = [int(x) for x in out_nf[0] if x < 2 * num_r]
    inv_negs_q0 = [int(x) for x in out_ni[0] if x < 2 * num_r]
    assert 0 not in fwd_negs_q0 and 5 not in fwd_negs_q0, f"Augmented true rel leaked into fwd negs: {fwd_negs_q0}"
    assert 1 not in inv_negs_q0 and 4 not in inv_negs_q0, f"Augmented true rel leaked into inv negs: {inv_negs_q0}"
    assert 2 in fwd_negs_q0, f"Expected valid fwd negative 2, got {fwd_negs_q0}"
    assert 3 in inv_negs_q0, f"Expected valid inv negative 3, got {inv_negs_q0}"
    print("[PASS] test_r7_final_tensor_cap_and_augmented_neg_filter")


def test_cache_v3_invalidation_and_strict_integrity():
    import crme.dataset as dataset_module
    import crme.causal_memory as causal_module
    from unittest.mock import patch

    # Cache version bumps invalidate cache identities while provenance source hashes remain LF-normalized.
    source_probe = {"name": "SOURCE_PROBE", "num_e": 5, "num_r": 3, "num_t": 3,
                    "train": np.empty((0, 4), dtype=np.int32),
                    "valid": np.empty((0, 4), dtype=np.int32),
                    "test": np.empty((0, 4), dtype=np.int32)}
    path_fp = dataset_module._compute_cache_fingerprint(source_probe, {"probe": True})
    causal_fp = causal_module._compute_causal_fingerprint(source_probe, {"probe": True})
    assert len(dataset_module._extractor_source_sha256()) == 64
    assert len(causal_module._extractor_source_sha256()) == 64
    with patch.object(dataset_module, "CACHE_VERSION", "v999_probe"), \
         patch.object(causal_module, "CAUSAL_CACHE_VERSION", "causal_v999_probe"):
        assert path_fp != dataset_module._compute_cache_fingerprint(source_probe, {"probe": True})
        assert causal_fp != causal_module._compute_causal_fingerprint(source_probe, {"probe": True})

    tkg1 = {
        "name": "CACHETEST",
        "num_e": 5, "num_r": 3, "num_r_total": 6, "pad_rel": 6, "num_t": 3,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 0], [0, 2, 2, 1]], dtype=np.int32),
        "valid": np.array([[0, 0, 2, 2]], dtype=np.int32),
        "test": np.array([[1, 1, 2, 2]], dtype=np.int32),
    }
    tkg2 = dict(tkg1)
    tkg2["train"] = np.array([[1, 1, 2, 0], [0, 0, 1, 0], [0, 2, 2, 1]], dtype=np.int32)

    with tempfile.TemporaryDirectory() as tmp:
        # Read-only cache_only=True must fail with FileNotFoundError and not create missing dir
        missing_dir = os.path.join(tmp, "nonexistent_readonly_dir")
        raised_ro = False
        try:
            extract_or_load_paths(tkg1, history_len=2, max_path_len=4, rho=0.05, crme_rules=True, num_workers=1, cache_dir=missing_dir, cache_only=True)
        except FileNotFoundError:
            raised_ro = True
        assert raised_ro and not os.path.exists(missing_dir), "cache_only=True must fail without creating dir or writing"

        r1 = extract_or_load_paths(tkg1, history_len=2, max_path_len=4, rho=0.05, crme_rules=True, num_workers=1, cache_dir=tmp)
        r2 = extract_or_load_paths(tkg2, history_len=2, max_path_len=4, rho=0.05, crme_rules=True, num_workers=1, cache_dir=tmp)
        r3 = extract_or_load_paths(tkg1, history_len=2, max_path_len=4, rho=0.050001, crme_rules=True, num_workers=1, cache_dir=tmp)
        multi_a_dir = os.path.join(tmp, "multi_a")
        multi_b_dir = os.path.join(tmp, "multi_b")
        multi_a = extract_or_load_paths(tkg1, history_len=2, max_path_len=4, rho=0.05, crme_rules=True, num_workers=2, cache_dir=multi_a_dir)
        multi_b = extract_or_load_paths(tkg1, history_len=2, max_path_len=4, rho=0.05, crme_rules=True, num_workers=2, cache_dir=multi_b_dir)
        for split in ("train", "valid", "test"):
            for suffix in ("path_rels", "path_dts", "path_lens", "path_reached"):
                key = f"{split}_{suffix}"
                assert np.array_equal(multi_a[key], multi_b[key]), f"Streaming worker output is not reproducible for {key}"
        for key in ("train_neg_fwd", "train_neg_inv"):
            assert np.array_equal(multi_a[key], multi_b[key]), f"Streaming worker output is not reproducible for {key}"

        assert r1["cache_fingerprint"] != r2["cache_fingerprint"], "Row order change must invalidate cache!"
        assert r1["cache_fingerprint"] != r3["cache_fingerprint"], "Small rho change must invalidate cache!"
        assert r1["cache_path"] != r2["cache_path"]
        assert r1["cache_path"] != r3["cache_path"]

        # Strict read-only reload succeeds cleanly
        r1_reload = extract_or_load_paths(
            tkg1, history_len=2, max_path_len=4, rho=0.05, crme_rules=True,
            num_workers=1, cache_dir=tmp, cache_only=True, cache_path_override=r1["cache_path"],
        )
        assert r1_reload["loaded_from_cache"] is True

        # Snapshot valid payload to inject malformed cache cases while keeping valid v3 metadata & fingerprint
        with np.load(r1["cache_path"], allow_pickle=False) as d:
            base_payload = {k: d[k].copy() for k in d.files}

        def _assert_rejected(mutated_payload: dict, label: str):
            bad_path = os.path.join(tmp, f"bad_{label}.npz")
            with open(bad_path, "wb") as f:
                np.savez(f, **mutated_payload)
            try:
                extract_or_load_paths(
                    tkg1, history_len=2, max_path_len=4, rho=0.05, crme_rules=True,
                    num_workers=1, cache_dir=tmp, cache_only=True, cache_path_override=bad_path,
                )
            except ValueError:
                return
            raise AssertionError(f"Malformed cache scenario {label!r} was NOT rejected!")

        # 1) Missing train_path_reached
        p = {k: v.copy() for k, v in base_payload.items() if k != "train_path_reached"}
        _assert_rejected(p, "missing_train_path_reached")

        # 2) GPT Re-audit Case A: valid_path_dts reshaped to (1, 1, 1)
        p = {k: v.copy() for k, v in base_payload.items()}
        p["valid_path_dts"] = np.zeros((1, 1, 1), dtype=np.uint8)
        _assert_rejected(p, "bad_valid_path_dts_shape")

        # 3) GPT Re-audit Case B: deleted train_neg_inv
        p = {k: v.copy() for k, v in base_payload.items() if k != "train_neg_inv"}
        _assert_rejected(p, "missing_train_neg_inv")

        # 4) GPT Re-audit Case C: train_path_rels cast to float32
        p = {k: v.copy() for k, v in base_payload.items()}
        p["train_path_rels"] = p["train_path_rels"].astype(np.float32)
        _assert_rejected(p, "bad_train_path_rels_dtype")

        # 5) GPT Re-audit Case D: length=5 in 4-hop tensor
        p = {k: v.copy() for k, v in base_payload.items()}
        p["train_path_lens"][0, 0] = 5
        _assert_rejected(p, "length_exceeds_max_path_len")

        # 6) Padding mismatch: valid slot with dt=0 or padding slot with non-pad rel
        p = {k: v.copy() for k, v in base_payload.items()}
        p["test_path_rels"][0, 0, 3] = 0  # padding hop overwritten with non-pad rel
        _assert_rejected(p, "padding_rel_mismatch")

        # 7) Empty slot marked reached=1
        p = {k: v.copy() for k, v in base_payload.items()}
        p["train_path_lens"][0, 0] = 0
        p["train_path_rels"][0, 0, :] = 6
        p["train_path_dts"][0, 0, :] = 0
        p["train_path_reached"][0, 0] = 1
        _assert_rejected(p, "empty_slot_marked_reached")

        # 8) Out-of-range negative relation ID
        p = {k: v.copy() for k, v in base_payload.items()}
        p["train_neg_fwd"][0, 0] = 99
        _assert_rejected(p, "neg_out_of_range")

    print("[PASS] test_cache_v3_invalidation_and_strict_integrity")


def test_evaluate_tie_policy_and_nan_guard():
    # 1) All-zero scores across 460 relations -> average rank must be exact 230.5 for EVERY target index
    scores_zero = torch.zeros((4, 460), dtype=torch.float32)
    targets = torch.tensor([0, 1, 229, 459], dtype=torch.long)
    ranks = _compute_ranks(scores_zero, targets, tie_policy="average")
    assert torch.allclose(ranks, torch.full((4,), 230.5)), f"Expected 230.5 for all ties, got {ranks}"

    # 2) Distinct scores -> exact match with argsort rank
    scores_dist = torch.tensor([[0.1, 0.9, 0.5, 0.3], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    t_dist = torch.tensor([2, 0], dtype=torch.long)
    ranks_dist = _compute_ranks(scores_dist, t_dist, tie_policy="average")
    assert ranks_dist.tolist() == [2.0, 4.0], f"Expected [2.0, 4.0], got {ranks_dist.tolist()}"

    # 3) NaN and Inf scores MUST raise ValueError (never produce rank=0.5 / MRR=2.0)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_scores = torch.tensor([[bad_val, 1.0]], dtype=torch.float32)
        raised = False
        try:
            _compute_ranks(bad_scores, torch.tensor([0], dtype=torch.long), tie_policy="average")
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for non-finite score {bad_val}"
    print("[PASS] test_evaluate_tie_policy_and_nan_guard")


def test_param_bounds_and_plot_scope_guards():
    import argparse
    import json
    from train import train_and_eval
    from scripts.generate_plots_and_summary import load_json_strict

    tkg = {
        "name": "BOUNDS",
        "num_e": 4, "num_r": 2, "num_r_total": 4, "pad_rel": 4, "num_t": 2,
        "train": np.array([[0, 0, 1, 0]], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 1]], dtype=np.int32),
        "test": np.array([[0, 0, 1, 1]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for bad_kwargs in (
            {"max_path_len": 0},
            {"history_len": 0},
            {"history_len": 256},
        ):
            raised = False
            try:
                extract_or_load_paths(tkg, cache_dir=tmp, num_workers=1, **bad_kwargs)
            except ValueError:
                raised = True
            assert raised, f"extract_or_load_paths failed to reject {bad_kwargs}"

        # train_and_eval boundary checks
        for hl, mpl in ((0, 4), (256, 4), (3, 0)):
            dummy = argparse.Namespace(history_len=hl, max_path_len=mpl)
            raised = False
            try:
                train_and_eval(dummy)
            except ValueError:
                raised = True
            assert raised, f"train_and_eval failed to reject history_len={hl}, max_path_len={mpl}"

        # Plot scope guard checks (v3 vs pre-v3)
        p_v3 = os.path.join(tmp, "v3.json")
        p_old = os.path.join(tmp, "old.json")
        json.dump({"config": {"cache_version": "v3"}, "test": {"mrr": 0.5}}, open(p_v3, "w"))
        json.dump({"config": {}, "test": {"mrr": 0.5}}, open(p_old, "w"))

        assert load_json_strict(p_v3, "v3")["test"]["mrr"] == 0.5
        assert load_json_strict(p_old, "pre-v3")["test"]["mrr"] == 0.5
        for path, scope in ((p_v3, "pre-v3"), (p_old, "v3")):
            raised = False
            try:
                load_json_strict(path, scope)
            except ValueError:
                raised = True
            assert raised, f"load_json_strict failed to reject cross-scope {path} as {scope}"
        raised_missing = False
        try:
            load_json_strict(os.path.join(tmp, "missing.json"), "v3")
        except FileNotFoundError:
            raised_missing = True
        assert raised_missing, "load_json_strict failed to reject missing JSON"

    print("[PASS] test_param_bounds_and_plot_scope_guards")


def test_crme_v2_modes_gradients_and_fp16():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csr = {
        "hh_offsets": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "hh_rels": np.array([0, 3], dtype=np.int32),
        "hh_weights": np.array([1.0, 1.0], dtype=np.float32),
        "tt_offsets": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "tt_rels": np.array([2, 1], dtype=np.int32),
        "tt_weights": np.array([1.0, 1.0], dtype=np.float32),
    }
    M, K = 4, 3
    e_s = torch.tensor([0, 1, 0, 1], device=device)
    e_o = torch.tensor([1, 0, 1, 0], device=device)
    t_q = torch.tensor([1, 1, 0, 1], device=device)
    pr = torch.tensor([
        [[0, 4, 4], [1, 2, 4], [3, 4, 4], [4, 4, 4]],
        [[4, 4, 4], [4, 4, 4], [4, 4, 4], [4, 4, 4]],
        [[3, 1, 0], [2, 4, 4], [4, 4, 4], [4, 4, 4]],
        [[2, 4, 4], [4, 4, 4], [4, 4, 4], [4, 4, 4]],
    ], device=device)
    pd = torch.tensor([
        [[1, 0, 0], [1, 2, 0], [1, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[1, 1, 2], [2, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[2, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ], device=device)
    pl = torch.tensor([[1, 2, 1, 0], [0, 0, 0, 0], [3, 1, 0, 0], [1, 0, 0, 0]], device=device)
    rc = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], device=device)
    target = torch.tensor([0, 1, 2, 3], device=device)
    neg = torch.tensor([[1, 2], [4, 4], [0, 3], [1, 4]], device=device)

    for s1 in ("prior_logit", "logit_only", "len_weight"):
        for s2 in ("conf_3way", "conf_2way", "orig_gate"):
            for closs in ("counterfactual", "mean_sub", "none"):
                m = CRME(
                    4, 2, 2, csr, dim=32, history_len=3, max_paths=M,
                    crme_version="v2", v2_stage1_mode=s1, v2_conf_ctx=True,
                    v2_conf_loss=closs, v2_stage2_gate=s2,
                ).to(device)
                sc, aux = m(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True)
                beta = aux["beta"]
                assert torch.allclose(beta[0].sum(), torch.tensor(1.0, device=device), atol=1e-5)
                assert beta[0, 2].item() == 0.0, "Weak path must have 0 weight in CRME v2 Stage-1"
                assert beta[1].sum().item() == 0.0
                assert torch.allclose(beta[2].sum(), torch.tensor(1.0, device=device), atol=1e-5)
                assert beta[3].sum().item() == 0.0
                assert aux["ht_evidence"][1].abs().sum().item() == 0.0
                assert aux["ht_evidence"][3].abs().sum().item() == 0.0

                total_l, pred_l, conf_l = m.compute_loss(sc, target, neg, aux=aux, return_components=True)
                assert torch.isfinite(total_l) and torch.isfinite(conf_l)
                if closs == "none":
                    assert conf_l.item() == 0.0
                total_l.backward()

    # Verify gradient isolation when backpropagating ONLY L_conf (only conf_head receives grads)
    m_iso = CRME(4, 2, 2, csr, dim=32, history_len=3, max_paths=M, crme_version="v2").to(device)
    m_iso.zero_grad()
    _, aux_iso = m_iso(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True)
    l_conf_only = m_iso.compute_confidence_loss(aux_iso, target)
    l_conf_only.backward()
    for name, p in m_iso.named_parameters():
        g_norm = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
        if "conf_head" in name:
            assert g_norm > 0.0, f"Expected non-zero L_conf grad for {name}"
        else:
            assert g_norm == 0.0, f"L_conf leaked gradient into non-conf_head param {name}: {g_norm}"

    # Verify FP16 autocast stability for CRME v2
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            m16 = CRME(4, 2, 2, csr, dim=32, history_len=3, max_paths=M, crme_version="v2").to(device)
            sc16, aux16 = m16(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True)
            assert torch.isfinite(sc16).all()
            assert torch.isfinite(aux16["beta"]).all()

    print("[PASS] test_crme_v2_modes_gradients_and_fp16")


def test_crme_v3_strict_causality_inductive_and_modes():
    from crme.causal_memory import extract_or_load_causal_memory, reverse_pair_batch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(123)
    train_rows = []
    for t in range(5):
        for _ in range(40):
            s = int(rng.integers(0, 12))
            o = int(rng.integers(0, 12))
            if s != o:
                train_rows.append((s, int(rng.integers(0, 5)), o, t))
    valid_rows = [(int(rng.integers(0, 12)), int(rng.integers(0, 5)), int(rng.integers(0, 12)), 5) for _ in range(25)]
    test_rows_t5 = [(int(rng.integers(0, 12)), int(rng.integers(0, 5)), int(rng.integers(0, 12)), 5) for _ in range(15)]
    test_rows_t6 = [(int(rng.integers(0, 12)), int(rng.integers(0, 5)), int(rng.integers(0, 12)), 6) for _ in range(20)]

    def _mk(tr, va, te):
        return {
            "name": "SYNTH_V3",
            "num_e": 12, "num_r": 5, "num_r_total": 10, "pad_rel": 10, "num_t": 7,
            "train": np.array(tr, dtype=np.int32),
            "valid": np.array(va, dtype=np.int32),
            "test": np.array(te, dtype=np.int32),
        }

    with tempfile.TemporaryDirectory() as tmp:
        # 1) STRICT CAUSALITY (t' < t_q): perturb ALL same-timestamp t=5 labels & future t=6 facts
        tkg_a = _mk(train_rows, valid_rows, test_rows_t5 + test_rows_t6)
        valid_rows_mut = [(s, (r + 1) % 5, o, t) for (s, r, o, t) in valid_rows]
        test_t5_mut = [(s, (r + 2) % 5, o, t) for (s, r, o, t) in test_rows_t5]
        test_t6_mut = [((s + 1) % 12, (r + 3) % 5, (o + 2) % 12, t) for (s, r, o, t) in test_rows_t6]
        tkg_b = _mk(train_rows, valid_rows_mut, test_t5_mut + test_t6_mut)

        cm_a = extract_or_load_causal_memory(tkg_a, cache_dir=tmp)
        cm_b = extract_or_load_causal_memory(tkg_b, cache_dir=tmp)

        # At t=5: valid & test_t5 features MUST have ZERO diff despite mutated t=5 labels and mutated t=6 future!
        for k in ("valid_pair_rels", "valid_pair_feats", "valid_pair_summary"):
            assert np.array_equal(cm_a[k], cm_b[k]), f"Causality/label leakage in {k} at t=5!"
        for k in ("test_pair_rels", "test_pair_feats", "test_pair_summary"):
            assert np.array_equal(cm_a[k][:15], cm_b[k][:15]), f"Causality/future leakage in {k} at t=5!"
        # Also verify entity CSR profiles at t=5 are strictly identical
        s0, s1 = 5 * 12, 6 * 12
        for prefix in ("ent_med", "ent_slow"):
            assert np.array_equal(cm_a[f"{prefix}_activity"][s0:s1], cm_b[f"{prefix}_activity"][s0:s1])
            for e in range(12):
                sl = s0 + e
                a0, a1 = cm_a[f"{prefix}_offsets"][sl], cm_a[f"{prefix}_offsets"][sl + 1]
                b0, b1 = cm_b[f"{prefix}_offsets"][sl], cm_b[f"{prefix}_offsets"][sl + 1]
                assert np.array_equal(cm_a[f"{prefix}_rels"][a0:a1], cm_b[f"{prefix}_rels"][b0:b1])
                assert np.allclose(cm_a[f"{prefix}_weights"][a0:a1], cm_b[f"{prefix}_weights"][b0:b1])

        # 2) ZERO LABEL LEAKAGE & QUERY ROW-ORDER INVARIANCE at final snapshot t=6
        perm = np.arange(len(test_rows_t6))[::-1]
        test_t6_shuf = [(test_rows_t6[i][0], (test_rows_t6[i][1] + 1) % 5, test_rows_t6[i][2], 6) for i in perm]
        tkg_c = _mk(train_rows, valid_rows, test_rows_t5 + test_t6_shuf)
        cm_c = extract_or_load_causal_memory(tkg_c, cache_dir=tmp)
        for k in ("test_pair_rels", "test_pair_feats", "test_pair_summary"):
            orig_t6 = cm_a[k][15:]
            shuf_t6_aligned = cm_c[k][15:][perm]
            assert np.array_equal(orig_t6, shuf_t6_aligned), f"Query row-order/label leakage in {k}!"

        # 3) Read-only causal cache reload & malformed rejection
        cm_ro = extract_or_load_causal_memory(tkg_a, cache_dir=tmp, cache_only=True, cache_path_override=cm_a["cache_path"])
        assert cm_ro["loaded_from_cache"] is True
        raised_missing = False
        try:
            extract_or_load_causal_memory(tkg_a, cache_dir=os.path.join(tmp, "nope"), cache_only=True)
        except FileNotFoundError:
            raised_missing = True
        assert raised_missing

        with np.load(cm_a["cache_path"], allow_pickle=False) as d:
            bad = {k: d[k] for k in d.files if k != "ent_slow_weights"}
        bad_p = os.path.join(tmp, "bad_causal.npz")
        with open(bad_p, "wb") as f:
            np.savez(f, **bad)
        raised_bad = False
        try:
            extract_or_load_causal_memory(tkg_a, cache_dir=tmp, cache_only=True, cache_path_override=bad_p)
        except ValueError:
            raised_bad = True
        assert raised_bad

        # 4) CRME-v3 model forward/backward, ablation modes, unseen-entity inductive inference, L_conf grad isolation, FP16
        csr = build_snapshot_csr(tkg_a)
        B, M, K, Kp = 4, 4, 3, 12
        e_s = torch.tensor([0, 1, 2, 99], device=device)  # entity 99 is UNSEEN (> num_e=12)!
        e_o = torch.tensor([1, 2, 3, 88], device=device)  # entity 88 is UNSEEN!
        t_q = torch.tensor([5, 5, 6, 6], device=device)
        pad = 10
        pr = torch.full((B, M, K), pad, dtype=torch.long, device=device)
        pd = torch.zeros((B, M, K), dtype=torch.long, device=device)
        pl = torch.tensor([[1, 2, 1, 0], [0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]], device=device)
        rc = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], device=device)
        pr[0, 0, 0] = 1; pd[0, 0, 0] = 1
        pr[0, 1, :2] = torch.tensor([2, 3], device=device); pd[0, 1, :2] = torch.tensor([1, 2], device=device)
        pr[0, 2, 0] = 4; pd[0, 2, 0] = 1
        pr[2, 0, :2] = torch.tensor([0, 6], device=device); pd[2, 0, :2] = torch.tensor([1, 1], device=device)
        p_rels = torch.from_numpy(cm_a["valid_pair_rels"][:B]).long().to(device)
        p_feats = torch.from_numpy(cm_a["valid_pair_feats"][:B]).float().to(device)
        p_sum = torch.from_numpy(cm_a["valid_pair_summary"][:B]).float().to(device)
        # Ensure unseen entity query (row 3) has empty pair history
        p_rels[3] = pad; p_feats[3] = 0.0; p_sum[3] = 0.0
        target = torch.tensor([0, 1, 2, 3], device=device)
        neg = torch.tensor([[1, 2], [pad, pad], [0, 3], [1, pad]], device=device)

        # Verify reverse_pair_batch swaps r <-> r + R cleanly
        inv_pr, _, _ = reverse_pair_batch(torch.tensor([[0, 5, 10]], device=device), p_feats[:1, :3], p_sum[:1], 5)
        assert inv_pr[0].tolist() == [5, 0, 10]

        for kwargs in (
            {},
            {"v3_use_pair": False},
            {"v3_use_recur": False},
            {"v3_use_ent_long": False},
            {"v3_use_inter": False},
            {"v3_use_ht_conf": False},
        ):
            m = CRME(
                10, 12, 7, csr, dim=32, history_len=3, max_paths=M,
                crme_version="v3", causal_mem=cm_a, **kwargs,
            ).to(device)
            sc, aux = m(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True,
                        pair_rels=p_rels, pair_feats=p_feats, pair_summary=p_sum)
            assert torch.isfinite(sc).all(), f"Non-finite scores for CRME-v3 {kwargs}"
            # Non-persistent CSR check
            for k in m.state_dict().keys():
                assert "ent_med_" not in k and "ent_slow_" not in k, f"Static causal CSR leaked into state_dict: {k}"
            total_l, _, conf_l = m.compute_loss(sc, target, neg, aux=aux, return_components=True)
            assert torch.isfinite(total_l) and torch.isfinite(conf_l)
            total_l.backward()

        # Verify L_conf gradient isolation on CRME-v3
        m_iso = CRME(10, 12, 7, csr, dim=32, history_len=3, max_paths=M, crme_version="v3", causal_mem=cm_a).to(device)
        m_iso.zero_grad()
        _, aux_iso = m_iso(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True,
                           pair_rels=p_rels, pair_feats=p_feats, pair_summary=p_sum)
        m_iso.compute_confidence_loss(aux_iso, target).backward()
        for name, p in m_iso.named_parameters():
            g_norm = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
            if "conf_head" in name:
                assert g_norm > 0.0, f"Expected non-zero L_conf grad for {name}"
            else:
                assert g_norm == 0.0, f"CRME-v3 L_conf leaked gradient into {name}: {g_norm}"

        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                m16 = CRME(10, 12, 7, csr, dim=32, history_len=3, max_paths=M, crme_version="v3", causal_mem=cm_a).to(device)
                sc16, aux16 = m16(e_s, e_o, t_q, pr, pd, pl, path_reached=rc, return_aux=True,
                                  pair_rels=p_rels, pair_feats=p_feats, pair_summary=p_sum)
                assert torch.isfinite(sc16).all() and torch.isfinite(aux16["beta"]).all()

    print("[PASS] test_crme_v3_strict_causality_inductive_and_modes")


def test_cross_split_dedup():
    splits = {
        "train": np.array([[0, 1, 2, 0], [1, 0, 2, 1]], dtype=np.int32),
        "valid": np.array([[1, 0, 2, 1], [2, 1, 3, 2]], dtype=np.int32),  # 1st overlaps train
        "test": np.array([[2, 1, 3, 2], [0, 1, 2, 0], [3, 0, 1, 3]], dtype=np.int32),  # 1st overlaps valid, 2nd overlaps train
    }
    cleaned, stats = _dedup_cross_split_quads(splits, dataset_name="SYNTH_DEDUP")
    assert stats["valid_removed"] == 1 and stats["test_removed"] == 2
    assert len(cleaned["train"]) == 2 and len(cleaned["valid"]) == 1 and len(cleaned["test"]) == 1
    print("[PASS] test_cross_split_dedup")


def test_filtered_multistep_bridges_and_stage2_fusions():
    from crme.causal_memory import (
        extract_or_load_causal_memory,
        compute_adaptive_gammas,
        reverse_bridge_batch,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Time-aware filtered ranking test: (0, 0, 1, 2) and (0, 2, 1, 2) co-occur at t=2
    tkg_f = {
        "name": "FILT_SYNTH",
        "num_e": 8, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 6,
        "train": np.array([
            [0, 0, 2, 0],
            [2, 1, 1, 1],
            [3, 2, 4, 2],
        ], dtype=np.int32),
        "valid": np.array([
            [0, 3, 5, 3],
        ], dtype=np.int32),
        "test": np.array([
            [0, 0, 1, 4],
            [0, 2, 1, 4],
            [5, 1, 6, 5],
        ], dtype=np.int32),
    }
    fdict = build_time_filter_dict(tkg_f)
    # Score rel 2 higher than rel 0 for query (0, 0, 1, 4) -> raw rank = 2, filtered rank = 1!
    sc = torch.tensor([[1.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=device)
    tg = torch.tensor([0], device=device)
    es = torch.tensor([0], device=device)
    eo = torch.tensor([1], device=device)
    tq = torch.tensor([4], device=device)
    raw_rk = _compute_ranks(sc, tg)
    flt_rk = _compute_filtered_ranks(sc, tg, es, eo, tq, fdict)
    assert raw_rk.item() == 2.0 and flt_rk.item() == 1.0, f"Expected raw=2, filt=1; got {raw_rk.item()}, {flt_rk.item()}"

    # 2. Strict causality of 2-hop bridges + multi-step history_cutoff_t isolation
    tkg_fut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tkg_f.items()}
    # Add extra edges at t=4 (same-timestamp as test[0]) and t=5 (future)
    tkg_fut["test"] = np.array([
        [0, 0, 1, 4],
        [0, 2, 1, 4],
        [5, 1, 6, 5],
        [0, 3, 7, 4],
        [7, 2, 1, 4],
    ], dtype=np.int32)

    with tempfile.TemporaryDirectory() as tmp:
        cm_a = extract_or_load_causal_memory(tkg_f, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp, extract_bridges=True, max_bridges=4)
        cm_b = extract_or_load_causal_memory(tkg_fut, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp, extract_bridges=True, max_bridges=4)
        # Bridge 0->2 (r=0, t=0) and 2->1 (r=1, t=1) MUST be found for test[0] (0, 0, 1, 4)
        assert cm_a["test_bridge_summary"][0, 0] == 1.0, "Expected 2-hop bridge 0->2->1 for test[0]"
        assert tuple(cm_a["test_bridge_rels"][0, 0].tolist()) == (0, 1), f"Unexpected bridge rels: {cm_a['test_bridge_rels'][0, 0]}"
        # Same-timestamp t=4 extra bridge 0->7->1 MUST NOT affect test[0] at t=4!
        assert np.array_equal(cm_a["test_bridge_rels"][:2], cm_b["test_bridge_rels"][:2]), "Bridge causality violation!"
        assert np.array_equal(cm_a["test_bridge_feats"][:2], cm_b["test_bridge_feats"][:2]), "Bridge feat causality violation!"

        # Multi-step cutoff at t <= 3: t=4 edges must NEVER leak into t=5 queries!
        cm_ms_a = extract_or_load_causal_memory(tkg_f, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp, history_cutoff_t=3, extract_bridges=True, max_bridges=4)
        cm_ms_b = extract_or_load_causal_memory(tkg_fut, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp, history_cutoff_t=3, extract_bridges=True, max_bridges=4)
        assert np.array_equal(cm_ms_a["test_pair_rels"][2], cm_ms_b["test_pair_rels"][2])
        assert np.array_equal(cm_ms_a["test_bridge_rels"][2], cm_ms_b["test_bridge_rels"][2])

        # Adaptive gammas check
        pg, eg = compute_adaptive_gammas(365)
        assert 0.0 < pg[0] < pg[1] < pg[2] < 1.0 and 0.0 < eg[0] < eg[1] < 1.0

        # reverse_bridge_batch check: (0, 1) with num_r=4 -> (5, 4)
        br_t = torch.from_numpy(cm_a["test_bridge_rels"][:1]).long().to(device)
        bf_t = torch.from_numpy(cm_a["test_bridge_feats"][:1]).float().to(device)
        bs_t = torch.from_numpy(cm_a["test_bridge_summary"][:1]).float().to(device)
        inv_br, inv_bf, _ = reverse_bridge_batch(br_t, bf_t, bs_t, num_r=4)
        assert tuple(inv_br[0, 0].tolist()) == (5, 4)
        assert torch.allclose(inv_bf[0, 0, 0], bf_t[0, 0, 1])

        # Forward + backward for all 4 Stage-2 fusion modes + CausalBridgeEncoder
        csr = build_snapshot_csr(tkg_f, remove_self_loops=True)
        pd_x = extract_or_load_paths(tkg_f, history_len=3, max_paths=4, max_path_len=3, num_walks=4, max_neg=2, num_workers=1, cache_dir=tmp, crme_rules=True, max_weak_paths=2)
        M = pd_x["test_path_lens"].shape[1]
        q_te = tkg_f["test"]
        es_t = torch.from_numpy(q_te[:, 0]).long().to(device)
        eo_t = torch.from_numpy(q_te[:, 2]).long().to(device)
        tq_t = torch.from_numpy(q_te[:, 3]).long().to(device)
        rg_t = torch.from_numpy(q_te[:, 1]).long().to(device)
        pr_t = torch.from_numpy(pd_x["test_path_rels"]).long().to(device)
        pdt_t = torch.from_numpy(pd_x["test_path_dts"]).long().to(device)
        pl_t = torch.from_numpy(pd_x["test_path_lens"]).long().to(device)
        rc_t = torch.from_numpy(pd_x["test_path_reached"]).long().to(device)
        p_r = torch.from_numpy(cm_a["test_pair_rels"]).long().to(device)
        p_f = torch.from_numpy(cm_a["test_pair_feats"]).float().to(device)
        p_s = torch.from_numpy(cm_a["test_pair_summary"]).float().to(device)
        b_r = torch.from_numpy(cm_a["test_bridge_rels"]).long().to(device)
        b_f = torch.from_numpy(cm_a["test_bridge_feats"]).float().to(device)
        b_s = torch.from_numpy(cm_a["test_bridge_summary"]).float().to(device)

        for s2_mode in ("conf_gate", "plain_gate", "mean", "concat"):
            for use_br in (False, True):
                m = CRME(
                    8, 8, 6, csr, dim=32, history_len=3, max_paths=M,
                    crme_version="v3", causal_mem=cm_a,
                    v3_stage2_fusion=s2_mode, v3_use_bridge=use_br,
                ).to(device)
                kw = {"pair_rels": p_r, "pair_feats": p_f, "pair_summary": p_s}
                if use_br:
                    kw.update({"bridge_rels": b_r, "bridge_feats": b_f, "bridge_summary": b_s})
                sc_o, aux_o = m(es_t, eo_t, tq_t, pr_t, pdt_t, pl_t, path_reached=rc_t, return_aux=True, **kw)
                tot_l, _, c_l = m.compute_loss(sc_o, rg_t, aux=aux_o, return_components=True)
                assert torch.isfinite(sc_o).all() and torch.isfinite(tot_l) and torch.isfinite(c_l)
                tot_l.backward()

    print("[PASS] test_filtered_multistep_bridges_and_stage2_fusions")


def test_audit_m2_n1_n6_regressions():
    from crme.dataset import load_raw_tkg
    from crme.causal_memory import extract_or_load_causal_memory

    tkg_interleaved = {
        "name": "M2_INTERLEAVED", "num_e": 6, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 4,
        "train": np.array([[3, 0, 4, 0]], dtype=np.int32),
        "valid": np.array([[4, 0, 5, 2]], dtype=np.int32),
        "test": np.array([[0, 1, 2, 1], [0, 2, 2, 2], [0, 3, 2, 3]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csr_nt = build_snapshot_csr(tkg_interleaved, history_cutoff_t=2, exclude_test_history=True)
        assert csr_nt["hh_offsets"][1 * 6 + 0] == csr_nt["hh_offsets"][1 * 6 + 1]
        pd_nt = extract_or_load_paths(
            tkg_interleaved, history_len=3, max_paths=4, max_path_len=3, num_walks=8, max_neg=2,
            num_workers=1, cache_dir=tmp, crme_rules=True, history_cutoff_t=2, exclude_test_history=True,
        )
        assert pd_nt["test_path_lens"][2].sum() == 0
        cm_nt = extract_or_load_causal_memory(
            tkg_interleaved, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
            history_cutoff_t=2, extract_bridges=True, max_bridges=4, exclude_test_history=True,
        )
        assert cm_nt["test_pair_summary"][2, 0] == 0.0 and cm_nt["test_bridge_summary"][2, 0] == 0.0

        # N1: cache_only + force_recompute & corrupted offsets rejected
        raised_c = False
        try:
            extract_or_load_causal_memory(
                tkg_interleaved, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
                history_cutoff_t=2, extract_bridges=True, max_bridges=4, exclude_test_history=True,
                cache_only=True, force_recompute=True,
            )
        except ValueError:
            raised_c = True
        assert raised_c

        with np.load(cm_nt["cache_path"], allow_pickle=False) as d:
            raw_cm = {k: d[k].copy() for k in d.files}
        raw_cm["ent_med_offsets"][1] = 999999999
        bp = os.path.join(tmp, "bad_off.npz")
        np.savez(bp, **raw_cm)
        raised_o = False
        try:
            extract_or_load_causal_memory(
                tkg_interleaved, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
                history_cutoff_t=2, extract_bridges=True, max_bridges=4, exclude_test_history=True,
                cache_only=True, cache_path_override=bp,
            )
        except ValueError:
            raised_o = True
        assert raised_o

        # N6: empty valid split loads as (0, 4)
        ds_dir = os.path.join(tmp, "EMPTY_VAL")
        os.makedirs(ds_dir, exist_ok=True)
        open(os.path.join(ds_dir, "stat.txt"), "w").write("4\t2\n")
        open(os.path.join(ds_dir, "train.txt"), "w").write("0\t0\t1\t0\n")
        open(os.path.join(ds_dir, "valid.txt"), "w").write("")
        open(os.path.join(ds_dir, "test.txt"), "w").write("0\t1\t1\t1\n")
        tkg_ev = load_raw_tkg("EMPTY_VAL", data_root=tmp)
        assert tkg_ev["valid"].shape == (0, 4)
        build_snapshot_csr(tkg_ev, exclude_test_history=True)

    print("[PASS] test_audit_m2_n1_n6_regressions")


def test_bce_loss_and_rway_cand_space():
    from crme.evaluate import evaluate_split
    from crme.causal_memory import extract_or_load_causal_memory
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg_s = {
        "name": "SYNTH_BCE_R", "num_e": 6, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 4,
        "train": np.array([[0, 0, 1, 0], [1, 1, 2, 1], [0, 2, 1, 2]], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 2]], dtype=np.int32),
        "test": np.array([[0, 0, 1, 3], [0, 2, 1, 3]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csr = build_snapshot_csr(tkg_s, remove_self_loops=True)
        pd_x = extract_or_load_paths(tkg_s, history_len=3, max_paths=4, max_path_len=3, num_walks=4, max_neg=2, num_workers=1, cache_dir=tmp, crme_rules=True)
        cm_x = extract_or_load_causal_memory(tkg_s, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp)
        fdict = build_time_filter_dict(tkg_s)
        M = pd_x["test_path_lens"].shape[1]
        for lt in ("softmax", "bce"):
            for cs in ("2R", "R"):
                m = CRME(8, 6, 4, csr, dim=32, history_len=3, max_paths=M, crme_version="v3", causal_mem=cm_x).to(device)
                q = tkg_s["test"]
                es = torch.from_numpy(q[:, 0]).long().to(device)
                rg = torch.from_numpy(q[:, 1]).long().to(device)
                eo = torch.from_numpy(q[:, 2]).long().to(device)
                tq = torch.from_numpy(q[:, 3]).long().to(device)
                pr = torch.from_numpy(pd_x["test_path_rels"]).long().to(device)
                pdt = torch.from_numpy(pd_x["test_path_dts"]).long().to(device)
                pl = torch.from_numpy(pd_x["test_path_lens"]).long().to(device)
                rc = torch.from_numpy(pd_x["test_path_reached"]).long().to(device)
                p_r = torch.from_numpy(cm_x["test_pair_rels"]).long().to(device)
                p_f = torch.from_numpy(cm_x["test_pair_feats"]).float().to(device)
                p_s = torch.from_numpy(cm_x["test_pair_summary"]).float().to(device)
                sc, aux = m(es, eo, tq, pr, pdt, pl, path_reached=rc, return_aux=True, pair_rels=p_r, pair_feats=p_f, pair_summary=p_s)
                tot_l, pred_l, conf_l = m.compute_loss(sc, rg, aux=aux, return_components=True, loss_type=lt, cand_space=cs)
                assert torch.isfinite(tot_l) and torch.isfinite(pred_l) and torch.isfinite(conf_l)
                tot_l.backward()
                ev = evaluate_split(
                    m, q, pd_x["test_path_rels"], pd_x["test_path_dts"], pd_x["test_path_lens"],
                    num_r=4, device=device, bidirectional=False, path_reached=pd_x["test_path_reached"],
                    pair_rels=cm_x["test_pair_rels"], pair_feats=cm_x["test_pair_feats"], pair_summary=cm_x["test_pair_summary"],
                    filter_dict=fdict, cand_space=cs,
                )
                assert 0.0 < ev["mrr"] <= 1.0 and 0.0 < ev["filtered_mrr"] <= 1.0
    print("[PASS] test_bce_loss_and_rway_cand_space")


def test_fixed_stage1_stage2_invariants():
    """Verify fixed CRME v3 mechanistic invariants:
      - Stage-2 w_src sums to 1.0 over active branches and is strictly 0.0 on missing branches
      - Non-saturating softplus gamma_rec is strictly 0.0 when pair absent and > 0 when pair present
      - Stage-1 softplus priors are strictly positive and path_aux_proj receives finite grads
    """
    from crme.causal_memory import extract_or_load_causal_memory
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg_s = {
        "name": "SYNTH_INV", "num_e": 6, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 4,
        "train": np.array([[0, 0, 1, 0], [2, 1, 3, 1]], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 2]], dtype=np.int32),
        # Query 0: (0, ?, 1, 3) has pair+path; Query 1: (4, ?, 5, 3) is completely cold-start (no pair, no path)
        "test": np.array([[0, 0, 1, 3], [4, 2, 5, 3]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csr = build_snapshot_csr(tkg_s, remove_self_loops=True)
        pd_x = extract_or_load_paths(tkg_s, history_len=3, max_paths=4, max_path_len=3, num_walks=8, max_neg=2, num_workers=1, cache_dir=tmp, crme_rules=True)
        cm_x = extract_or_load_causal_memory(tkg_s, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp)
        M = pd_x["test_path_lens"].shape[1]
        m = CRME(8, 6, 4, csr, dim=32, history_len=3, max_paths=M, crme_version="v3", causal_mem=cm_x).to(device)
        q = tkg_s["test"]
        es, rg, eo, tq = [torch.from_numpy(q[:, i]).long().to(device) for i in range(4)]
        pr, pdt, pl, rc = [torch.from_numpy(pd_x[f"test_{k}"]).long().to(device) for k in ("path_rels", "path_dts", "path_lens", "path_reached")]
        p_r = torch.from_numpy(cm_x["test_pair_rels"]).long().to(device)
        p_f = torch.from_numpy(cm_x["test_pair_feats"]).float().to(device)
        p_s = torch.from_numpy(cm_x["test_pair_summary"]).float().to(device)
        sc, aux = m(es, eo, tq, pr, pdt, pl, path_reached=rc, return_aux=True, pair_rels=p_r, pair_feats=p_f, pair_summary=p_s)
        ws = aux["v3_src_weights"]
        assert torch.allclose(ws.sum(dim=-1), torch.ones(2, device=device), atol=1e-5), f"w_src sum != 1: {ws}"
        # Cold-start query 1 must have w_ht == 0, w_pair == 0, gamma_rec == 0
        assert ws[1, 0].item() == 0.0 and ws[1, 1].item() == 0.0, f"Missing branch weight non-zero: {ws[1]}"
        assert aux["gamma_rec"][1].item() == 0.0, f"Cold-start gamma_rec != 0: {aux['gamma_rec'][1]}"
        assert aux["gamma_rec"][0].item() > 0.0, f"Pair-present gamma_rec <= 0: {aux['gamma_rec'][0]}"
        tot_l, _, _ = m.compute_loss(sc, rg, aux=aux, return_components=True)
        tot_l.backward()
        assert m.path_aux_proj[1].weight.grad is not None and torch.isfinite(m.path_aux_proj[1].weight.grad).all()
        assert m.v3_fusion.rel_router[0].weight.grad is not None and torch.isfinite(m.v3_fusion.rel_router[0].weight.grad).all()
    print("[PASS] test_fixed_stage1_stage2_invariants")


def test_epoch_resume_exact_equivalence_and_mismatch_guard():
    import train as train_module
    from unittest.mock import patch
    from crme.evaluate import evaluate_split as real_evaluate_split
    with tempfile.TemporaryDirectory() as tmp:
        full_args = _tiny_args(tmp)
        full_result = _run_tiny_train(full_args)
        full_state = torch.load(os.path.join(tmp, "best.pt"), map_location="cpu", weights_only=True)

        resume_path = os.path.join(tmp, "resume.pt")
        interrupted_args = _tiny_args(tmp, ["--resume_ckpt", resume_path])
        def request_stop_after_validation():
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
        try:
            _run_tiny_train(interrupted_args, request_stop_after_validation)
            raise AssertionError("Expected graceful SIGTERM path to exit non-zero")
        except SystemExit as exc:
            assert exc.code == 143, f"Unexpected interrupt status {exc.code}"
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        assert state["epoch"] == 1, f"Expected an epoch-1 resume state, got {state['epoch']}"

        resumed_args = _tiny_args(tmp, ["--resume_ckpt", resume_path])
        resumed_result = _run_tiny_train(resumed_args)
        resumed_state = torch.load(os.path.join(tmp, "best.pt"), map_location="cpu", weights_only=True)
        assert full_state.keys() == resumed_state.keys()
        assert all(torch.equal(full_state[k], resumed_state[k]) for k in full_state), "Resumed weights differ from uninterrupted training"
        for metric in ("mrr", "hits1", "hits3", "hits10"):
            assert full_result["valid"][metric] == resumed_result["valid"][metric]
            assert full_result["test"][metric] == resumed_result["test"][metric]

        mismatch_args = _tiny_args(tmp, ["--resume_ckpt", resume_path])
        mismatch_args.lr *= 2
        try:
            _run_tiny_train(mismatch_args)
            raise AssertionError("Expected mismatched resume config to raise ValueError")
        except ValueError as exc:
            assert "config_fingerprint mismatch" in str(exc)
    print("[PASS] test_epoch_resume_exact_equivalence_and_mismatch_guard")


def test_bridge_checkpoint_loading_and_runner_helper_parity():
    from crme.causal_memory import extract_or_load_causal_memory, reverse_bridge_batch
    from scripts.run_fixed_crme_suite import _bridge_batch_kwargs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg = {
        "name": "BRIDGE_CKPT", "num_e": 6, "num_r": 4, "num_r_total": 8, "pad_rel": 8, "num_t": 4,
        "train": np.array([[0, 0, 2, 0], [2, 1, 1, 1], [1, 2, 3, 2]], dtype=np.int32),
        "valid": np.array([[0, 0, 1, 3]], dtype=np.int32),
        "test": np.array([[0, 0, 1, 3]], dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmp:
        csr = build_snapshot_csr(tkg, remove_self_loops=True)
        pd = extract_or_load_paths(tkg, history_len=3, max_paths=2, max_path_len=2, num_walks=2,
                                   max_neg=1, num_workers=1, cache_dir=tmp, crme_rules=True)
        cm = extract_or_load_causal_memory(tkg, max_pair_rels=4, max_ent_rels=4, cache_dir=tmp,
                                           extract_bridges=True, max_bridges=3)
        m = CRME(8, 6, 4, csr, dim=16, history_len=3, max_paths=pd["train_path_lens"].shape[1],
                 crme_version="v3", causal_mem=cm, v3_use_bridge=True).to(device).eval()
        q = tkg["test"]
        es, eo, tq = [torch.from_numpy(q[:, i]).long().to(device) for i in (0, 2, 3)]
        pr = torch.from_numpy(pd["test_path_rels"]).long().to(device)
        pdt = torch.from_numpy(pd["test_path_dts"]).long().to(device)
        pl = torch.from_numpy(pd["test_path_lens"]).long().to(device)
        rc = torch.from_numpy(pd["test_path_reached"]).long().to(device)
        pair_kw = {"pair_rels": torch.from_numpy(cm["test_pair_rels"]).long().to(device),
                   "pair_feats": torch.from_numpy(cm["test_pair_feats"]).float().to(device),
                   "pair_summary": torch.from_numpy(cm["test_pair_summary"]).float().to(device)}
        helper_kw = _bridge_batch_kwargs(cm, "test", 0, len(q), device, tkg["num_r"])
        with torch.no_grad():
            expected = m(es, eo, tq, pr, pdt, pl, path_reached=rc, **pair_kw,
                         bridge_rels=torch.from_numpy(cm["test_bridge_rels"]).long().to(device),
                         bridge_feats=torch.from_numpy(cm["test_bridge_feats"]).float().to(device),
                         bridge_summary=torch.from_numpy(cm["test_bridge_summary"]).float().to(device))
            actual = m(es, eo, tq, pr, pdt, pl, path_reached=rc, **pair_kw, **helper_kw)
        assert torch.equal(expected, actual), "Runner bridge helper changed model output"
        inverse_kw = _bridge_batch_kwargs(cm, "test", 0, len(q), device, tkg["num_r"], inverse=True)
        direct = reverse_bridge_batch(helper_kw["bridge_rels"], helper_kw["bridge_feats"], helper_kw["bridge_summary"], tkg["num_r"])
        assert all(torch.equal(inverse_kw[k], v) for k, v in zip(("bridge_rels", "bridge_feats", "bridge_summary"), direct))
        checkpoint = os.path.join(tmp, "bridge.pt")
        torch.save(m.state_dict(), checkpoint)
        m_loaded = CRME(8, 6, 4, csr, dim=16, history_len=3, max_paths=pd["train_path_lens"].shape[1],
                        crme_version="v3", causal_mem=cm, v3_use_bridge=True).to(device).eval()
        m_loaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
        with torch.no_grad():
            loaded = m_loaded(es, eo, tq, pr, pdt, pl, path_reached=rc, **pair_kw, **helper_kw)
        assert torch.equal(expected, loaded), "Bridge checkpoint round-trip changed evaluation output"
    print("[PASS] test_bridge_checkpoint_loading_and_runner_helper_parity")


def test_bf16_empty_path_cold_singleton_stability():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[SKIP] test_bf16_empty_path_cold_singleton_stability (CUDA BF16 unsupported)")
        return
    from crme.causal_memory import extract_or_load_causal_memory
    device = torch.device("cuda")
    tkg = {"name": "BF16_COLD", "num_e": 4, "num_r": 2, "num_r_total": 4, "pad_rel": 4, "num_t": 2,
           "train": np.empty((0, 4), dtype=np.int32),
           "valid": np.array([[0, 0, 1, 0]], dtype=np.int32),
           "test": np.array([[2, 1, 3, 1]], dtype=np.int32)}
    with tempfile.TemporaryDirectory() as tmp:
        csr = build_snapshot_csr(tkg)
        paths = extract_or_load_paths(tkg, history_len=2, max_paths=2, max_path_len=2, num_walks=1,
                                      max_neg=1, num_workers=1, cache_dir=tmp)
        cm = extract_or_load_causal_memory(tkg, max_pair_rels=2, max_ent_rels=2, cache_dir=tmp)
        model = CRME(4, 4, 2, csr, dim=16, history_len=2, max_paths=2, crme_version="v3", causal_mem=cm).to(device)
        q = tkg["test"]
        es, rg, eo, tq = [torch.from_numpy(q[:, i]).long().to(device) for i in range(4)]
        pr = torch.from_numpy(paths["test_path_rels"]).long().to(device)
        pdt = torch.from_numpy(paths["test_path_dts"]).long().to(device)
        pl = torch.from_numpy(paths["test_path_lens"]).long().to(device)
        rc = torch.from_numpy(paths["test_path_reached"]).long().to(device)
        pair_kw = {"pair_rels": torch.from_numpy(cm["test_pair_rels"]).long().to(device),
                   "pair_feats": torch.from_numpy(cm["test_pair_feats"]).float().to(device),
                   "pair_summary": torch.from_numpy(cm["test_pair_summary"]).float().to(device)}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            scores, aux = model(es, eo, tq, pr, pdt, pl, path_reached=rc, return_aux=True, **pair_kw)
            loss = model.compute_loss(scores, rg, aux=aux)
        loss.backward()
        assert torch.isfinite(scores).all() and torch.isfinite(loss), "BF16 forward/loss became non-finite"
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), "BF16 gradients became non-finite"
    print("[PASS] test_bf16_empty_path_cold_singleton_stability")


def test_deterministic_cli_flag_scatter_smoke():
    import train as train_module
    from unittest.mock import patch
    with patch.object(sys, "argv", ["train.py", "--deterministic"]):
        args = train_module.parse_args()
    assert args.deterministic is True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = torch.ones(4, device=device)
    index = torch.tensor([0, 1, 0, 1], device=device)
    out = torch.zeros(2, device=device)
    out.scatter_add_(0, index, src)
    assert out.tolist() == [2.0, 2.0]
    print("[PASS] test_deterministic_cli_flag_scatter_smoke")


def test_dataset_loader_repo_root_cwd_fallback():
    from crme.dataset import load_raw_tkg
    from pathlib import Path
    if not (Path(__file__).resolve().parents[1] / "data" / "ICEWS14" / "train.txt").is_file():
        print("[SKIP] test_dataset_loader_repo_root_cwd_fallback (data/ICEWS14 not present in fresh clone)")
        return
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            loaded = load_raw_tkg("ICEWS14")
            assert loaded["name"] == "ICEWS14" and len(loaded["train"]) > 0
        finally:
            # Restore CWD before TemporaryDirectory attempts to remove its directory on Windows.
            os.chdir(old_cwd)
    print("[PASS] test_dataset_loader_repo_root_cwd_fallback")


def test_active_script_windows_path_static_check():
    from pathlib import Path
    import re
    root = Path(__file__).resolve().parents[1]
    names = ["generate_paper_diagrams.py", "plot_hedra_comparison_figures.py",
             "regenerate_all_paper_figures.py", "run_fixed_crme_suite.py"]
    pattern = re.compile(r"(?i)(?<![a-z0-9_])[a-z]:[\\/]")
    for name in names:
        text = (root / "scripts" / name).read_text(encoding="utf-8-sig")
        assert not pattern.search(text), f"Windows drive path remains in scripts/{name}"
    print("[PASS] test_active_script_windows_path_static_check")


if __name__ == "__main__":
    test_pool_slots()
    test_r8_csr_dedup_and_cap()
    test_r4_no_inverse_backtracking_node_pingpong_and_r9_dedup()
    test_reverse_paths()
    test_all_rme_and_crme_modes_and_fp16()
    test_zero_eval_label_leakage_worker_and_multilabel_consistency()
    test_r7_final_tensor_cap_and_augmented_neg_filter()
    test_cache_v3_invalidation_and_strict_integrity()
    test_evaluate_tie_policy_and_nan_guard()
    test_param_bounds_and_plot_scope_guards()
    test_crme_v2_modes_gradients_and_fp16()
    test_crme_v3_strict_causality_inductive_and_modes()
    test_cross_split_dedup()
    test_filtered_multistep_bridges_and_stage2_fusions()
    test_audit_m2_n1_n6_regressions()
    test_bce_loss_and_rway_cand_space()
    test_fixed_stage1_stage2_invariants()
    test_epoch_resume_exact_equivalence_and_mismatch_guard()
    test_bridge_checkpoint_loading_and_runner_helper_parity()
    test_bf16_empty_path_cold_singleton_stability()
    test_deterministic_cli_flag_scatter_smoke()
    test_active_script_windows_path_static_check()
    test_dataset_loader_repo_root_cwd_fallback()
    print("\nALL 23 UNIT & REGRESSION TESTS PASSED!")
