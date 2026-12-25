from collections import defaultdict
import torch
import numpy as np
from crme.dataset import reverse_paths_batch
from crme.causal_memory import reverse_pair_batch, reverse_bridge_batch


def build_time_filter_dict(tkg: dict) -> dict:
    """
    Build time-aware filter dictionary mapping (e_s, e_o, t) -> list of all true augmented
    relations occurring on (e_s, r, e_o, t) or inverse (e_o, r + R, e_s, t) across all splits.
    Standard time-aware filtered setting for TKG relation prediction.
    """
    num_r = int(tkg["num_r"])
    fdict = defaultdict(set)
    for sp in ("train", "valid", "test"):
        arr = tkg[sp]
        for s, r, o, t in arr:
            si, ri, oi, ti = int(s), int(r), int(o), int(t)
            fdict[(si, oi, ti)].add(ri)
            fdict[(oi, si, ti)].add(ri + num_r)
    return {k: tuple(sorted(v)) for k, v in fdict.items()}


def _compute_filtered_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    e_s: torch.Tensor,
    e_o: torch.Tensor,
    t_q: torch.Tensor,
    filter_dict: dict,
    tie_policy: str = "average",
) -> torch.Tensor:
    """Time-aware filtered ranking: masks all other true relations at the exact same (s, o, t_q)."""
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite values (NaN or Inf) encountered in evaluation scores")
    f_scores = scores.clone()
    es_np = e_s.detach().cpu().numpy()
    eo_np = e_o.detach().cpu().numpy()
    tq_np = t_q.detach().cpu().numpy()
    tg_np = targets.detach().cpu().numpy()
    rows_to_mask = []
    cols_to_mask = []
    for i in range(len(es_np)):
        trues = filter_dict.get((int(es_np[i]), int(eo_np[i]), int(tq_np[i])))
        if trues is not None and len(trues) > 1:
            tg = int(tg_np[i])
            max_c = scores.shape[1]
            for r_other in trues:
                if r_other != tg and r_other < max_c:
                    rows_to_mask.append(i)
                    cols_to_mask.append(r_other)
    if rows_to_mask:
        idx_r = torch.tensor(rows_to_mask, dtype=torch.long, device=scores.device)
        idx_c = torch.tensor(cols_to_mask, dtype=torch.long, device=scores.device)
        f_scores[idx_r, idx_c] = float("-inf")
    return _compute_ranks(f_scores, targets, tie_policy=tie_policy, allow_neg_inf=True)


@torch.no_grad()
def evaluate_split(
    model,
    quads: np.ndarray,
    path_rels: np.ndarray,
    path_dts: np.ndarray,
    path_lens: np.ndarray,
    num_r: int,
    device: torch.device,
    batch_size: int = 5000,
    bidirectional: bool = True,
    path_reached: np.ndarray = None,
    tie_policy: str = "average",
    pair_rels: np.ndarray = None,
    pair_feats: np.ndarray = None,
    pair_summary: np.ndarray = None,
    bridge_rels: np.ndarray = None,
    bridge_feats: np.ndarray = None,
    bridge_summary: np.ndarray = None,
    filter_dict: dict = None,
    cand_space: str = "2R",
):
    """
    Evaluate relation prediction under the raw setting (and optionally time-aware filtered
    setting when filter_dict is provided), ranking over all 2 * num_r candidate relations
    (or forward-only num_r relations when cand_space='R') with deterministic tie handling.
    """
    if cand_space == "R" and bidirectional:
        raise ValueError("cand_space='R' requires bidirectional=False")
    if cand_space not in ("2R", "R"):
        raise ValueError(f"Unknown cand_space: {cand_space!r}")
    model.eval()
    n = len(quads)
    ranks_fwd = []
    ranks_inv = []
    franks_fwd = []
    franks_inv = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        q = quads[start:end]
        e_s = torch.from_numpy(q[:, 0]).long().to(device)
        r_gt = torch.from_numpy(q[:, 1]).long().to(device)
        e_o = torch.from_numpy(q[:, 2]).long().to(device)
        t_q = torch.from_numpy(q[:, 3]).long().to(device)

        pr = torch.from_numpy(path_rels[start:end]).long().to(device)
        pd = torch.from_numpy(path_dts[start:end]).long().to(device)
        pl = torch.from_numpy(path_lens[start:end]).long().to(device)
        prc = torch.from_numpy(path_reached[start:end]).long().to(device) if path_reached is not None else None

        kw_f = {}
        if pair_rels is not None:
            p_r = torch.from_numpy(pair_rels[start:end]).long().to(device)
            p_f = torch.from_numpy(pair_feats[start:end]).float().to(device)
            p_s = torch.from_numpy(pair_summary[start:end]).float().to(device)
            kw_f.update({"pair_rels": p_r, "pair_feats": p_f, "pair_summary": p_s})
        if bridge_rels is not None:
            b_r = torch.from_numpy(bridge_rels[start:end]).long().to(device)
            b_f = torch.from_numpy(bridge_feats[start:end]).float().to(device)
            b_s = torch.from_numpy(bridge_summary[start:end]).float().to(device)
            kw_f.update({"bridge_rels": b_r, "bridge_feats": b_f, "bridge_summary": b_s})

        scores_f = model(e_s, e_o, t_q, pr, pd, pl, path_reached=prc, **kw_f)
        if cand_space == "R":
            scores_f = scores_f[:, :num_r]
        ranks_fwd.append(_compute_ranks(scores_f, r_gt, tie_policy=tie_policy))
        if filter_dict is not None:
            franks_fwd.append(_compute_filtered_ranks(scores_f, r_gt, e_s, e_o, t_q, filter_dict, tie_policy=tie_policy))

        if bidirectional:
            pr_inv, pd_inv, pl_inv = reverse_paths_batch(pr, pd, pl, num_r, path_reached=prc)
            prc_inv = torch.where(prc > 0, prc, torch.zeros_like(prc)) if prc is not None else None
            kw_i = {}
            if pair_rels is not None:
                p_ri, p_fi, p_si = reverse_pair_batch(p_r, p_f, p_s, num_r)
                kw_i.update({"pair_rels": p_ri, "pair_feats": p_fi, "pair_summary": p_si})
            if bridge_rels is not None:
                b_ri, b_fi, b_si = reverse_bridge_batch(b_r, b_f, b_s, num_r)
                kw_i.update({"bridge_rels": b_ri, "bridge_feats": b_fi, "bridge_summary": b_si})
            scores_i = model(e_o, e_s, t_q, pr_inv, pd_inv, pl_inv, path_reached=prc_inv, **kw_i)
            ranks_inv.append(_compute_ranks(scores_i, r_gt + num_r, tie_policy=tie_policy))
            if filter_dict is not None:
                franks_inv.append(
                    _compute_filtered_ranks(scores_i, r_gt + num_r, e_o, e_s, t_q, filter_dict, tie_policy=tie_policy)
                )

    rf = torch.cat(ranks_fwd).float()
    if bidirectional:
        ri = torch.cat(ranks_inv).float()
        all_ranks = torch.cat([rf, ri])
    else:
        all_ranks = rf

    metrics = {
        "mrr": float((1.0 / all_ranks).mean().item()),
        "hits1": float((all_ranks <= 1).float().mean().item()),
        "hits3": float((all_ranks <= 3).float().mean().item()),
        "hits10": float((all_ranks <= 10).float().mean().item()),
        "fwd_mrr": float((1.0 / rf).mean().item()),
        "fwd_hits1": float((rf <= 1).float().mean().item()),
        "fwd_hits3": float((rf <= 3).float().mean().item()),
        "fwd_hits10": float((rf <= 10).float().mean().item()),
    }
    if filter_dict is not None:
        frf = torch.cat(franks_fwd).float()
        fall = torch.cat([frf, torch.cat(franks_inv).float()]) if bidirectional else frf
        metrics.update({
            "filtered_mrr": float((1.0 / fall).mean().item()),
            "filtered_hits1": float((fall <= 1).float().mean().item()),
            "filtered_hits3": float((fall <= 3).float().mean().item()),
            "filtered_hits10": float((fall <= 10).float().mean().item()),
        })
    return metrics


def _compute_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    tie_policy: str = "average",
    allow_neg_inf: bool = False,
) -> torch.Tensor:
    """
    Deterministic ranking (1-indexed) over all candidate relations.
    Raises ValueError if scores contain NaN or unexpected Inf to prevent out-of-range ranks.
    """
    if allow_neg_inf:
        if torch.isnan(scores).any() or torch.isposinf(scores).any():
            raise ValueError("NaN or +Inf encountered in filtered evaluation scores")
        target_scores = scores.gather(1, targets.view(-1, 1))
        if not torch.isfinite(target_scores).all():
            raise ValueError("Target score is non-finite in filtered evaluation")
    else:
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite values (NaN or Inf) encountered in evaluation scores")
        target_scores = scores.gather(1, targets.view(-1, 1))
    strictly_greater = (scores > target_scores).sum(dim=1).float()
    if tie_policy == "optimistic":
        return strictly_greater + 1.0
    equal = (scores == target_scores).sum(dim=1).float()
    if tie_policy == "average":
        return strictly_greater + 0.5 * (equal + 1.0)
    elif tie_policy == "pessimistic":
        return strictly_greater + equal
    else:
        raise ValueError(f"Unknown tie_policy: {tie_policy}")
