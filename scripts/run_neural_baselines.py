import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from crme.dataset import load_raw_tkg
from crme.evaluate import _compute_ranks, build_time_filter_dict, _compute_filtered_ranks


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConvTransEDecoder(nn.Module):
    """Standard ConvTransE relation decoder (Shang et al., AAAI 2019; also used in RE-GCN SIGIR 2021)."""

    def __init__(self, dim: int, channels: int = 50, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.dim = dim
        self.bn0 = nn.BatchNorm1d(2)
        self.conv = nn.Conv1d(2, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.drop_in = nn.Dropout(dropout)
        self.drop_feat = nn.Dropout(dropout)
        self.fc = nn.Linear(channels * dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.drop_out = nn.Dropout(dropout)

    def forward(self, h_s: torch.Tensor, h_o: torch.Tensor, rel_weight: torch.Tensor) -> torch.Tensor:
        x = torch.stack([h_s, h_o], dim=1)  # (B, 2, D)
        if x.shape[0] > 1:
            x = self.bn0(x)
        x = self.drop_in(x)
        x = self.conv(x)
        if x.shape[0] > 1:
            x = self.bn1(x)
        x = F.relu(x)
        x = self.drop_feat(x).flatten(1)
        x = self.fc(x)
        if x.shape[0] > 1:
            x = self.bn2(x)
        x = self.drop_out(F.relu(x))
        return torch.matmul(x, rel_weight.t())


class ConvTransEModel(nn.Module):
    """Static ConvTransE baseline for TKG relation prediction (2R candidates)."""

    def __init__(self, num_e: int, num_r_total: int, dim: int = 200, dropout: float = 0.2):
        super().__init__()
        self.ent_emb = nn.Embedding(num_e, dim)
        self.rel_emb = nn.Embedding(num_r_total, dim)
        self.decoder = ConvTransEDecoder(dim=dim, channels=50, kernel_size=3, dropout=dropout)
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, e_s: torch.Tensor, e_o: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.ent_emb(e_s), self.ent_emb(e_o), self.rel_emb.weight)


class RGCNLayer(nn.Module):
    """Relational Graph Convolution layer (vectorized CompGCN/RGCN message passing over augmented snapshot edges)."""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.w_rel = nn.Linear(dim, dim, bias=False)
        self.w_self = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        H: torch.Tensor,            # (num_e, D)
        src: torch.Tensor,          # (E_aug,)
        rel: torch.Tensor,          # (E_aug,)
        dst: torch.Tensor,          # (E_aug,)
        rel_emb: torch.Tensor,      # (2R, D)
    ) -> torch.Tensor:
        num_e, dim = H.shape
        if src.numel() == 0:
            return self.norm(F.relu(self.w_self(H)))
        msg = self.w_rel(H[src] + rel_emb[rel])
        agg = H.new_zeros((num_e, dim))
        agg.index_add_(0, dst, msg)
        deg = H.new_zeros((num_e,))
        deg.index_add_(0, dst, H.new_ones((dst.numel(),)))
        agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        out = self.drop(agg) + self.w_self(H)
        return self.norm(F.relu(out))


class REGCNModel(nn.Module):
    """
    Faithful RE-GCN (Li et al., SIGIR 2021) for extrapolative relation prediction:
      - 2-layer Relational GCN over each strictly historical snapshot tau in [t_q - L, t_q - 1]
      - Exact RE-GCN Time Gate (Eqs. 5-6): U = sigmoid(W_g H_prev + b_g); H_t = U * H_gcn + (1 - U) * H_prev
      - ConvTransE relation decoder over all 2R candidate relations
    """

    def __init__(self, num_e: int, num_r_total: int, dim: int = 200, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.num_e = num_e
        self.num_r_total = num_r_total
        self.dim = dim
        self.ent_emb = nn.Parameter(torch.empty(num_e, dim))
        self.rel_emb = nn.Parameter(torch.empty(num_r_total, dim))
        self.layers = nn.ModuleList([RGCNLayer(dim, dropout=dropout) for _ in range(n_layers)])
        self.time_gate = nn.Linear(dim, dim)
        self.decoder = ConvTransEDecoder(dim=dim, channels=50, kernel_size=3, dropout=dropout)
        nn.init.xavier_uniform_(self.ent_emb)
        nn.init.xavier_uniform_(self.rel_emb)

    def evolve_window(self, window_edges: list) -> torch.Tensor:
        """
        Chronologically evolve entity embeddings over strictly historical snapshots tau in [t_q - L .. t_q - 1].
        window_edges: list of (src, rel, dst) GPU tensors (one per historical snapshot).
        """
        H = F.normalize(self.ent_emb, p=2, dim=-1)
        R = F.normalize(self.rel_emb, p=2, dim=-1)
        for src, rel, dst in window_edges:
            if src.numel() == 0:
                continue
            H_in = H
            for layer in self.layers:
                H_in = layer(H_in, src, rel, dst, R)
            u = torch.sigmoid(self.time_gate(H))
            H = u * H_in + (1.0 - u) * H
        return H

    def decode(self, H: torch.Tensor, e_s: torch.Tensor, e_o: torch.Tensor) -> torch.Tensor:
        return self.decoder(H[e_s], H[e_o], self.rel_emb)


def build_snap_edge_tensors(tkg: dict, device: torch.device, exclude_test_history: bool = False, history_cutoff_t: int = -1):
    num_r = int(tkg["num_r"])
    splits = ("train", "valid") if exclude_test_history else ("train", "valid", "test")
    by_t = defaultdict(list)
    for sp in splits:
        arr = tkg[sp]
        for s, r, o, t in arr:
            ti = int(t)
            if history_cutoff_t >= 0 and ti > history_cutoff_t:
                continue
            by_t[ti].append((int(s), int(r), int(o)))
    empty = (torch.empty(0, dtype=torch.long, device=device),
             torch.empty(0, dtype=torch.long, device=device),
             torch.empty(0, dtype=torch.long, device=device))
    snap_gpu = {}
    for ti, elist in by_t.items():
        arr = np.array(elist, dtype=np.int64)
        s, r, o = arr[:, 0], arr[:, 1], arr[:, 2]
        src = torch.from_numpy(np.concatenate([s, o])).long().to(device)
        rel = torch.from_numpy(np.concatenate([r, r + num_r])).long().to(device)
        dst = torch.from_numpy(np.concatenate([o, s])).long().to(device)
        snap_gpu[ti] = (src, rel, dst)
    return snap_gpu, empty


def summarize_ranks(raw_ranks: torch.Tensor, flt_ranks: torch.Tensor, tkg: dict):
    q_all = tkg["test"]
    tr_e = set(tkg["train"][:, 0].tolist()) | set(tkg["train"][:, 2].tolist())
    u_any = torch.tensor([(int(s) not in tr_e) or (int(o) not in tr_e) for s, o in zip(q_all[:, 0], q_all[:, 2])])
    u_both = torch.tensor([(int(s) not in tr_e) and (int(o) not in tr_e) for s, o in zip(q_all[:, 0], q_all[:, 2])])

    def _agg(rk):
        if rk.numel() == 0:
            return {"n": 0, "mrr": None, "hits1": None, "hits3": None, "hits10": None}
        return {
            "n": int(rk.numel()),
            "mrr": float((1.0 / rk).mean().item()),
            "hits1": float((rk <= 1).float().mean().item()),
            "hits3": float((rk <= 3).float().mean().item()),
            "hits10": float((rk <= 10).float().mean().item()),
        }

    return {
        "raw": _agg(raw_ranks),
        "filtered": _agg(flt_ranks),
        "unseen_any_raw": _agg(raw_ranks[u_any]),
        "unseen_both_raw": _agg(raw_ranks[u_both]),
    }


@torch.no_grad()
def eval_convtranse(model, quads: np.ndarray, fdict: dict, device: torch.device, batch_size: int = 10000):
    model.eval()
    raw_r, flt_r = [], []
    for start in range(0, len(quads), batch_size):
        q = quads[start:start + batch_size]
        es = torch.from_numpy(q[:, 0]).long().to(device)
        rg = torch.from_numpy(q[:, 1]).long().to(device)
        eo = torch.from_numpy(q[:, 2]).long().to(device)
        tq = torch.from_numpy(q[:, 3]).long().to(device)
        sc = model(es, eo)
        raw_r.append(_compute_ranks(sc, rg, tie_policy="average").cpu())
        if fdict is not None:
            flt_r.append(_compute_filtered_ranks(sc, rg, es, eo, tq, fdict, tie_policy="average").cpu())
    rr = torch.cat(raw_r).float()
    fr = torch.cat(flt_r).float() if fdict is not None else None
    return rr, fr


def run_convtranse_dataset(ds: str, seed: int = 42, epochs: int = 35, patience: int = 7, lr: float = 1e-3, dim: int = 200):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg = load_raw_tkg(ds)
    fdict = build_time_filter_dict(tkg)
    model = ConvTransEModel(tkg["num_e"], tkg["num_r_total"], dim=dim, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    tr = tkg["train"]
    va = tkg["valid"]
    te = tkg["test"]
    bs = 5000
    best_val, best_ep, best_st, no_imp = -1.0, 0, None, 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr))
        tot_l = 0.0
        for s in range(0, len(tr), bs):
            q = tr[perm[s:s + bs]]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(es, eo), rg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += loss.item() * len(q)

        val_rr, _ = eval_convtranse(model, va, None, device)
        val_mrr = float((1.0 / val_rr).mean().item())
        if val_mrr > best_val + 1e-5:
            best_val, best_ep, no_imp = val_mrr, ep, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if ep == 1 or ep % 5 == 0 or no_imp == 0 or no_imp >= patience:
            print(f"  [ConvTransE {ds}] ep={ep:02d} loss={tot_l/len(tr):.4f} val_MRR={val_mrr:.4f}", flush=True)
        if no_imp >= patience:
            break

    train_sec = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    test_rr, test_fr = eval_convtranse(model, te, fdict, device)
    res = summarize_ranks(test_rr, test_fr, tkg)
    return {
        "model": "ConvTransE",
        "dataset": ds,
        "seed": seed,
        "dim": dim,
        "n_params": n_params,
        "best_epoch": best_ep,
        "valid_mrr": best_val,
        "train_sec": train_sec,
        "single_step": res,
        "multi_step": res,  # Static model never reads test history
    }


@torch.no_grad()
def eval_regcn(model, quads: np.ndarray, snap_gpu: dict, empty_e, history_len: int, fdict: dict, device: torch.device, batch_size: int = 10000):
    model.eval()
    by_t = defaultdict(list)
    for i, row in enumerate(quads):
        by_t[int(row[3])].append(i)
    n = len(quads)
    raw_ranks = torch.empty(n, dtype=torch.float32)
    flt_ranks = torch.empty(n, dtype=torch.float32) if fdict is not None else None

    for t_q in sorted(by_t.keys()):
        idxs = by_t[t_q]
        win = [snap_gpu.get(tau, empty_e) for tau in range(t_q - history_len, t_q) if tau >= 0]
        H = model.evolve_window(win)
        for s in range(0, len(idxs), batch_size):
            sl = idxs[s:s + batch_size]
            q = quads[sl]
            es = torch.from_numpy(q[:, 0]).long().to(device)
            rg = torch.from_numpy(q[:, 1]).long().to(device)
            eo = torch.from_numpy(q[:, 2]).long().to(device)
            tq = torch.from_numpy(q[:, 3]).long().to(device)
            sc = model.decode(H, es, eo)
            idx_t = torch.tensor(sl, dtype=torch.long)
            raw_ranks[idx_t] = _compute_ranks(sc, rg, tie_policy="average").cpu()
            if fdict is not None:
                flt_ranks[idx_t] = _compute_filtered_ranks(sc, rg, es, eo, tq, fdict, tie_policy="average").cpu()
    return raw_ranks, flt_ranks


def run_regcn_dataset(ds: str, seed: int = 42, history_len: int = 3, epochs: int = 30, patience: int = 6, lr: float = 1e-3, dim: int = 200):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tkg = load_raw_tkg(ds)
    fdict = build_time_filter_dict(tkg)
    cutoff_t = int(tkg["valid"][:, 3].max())

    snap_ss, empty_e = build_snap_edge_tensors(tkg, device, exclude_test_history=False, history_cutoff_t=-1)
    snap_ms, _ = build_snap_edge_tensors(tkg, device, exclude_test_history=True, history_cutoff_t=cutoff_t)

    model = REGCNModel(tkg["num_e"], tkg["num_r_total"], dim=dim, n_layers=2, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    tr = tkg["train"]
    va = tkg["valid"]
    te = tkg["test"]
    tr_by_t = defaultdict(list)
    for i, row in enumerate(tr):
        tr_by_t[int(row[3])].append(i)
    tr_ts = sorted(tr_by_t.keys())
    tr_chunks = {t_q: tr[idxs] for t_q, idxs in tr_by_t.items()}

    best_val, best_ep, best_st, no_imp = -1.0, 0, None, 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_ts = list(tr_ts)
        random.shuffle(ep_ts)
        tot_l, tot_n = 0.0, 0
        ep_t0 = time.time()

        for t_q in ep_ts:
            q_all = tr_chunks[t_q]
            win = [snap_ss.get(tau, empty_e) for tau in range(t_q - history_len, t_q) if tau >= 0]
            # Backprop per snapshot (standard RE-GCN snapshot training)
            opt.zero_grad(set_to_none=True)
            H = model.evolve_window(win)
            if len(q_all) <= 10000:
                es = torch.from_numpy(q_all[:, 0]).long().to(device)
                rg = torch.from_numpy(q_all[:, 1]).long().to(device)
                eo = torch.from_numpy(q_all[:, 2]).long().to(device)
                loss = F.cross_entropy(model.decode(H, es, eo), rg)
            else:
                # Sub-batch huge snapshots cleanly
                perm_q = np.random.permutation(len(q_all))[:10000]
                q_sub = q_all[perm_q]
                es = torch.from_numpy(q_sub[:, 0]).long().to(device)
                rg = torch.from_numpy(q_sub[:, 1]).long().to(device)
                eo = torch.from_numpy(q_sub[:, 2]).long().to(device)
                loss = F.cross_entropy(model.decode(H, es, eo), rg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += loss.item() * len(q_all)
            tot_n += len(q_all)

        val_rr, _ = eval_regcn(model, va, snap_ss, empty_e, history_len, None, device)
        val_mrr = float((1.0 / val_rr).mean().item())
        if val_mrr > best_val + 1e-5:
            best_val, best_ep, no_imp = val_mrr, ep, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        print(
            f"  [RE-GCN {ds}] ep={ep:02d} loss={tot_l/max(tot_n,1):.4f} "
            f"val_MRR={val_mrr:.4f} ({time.time()-ep_t0:.1f}s){' *' if no_imp==0 else ''}",
            flush=True,
        )
        if no_imp >= patience:
            break

    train_sec = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    ss_rr, ss_fr = eval_regcn(model, te, snap_ss, empty_e, history_len, fdict, device)
    ms_rr, ms_fr = eval_regcn(model, te, snap_ms, empty_e, history_len, fdict, device)
    return {
        "model": "RE-GCN",
        "dataset": ds,
        "seed": seed,
        "dim": dim,
        "history_len": history_len,
        "n_params": n_params,
        "best_epoch": best_ep,
        "valid_mrr": best_val,
        "train_sec": train_sec,
        "single_step": summarize_ranks(ss_rr, ss_fr, tkg),
        "multi_step": summarize_ranks(ms_rr, ms_fr, tkg),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["convtranse", "regcn"], choices=["convtranse", "regcn"])
    p.add_argument("--datasets", nargs="+", default=["ICEWS14", "YAGO", "WIKI", "GDELT"])
    args = p.parse_args()

    os.makedirs("results/baselines", exist_ok=True)
    ep_map = {"ICEWS14": (35, 7), "YAGO": (25, 6), "WIKI": (20, 5), "GDELT": (12, 4)}

    for m in args.models:
        for ds in args.datasets:
            out_p = f"results/baselines/{m}_{ds.lower()}.json"
            if os.path.exists(out_p):
                j = json.load(open(out_p))
                print(f"[SKIP cached] {m:10s} {ds:7s} | SS Raw={j['single_step']['raw']['mrr']:.4f} | MS Raw={j['multi_step']['raw']['mrr']:.4f}", flush=True)
                continue
            eps, pat = ep_map[ds]
            print(f"\n>>> Running {m.upper()} on {ds} (epochs={eps}, patience={pat})...", flush=True)
            if m == "convtranse":
                res = run_convtranse_dataset(ds, seed=42, epochs=eps, patience=pat)
            else:
                res = run_regcn_dataset(ds, seed=42, history_len=3, epochs=eps, patience=pat)
            with open(out_p, "w") as f:
                json.dump(res, f, indent=2)
            ss = res["single_step"]
            ms = res["multi_step"]
            print(
                f"[DONE] {m.upper():10s} {ds:7s} (ep={res['best_epoch']:2d}, {res['train_sec']:.1f}s) | "
                f"SS Raw={ss['raw']['mrr']:.4f} (H@1={ss['raw']['hits1']:.4f}) | "
                f"SS Filt={ss['filtered']['mrr']:.4f} | MS Raw={ms['raw']['mrr']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
