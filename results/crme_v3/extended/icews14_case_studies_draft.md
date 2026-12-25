# ICEWS14 Qualitative Case Studies (RME vs. CRME)

All three cases below are extracted directly from the verified ICEWS14 test split (`N = 7,371`) using the published single-step checkpoints (`RME` Raw MRR = `0.4580`, `CRME` Raw MRR = `0.5487`, `cache_only=True`, strictly causal $t' < t_q$). Entity/relation strings are verified against exact 100%-matching ICEWS14 vocabularies (`entity2id.txt`, `relation2id.txt`), and structured records are saved in `results/crme_v3/extended/icews14_case_studies_selected.json`.

---

## 1. Ready-to-Use LaTeX Table (IEEE / Elsevier Compatible)

```latex
\begin{table*}[t]
\centering
\caption{Qualitative case studies on ICEWS14 comparing same-corpus RME and CRME under strict causality ($t' < t_q$). ``Eff. Share'' denotes each Stage-2 branch's normalized gated norm $\|g_m \odot \mathbf{h}_m\|_2 / \sum_j \|g_j \odot \mathbf{h}_j\|_2$; $\Delta s_{\text{rec}}$ is the gated persistence/reciprocity logit on the ground-truth relation.}
\label{tab:case_study}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}p{2.3cm}p{4.3cm}p{3.6cm}p{3.6cm}p{5.4cm}@{}}
\toprule
\textbf{Regime / Case} & \textbf{Query $(e_s, ?, e_o, t_q)$ \& Ground Truth} & \textbf{RME Pred. (Rank / Top-2)} & \textbf{CRME Pred. (Rank / Top-2)} & \textbf{Strictly Causal Evidence ($t' < t_q$) \& Gated Attribution} \\
\midrule
\textbf{Case 1:} Long-Range Pair Memory ($L{=}3$ Blind) &
(\textit{France}, ?, \textit{Iraq}, 2014-12-12) \newline
\textbf{Gold:} \textit{Employ aerial weapons} &
Rank \textbf{46} ($p{=}0.0016$) \newline
1. \textit{Engage in dipl. coop.} \newline
2. \textit{Make statement} &
Rank \textbf{1} ($p{=}0.3599$) \newline
1. \textbf{\textit{Employ aerial weapons}} \newline
2. \textit{Use conv. mil. force} &
No $L{=}3$ path (\texttt{ht}=0.0\%). Pair memory recalls 60 events incl. \textit{Employ aerial weapons} ($\Delta t{=}13, 16$ d). \textbf{Eff. Share:} \texttt{pair}=\textbf{34.4\%}, \texttt{t}=34.3\%, \texttt{h}=26.1\%, \texttt{inter}=5.2\%; $\Delta s_{\text{rec}}{=}\mathbf{+4.35}$. \\
\midrule
\textbf{Case 2:} Multi-Path Confidence Arbitration &
(\textit{UAE}, ?, \textit{Qatar}, 2014-12-11) \newline
\textbf{Gold:} \textit{Reduce or break diplomatic relations} &
Rank \textbf{20} ($p{=}0.0096$) \newline
1. \textit{Make statement} \newline
2. \textit{Criticize or denounce} &
Rank \textbf{1} ($p{=}0.4449$) \newline
1. \textbf{\textit{Reduce or break dipl. rel.}} \newline
2. \textit{Accuse} &
8 $L{=}3$ paths: Stage-1 assigns highest $\beta{=}\mathbf{0.254}$ to 1-hop \textit{Reduce/break dipl. rel.} ($\Delta t{=}2$ d) vs. 0.10--0.11 to 2-hop noise; reinforced by 71 pair events \& Qatar role profile (56$\times$). \textbf{Eff. Share:} \texttt{ht}=\textbf{32.4\%}, \texttt{pair}=\textbf{26.3\%}, \texttt{t}=19.1\%, \texttt{h}=18.8\%; $\Delta s_{\text{rec}}{=}\mathbf{+4.98}$. \\
\midrule
\textbf{Case 3:} Unseen-Entity Inductive Role Profile &
(\textit{Military (UK)}, ?, \textit{Armed Rebel (Ireland)}$^\dagger$, 2014-12-16) \newline
\textbf{Gold:} \textit{Use conventional military force} &
Rank \textbf{12} ($p{=}0.0169$) \newline
1. \textit{Host a visit} \newline
2. \textit{Consult} &
Rank \textbf{1} ($p{=}0.3844$) \newline
1. \textbf{\textit{Use conv. mil. force}} \newline
2. \textit{Make statement} &
Zero $L{=}3$ paths, zero pair history, and \textbf{train-unseen tail} ($\dagger$, 0 tail events). \texttt{ht}=0\%, \texttt{pair}=0\%, $\Delta s_{\text{rec}}{=}0$. Relying purely on UK Military's 41-event role profile (top-1: \textit{Use conv. mil. force}, 9$\times$). \textbf{Eff. Share:} \texttt{h}=\textbf{69.5\%}, \texttt{t}=18.4\%, \texttt{inter}=\textbf{12.1\%}. \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

---

## 2. Draft Section 5.X: Qualitative Case Study (English, Journal Style)

To complement our aggregate regime and gate analyses, Table~\ref{tab:case_study} presents three representative ICEWS14 test queries illustrating how CRME's modules resolve distinct failure modes of short-horizon path reasoning under strict causality ($t' < t_q$).

- **Case 1 (Breaking $L=3$ horizon blindness via long-range causal pair memory).** For the query $(\textit{France}, ?, \textit{Iraq}, \text{2014-12-12})$, no connecting path exists between \textit{France} and \textit{Iraq} within the recent $L=3$ window (Dec 9--11). Deprived of short-range H-T evidence, RME defaults to France's dominant generic diplomatic actions (\textit{Engage in diplomatic cooperation}, \textit{Make statement}), ranking the ground-truth military action \textit{Employ aerial weapons} at **#46** ($p=0.0016$). In contrast, CRME's strictly causal pairwise memory retrieves 60 historical interactions between the pair—including repeated \textit{Employ aerial weapons} events 13 and 16 days earlier (Nov 29 and Nov 26)—allocating **34.4%** of the effective gated norm to the pair branch alongside a strong persistence residual ($\Delta s_{\text{rec}}=+4.35$), elevating the target relation to **Rank 1** ($p=0.3599$).
- **Case 2 (Confidence-aware multi-path disambiguation and multi-source synergy).** For $(\textit{United Arab Emirates}, ?, \textit{Qatar}, \text{2014-12-11})$, eight $L=3$ paths exist, mixing direct 1-hop evidence with five noisier 2-hop detours (e.g., $\textit{Meet at a `third' location}^{-1} \to \textit{Express intent to release persons or property}$). RME's length-only heuristic fails to isolate the discriminative signal and predicts generic verbal relations (\textit{Make statement}, \textit{Criticize or denounce}), placing \textit{Reduce or break diplomatic relations} at **#20** ($p=0.0096$). CRME's Stage-1 counterfactual confidence head assigns the highest path weight ($\beta = 0.2537$) to the 1-hop \textit{Reduce or break diplomatic relations} path while down-weighting 2-hop detours to $0.10\text{--}0.11$; reinforced by 71 long-range pairwise records and Qatar's entity role profile (56 prior occurrences), Stage-2 jointly activates the H-T (**32.4%**) and pair (**26.3%**) streams plus $\Delta s_{\text{rec}}=+4.98$, promoting the true relation to **Rank 1** ($p=0.4449$).
- **Case 3 (Pure inductive generalization on a train-unseen entity with zero pair history).** For $(\textit{Military (United Kingdom)}, ?, \textit{Armed Rebel (Ireland)}, \text{2014-12-16})$, there are no $L=3$ paths, no prior pairwise interactions, and the tail entity \textit{Armed Rebel (Ireland)} never appears in the training split (zero historical facts). While RME collapses to frequent generic relations (\textit{Host a visit}, \textit{Consult}; ground-truth rank **#12**), CRME requires no entity-ID embeddings: with both short-range H-T and pairwise streams strictly zeroed ($\texttt{ht}=\texttt{pair}=0\%$, $\Delta s_{\text{rec}}=0$), Stage-2 concentrates **69.5%** of effective gated mass on the head's multi-scale entity role profile (capturing \textit{Use conventional military force} as the top historical role of \textit{Military (United Kingdom)}) and **12.1%** on role interaction, accurately predicting \textit{Use conventional military force} at **Rank 1** ($p=0.3844$).
