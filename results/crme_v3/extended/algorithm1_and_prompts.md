# Algorithm 1 (LaTeX) & Ready-to-Use GPT Image Prompts

## 1. Algorithm 1: Strictly Causal Single-Pass Memory & CRME Training (LaTeX `algorithm2e` / `algorithmic`)

```latex
\begin{algorithm}[t]
\caption{Strictly Causal Multi-Scale Memory Construction and CRME Optimization}
\label{alg:crme}
\begin{algorithmic}[1]
\REQUIRE Chronological TKG snapshots $\{\mathcal{G}_0, \dots, \mathcal{G}_{T-1}\}$, decay scales $\Gamma_p=\{0.85,0.97,0.995\}$, $\Gamma_e=\{0.95,0.995\}$, capacities $K_p=12, K_e=16$, window $L=3$, mode $\in\{\text{Single-Step}, \text{Frozen Multi-Step}\}$.
\ENSURE Trained inductive parameters $\Theta$ (with zero entity-ID embeddings).
\STATE \textbf{Phase 1: Single-Pass Strictly Causal Memory (\texttt{READ-BEFORE-WRITE})}
\STATE Initialize empty pair tables $\mathcal{M}_{\text{pair}}$ and entity role tables $\mathcal{M}_{\text{ent}}$; set history split $\mathcal{D}_{\text{hist}} \leftarrow \mathcal{D}_{\text{train}}\cup\mathcal{D}_{\text{valid}}\cup\mathcal{D}_{\text{test}}$ (or $\mathcal{D}_{\text{train}}\cup\mathcal{D}_{\text{valid}}$ if Frozen Multi-Step).
\FOR{$t = 0$ \TO $T-1$}
    \STATE \textit{// READ strictly earlier state ($t' < t$) before observing $\mathcal{G}_t$}
    \STATE Snapshot top-$K_e$ decayed role distributions from $\mathcal{M}_{\text{ent}}$ into GPU CSR buffers for timestamp $t$.
    \FORALL{query $(e_s, r_q, e_o, t)$ at timestamp $t$}
        \STATE Read top-$K_p$ multi-scale pairwise relations & recency $\Delta t$ for $(e_s, e_o)$ from $\mathcal{M}_{\text{pair}}$ (strictly $t'<t$).
        \STATE Extract leak-free $L$-step H-T paths via Controlled Random Walk (Rules R1--R10) over $\{\mathcal{G}_{t-L},\dots,\mathcal{G}_{t-1}\}$.
    \ENDFOR
    \STATE \textit{// WRITE current snapshot $\mathcal{G}_t$ (only if in $\mathcal{D}_{\text{hist}}$)}
    \FORALL{$(s, r, o, t) \in \mathcal{G}_t \cap \mathcal{D}_{\text{hist}}$}
        \STATE Update $\mathcal{M}_{\text{pair}}[(s,o)]$ with $r$ and $\mathcal{M}_{\text{pair}}[(o,s)]$ with $r^{-1}$ across scales $\Gamma_p$.
        \STATE Update $\mathcal{M}_{\text{ent}}[s]$ with $r$ and $\mathcal{M}_{\text{ent}}[o]$ with $r^{-1}$ across scales $\Gamma_e$.
    \ENDFOR
\ENDFOR
\STATE \textbf{Phase 2: End-to-End Multi-Task Optimization}
\FOR{epoch $= 1$ \TO $E_{\max}$}
    \FORALL{mini-batch $\mathcal{B} \subset \mathcal{D}_{\text{train}}$}
        \STATE Encode short-range H-T paths $\mathbf{h}_{ht}$ via Causal TCN + Stage-1 confidence weights $\beta_k$.
        \STATE Encode multi-scale pair memory $\mathbf{h}_{\text{pair}}$, recurrence residual $\mathbf{s}_{\text{rec}}$, entity role profiles $(\tilde{\mathbf{h}}_h, \tilde{\mathbf{h}}_t)$, and role interaction $\mathbf{h}_{\text{inter}}$.
        \STATE Compute 14-d reliability summary $\mathbf{e}_{\text{rel}}$ and Stage-2 5-way gates $(g_{ht}, g_{\text{pair}}, g_h, g_t, g_{\text{inter}}, \gamma_{\text{rec}})$.
        \STATE Fuse $\mathbf{h}_{\text{fused}}$ and score $2|\mathcal{R}|$ relations: $\mathbf{s} = \mathbf{h}_{\text{fused}}\mathbf{R}^\top / \sqrt{d} + \gamma_{\text{rec}}\mathbf{s}_{\text{rec}}$.
        \STATE Compute counterfactual marginal confidence loss $\mathcal{L}_{\text{conf}}$ (gradient-isolated to Stage-1 confidence head) and prediction loss $\mathcal{L}_{\text{pred}}$ with augmented opposite-direction negative filtering.
        \STATE Update $\Theta$ by minimizing $\mathcal{L} = \mathcal{L}_{\text{pred}} + \lambda_{\text{conf}} \mathcal{L}_{\text{conf}}$ via AdamW.
    \ENDFOR
\ENDFOR
\end{algorithmic}
\end{algorithm}
```

---

## 2. Ready-to-Paste Prompts for OpenAI GPT Image (`gpt-image-1` / ChatGPT)

If you also want to generate alternative visual variants directly in ChatGPT / GPT Image, paste either prompt below verbatim:

### Prompt A (Upgraded — LogCL ICDE '24 + MS3M Style: Multi-Snapshot TKG Timeline + Comparison, `16:10`, white background)
> Create an authentic top-venue academic Figure 1 motivation diagram (16:10, pure white background, crisp IEEE TKDE / ICDE / AIJ style — NOT a text-heavy infographic!) with circular national flag nodes, directed relation edges, and mini prediction bar charts:
> - TOP HALF (Chronological TKG Snapshots along a clean black horizontal timeline, separated from the query by a vertical teal dashed line labeled "Causal Boundary (t' < t_q)"):
>   1. "t_q - 16 (Nov 26)": Circular French flag ("France") —[bold orange arrow: Employ aerial weapons]→ circular Iraqi flag ("Iraq"); thin gray arrow France —[Consult]→ circular German flag ("Germany").
>   2. "t_q - 13 (Nov 29)": Circular French flag ("France") —[bold orange arrow: Employ aerial weapons]→ circular Iraqi flag ("Iraq"); thin gray arrow circular US flag ("USA") —[Military aid]→ Iraq.
>   3. Red dashed box "Short Window (L=3): t_q - 3 ... t_q - 1 (Dec 9–11)": France —[Host a visit]→ UK flag, France —[Consult]→ Germany flag; Iran flag —[Make statement]→ Iraq — visibly NO connecting path between France and Iraq (subtle red dashed broken link with a red X).
>   4. Query box "t_q (Dec 12)": France —[bold dashed blue arrow: ?]→ Iraq.
> - BOTTOM HALF (Two side-by-side comparison cards):
>   - Left "(a) Short-Horizon Methods (e.g., RME, L=3)": "L=3 Only -> No H-T Path (60.4% on ICEWS14)" -> mini probability bar chart where gray bar "Dipl. Coop." is #1 and tiny red bar "Aerial Weapons" is #46 (red X).
>   - Right "(b) CRME: Strictly Causal Multi-Scale Fusion": Three compact streams — Orange "Long-Range Pair Memory" (thick, active), Blue "Short-Range Paths (L=3)" (dimmed), Teal "Inductive Entity Role Profiles (Zero Entity ID)" -> "Stage-2 Confidence Gate" -> mini probability bar chart where bold crimson bar "Employ aerial weapons" dominates at Rank #1 (green checkmark).
> Crisp vector lines, clean circular national flags, concise labels (zero long paragraphs), zero typos, generous whitespace.

### Prompt B (Upgraded — RME CIKM '25 + TiRGN IJCAI '22 Style: Unified Relational Graph with Flag Nodes, `16:10`, white background)
> Create a compact, elegant academic Figure 1 motivation diagram (16:10, pure white background, inspired directly by RME CIKM 2025 Fig. 1 and TiRGN IJCAI 2022 Fig. 1):
> - Center-Left node: circular French flag ("France"); Center-Right node: circular Iraqi flag ("Iraq"); connected by a bold dashed navy query arrow "?, 2014-12-12 (t_q)".
> - Above the center (soft amber region "Long-Range Causal Pair Memory, t' < t_q - 3"): Two bold curved orange arrows France -> Iraq labeled "Employ aerial weapons (Nov 29, t_q-13)" and "Employ aerial weapons (Nov 26, t_q-16)", plus thinner amber arrow "Use military force (Nov 19, t_q-23)".
> - Below the center (soft red-dashed region "Short Window L=3 (Dec 9–11): No H-T Path"): France links to UK flag ("Host a visit, Dec 10") and Germany flag ("Consult, Dec 11"); Iran flag links to Iraq ("Make statement, Dec 10"), visibly disconnected.
> - Outer teal mini role-profile bar badges near France and Iraq ("Inductive Entity Role Profiles — Zero Entity IDs"), a clean rounded legend box for the 3 arrow styles, and a compact bottom-right comparison badge: "RME (L=3): Dipl. Coop. (#46) ✗ vs. CRME: Employ aerial weapons (#1) ✓".
> Pure white background, authentic IEEE/ACM journal typography, crisp flag icons, zero clutter, zero typos.

### Prompt B: Overall CRME Architecture Diagram (`16:9`, white background)
> Create a publication-grade academic neural network architecture diagram (16:9, pure white background, crisp flat vector style for IEEE TKDE / Information Fusion) titled "CRME: Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement". Four clean left-to-right vertical zones:
> 1. Far Left (Slate Gray box): "Strictly Causal TKG History (t' < t_q)" showing stacked historical snapshots G_{t-k}...G_{t-1}, separated by a vertical dashed line "Causal Barrier (t' < t_q)".
> 2. Middle-Left (Three parallel horizontal cards):
>    - Top (Blue): "Short-Range H-T Path Encoder (L=3)" -> "Controlled Random Walk (R1-R10)" -> "Causal TCN + Self-Attn" -> "Stage-1 Counterfactual Confidence Head" -> h_ht.
>    - Middle (Amber): "Multi-Scale Pairwise Causal Memory" -> "READ-BEFORE-WRITE Scan (K_p=12, 3 Scales)" -> "Pair Encoder" -> h_pair + skip path "Persistence & Reciprocity Residual (s_rec)".
>    - Bottom (Teal): "Inductive Entity Role Profile (Zero Entity ID Table)" -> "Multi-Scale CSR Pooling (K_e=16)" -> "Head & Tail Role Encoders (h_h, h_t)" -> "Role Interaction MLP (h_inter)".
> 3. Middle-Right (Violet box): "Stage-2 Confidence-Aware Gated Fusion" receiving the 5 vectors + "14-d Evidence Reliability Summary", showing a 5-way sigmoid gate producing h_fused and gamma_rec.
> 4. Far Right (Navy box): "Relational Decoder & Ranking" combining h_fused and gamma_rec * s_rec to score 2R relations and output predicted relation r*.
> Sharp flat vector lines, muted scholarly colors, legible sans-serif labels, generous margins, no overlapping arrows, no spelling errors.
