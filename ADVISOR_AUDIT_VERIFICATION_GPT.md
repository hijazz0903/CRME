# CRME Adversarial Scientific Integrity, Data-Leakage & Advisor-Presentation Audit

审计日期为 2026-12-24。审计目标是主动寻找数据泄漏、时间错位、评估排名错误、训练污染、结果摘要不一致和比较协议不公平。审计没有修改源代码、数据、checkpoint 或已有结果 JSON。

## 顶部 Verdict

### 1. Relation Prediction 是否安全汇报

**YELLOW。条件安全。**

代码级审计、真实数据扰动和 23 项回归测试没有发现可复现的同时间或未来历史泄漏。关系路径提取明确读取 `[t_q-L, t_q-1]`，见 `rme/dataset.py:316-334`。`SharedPathEncoder` 只访问 `tau=t_q-dts` 且 `dts=L,...,1`，见 `rme/model.py:519-554`。CRME 因果记忆在每个时间戳先读后写，见 `rme/causal_memory.py:354-367` 与 `rme/causal_memory.py:505-520`。

汇报前必须明确一个协议事实。RTX 4090 主结果 JSON 的 `config.query_dir` 是 `forward`，训练和评估是否双向由 `train.py:386` 决定，而 CLI 默认值也是 `forward`，见 `train.py:737`。主关系 JSON 的 test `n` 等于原始 test 行数，例如 ICEWS14 为 7,371，说明主数值是正向查询集合在 `2R` 候选空间上的结果，而不是 `(s,r,o,t)` 与反向查询都计入的 14,742 个查询。若 HEDRA 或其他文献数字采用双向查询，当前 `+7` 到 `+12` 个百分点不能直接称为公平同口径提升。应把“候选空间为 2R”与“查询方向为 forward”分开写清楚，并补做 `query_dir=both` 对照后再使用 SOTA 结论。

### 2. Entity Prediction 是否安全汇报

**YELLOW。条件安全。**

实体 extractor 采用严格 read-before-write。`ent_act`、`subj_nbrs`、`sr_hist`、`snap_adj` 在时间 `t` 的读取都发生在写入时间 `t` 边之前，见 `scripts/run_entity_suite.py:162-176` 和 `scripts/run_entity_suite.py:367-407`。双向扩展只改变查询集合，见 `scripts/run_entity_suite.py:85-91`，历史写入仍使用原始边及其逆边，且同时间边不会进入该时间的读阶段。Frozen Multi-Step 使用 `history_cutoff_t=max(valid_t)` 和 `exclude_test_history=True`，见 `scripts/run_entity_suite.py:1169-1186`。

真实 ICEWS14 和 YAGO 扰动实验中，隔离 test 目标改写后，同时间 forward 查询的 `cids`、`pfeats`、`qevid` 均完全相同，模型 logits 也完全相同，最大绝对差为 0。Frozen Multi-Step 下同样得到按位相同的 features 和 logits。所有 recency 特征最大值均为 0.5，意味着最小 `dt` 为 1，未发现 `dt=0`。

需要保留三项限制。第一，磁盘中可核验的 entity probe 是 seed=42 的 `run_entity_probe.py` 结果。`ICEWS14` 纯归纳 filtered MRR 为 54.1324%，YAGO 为 90.8722%。`run_entity_suite.py` 设计上支持 3 seeds，但本工作区没有对应的 `entity_suite` 三 seed JSON 归档，因此不能把探针 JSON 说成已完成的三 seed 证据。第二，ICEWS14 test candidate recall 只有 72.2358%，YAGO 为 92.2750%。模型仍然对所有实体计算 global logits，所以这不是排名截断错误，但它说明候选分支本身不是完整覆盖。第三，独立零训练因果启发式的 filtered MRR 只有 ICEWS14 23.4865% 和 YAGO 43.8448%。该启发式证明严格因果 pair signal 非零，却不能独立证明 54.13% 和 90.87% 的全部增益来自该信号。

### 3. Numbers 与 `EXPERIMENT_SUMMARY.md` 一致性

**YELLOW。关系主结果可由磁盘 JSON 重算，实体 suite 叙述证据不完整。**

5 个关系基准的 seed 42、43、44 JSON 可重算出摘要中的 Raw MRR、H@1、H@3、H@10、Filtered MRR、Frozen Multi-Step 和 unseen-any Raw MRR，误差仅来自四舍五入。例如 ICEWS14 Raw MRR 为 `54.896833%`，总体标准差为 `0.127311%`，摘要写成 `54.90 ± 0.13`。ICEWS18 为 `54.528028% ± 0.085073%`，GDELT 为 `36.585265% ± 0.040089%`，YAGO 为 `99.851288% ± 0.002341%`，WIKI 为 `99.024624% ± 0.024950%`。

摘要中的 entity probe 数值与 4 个 `results/crme_v3/extended/entity_probe/*.json` 相符，但完整 entity suite 三 seed 与 Frozen Multi-Step 文件不在本工作区的 `results` 目录中。该部分应标注为 seed=42 probe，或补齐原始 suite JSON 后再写“三 seed suite”。

## 一、真实数据统计

`load_raw_tkg` 将所有 split 的原始时间排序并映射为连续 `0..T-1`，见 `rme/dataset.py:82-153`。跨 split 完全重复四元组会在内存中移除，见 `rme/dataset.py:28-79`。

| Dataset | E | R | T | train | valid | test | train 时间 | valid 时间 | test 时间 | valid/test unseen entity 数 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| ICEWS14 | 7,128 | 230 | 365 | 74,845 | 8,514 | 7,371 | 0–303 | 304–333 | 334–364 | 277 / 258 |
| ICEWS18 | 23,033 | 256 | 304 | 373,018 | 45,995 | 49,545 | 0–239 | 240–269 | 270–303 | 903 / 1,124 |
| GDELT | 7,691 | 240 | 2,751 | 1,734,399 | 238,765 | 305,241 | 0–2,137 | 2,138–2,402 | 2,403–2,750 | 252 / 337 |
| YAGO | 10,623 | 10 | 189 | 161,540 | 19,523 | 20,026 | 0–177 | 178–182 | 183–188 | 494 / 540 |
| WIKI | 12,554 | 24 | 232 | 539,286 | 67,538 | 63,110 | 0–210 | 211–221 | 222–231 | 2,680 / 2,968 |

所有五个数据集在加载后的 train-valid、train-test、valid-test exact quadruple overlap 均为 0。ICEWS14 的统计精确复现用户给出的 `7,128 / 230 / 74,845 / 8,514 / 7,371`。

## 二、Entity Prediction 逐组件审计

### 时间因果与历史隔离

- `build_entity_time_filter` 只构造同一 `(s,r_aug,t)` 的过滤真值集合，包含 train、valid、test，见 `scripts/run_entity_suite.py:73-82`。这是 time-aware filtered evaluation 的标准做法，不参与梯度更新。
- `extract_entity_causal_features` 在 `t` 先衰减并读取已有状态，再处理该时间查询，见 `scripts/run_entity_suite.py:162-176`。原始边只在之后写入，见 `scripts/run_entity_suite.py:367-407`。
- same-t forward edge、same-t inverse edge 和其他 same-t edge 均不会进入当前 query 的 `ent_act`、`subj_nbrs`、`sr_hist` 或 `snap_adj`。inverse edge 只在写入历史时生成，见 `scripts/run_entity_suite.py:370-375`。
- `SharedPathEncoder` 访问 `t-1` 到 `t-L`，没有 `t` slot，见 `rme/model.py:532-554`。
- `CausalEntityProfileEncoder` 使用因果记忆中按 `t` slot 保存的 read-before-write profile，见 `rme/model.py:557-613` 以及 `rme/causal_memory.py:354-367`。
- `swap_runtime_history` 仅替换 CSR、causal memory 和 `ent_act` 非持久 buffer，不改变权重，见 `scripts/run_entity_suite.py:542-555`。
- 训练只按 `ef["bi_queries"]["train"]` 的时间分组，见 `scripts/run_entity_suite.py:885-890`。验证和测试在独立 evaluate 调用中执行，见 `scripts/run_entity_suite.py:937-966`。没有看到把 valid/test label 放入 optimizer 或 normalization stats 的路径。

### 过滤排名与 tie policy

`_compute_entity_filtered_ranks` 保留 target，只把同 `(s,r,t)` 的其他 true objects 设为 `min_score-1e6`，见 `scripts/run_entity_suite.py:686-710`。`_compute_ranks(..., tie_policy="average")` 使用 `strictly_greater + 0.5*(equal+1)`，见 `rme/evaluate.py:176-205`。target 不会被 mask。`safe_cids = cids.clamp(min=0)` 的 padding index 0 由 `valid_c` 控制，`cand_delta` 在 scatter 前被置零，见 `scripts/run_entity_suite.py:606-665`。真实 ICEWS14 和 YAGO 的 candidate rows 没有重复 cids，也没有 invalid valid-cid。

### 真实数据 recency audit

| Dataset | same-(s,r) dt feature max | reciprocal dt max | any-pair dt max | 2-hop dt max | entity activity last-time max | causal-memory pair dt max |
|---|---:|---:|---:|---:|---:|---:|
| ICEWS14 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| YAGO | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |

由于这些 features 使用 `1/(1+dt)`，最大值 0.5 直接证明实测最小 dt 为 1。

### 真实数据 target perturbation

临时只读 Python 检查将 test target 改写为另一个 entity，并把 query 放入独立 valid slot 以避免 query 自身变化混入比较。

- ICEWS14 isolated target mutation：`cids=True, pfeats=True, qevid=True`。同时间 forward 模型 logits `torch.equal=True`，`maxabs=0.0`。
- YAGO isolated target mutation：`cids=True, pfeats=True, qevid=True`。同时间 forward 模型 logits `torch.equal=True`，`maxabs=0.0`。
- ICEWS14 Frozen Multi-Step：features 和 logits 均 `torch.equal=True`，`maxabs=0.0`。
- YAGO Frozen Multi-Step：features 和 logits 均 `torch.equal=True`，`maxabs=0.0`。

这也解释了一个测试设计细节。`run_entity_probe.py:739-746` 的 synthetic self-test 只把扰动放在最后一个时间戳，因此没有真正覆盖“扰动后一个时间戳”的 single-step 未来影响。本审计已用真实数据补做 same-time、next-time frozen isolation 和 logits 检查。

### 零训练严格因果启发式 floor

使用 `extract_entity_causal_features` 产生的历史 candidate features，按 same-(s,r)、reciprocal、any-pair 和 2-hop 的固定衰减分数排序，未使用训练参数。平均 tie policy 与模型评估一致。

| Dataset | bidirectional test queries | heuristic Raw MRR | heuristic Filtered MRR | Filtered H@1 | Filtered H@10 |
|---|---:|---:|---:|---:|---:|
| ICEWS14 | 14,742 | 23.0891% | 23.4865% | 0.00% | 59.1779% |
| YAGO | 40,052 | 34.3370% | 43.8448% | 0.00% | 92.0204% |

该 floor 支持“严格因果历史中存在可预测 pair signal”，但与训练模型 54.13% 和 90.87% 之间仍有巨大差距，因此不能作为模型结果的独立复现。

## 三、Entity probe JSON anomalies

- `icews14_inductive.json`：best valid filtered MRR 54.2036%，test filtered MRR 54.1324%，差距很小。candidate recall 72.2358%。unseen-target filtered MRR 14.1024%，unseen-subj 22.3318%，unseen-any 18.9585%。
- `icews14_hybrid.json`：test filtered MRR 54.0730%，略低于纯归纳。实体 ID 残差没有带来收益。
- `yago_inductive.json`：best valid filtered MRR 85.5510%，test filtered MRR 90.8722%，test 高于 valid。candidate recall 92.2750%。unseen-any filtered MRR 69.5145%。
- `yago_hybrid.json`：test filtered MRR 90.6941%，略低于纯归纳。
- 四个文件的 `gamma_rec_absent_max` 均为 0，符合代码中 recurrence 只在有 recurrence evidence 时激活的设计，见 `scripts/run_entity_suite.py:647-655`。

## 四、Relation Prediction 逐组件审计

### 关系路径和 causal memory

`rme/dataset.py:259-334` 在每个 query timestamp 构建历史窗口 `[t_q-L,t_q-1]`。训练 anti-shortcut 规则只在明确启用 `r3_drop_shortcut` 时去掉训练 target edge，见 `rme/dataset.py:357-366`。这不是 test leakage，因为 test query 的历史仍只来自过去窗口。

`rme/causal_memory.py:256-285` 把 query 和 snapshot history 分开收集。`exclude_test_history=True` 时 test split 不进入 `snap_edges`，见 `rme/causal_memory.py:278-285`。Frozen Multi-Step 的 `history_cutoff_t` 同时作用于 CSR 和 causal memory，见 `rme/dataset.py:180-186` 与 `rme/causal_memory.py:508-520`。

### 训练和评估隔离

训练 batch 来源是 `tkg["train"]`，见 `train.py:378-386`。valid 只用于 early stopping，见 `train.py:497-546`。best checkpoint 加载后才执行 test evaluate，见 `train.py:581-640`。没有发现 test label 进入梯度更新或 normalization stats 的路径。

### 关系过滤、并列秩和反向边

`build_time_filter_dict` 收集所有 split 在同一 `(s,o,t)` 的 true relation，并添加 inverse relation，见 `rme/evaluate.py:8-22`。`_compute_filtered_ranks` 保留 target，只 mask 其他 true relation，见 `rme/evaluate.py:25-57`。`_compute_ranks` 的 average tie policy 和 finite-value guard 见 `rme/evaluate.py:176-205`。

主 JSON 的 `query_dir=forward` 是必须在报告中显式披露的协议事实。若需要与双向文献结果对齐，应重新运行 `--query_dir both` 并同时报告 query count。

## 五、摘要数字复算

从磁盘重算的三 seed Raw MRR 为：

| Dataset | seed42 | seed43 | seed44 | mean | population std |
|---|---:|---:|---:|---:|---:|
| ICEWS14 | 54.842556% | 55.072641% | 54.775304% | 54.896833% | 0.127311% |
| ICEWS18 | 54.525548% | 54.633439% | 54.425097% | 54.528028% | 0.085073% |
| GDELT | 36.531293% | 36.627284% | 36.597219% | 36.585265% | 0.040089% |
| YAGO | 99.848175% | 99.853820% | 99.851871% | 99.851288% | 0.002341% |
| WIKI | 99.046826% | 98.989773% | 99.037272% | 99.024624% | 0.024950% |

这与 `EXPERIMENT_SUMMARY.md` 的 `54.90 ± 0.13`、`54.53 ± 0.09`、`36.59 ± 0.04`、`99.85 ± 0.00`、`99.02 ± 0.02` 一致。关系 Frozen Multi-Step Raw MRR 由 `results/crme_v3/extended/comprehensive_eval_summary.json` 重算为 ICEWS14 51.7425%、ICEWS18 51.5066%、GDELT 29.9531%、YAGO 99.5294%、WIKI 97.2075%，与摘要四舍五入一致。

摘要中的 ICEWS14 ablation 也与磁盘文件一致。`icews14_V3_full.json` 为 54.8426%，`icews14_V3_no_ht_conf.json` 为 54.8851%，`icews14_V3_no_recur.json` 为 53.9249%，`icews14_V3_no_pair.json` 为 52.7403%，`icews14_V3_no_ent_long.json` 为 52.9122%。因此 `no_ht_conf` 与 Full 几乎持平不是 JSON 抄写错误，但它是单 seed 结果，不能据此声称 confidence head 无效。

Loss×candidate-space 也可复算。`ICEWS14_softmax_R` 为 54.8921%，`ICEWS14_bce_R` 为 54.4808%，`ICEWS14_bce_2R` 为 54.2551%，与摘要的 54.89%、54.48% 和对应描述一致。

## 六、最可能被导师或审稿人追问的问题

1. **为什么 CRME Relation Prediction 比 HEDRA 高 7–12 个百分点？**
   - 目前可防守的部分是严格因果代码和本地复算均通过。
   - 尚未被本审计证明的是文献比较的 query direction、候选空间、时间过滤、训练预算和 early stopping 完全一致。
   - 当前主 JSON 是 forward-only query。必须先补 `query_dir=both` 或取得 HEDRA 的确切评测脚本，再做强 SOTA 表述。

2. **关系结果是否使用了 single-step ground-truth history？**
   - 是。single-step 的 CSR 与 causal memory 会写入过去 test snapshots，当前 query 仍只读过去时间，见 `rme/dataset.py:180-186`、`rme/causal_memory.py:354-367`。
   - 这是 rolling forecast 协议，不是 frozen multi-step。摘要已有 Frozen Multi-Step 结果，汇报时必须并列给出。

3. **为什么纯归纳 Entity MRR 高于 QTI-MoE、LogCL 和 TiRGN？**
   - 代码没有发现同时间或未来泄漏。真实 target perturbation 和 `dt>=1` 检查通过。
   - 但当前证据是 seed=42 probe JSON，且 candidate recall 不是 100%。与文献的 split、双向查询和过滤细节仍需逐项核对，不能只比较一个百分比。

4. **纯归纳是否偷偷用了 entity ID？**
   - `use_ent_emb=False` 时没有 `ent_emb` 分支，见 `scripts/run_entity_suite.py:475-485` 和 `scripts/run_entity_suite.py:571-576`。entity rows 由 causal profiles 和 activity 生成。实体索引仍用于查表和输出位置，但不是可学习 ID embedding。

5. **`no_ht_conf` 为什么单 seed ICEWS14 与 Full 持平甚至略高？**
   - 磁盘值为 Full 54.8426%、no-HT-conf 54.8851%，差 0.0425 个百分点。该差异低于单 seed 波动，不能解释为稳定消融结论。

6. **为什么 WIKI Raw 99.02% 低于 HEDRA 99.14%？**
   - 这是一个小幅差异，且 WIKI Filtered 为 99.57%。由于 query direction、candidate space 和文献实现尚未全部同证，不能把 0.12 个百分点解释成模型缺陷或优势。

7. **YAGO 99.85% 是否可疑地接近完美？**
   - YAGO 关系 JSON 的三 seed 结果都接近 99.85%，Filtered 与 Raw 相同。该现象和数据的 10 relations、短时间 split 以及强重复结构相容，但应额外报告 per-timestamp、per-relation 和 zero-history 分层结果。

8. **Filtered 结果是否通过 mask target 取得？**
   - 代码显式排除 target 后才 mask 其他 true labels，见 `rme/evaluate.py:44-57` 和 `scripts/run_entity_suite.py:702-710`。真实 rank finite guard 和 tie-policy regression test 通过。

## 七、最终建议

可以向导师汇报“代码级严格因果审计通过，真实 ICEWS14/YAGO 扰动检查通过，现有关系主 JSON 可复算”。不要在补齐协议对照前把关系结果写成无条件优于 HEDRA，也不要把 seed=42 entity probe 写成已完成三 seed suite。报告中应明确 `query_dir=forward`、single-step rolling、Frozen Multi-Step、time-aware filtered、tie policy=`average`、entity candidate recall 和 unseen-entity 分层结果。

## 八、审计命令与原始输出摘要

```text
PYTHONPATH=. python scripts/test_rme.py
ALL 23 UNIT & REGRESSION TESTS PASSED!

PYTHONPATH=. python scripts/run_entity_suite.py --self_test
[PASS] CRME-Entity Suite self-test (multi-step strict isolation, dedup, sub-batching, all 7 modes)!

PYTHONPATH=. python scripts/run_entity_probe.py --self_test
[PASS] CRME-Entity self-test (strict causality + inductive/hybrid forward-backward)!
```

本审计新增文件为 `C:\Data\Gemini\RME\ADVISOR_AUDIT_VERIFICATION_GPT.md`。未修改任何源代码、数据、checkpoint 或已有结果 JSON。


## 二轮最终复核附录 (Final Sign-Off Addendum)

**本附录取代首轮相冲突的结论，尤其撤回“实体按位零泄漏”和首轮启发式表。** 复核对象为本地 RTX 4090 归档与本轮取证时的实现。下文 L 指 `results/crme_v3/EXPERIMENT_SUMMARY.md` 行号。分数均为百分数，差值用百分点，种子顺序为 42/43/44，标准差按总体计算。SS 为逐时滚动使用已揭晓真值，MS 为冻结至验证末刻，F 为同时间过滤，UA 为相对训练集任一端未见的查询。

| 项目 | 最终结论 | 对导师可说的范围 |
|---|---|---|
| Relation Prediction | **YELLOW** | 可报本仓库 forward、2R、Raw、average、SS 的复算结果及 both 对照。未发现同类目标泄漏。撤回三篇论文均 forward-only、完全同口径和确定超越 SOTA 的说法。 |
| Entity Prediction | **RED** | 已复现同刻真实端点集合进入候选画像及 logits。主表、MS、旧 probe 和相关消融暂停作为有效预测结果引用。 |
| 数字及摘要一致性 | **YELLOW** | 三种子汇总和新增 CRME 指标可复算。摘要原文仍含已证伪的因果与协议断言、文献错值、诊断范围和计时误差，不能原样签发。 |

**CLEAR_TO_SHUTDOWN: NO**。科学签核的阻塞项是实体流程需要修复、重训及重新评估。先保全云端独有 checkpoint、日志及对照产物，确认可恢复后再决定是否释放算力。当地两份下载归档逐项核对了 68 份关系及基线 JSON 与 27 份实体 JSON，均与解包结果一致，未覆盖 `query_dir_both` 或 `.pt`。`cloud_runs/rtx4090_2026-12-24/extracted/cloud_run.log` 末尾记载的独立约 626 MB checkpoint 包未在本地核实。此次审计未操作云机。

### 1. 实体反例与首轮纠错

`rme/causal_memory.py:278–285,297–306,354–368` 即使设置 `exclude_test_history=True` 也会把当前真值的两端写入 `queries_by_t`，按 `q_ents` 仅为当刻出现的实体生成 medium/slow 画像。历史权重可全部满足 `dt≥1`，但**哪些候选有画像**已暴露当前快照成员资格。`rme/model.py:590–613` 把空槽压为零，`scripts/run_entity_suite.py:557–600` 给全部实体打分，`scripts/run_entity_probe.py:508–520` 同样受影响。`scripts/run_entity_suite.py:1169–1186` 冻结历史仍保留该通道。关系任务中两端均为给定输入，见 `rme/model.py:1247–1248`。若另行允许整个双向批次的已知主语集合，应单独声明该额外信息，不能沿用严格历史预测口径。

固定 CPU 随机权重、seed 42、dim 192、eval，使用独立临时缓存。ICEWS14/YAGO 保留完整 train、valid 和首两个 test 快照。将当刻只出现一次的目标换成当刻未出现且有历史的实体，保持正向输入和另一条对照查询不变。首轮把原目标又复制到了 valid，保留了它在该时刻的成员资格，掩盖了问题。本轮不复制。下表的差异是过滤前 logits 最大绝对差，行号从 0 起。

| 数据与模式 | t / 行及变更 | 原查询 / 另一查询，同刻 | MS 下一刻 |
|---|---|---|---|
| ICEWS14 SS、MS | 334 / 18，(2843,35,585) 中 585→21 | 0.6491221 / 1.0896754 | 3.5762787e−7 |
| YAGO SS、MS | 183 / 0，(4048,1,4049) 中 4049→6224 | 1.0012391 / 0.32811803 | 0 |
| WIKI MS 子集 | 222 / 1，(1951,5,1952) 中 1952→1776，valid 220–221、test 222–223 | 0.25720382 / 0.29792637 | 0 |

同刻六组局部特征及 `ent_act[t]` 不变，两行候选画像及对应分数改变。关闭 `use_ent_long` 后同刻差值归零。ICEWS14 的 6,893 个历史实体仅 294 个当刻有交集，YAGO 为 10,230 中的 3,689。ICEWS14 的 MS 下一刻画像权重差 2.98e−8，符合延迟衰减的浮点舍入量级（`rme/causal_memory.py:308–320`）。随机权重反例足以证明依赖，无法估计训练后虚增多少分。26 份运行中 25 份启用受影响分支，仅 `no_ent_long` 避开此通道。−9.05 同时移除了合法历史信息，不能当成泄漏增益。L80–82、110 的因果结论撤回。

修复应让全体候选的画像存在性和数值仅依赖历史，采用全量计算或等价的按历史惰性查询。更新缓存版本并重建，重训受影响模型，复测 SS 与 MS。对原查询、无关查询和下一刻冻结查询做端到端扰动回归。重跑 `PYTHONPATH=. python scripts/test_rme.py` 得 `ALL 23 UNIT & REGRESSION TESTS PASSED!`，`PYTHONPATH=. python scripts/run_entity_suite.py --self_test` 得 `[PASS] CRME-Entity Suite self-test (multi-step strict isolation, dedup, sub-batching, all 7 modes)!`。后者在 `scripts/run_entity_suite.py:1007–1018,1026–1045` 未验证上述全候选分数不变性。

**首轮另两项更正。** ICEWS18 仅按训练两端统计的 valid/test 未见实体数为 910/1,140，首轮混入关系列。首轮启发式排名多加了 1。改从原始双向事实独立逐时先读后写，对 `(s,r′,e,u)` 累加 `(1+4·[r′=r]+2·[r′=inv(r)])·Σg^(t−u)`，`g∈{.85,.97,.995}`、`u<t`。全实体平均秩 `#greater+(#equal+1)/2`，F 仅去掉同刻其他真值。该独立基线说明历史信号很强，不能为受污染模型背书。

| 数据 | n | Raw MRR | F MRR | F H@1 / 3 / 10 |
|---|---:|---:|---:|---|
| ICEWS14 | 14742 | 38.272907 | 38.994320 | 29.358296 / 43.718627 / 58.350292 |
| YAGO | 40052 | 61.818022 | 83.963763 | 79.673924 / 86.847099 / 91.738240 |

### 2. 实体 27 份文件复算，仅作取证

逐份读 `extended/entity_suite/` 的 15 份 `*_inductive_s*.json`、5 份 `*_multistep_s42.json`、6 份 `icews14_abl_*.json`。与第 27 份 `entity_suite_summary.json` 的逐种子数组、均值、总体标准差、s42/MS 及消融副本一致。L88–92、102–108 的 CRME 指标按原精度均相符。26/26 的 `raw.n=filtered.n=2×test 行数`，`gamma_rec.absent_max=0.0`，非空 `Cold_Start.weights=[1,0,0]`，这些检查覆盖不了候选画像。

| 数据 | n | 参数 | best valid F MRR 三种子 | test F MRR 三种子 | test F MRR 均值 ± σ | F H@1/3/10 |
|---|---:|---:|---|---|---|---|
| ICEWS14 | 14742 | 1099972 | 54.225886/54.097772/54.386014 | 54.215884/53.853995/53.991610 | 54.020496 ± 0.149146 | 44.24/59.56/71.37 |
| ICEWS18 | 99090 | 1109956 | 38.324460/38.429186/38.537285 | 38.085532/38.174260/38.465291 | 38.241694 ± 0.162203 | 28.30/43.30/57.36 |
| GDELT | 610482 | 1103812 | 28.063989/28.002742/27.946645 | 27.810687/27.808806/27.737504 | 27.785666 ± 0.034064 | 18.81/30.84/45.42 |
| YAGO | 40052 | 1015492 | 86.755627/87.073982/86.961520 | 91.366553/91.646123/91.464728 | 91.492468 ± 0.115807 | 89.82/92.74/93.64 |
| WIKI | 126220 | 1020868 | 80.612457/80.549777/80.447179 | 81.513971/81.541628/81.291163 | 81.448921 ± 0.112121 | 78.76/83.58/84.52 |

| 数据 | SS Raw MRR ± σ | MS s42 F/Raw MRR | cutoff | SS UA n · F MRR ± σ | exact→union | SS 训练峰值 GiB |
|---|---|---|---:|---|---|---|
| ICEWS14 | 52.333039 ± 0.162981 | 46.081382/44.904909 | 333 | 832 · 18.566212 ± 0.315548 | 51.81→72.24 | 1.00–1.17 |
| ICEWS18 | 36.085398 ± 0.154775 | 28.851017/27.780354 | 269 | 3896 · 10.294180 ± 0.205217 | 48.06→66.22 | 3.58–4.05 |
| GDELT | 26.827624 ± 0.033146 | 19.549595/19.089426 | 2402 | 1526 · 19.715339 ± 0.229757 | 50.62→61.00 | 2.91–4.47 |
| YAGO | 65.727202 ± 0.028841 | 81.030399/60.114449 | 182 | 3218 · 70.943620 ± 0.094214 | 92.21→92.28 | 1.96–2.09 |
| WIKI | 54.401137 ± 0.106306 | 62.775242/41.440734 | 221 | 54158 · 67.415239 ± 0.254927 | 83.15→83.24 | 2.22–2.41 |

YAGO test 高于 valid 约 4.50–4.61 点，WIKI 高 0.84–0.99 点，单凭差距不能诊断泄漏。逐项实例化核对参数，15 个 SS 和 5 个无 ID 消融均无可学习的实体表，停用模块仍可保留参数。Hybrid 多出 `ent_emb.weight[7128,192]` 等。零学习型 ID 仍用实体索引、全局词表和滚动历史，不能据此断言严格归纳泛化。

| ICEWS14 s42 | 参数 | valid F | test F | ΔF | F H@1/3/10 | Raw | UA F |
|---|---:|---:|---:|---:|---|---:|---:|
| full_inductive | 1099972 | 54.225886 | 54.215884 | +0.000000 | 44.51/59.67/71.39 | 52.545863 | 18.979689 |
| hybrid_ent_emb | 2524900 | 54.068393 | 54.010421 | -0.205463 | 44.19/59.52/71.52 | 52.314293 | 18.237382 |
| no_2hop | 1099972 | 54.341567 | 54.237819 | +0.021935 | 44.63/59.70/71.42 | 52.547801 | 18.742639 |
| plain_sum | 1099972 | 54.185545 | 54.066050 | -0.149834 | 44.34/59.56/71.35 | 52.354246 | 18.169388 |
| no_recur | 1099972 | 52.853727 | 52.463394 | -1.752490 | 42.19/58.58/70.85 | 50.903791 | 18.841195 |
| no_pair_ctx | 1099972 | 47.332898 | 47.600374 | -6.615511 | 39.12/51.24/62.68 | 46.058950 | 13.837811 |
| no_ent_long | 1099972 | 46.795776 | 45.162043 | -9.053841 | 35.94/50.23/62.56 | 44.107845 | 14.383332 |

L94–96 的 `present_mean` 1.14–7.28 仅适用 SS s42，15 次 SS 为 1.078032–7.278094，含 5 次 MS 为 0.979174–7.278094。桥接权重 0.287/0.194/0.096/0.002/0.000 来自 SS s42 的 `Repeat+Pair`，无法据此推断全体自适应或“完全不饱和”。MS 文件没有独立峰值显存。L110 仅有 ICEWS14 单种子消融，不能外推 GDELT 或断言 ID 必然有害。

### 3. 关系方向、原文与数值

| 数据 | forward Raw MRR 三种子 | 均值 ± σ | Raw H@1/3/10 | F MRR 均值 | s42 MS / UA Raw MRR |
|---|---|---|---|---:|---|
| ICEWS14 | 54.842556/55.072641/54.775304 | 54.896833 ± 0.127311 | 40.17/63.14/84.73 | 56.839329 | 51.74 / 47.75 |
| ICEWS18 | 54.525548/54.633439/54.425097 | 54.528028 ± 0.085073 | 39.38/63.19/85.15 | 56.500185 | 51.51 / 51.58 |
| GDELT | 36.531293/36.627284/36.597219 | 36.585265 ± 0.040089 | 22.38/40.76/68.75 | 37.810034 | 29.95 / 38.82 |
| YAGO | 99.848175/99.853820/99.851871 | 99.851288 ± 0.002341 | 99.74/99.96/100.00 | 99.851288 | 99.53 / 98.14 |
| WIKI | 99.046826/98.989773/99.037272 | 99.024624 ± 0.024950 | 98.29/99.71/99.98 | 99.571496 | 97.21 / 98.59 |

| `extended/query_dir_both/*_both_s42.json` | 推算 n / 重复键数 | forward s42 Raw MRR/H@1 | both Raw MRR/H@1 | both F MRR/H@1 |
|---|---:|---|---|---|
| ICEWS14 | 14742 / 2414 | 54.842556/40.089542 | 43.884775/28.646046 | 49.550214/37.172705 |
| ICEWS18 | 99090 / 15802 | 54.525548/39.323848 | 44.079372/28.842467 | 48.767677/35.649410 |
| YAGO | 40052 / 4070 | 99.848175/99.730349 | 94.608802/89.333862 | 99.689698/99.495649 |

L60 数字相符。三份 both 的 `test` 未存 n，表中按测试行与实际扩展规则计算。YAGO 同种子 Raw H@1 是 **99.73→89.33**，99.74 为三种子均值。**99.69 是 F MRR，F H@1 是 99.50**。40,052 行中有 4,070 个冲突键各两行，31,912 行单例，无自环。在相同键必给相同分数的假设下，最优 H@1 为 `(31912+4070)/40052=89.838210%`，MRR 为 94.919105%。这约束名次，未要求概率五五分。both 的正反 H@1 分别约 98.6867/79.9810。`train.py:386–387,429–446,520,620,635` 同时改变训练与测试，`rme/evaluate.py:123–171`、`rme/dataset.py:1078–1101` 对逆向弱路径的处理可使实际特征不同。过滤回升支持歧义解释，无法排除其他变化。

- **HEDRA** 本地 PDF p.7 §4.5 Eq.(16) BCE 对 `N_r` 求和，p.9 Table 2 以 YAGO 仅 10 种关系解释省略 H@10，支持 R 类解释。p.14 Table 6 规模相符、C.1 为五次运行。候选类数不能独立证明测试查询如何扩展或使用 Raw。
- **RME** `CIKM2025.pdf` p.6 §3.7–3.8 Eq.(18–20) 为 `Q=(e_s,?,e_o,τ_q)`、`|R|`，p.8 Table 2 明示 raw。p.3 §3.1.1 加入逆四元组。p.7 YAGO R=10，p.8 H@10=0.999 且多个基线不足 1，与穷举恰好十类的常规排名不相容。其 GDELT 为 500 实体、20 关系，本仓库采用 GDELT_REGCN 重实现。
- **RE-GCN** `reference_papers/REGCN_SIGIR2021_2104.10353.pdf` p.3 Problem 2 写 `(s,?,o,t+1)`，同页还说明添加逆边。公开实现 [rrgcn.py](https://github.com/Lee-zix/RE-GCN/blob/master/src/rrgcn.py#L181-L221) 第 93、181–192、207–221 行使用 2R 并拼接逆测试三元组，[main.py](https://github.com/Lee-zix/RE-GCN/blob/master/src/main.py#L70-L73) 和 [utils.py](https://github.com/Lee-zix/RE-GCN/blob/master/rgcn/utils.py#L138-L157) 对扩展集合排名。故 L3、59 的“普遍仅正向”有直接反例。

固定原分数添加候选只能使名次不变或变差，重新训练后无此保证。ICEWS14/18 的 BCE+R 为 54.480827/54.504794，较 HEDRA 表值高 6.620827/7.734794 点，Softmax+R 为 54.892111/54.504859。`rme/model.py:1508–1590` 使用单行 one-hot 及辅助损失。以上仅控制部分变量，L21 差值可作描述性对照。

### 4. 摘要与图表的剩余更正

- L13–32、40–44 已列数值、51–57、60、62–63 的本地数值复算及 HEDRA pp.8–9 Tables 1–3、p.18 Table 11 抄录符合显示精度。L28–32 的 MS/UA 仅 s42。WIKI test 内保留 1,226 个重复行，99.395764% 为同键同分、按行加权条件下的上界。L41 漏列 ICEWS18 3–4 hop 0.569233（n=21,009），高于 2 hop 0.563866，YAGO 无该档。L54 `no_ht_conf` 高 0.0425 点只是一种子。Few-shot 的配对增益为 12.859863±1.469885、7.946127±1.110002，子集 n 分别为 747/2595/1466 与 4849/11214/4958，未证与 HEDRA 同抽样。
- L69–76 与 HEDRA pp.16–17 Tables 8–9 核对，L72 用未舍入数 `1226.63/28.2932248=43.3542`，一位应为 **43.4×**，摘要 43.3×。提取加推理约 5.541746 s，一位应为 **5.5 s**，摘要 5.6 s。其余表列计时按显示精度相符。HEDRA 训练时间和 CRME `total_with_extract` 边界不同，GPU 亦不同。五组实际 wall 秒数依表序为 32.3986/129.8104/508.4029/48.3977/143.5766。L4 应区分批次日期与各作业实际完成时刻。
- `figures/fig8_entity_prediction_unified.png` 存在，临时重绘逐字节一致，4584×1590、418849 字节，SHA-256 为 `39ec5a673374d3b9f65242939aa4f9a2ba20207926a97e89f025fd9cc6300478`。CRME 柱与汇总一致。`scripts/plot_entity_figure.py:53–63` 的外部基线是硬编码，图与正文不全一致。
- [QTI-MoE 原文](https://aclanthology.org/2026.emnlp-main.1274.pdf) p.5 Table 1、§4.2 和 p.6 Table 2 报时间过滤，ICEWS14 51.53，ICEWS18 **38.45**、H@1 27.07，L89 的 39.20 位于 ANRE 的 H@3 列。SRM-LLM 37.23 可由该表旁证。GDELT **27.53** 高于图示最强先前值 24.48，表面差值仅 +0.26 点。其快照 2,975 与本地 2,751 有差异，尚不能确认逐样本等价。DSEE-MDiff 37.73/24.48 缺独立原文核验。
- 本地 TiPNN p.15 Table 3 给出 YAGO **92.06**、H@10 93.58（L91 为 92.54），DaeMon YAGO 91.59、WIKI **82.38**（L92 为 83.48）。LogCL p.8 支持 48.87/35.67/23.75，未支持 WIKI 82.93。MS3M p.9 Table 2 的 0.478 是粗精度，p.10 Table 4 为 0.4776±0.0019，精确转写为 **47.76±0.19**。另报 ICEWS18 35.74、GDELT 24.33、WIKI 84.25、YAGO 89.80。TiRGN p.5 表值相符。以上文献数字仅供校对，实体修复前暂停全部胜负判断。

## 三轮终审签核附录 (Round-3 Final Sign-Off Addendum)

### 最终 Verdict

- **Relation Prediction：GREEN。** 本轮未发现新的因果泄漏、排名实现错误或结果文件异常。上一轮已经核实的 `query_dir=forward` 主结果、`query_dir=both` 控制、BCE+R/Softmax+R 对照以及 HEDRA/RME/RE-GCN 协议证据仍成立。需要口头说明的是，RE-GCN 官方实现存在 2R/逆查询扩展，因此不能把“所有文献都只做 forward”表述成普遍事实；当前摘要已采用更谨慎的 HEDRA-aligned/forward 主协议措辞。
- **Entity Prediction v2：GREEN。** `extract_all_entity_causal_profiles` 在每个时间戳先固化版本再摄入该时刻边，`VersionedAllEntityProfileEncoder` 仅读取历史版本；`scripts/run_entity_probe.py` 复用同一实现。真实 ICEWS14/YAGO/WIKI 目标扰动在 SS、MS 下均得到严格 `0.0` logits 差异，旧 v1 同时刻 target-set leak 已被修复并从 `results/` 清除。
- **Numbers & `EXPERIMENT_SUMMARY.md` Consistency：YELLOW（仅文档计时口径微瑕疵）。** 所有复算的关系/实体主指标、诊断、MS、UA、消融、query_dir_both、few-shot、图 8 与磁盘 JSON 对齐到显示精度，未发现 >=0.01% 的数值误差。唯一残留问题是 Section 4 表头仍写 ``total_with_extract`（实际 wall）`，但该字段与真实 `wall_sec` 并不相同，例如 ICEWS14 为 `28.2932248s` vs `32.3985739s`；`43.4×` 使用前者计算，因此数字本身正确，列名“实际 wall”不准确。
- **CLEAR_TO_SHUTDOWN: YES。** 本轮所需 v2 结果已本地落盘并与 `crme_entity_suite_v2_leakfree.tar.gz` 中 27 个 JSON 逐字节一致，不需要继续占用 RTX 4090 做额外实验。若未来需要保留训练权重用于逐 checkpoint 复现，应在关机前另行确认云端是否存在未同步的 v2 entity checkpoint；这不是当前结果签核或继续实验的 blocker。

### 真实数据扰动复核

条件：seed 42，dim 192，`eval()`，`use_ent_long=True`，无 valid duplication；Frozen Multi-Step 使用冻结历史。

| 数据集 | 目标扰动 | SS 原查询 max abs diff | SS 无关查询 max abs diff | MS 同刻原/无关 max abs diff | MS 下一时刻 max abs diff |
|---|---|---:|---:|---:|---:|
| ICEWS14 | `t=334`, row 18, `585→21` | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 |
| YAGO | `t=183`, row 0, `4049→6224` | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 |
| WIKI subset | `t=222`, row 1, `1952→1776` | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 |

三组实验中 `ver_id[t]` 与 `ent_act[t]` 也逐位一致。自测结果为：`scripts/run_entity_suite.py --self_test` 通过全部 7 modes，并包含 all-candidate target-mutation invariance SS+MS；`scripts/run_entity_probe.py --self_test` 通过；`scripts/test_rme.py` 返回 `ALL 23 UNIT & REGRESSION TESTS PASSED!`。

### 27-file v2 与归档复算

- `results/crme_v3/extended/entity_suite/` 共 27 个 JSON，全部携带 `profile_version = all_entity_versioned_v2_leakfree`，并与 `cloud_runs/rtx4090_2026-12-24/crme_entity_suite_v2_leakfree.tar.gz` 中对应成员逐字节一致。归档 SHA-256 为 `b8e498789beb676cc4a4ebf5e0ea1595da1ae69d441084659f3d048261981ffa`。
- 26/26 run JSON 均满足 `gamma_rec.absent_max == 0.0`；所有非空 `Cold_Start.weights == [1.0, 0.0, 0.0]`；`raw.n == filtered.n == 2 * len(test)`；`no_ent_long` Filtered MRR 为 `45.1620429754%`。
- 5-benchmark 3-seed Filtered MRR 均值±总体标准差：ICEWS14 `45.982771±0.016305`，ICEWS18 `34.588439±0.101706`，GDELT `25.866935±0.062016`，YAGO `91.422931±0.039056`，WIKI `80.552814±0.171929`。
- Frozen MS Filtered/Raw MRR：ICEWS14 `38.098016/37.430418`，ICEWS18 `27.682683/26.478845`，GDELT `19.968015/19.515477`，YAGO `81.190467/59.949768`，WIKI `60.372460/40.637106`。
- Unseen-Any Filtered MRR 均值±总体标准差：ICEWS14 `14.4201±0.1629`，ICEWS18 `8.5906±0.1420`，GDELT `15.0347±0.3913`，YAGO `69.8361±0.0359`，WIKI `65.8919±0.3500`。
- `fig8_entity_prediction_unified.png` 已由当前 `scripts/plot_entity_figure.py` 与 `entity_suite_summary.json` 在临时目录重绘，并与磁盘 PNG 逐字节一致。该次复核文件大小 `425,839` bytes，SHA-256 `6fe7f81caefe71103fe0166d7f98d443c4f3d5bbb82b9fdf914b8b25fd7479ae`。
- `results/` 下未检出旧 profile-version 的实体 JSON，也未发现残留 v1 entity/inductive/multistep 结果文件。

### 仍应向导师口头说明的科学 caveats

1. Entity v2 的“pure inductive”含义是**无可学习 entity-ID embedding/table**，模型仍使用实体索引作为查询/历史键、固定全局词表和滚动历史；不要把它扩张成“完全不接触实体身份信息”。
2. SS 使用严格过去历史，但属于 rolling/single-step ground-truth history；Frozen Multi-Step 是更严格、没有测试期 GT history 更新的补充结果，两者应同时报告。
3. Few-shot relation 的随机 20% 稀疏关系子集已按本仓库三 seed 复算，但尚未证明与 HEDRA 使用的是同一组具体 sampled relations，因此应称描述性对照。
4. Section 4 的 `total_with_extract` 与真实进程 `wall_sec` 是两个不同口径。ICEWS14 的 `43.4×` 和冷启动 `5.5s` 数字可保留，但不应把 `28.3s` 称为“actual wall”；真实 wall 为 `32.4s`。其余真实 wall 依次为 ICEWS18 `129.8104s`、GDELT `508.4029s`、YAGO `48.3977s`、WIKI `143.5766s`。

综合签核：**关系预测 GREEN；实体预测 v2 GREEN；数值/摘要一致性因一个计时列名口径问题保留 YELLOW；CLEAR_TO_SHUTDOWN: YES。**
