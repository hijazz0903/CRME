# CRME 全仓代码审计报告

审计日期为 2026-12-23。范围包括核心包、训练入口、根目录依赖和说明、`scripts/*.py`、实验汇总及本地数据布局。工作树在审计开始前已有已修改文件和未跟踪文件，审计过程没有改动已有源码、脚本、数据、检查点或结果。仅新增本报告文件。

## 1. 执行摘要与云 GPU 租用结论

**结论为暂缓启动完整云端论文复跑，先处理 P1 并完成一次干净环境预检。**综合准备度为 **58/100**。核心因果抽取、路径缓存校验、排名实现和模型梯度测试覆盖较好，现有回归测试全部通过。当前主要风险集中在从空白工作区启动的实验编排、训练中断恢复、CUDA 同种子确定性、数据/环境准备说明以及 Linux 论文图输出路径。

严重度计数为 **P0 0 项、P1 6 项、P2 10 项、P3 3 项**。

租用前优先事项如下。

1. 不能把 `scripts/run_fixed_crme_suite.py` 当作空白机器上的完整复现入口。它漏掉 ICEWS14 的常规训练分支，并读取本轮不会生成的旧结果文件。
2. `train.py` 只在训练全部结束后保存最佳模型权重，未保存优化器和随机数状态，也没有恢复参数。云实例被中断后无法从 epoch 继续。
3. CUDA 训练只设置种子，没有打开确定性模式。CRME 的 CUDA `scatter_add_` 以及 RE-GCN baseline 的 `index_add_` 可能存在原子加法顺序差异。
4. 论文图脚本含 Windows 绝对路径。核心训练代码的 `DATASET_DIRS` 大小写与本地目录相符，但 `.gitignore` 排除了全部 `data/`，README 没有给出完整数据准备/校验清单。
5. 依赖只写最低版本且没有 Python/CUDA 环境锁。`render_crme_architecture.py` 和 `render_crme_motivation.py` 导入了未列入 `requirements.txt` 的 `pymupdf`。

## 2. 按严重度列出的发现

### P0 Critical

无。没有发现能证明主五个基准的默认训练路径必然使用测试标签或同时间戳目标事实的 P0 级漏洞。主数据集边界、路径窗口和因果记忆的 READ-BEFORE-WRITE 顺序在当前代码与本地数据上相符。

### P1 High / Pre-Rental Must-Fix

#### P1-1 完整实验 runner 无法在干净工作区完成全套复跑

**位置** `scripts/run_fixed_crme_suite.py:314-340`、`scripts/run_fixed_crme_suite.py:347-368`、`scripts/run_fixed_crme_suite.py:475-476`、`scripts/run_fixed_crme_suite.py:520-535`

**证据与复现推理** Phase 1 的 `ds_recipes` 只有 YAGO、WIKI、ICEWS18、GDELT，ICEWS14 仅在 `trial_final_s42` 与 checkpoint 已存在时走复制分支。该分支只检查 seed 42 的两个文件，却无条件复制 seed 43 和 44 的文件。没有这些试验文件时，ICEWS14 不会被训练，Phase 2 随即读取它的 JSON 和 checkpoint。即使绕过该处，Phase 3 还会读取预先存在的 `loss_cand_ablation_summary.json`，Phase 4 会读取预先存在的 `fewshot_summary.json`。这些输入不由本 runner 从干净状态生成。

**影响** 云端从新 checkout 启动会在阶段 2 或更早失败，或依赖未校验的旧产物。该脚本还会在 Phase 3 重训并覆盖多个结果文件，末尾删除 trial 中间文件，失败恢复困难。

**数值影响** Metrics-Neutral。只要补齐的命令沿用当前 recipe，编排改动不改变算法。

**建议修复** 先做完整依赖预检并列出缺失文件。增加 ICEWS14 的正常 seed 42/43/44 训练 recipe。复用产物前验证全部文件、数据指纹、配置和 checkpoint 对应关系。把已有 few-shot 与 loss baseline 作为可重建输入，或明确列为 runner 的必需输入。输出使用临时目录和原子晋升，避免覆盖已完成结果，并保留恢复所需中间文件。

#### P1-2 训练没有 epoch 级可恢复 checkpoint

**位置** `train.py:234-240`、`train.py:361-365`、`train.py:382-386`、`train.py:503-505`

**证据与复现推理** 训练循环在内存保存 `best_state`，训练结束才写 `save_ckpt`。保存内容只有模型 `state_dict`，没有 optimizer、当前 epoch、最佳分数/耐心计数、NumPy/Python/Torch CPU/CUDA RNG 状态，也没有 `--resume`。主 runner 通过 `subprocess.run` 顺序启动长实验，任一进程或实例中断都会从头训练该实验。

**影响** 云 GPU 计费期间中断可能丢失数小时计算，且重启后无法精确续跑。当前最小数据集成本较低，但 ICEWS18、GDELT 和全消融组合的风险明显。

**数值影响** Metrics-Neutral，前提是 checkpoint 恢复完整优化器和全部 RNG 状态，并在相同软件/硬件环境继续。

**建议修复** 定期保存可原子恢复的 epoch checkpoint，包含模型、optimizer、scheduler（若增加）、epoch、早停状态、配置/数据/cache 指纹和 RNG 状态。使用 SIGTERM 处理器在实例关闭信号下尽量落盘。保留当前“仅最佳权重”文件作为推理 artifact。

#### P1-3 Linux 上论文图生成路径不可移植

**位置** `scripts/generate_paper_diagrams.py:24-25`、`scripts/generate_paper_diagrams.py:375`、`scripts/plot_hedra_comparison_figures.py:44`、`scripts/regenerate_all_paper_figures.py:36-37`

**证据与复现推理** 三个绘图脚本把 `OUT_DIR` 或输入 JSON 写死为 `C:\Data\Gemini\RME\...`。Linux 会把反斜杠和盘符当普通字符，不能访问仓库内目标 JSON，输出也不会落到预期 `results/crme_v3/figures`。

**影响** 训练可完成，但全套论文图复现不完整，可能在相对路径加载前因绝对路径输入缺失而退出。当前图字体用 `DejaVu Sans`，未发现 Windows 字体目录硬编码。

**数值影响** Metrics-Neutral。

**建议修复** 统一用 `Path(__file__).resolve().parents[1]` 定位仓库根目录，输出和输入路径均基于根目录构造，并允许 `--output-dir` 覆盖。Linux 临时目录执行一次全部图脚本验证。

#### P1-4 新机器缺少完整数据获取、校验和环境安装路径

**位置** `.gitignore:10`、`rme/dataset.py:15-23`、`README.md:67-83`、`scripts/prepare_and_check_data.py:29-37`、`scripts/prepare_and_check_data.py:53-79`

**证据与复现推理** `data/` 被忽略，不会随常规仓库 clone 提供。README 仅列出运行命令，没有五个主数据集的下载来源、版本、校验和、预期目录/文件及 stat 格式。`prepare_and_check_data.py` 假设原始 GDELT 文件已经位于 `data/GDELT/raw_*.txt`，然后会覆盖 `data/GDELT/{train,valid,test}.txt` 和 `stat.txt`。主 `GDELT` 别名实际读 `data/GDELT_REGCN`，所以该脚本准备的是可选 `GDELT_500` 数据，不是主 GDELT。

**影响** 在 Linux GPU 主机上，代码安装成功仍可能因缺数据或准备错目录而无法复跑。缺少数据清单也难以确认复跑使用了相同 corpus。

**数值影响** Metrics-Affecting。任何不同数据版本、排序或预处理边界都可改变缓存和最终指标。

**建议修复** 增加只读数据预检命令，核对所有目录大小写、必需文件、stat、实体/关系/timestamp 范围和 split hash。提供独立数据准备说明或脚本，避免默默覆盖现有数据。记录 Python、PyTorch/CUDA build、NumPy 和 matplotlib 的可复现版本。

#### P1-5 设定随机种子不等于 CUDA 确定性

**位置** `train.py:26-32`、`rme/model.py:688-703`、`scripts/run_icews18_suite.py:364-377`

**证据与复现推理** `set_seed` 设置 Python、NumPy、Torch 和 CUDA seeds，但没有设 `torch.use_deterministic_algorithms`、cuDNN deterministic/baseline、TF32 策略或记录设备/驱动元数据。`CausalPairHistoryEncoder` 对同一关系槽执行 CUDA `scatter_add_`。本地 RE-GCN baseline 使用 CUDA `index_add_`。这些累加可能以不同原子顺序执行。

**影响** 同一 seed 在不同 CUDA/PyTorch/硬件环境上可能有轻微数值差异，继而改变 early stopping 或指标。三 seed 的标准差不能证明相同 seed 在重复运行时确定。

**数值影响** Metrics-Affecting，预期差异可能很小，但训练更新和最终指标不保证完全一致。

**建议修复** 为“严格确定性”实验实现并测试确定性聚合路径，记录软件栈和 GPU 信息，或明确将跨硬件复跑定义为容差复现并提供同一 GPU/软件环境下的同 seed 重复试验。不要仅凭 seed 字段宣称逐位确定。

#### P1-6 依赖和启动环境没有锁定，云端安装结果不稳定

**位置** `requirements.txt:1-3`、`README.md:67-83`、`scripts/render_crme_architecture.py:6`、`scripts/render_crme_motivation.py:6`

**证据与复现推理** 依赖仅有 `torch>=2.0.0`、`numpy>=1.24.0`、`matplotlib>=3.7.0`，没有 Python 版本、精确版本或 CUDA wheel/index 说明。两支渲染脚本直接 `import pymupdf`，但它不在依赖文件。

**影响** 新机器可能解析到不同 PyTorch/CUDA 组合，或在图脚本处因缺 PyMuPDF 退出。当前审计环境已安装 PyMuPDF 1.28.2，因此此缺项未在当前环境触发。

**数值影响** Metrics-Affecting。PyTorch/CUDA 版本可能影响 kernel 数值、性能和确定性。

**建议修复** 增加带 Python/CUDA 目标说明的 lock/环境文件，列出可选绘图依赖。安装后运行版本自检和 CUDA smoke test。`requirements.txt` 若继续保留宽松范围，应配套锁文件作为复现实验入口。

### P2 Medium / Quality & Maintainability

#### P2-1 可选 GDELT_500 在重叠边界时间存在跨 split 同时刻真关系未进入训练负采样过滤

**位置** `rme/dataset.py:298-305`、`rme/dataset.py:387-392`、`scripts/prepare_and_check_data.py:53-62`

**证据与复现推理** 本地 `GDELT_500` 的 train/valid 在 timestamp 301 共用 722 个 `(s,o,t)`，valid/test 在 timestamp 333 共用 425 个。逐对核查显示这些共享 pair-time 中关系集合并不总相同，例如 `(10,20,301)` 的 train 关系为 2、valid 关系为 1。`true_by_pair` 只从当前 split 的 `q_list` 建立，因此 timestamp 301 的 train query 不知道同一 pair-time 的 valid 关系。采样的历史关系如果碰巧是该 valid 真关系，会被作为负例。

**影响** 只影响可选 `GDELT_500`，主 `GDELT` 映射到时间严格分离的 `GDELT_REGCN`，当前主五基准不受此边界问题影响。

**数值影响** Metrics-Affecting。

**建议修复** 对该数据明确采用按完整 snapshot 划分，或在训练负采样真值过滤中加入同时间戳所有 split 的 augmented true relation 集合。若保留时间重叠，应在数据协议中明确并增加对应回归测试。

#### P2-2 BCE 消融的 confidence pseudo-label 只比较正类项，不等于完整独立 Bernoulli log-likelihood

**位置** `rme/model.py:1387-1401`、`rme/model.py:1535-1538`

**证据与复现推理** `loss_type='bce'` 时，`compute_confidence_loss` 用 `logsigmoid(logit_target)` 计算 base/path 分数差；主 BCE 目标则对所有候选关系求和。负类项 `logsigmoid(-logit_r)` 没进入 counterfactual 伪标签。代码注释将该量描述为与实际损失对齐的 likelihood gain，因此两者定义不完全一致。

**影响** 默认 softmax 主实验不受影响。BCE/R 或 BCE/2R 消融中的 Stage-1 confidence 监督可能与主预测目标产生不同解释。

**数值影响** Metrics-Affecting，仅限启用 BCE 且启用 confidence supervision 的配置。

**建议修复** 由实验定义决定。若目标是完整 BCE 对数似然增益，伪标签应比较目标正类和全部负类项。若目标刻意只表示真关系正类支持，则保留计算并将文档/图注改为“正类 logit 支持差”，避免称作完整 BCE likelihood。

#### P2-3 README 的指标和测试数量落后于当前结果

**位置** `README.md:60`、`README.md:96`、`README.md:101`、`README.md:105`、`README.md:109`

**证据与复现推理** README 报告 13 个测试套件，但当前 `scripts/test_rme.py` 实际有 17 个测试函数并全部通过。README 的 seed-42 CRME v3 表中 ICEWS14/YAGO/WIKI/GDELT MRR 分别为 0.5487/0.9984/0.9905/0.3644，而当前同名 `results/crme_v3/crme_v3_*.json` 分别为 0.54996/0.99852/0.99029/0.36590。`results/crme_v3/EXPERIMENT_SUMMARY.md` 的 3-seed均值与当前三个 seed JSON 在舍入范围内一致，故主要漂移在 README 单 seed 表。

**影响** 读者可能无法判断究竟哪个结果文件代表当前定稿。当前脚本配方与主结果 JSON 的关键配置相符，例如 forward query、single-step、softmax、2R 和各数据集 cap。

**数值影响** Metrics-Neutral，修订说明不会改变结果。

**建议修复** 从当前 JSON 自动生成 README 指标表和测试数量，注明 JSON 文件、commit/数据指纹和统计口径。不要手动维护两份指标。

#### P2-4 缓存指纹没有自动包含提取算法源码版本

**位置** `rme/dataset.py:12`、`rme/dataset.py:625-644`、`rme/causal_memory.py:9`、`rme/causal_memory.py:12-28`

**证据与复现推理** 两类缓存都纳入数据 split 内容、参数和手动 `CACHE_VERSION`，整体 SHA-256 与 atomic save 做得扎实。但缓存文件没有源码 hash。提取算法修 bug 而忘记提升 `CACHE_VERSION` / `CAUSAL_CACHE_VERSION` 时，旧缓存仍会通过 fingerprint 验证。

**影响** 复用长期 cache 的机器可能安静地加载由旧算法生成的路径或因果特征。

**数值影响** Metrics-Affecting。

**建议修复** 规定每次改变缓存输出语义必须 bump 版本，并把规则写进测试。更稳妥的方式是在 cache metadata 纳入明确的 extractor schema/commit identifier。保留数据和参数的完整哈希。

#### P2-5 GPU 每批有 CPU-GPU 同步点与同步式数据搬运

**位置** `rme/model.py:477-517`、`train.py:248-262`、`rme/evaluate.py:98-121`

**证据与复现推理** `_pool_slots` 用 `int(lens.sum().item())` 读取 GPU 标量到 CPU，这会同步 CUDA stream。CRME v3 一次前向可能对 shared head/tail 和 entity profile 多次调用该函数。训练每批通过 NumPy 高级索引复制再 `.to(device)`，没有 pinned memory 或 `non_blocking=True`。目前 GPU 计算前后夹着 CPU 工作，快卡更可能受 Python/同步限制。

**影响** 4090/A100/H100 的利用率和每美元吞吐可能偏低，尤其 ICEWS18/GDELT 多批训练与每 epoch 验证。

**数值影响** Metrics-Neutral，前提是仅改传输/表示实现并做等价性测试。

**建议修复** 先用 profiler 对 `pool_slots`、batch 转换、前向、验证排名逐段计时。尝试在 CPU 端预计算 bag 长度/偏移并批量传输，或用可变长度段聚合替代 `.item()`。再测试 pinned host buffers 与非阻塞 copy。不要未经验证把 AMP/TF32 作为精确等价优化。

#### P2-6 GDELT 路径抽取和缓存会造成明显 CPU 内存峰值

**位置** `rme/dataset.py:284-290`、`rme/dataset.py:936-940`、`rme/dataset.py:958-995`、`rme/dataset.py:1023-1029`

**证据与复现推理** GDELT 训练 split 有 1,734,399 条事实。按默认 CRME v3 `M+W=10`、路径长度 4 和 5 个负例，仅训练 split 的 `path_rels/path_dts/path_lens/path_reached/neg_fwd/neg_inv` 固定数组约 265 MiB。函数先分配目标 split 全量输出，`list(ex.map(...))` 又保留各 worker 输出，再将 worker 数组复制进目标数组。causal memory 还会保留 split 级 pair relation/features/summary 数组。`np.savez` 是未压缩存储。

**影响** CPU RAM、进程间 pickle/复制及磁盘占用可能成为云端瓶颈，低内存实例可能 OOM。实际峰值取决于 worker 分桶和平台 multiprocessing 行为，本次没有把完整 GDELT cache 重算一遍。

**数值影响** Metrics-Neutral。

**建议修复** 在目标 Linux 主机先用 RSS/磁盘监控跑单数据集 cache-only 与冷 cache。将 worker 结果分批回收并写入预分配数组，避免 `outputs` 长期保留。评估 memmap、共享内存或按 split 独立 cache。先按数据实际测量再选压缩，压缩可能增加 CPU 成本。

#### P2-7 GDELT 准备脚本不是主五数据集的一站式准备器，并会覆盖可选数据文件

**位置** `scripts/prepare_and_check_data.py:29-37`、`scripts/prepare_and_check_data.py:53-79`、`scripts/prepare_and_check_data.py:81-84`

**证据与复现推理** 主函数只检查 ICEWS14、YAGO、WIKI，然后强制读取 GDELT raw 文件并重新写 `data/GDELT/`。它没有检查 ICEWS18 和 `GDELT_REGCN`，也没有判断目标文件是否存在/与已有文件 hash 是否一致。它是 GDELT_500 的重建脚本，不能代表主实验数据预检。

**影响** 误把该脚本当全数据准备入口会遇到缺失原始文件或覆盖本地 GDELT_500 split。

**数值影响** Metrics-Affecting，若重写的数据边界或原始来源变化。

**建议修复** 将只读验证与数据生成拆开。重建前打印目标、输入 hash 和 split 参数，要求显式指定输出路径。另建五主数据集完整预检清单。

#### P2-8 可选 bridge 扩展没有贯穿全部 checkpoint 评估脚本

**位置** `scripts/run_fixed_crme_suite.py:112-125`、`scripts/run_fixed_crme_suite.py:169-173`、`scripts/analyze_crme_v3.py:86-105`

**证据与复现推理** `run_fixed_crme_suite.py` 可按 JSON 配置构造 `v3_use_bridge=True` 模型，但验证循环只送 `pair_rels/pair_feats/pair_summary`，未送 `bridge_*`。`analyze_crme_v3.py` 的 causal cache 读取和模型构造也未读取 `v3_use_bridge`。当前主结果使用默认 `v3_use_bridge=False`，因此不会破坏已审计的主结果。

**影响** 如果启用 bridge 训练后用这些脚本复核，会用缺失 bridge 的零输入，指标断言失败或诊断与 checkpoint 不一致。

**数值影响** Metrics-Affecting，仅限 bridge 配置下的分析/复评。

**建议修复** 从 JSON config 读取 `v3_use_bridge`、`v3_max_bridges`、`adaptive_gammas` 和 cutoff 参数，加载 bridge cache 数组并向正/逆向模型调用传入对应 tensors。增加 bridge checkpoint round-trip 与指标一致测试。

#### P2-9 Linux 运行依赖当前工作目录

**位置** `rme/dataset.py:15-23`、`train.py:93-94`、`scripts/run_crme_v3.py:9-13`、`scripts/run_fixed_crme_suite.py:31-33`

**证据与复现推理** 数据、cache、results 和子进程训练入口大都相对当前目录。`subprocess.run` 未传 `cwd`，runner 默认调用相对路径 `train.py`。从仓库根目录按 README 命令运行是可行的，换工作目录或由调度器用绝对 script path 启动则容易找不到数据或入口。

**影响** Linux job scheduler、notebook 或容器 ENTRYPOINT 的启动方式不统一时可能启动失败，或把 cache/results 写到意外目录。

**数值影响** Metrics-Neutral。

**建议修复** 所有脚本基于 `__file__` 解析 repo root，显式设置 subprocess `cwd`，增加 CLI `--data-root/--cache-dir/--output-dir` 参数。README 明确推荐从根目录执行。

#### P2-10 当前回归测试不是 Linux BF16/多进程部署验证

**位置** `scripts/test_rme.py:491-567`、`scripts/test_rme.py:963-1001`、`rme/model.py:8-12`

**证据与复现推理** 17 项测试覆盖因果性、cache、逆向、BCE/R-way、FP16、梯度和 cold query。测试使用 `torch.cuda.is_available()`，本次 Windows 环境有 CUDA，因此测试包含 CUDA 路径。但没有 BF16 autocast 训练/评估测试，也没有在目标 Linux + CUDA 镜像上运行全 suite。当前 `_mask_neg_value` 为 BF16 选用 `-1e9`，代码注释支持 BF16，测试仍不足以证明端到端混合精度边缘稳定。

**影响** 现有 PASS 不能替代云端 Linux multiprocessing/driver 和 BF16 冒烟验证。

**数值影响** Metrics-Neutral，增加测试本身不改算法；若据测试采用 AMP 则属于 Metrics-Affecting。

**建议修复** 在真正的目标 Linux 镜像运行测试和一个 tiny one-epoch train/eval。若计划启用 BF16/FP16，加覆盖空路径、零历史、单样本和完整反传的测试，并单独报告其结果与 FP32 的差异。

### P3 Low / Nice-to-Have

#### P3-1 保留的旧辅助函数与多套 runner 增加维护分叉

**位置** `rme/dataset.py:524-556`、`scripts/run_crme_v2.py:1-90`、`scripts/run_crme_v3.py:1-89`、`scripts/run_fixed_crme_suite.py:1-13`

`_compute_r7_per_query_caps` 标注为 legacy，但当前抽取走 `_enforce_r7_budget`。另外 `retrain_clean_crme.py`、v2/v3 runner、fixed suite 和 ICEWS18 suite 都含独立命令配方。建议后续集中配方定义并加配置 schema 校验，旧入口明确标为历史用法。移除 helper 前先搜索外部调用。

**数值影响** Metrics-Neutral，前提是只清理未调用代码并保留 recipe。

#### P3-2 `output/` 中有 43 个一次性 figure/PPT 工具脚本

**位置** `output/crme_main_figure*/source/**/*.py`、`output/image-ppt/image_ppt_1/*.py`

递归静态检查发现 43 个 `output/` Python 工具/迭代脚本，不属于 `rme` 或训练 runner。它们全部可被 Python parser 编译，但没有被当前 `requirements.txt` 或测试套件验证，也未作为正式复现实验入口。建议在仓库文档中标成制作 artifact，或移到独立归档目录，避免云端训练环境误扫/误执行。

**数值影响** Metrics-Neutral。

#### P3-3 依赖为宽松范围，缺少发布式环境锁

此项与 P1-6 的运行风险相关，但可在紧急复跑后补齐更细的容器镜像 digest、Linux 驱动范围和图形库清单。模型核心代码使用常见 Python 标准库与 Torch/NumPy，未发现额外隐式训练包。

**数值影响** Metrics-Neutral，若只是补充环境文件；换版本后复跑指标可能有小差异。

## 3. 云 GPU 性能与成本优化排序

1. **先消除 CPU-GPU 同步点。** `SharedPathEncoder._pool_slots` 中 `.item()` 是每次调用的 stream sync。通过 profiler 量化前向占比后，尝试预先形成 bag offsets 或以无 host readback 的段聚合实现替换，保持 FP32 等价对照。
2. **减少 batch 数据搬运。** 训练与评估每个 batch 都从 NumPy 高级索引构建新数组并同步 `.to(device)`。可按测试结果使用 pinned host buffers、预分配 CPU batch tensor 和 `non_blocking=True`。不要假设 `num_workers` 是 DataLoader worker，它只控制路径提取的 `ProcessPoolExecutor`。
3. **预处理 CPU 与 RAM 预算。** GDELT 的 Python walk、按 timestamp 构图、causal pair 字典扫描可能比更快 GPU 更难加速。冷 cache 和 warm cache 应分别计时。先让 CPU cache extraction 在 GPU 租用前完成并上传经过 fingerprint 校验的 cache，可节省 GPU 空闲等待时间。检查 Linux worker 的 RSS、pickle 和可用磁盘。
4. **控制验证频率需视作协议变更。** 每 epoch 完整验证用于 early stopping，减少 `eval_every` 会改变选中 epoch/模型，不能归为数值等价提速。若要减少成本，应报告新协议。
5. **AMP/TF32 与 `torch.compile` 属于需单独验证的优化。** 目前训练没有 autocast、GradScaler 或 compile。BF16 可能提高支持 GPU 的吞吐并减少显存，但 precision 和 kernel 路径会改变，必须与 FP32 对照报告。动态 `.item()` 和 Python 分支也会限制 compile 收益。
6. **缓存磁盘设计。** 当前用完整 SHA-256、原子 `os.replace` 和严格 schema validation，是可靠优点。`np.savez` 未压缩，速度较快但会写大文件。不要盲目换压缩格式，先测真实磁盘带宽与 CPU 代价。

恢复建议是持久卷保存 cache/checkpoint/results，按数据集与 seed 独立 job，训练阶段周期性原子 checkpoint，每个 job 写独立临时结果并成功后晋升。主 runner 应支持跳过已验证且 config/fingerprint 完全匹配的结果。

## 4. 脚本、依赖和数据布局清单

| 脚本 | 分类 | 审计状态 |
|---|---|---|
| `scripts/test_rme.py` | 活跃回归测试 | 本次 17/17 通过，见验证证据 |
| `scripts/run_fixed_crme_suite.py` | 当前完整套件候选 | 空白工作区阻塞，依赖旧产物并漏 ICEWS14 训练分支，见 P1-1 |
| `scripts/run_icews18_suite.py` | 活跃 ICEWS18 扩展套件 | seed 结果有存在性跳过，baseline 阶段会运行。依赖同目录 cache/JSON/ckpt |
| `scripts/run_fewshot_relations.py` | 活跃 few-shot | 训练前对 selected relation train 样本做 20% 留存，先 mask 再建路径/cache，逻辑无隐藏 dropped train edges；重跑没有逐 seed resume |
| `scripts/run_loss_cand_ablation.py` | 活跃 loss/candidate ablation | R/2R 和 softmax/BCE 路径存在；confidence BCE 定义差异见 P2-2 |
| `scripts/run_crme_v3.py` | 单 seed CRME v3 runner | 参数 recipe清楚但重复启动会覆盖结果，且 summary 阶段依赖既有 RME/v1/v2 文件 |
| `scripts/run_crme_v2.py` | 历史/比较 runner | 固定四数据集配方，输出固定文件名 |
| `scripts/retrain_clean_crme.py` | 基线与 CRME v1 重训 | 每次全部重跑并覆盖固定结果 |
| `scripts/run_ablations_icews14.py` | 传统 RME ablation | train outputs 固定，summary 另做 cache-version scope 检查 |
| `scripts/run_ablations_yago.py` | 传统 RME ablation | 会重训 YAGO 与 ICEWS14 anchors，结果文件名固定 |
| `scripts/run_wiki_param_study.py` | 历史超参实验 | 按文件存在跳过，文件存在不代表 recipe/config 一致 |
| `scripts/analyze_crme_confidence.py` | CRME v1 分析 | 只读 checkpoint/cache 与输出分析 |
| `scripts/analyze_crme_v2.py` | CRME v2 分析 | 只读分析，依赖 v2 checkpoint 和结果 |
| `scripts/analyze_crme_v3.py` | CRME v3 分析 | 对当前无 bridge 主配置适用，bridge 扩展支持不完整 |
| `scripts/analyze_gates.py` | RME gate 分析 | 只读加载，支持旧 CSR checkpoint key 清理 |
| `scripts/diagnose_graph.py` | 图统计诊断 | 只读且抽样确定性，但使用简化邻接诊断而非训练路径器逐路径复现 |
| `scripts/extract_case_studies.py` | 案例分析 | 只读模型输入后写 case-study JSON；要求 ICEWS14 id map 与现存 artifacts |
| `scripts/prepare_and_check_data.py` | 数据检查/转换 | 不是主五数据集完整准备器，且会覆盖 GDELT_500 split，见 P2-7 |
| `scripts/generate_plots_and_summary.py` | 旧版论文图 | 使用 `results/figures` 与旧/历史 JSON scope |
| `scripts/generate_paper_diagrams.py` | 论文示意图 | Windows 绝对路径，Linux 失效 |
| `scripts/plot_hedra_comparison_figures.py` | 新版论文对比图 | Windows 输出路径，依赖多份 baseline/extended JSON |
| `scripts/regenerate_all_paper_figures.py` | 新版论文图刷新 | Windows 输出目录，并要求已有 baseline/summary JSON |
| `scripts/render_crme_architecture.py` | 独立架构渲染 | `pathlib` 相对 repo 输出，缺 PyMuPDF requirements entry |
| `scripts/render_crme_motivation.py` | 独立动机图渲染 | `pathlib` 相对 repo 输出，缺 PyMuPDF requirements entry |
| `rme/__init__.py` | 包入口 | 仅包标识，无副作用 |

**依赖盘点** 核心和正式脚本的第三方顶级依赖是 Torch、NumPy、Matplotlib。额外发现 PyMuPDF，缺少声明。当前机器实际为 Python 环境中的 PyTorch 2.14.0+cu126、CUDA runtime 12.6、CUDA 可用、NumPy 2.3.5、Matplotlib 3.11.2、PyMuPDF 1.28.2。Linux 云机未在本次直接验证。

**数据大小写/目录核对** 本地目录为 `ICEWS14`、`ICEWS18`、`GDELT_REGCN`、`GDELT`、`YAGO`、`WIKI`。`DATASET_DIRS` 对应大小写一致，`GDELT` 主别名映射 `GDELT_REGCN`，`GDELT_500` 映射 `GDELT`。主数据集文件名为小写 `train.txt/valid.txt/test.txt/stat.txt`，Linux 下大小写匹配。ICEWS14/18 存在 entity/relation id map，WIKI/YAGO/GDELT_REGCN 本次未见 id map，但核心 loader 不需要这些映射。

## 5. 优先行动清单

### 安全且不会改变科学结果的工程处理

1. 修复 `run_fixed_crme_suite.py` 的干净状态路径、ICEWS14 seed recipe 和外部 JSON 依赖。加入 preflight、配置指纹校验、隔离输出目录和重启跳过逻辑。
2. 给 `train.py` 增加 epoch 级完整 checkpoint/resume 与实例终止信号处理。
3. 将绝对 Windows 图路径改为 repo-root 相对路径，提供显式 output-dir。
4. 写出数据文件 manifest/hash、完整五数据集校验流程和 Linux 安装锁。把 PyMuPDF 声明为绘图依赖。
5. 先在 Linux CUDA 容器用现有 cache 做 one-epoch smoke test，再测冷 cache、峰值 RAM、磁盘和训练/验证计时。
6. 根据 profiler 优化 `.item()` 同步、host-to-device 传输和 worker 输出复制。逐项用数值等价测试验证。
7. 自动从 JSON 更新 README 的指标与测试数量，避免旧表继续漂移。

### 需要科学定义或用户确认后再改变

1. 是否将可选 GDELT_500 重切为整 timestamp 分区，或扩展跨 split 同时刻负采样过滤。
2. BCE counterfactual confidence 采用完整 Bernoulli log-likelihood，还是继续使用真关系正类支持差并调整论文表述。
3. 是否启用 BF16/TF32/compile，启用后须将指标与 FP32 protocol 分开报告。
4. 是否追求跨 CUDA 环境逐位确定性，或以同一软件栈/硬件下重复 seed 加指标容差作为复现定义。

## 6. 验证证据

### 已执行命令和结果

- `git status --short`：审计开始前已有 `rme/dataset.py`、`rme/causal_memory.py`、`rme/evaluate.py`、`rme/model.py`、`train.py`、`scripts/test_rme.py` 等修改，以及多份未跟踪结果/脚本。本审计未触碰这些既有变化。
- PowerShell 命令 `$env:PYTHONPATH='.'; python scripts/test_rme.py`：**ALL 17 UNIT & REGRESSION TESTS PASSED!** 包括 cache、因果隔离、交叉 split 去重、FP16、BCE/R-way、filtered multi-step、bridge 和 Stage-1/Stage-2 不变量。
- Python AST/compile 静态语法检查：递归检查仓库内 `.py`，排除 `.git`、`__pycache__`、venv。共 **73 个 Python 文件，0 syntax failures**。其中 30 个为核心包/根训练脚本/正式 `scripts/*.py`，43 个在 `output/` 的 figure/PPT artifact 工具区。
- 运行时版本检查：Torch `2.14.0+cu126`，CUDA runtime `12.6`，`torch.cuda.is_available() == True`，NumPy `2.3.5`，Matplotlib `3.11.2`，PyMuPDF `1.28.2`。
- 只读数据边界检查：ICEWS14 train 0–303 / valid 304–333 / test 334–364；ICEWS18 0–239 / 240–269 / 270–303；GDELT 主数据 0–2137 / 2138–2402 / 2403–2750；YAGO 0–177 / 178–182 / 183–188；WIKI 0–210 / 211–221 / 222–231。主五集 split 之间没有共享 `(s,o,t)`。GDELT_500 在 train-valid 有 722 个、valid-test 有 425 个共享 pair-time。
- JSON 结果核对：当前 `results/crme_v3` 42/43/44 seed MRR 计算的 3-seed mean ± population std 舍入后与 `EXPERIMENT_SUMMARY.md` 相符，例如 ICEWS14 54.970 ± 0.019、ICEWS18 54.521 ± 0.092、GDELT 36.621 ± 0.034、YAGO 99.852 ± 0.001、WIKI 99.044 ± 0.012。README 单 seed表存在前述差异。
- 没有执行完整长实验、真实 cache 重建或 Linux 图脚本，因为本任务限定审计且禁止修改现有结果/数据。Linux 行为与大数据冷 cache 峰值仍需在租用镜像上做预检。

### 未发现的问题

- 主五数据集 split 按 timestamp 排序且区间互不重叠。默认 main GDELT 指向 `GDELT_REGCN`。
- 路径窗口使用 `t_q-1` 至 `t_q-history_len`，causal memory 对每个 timestamp 先读后写。默认 single-step rolling 对更早 test snapshot 的历史反馈与 README 描述相符，multi-step cutoff 与 `exclude_test_history=True` 一起阻止 test-history feedback。
- `evaluate.py` 的 time-aware filter 仅对同 `(s,o,t)` 其它真关系屏蔽，average tie formula 为 `greater + 0.5*(equal+1)`。逆向查询会逆序/取反路径及因果关系，测试覆盖了对应逻辑。
- 路径 cache fingerprint 包含数据内容/顺序、主要参数、浮点 `rho` repr 和 cache version。写入 atomic replace。评估 cache 加载 `allow_pickle=False`。
- 当前 checkpoint 加载脚本均使用 `weights_only=True`，符合较新 PyTorch 的安全加载用法。



## Post-Fix Verification Addendum

### 已完成的工程修复

- **P1-1** 已将 `scripts/run_fixed_crme_suite.py` 改为仓库根目录解析和 blank-workspace 预检，加入 ICEWS14 seed recipe、`--phases`、`--datasets`、`--skip_existing`、`--resume`、`--train_missing_rme`、`--dry_run`。缺失的 CRME/RME anchors 会按配方补训，Phase 3/4 summaries 可从空结构开始，summary JSON 原子替换；Phase 4 会按配方逐 seed 训练或复用 RME 与 CRME few-shot 结果。runner 不再自动删除旧 trial JSON/checkpoint，避免无关清理触碰用户结果。Phase 2 bridge 与 `scripts/analyze_crme_v3.py` 均按保存配置传入正向及逆向 bridge tensors。
- **P1-2、P1-5、P2-5** 已在 `train.py` 加入 epoch 级原子 resume state、SIGTERM/SIGINT 收尾、严格训练/数据/cache/source fingerprint、Python/NumPy/Torch CPU/CUDA RNG 恢复、`--deterministic` 和 batch 的 `non_blocking=True`。`--save_ckpt` 仍是仅含 `state_dict` 的 inference 文件，JSON 仍原子写入并包含完整 `env` 信息。
- **P1-3** 三个论文绘图脚本改用 `REPO_ROOT` 与 `--output_dir`，源码不再含 Windows drive path。
- **P1-4、P1-6、P2-7** 已加入五数据集 `data_manifest.json`、只读 `scripts/check_cloud_readiness.py`、绘图依赖和 reference lock。`prepare_and_check_data.py` 现将 GDELT_500 标为可选数据，并默认拒绝覆盖已有输出。
- **P2-3、P2-4、P2-6、P2-8、P2-9、P2-10** 已同步 README 的五数据集单 seed/三 seed 表与 23 项测试、在新建缓存中记录 LF 规范化的 `extractor_source_sha256` 溯源元数据（同时保持 `cache_fingerprint` 跨 Windows/Linux 与现有 `v3`/`causal_v1` 缓存及只读分析脚本完全兼容，并通过 `CACHE_VERSION`/`CAUSAL_CACHE_VERSION` 显式升级触发失效）、流式消费路径 worker 输出以减少 GDELT 临时峰值、补齐 bridge 评估、CWD fallback 和 resume/bridge/BF16/determinism/portability regression coverage。`rme/causal_memory.py` 本轮仅新增溯源哈希元数据字段，没有修改提取公式或模型计算。

### 仍然需要保留的边界

- **P2-1 GDELT_500 split 边界** 与 **P2-2 BCE confidence pseudo-label** 均保持未改，属于 Metrics-Affecting 项，等待用户决定。
- P2-6 的 worker 结果暂存峰值已通过流式消费降低，但本次没有在完整 1.73M 行 GDELT 冷 cache 上做 RSS/磁盘实测。测试环境为 Windows + RTX 4060 Ti，目标 Linux 云镜像尚未实际启动，因此 Linux multiprocessing、驱动和安装锁仍需在租用实例做一次 smoke verification。
- 修改提取器逻辑且输出语义变化时仍须显式提升 `CACHE_VERSION` / `CAUSAL_CACHE_VERSION` 以触发缓存失效；当前 `v3`/`causal_v1` 缓存保持跨系统完全复用。训练和模型/评估数学未改变。

### 本轮验证证据

- `$env:PYTHONPATH='.'; python scripts/test_rme.py` 输出 `ALL 23 UNIT & REGRESSION TESTS PASSED!`，进程退出码为 `0`。覆盖 epoch resume 权重和指标等价、配置不匹配拒绝、bridge checkpoint round-trip、双 worker 输出复现、BF16 edge case、deterministic scatter、Windows 路径扫描及仓库根目录数据 fallback。
- `python scripts/check_cloud_readiness.py --cuda_smoke --strict` 输出 `Read-only preflight complete. failures=0`，五个主数据集的大小写、SHA-256、行数、`stat.txt`、timestamp bounds 和零 `(s,o,t)` split overlap 均通过。CUDA RME forward/backward smoke 在 NVIDIA GeForce RTX 4060 Ti 上通过。
- `python scripts/run_fixed_crme_suite.py --dry_run --skip_existing --resume` 退出码为 `0`，输出 `Cloud preflight passed. Planned subprocess commands follow.` 和 `Planned subprocess count: 34`。另从系统临时目录以绝对脚本路径启动的 ICEWS14 dry-run 通过并列出 2 个 seed 命令，验证 runner 不依赖启动 CWD。两次均为 dry run，没有写入结果或 checkpoint。
- `py_compile` 对仓库内全部 74 个 `.py` 文件检查为 `0 errors`，包括所有本轮变更及新增 Python 文件。`git diff --check` 退出码为 `0`。
- `git status --short` 中 `results/` 的修改和未跟踪 artifacts 与本任务开始时相同，本轮验证未改写它们。`data/`、`checkpoints/`、`cache/` 没有本轮文件写入。`rme/model.py` 和 `rme/evaluate.py` 在任务开始前已有工作区改动，本轮未修改；`rme/causal_memory.py` 仅有上述 cache fingerprint source-hash 工程改动。
