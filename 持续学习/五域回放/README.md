# 五域经验回放实验记录

[PDF 报告](../../报告/ABCDF五域经验回放训练报告.pdf) · [Word 报告](../../报告/ABCDF五域经验回放训练报告.docx) · [验证集选型](run/frozen.json) · [复核结果](audit.json)

![不同回放量下末端分数和遗忘的变化](图3.png)

## 先核对公开结果

在本目录用 Python 3.9 或更新版本运行 `python audit.py --logs-only`。该命令只读本目录的代码和日志，无需 GPU、原始振动信号、模型权重或第三方库。它会核对 510 条训练记录、5,100 条评估记录、逐批回放量和汇总指标。完整训练还需下方所列的信号和环境。

2026 年 12 月 13 日。保留原六域归档。本目录使用 WDCNN 在 A、B、C、D、F 上重新训练，E 不参与。文件夹 `0_2026` 表示工况留出、种子 2026，`1_2026` 表示同主题跨来源、种子 2026，其他种子同理。

## 查一次训练

1. 打开 [训练日志](训练日志.csv)，按 `order`、`protocol`、`seed`、`method`、`stage` 筛选。例如 `ABCDF / condition_holdout / 2026 / down16 / D`。`old_domains` 给出到各旧域的距离，`distance` 是其均值。`new` 和 `old` 是窗口数，`per64` 为按整阶段折算的每 64 个新窗回放数，`fraction` 是旧窗在混合批中的占比。`train_loss`、`train_acc` 为按混合批大小加权的训练统计，`val_f1`、`val_acc` 在当期新域验证集测量。`seconds` 只计训练函数，包含启动开销，不能直接相加估算总用时。
2. `step_log`、`checkpoint` 均以本目录为起点。`source` 指示相同训练前缀共用的文件名。`plan.json` 记录每个阶段的缓存分组、距离、批大小及候选回放量。`*_steps.csv` 是逐批真实抽取数、损失与准确率。权重路径对应完整本地运行，GitHub 不含这些 `.pt` 文件。缓存只在训练时使用。
3. [各阶段评估](各阶段评估.csv) 按 `trained` 找训练阶段，按 `evaluated` 找被测域。准确率、召回率和 Macro-F1 为 0 至 1，类别顺序为正常、内圈、外圈、滚动体、复合故障。混淆矩阵行是真值，列是预测。不存在的类别召回率留为 None。`loss` 是每个窗口的平均交叉熵。
4. [逐种子结果](逐种子结果.csv) 取百分制。`final` 表示末端五域均值，`learned` 表示刚学完的对角均值，`score` 是两者平均。`af` 对旧域计算此前峰值减末端，`bwt` 对旧域计算末端减初训。`acc_` 表示用 Accuracy 重算。`old_windows` 为可重复抽取的旧窗口总数。

## 方法和运行顺序

- `run` 内有原顺序训练。`r0` 无回放，`r4/r8/r16/r32/r64` 固定回放。`up16/up32` 随频谱距离增大增加回放，`down16/down32` 反之。新域每类至多 128 个训练窗与旧缓存同类的 32 段归一化功率谱比较。`distance.py` 定义距离，`experiment.py` 的 `amount` 定义换算，按 4 取整并截到 4 至 64，第一域强制为 0。各域均先计算计划再顺序训练，每个动态阶段只用当前和既往训练样本。
- `run/validation.csv` 与 `run/frozen.json` 记录验证均分及入选方法。`run/equal` 为等量均匀补跑，训练行已合并到主目录，验证结果在独立目录。`reverse` 将顺序颠倒，沿用原选择。`sensitivity` 是查看主结果后追加的 `up_equal`，按正向 16 的各批权重缩放至反向 16 的实际旧窗总数。两种匹配对照均按累计数四舍五入，需预知全程预算，不用于模型选择。
- `train.log`、`reverse.log`、`sensitivity.log` 是控制台记录。`prepare2.log` 记录补齐 Ottawa 原始 MAT 后的成功预处理。`audit.json` 和 `CPU_check.json` 分别记录完整性检查与两份末阶段权重的 CPU 复测。

## 在本机复现

在本目录 PowerShell 运行 `& .\repeat.ps1`。脚本新建同级时间戳目录，沿用项目内的 `replay.py`、`fetch.py`、`metrics.py`、`程序/run_full_dataset_sequence.py`、`程序/wdcnn.py` 和原始划分。依次准备数据、运行候选、锁定选择、测试、反序、补充对照、CPU 复测和汇总。原实验目录及 Word 报告不会被覆盖。安装 [训练依赖](../requirements.txt) 并使用支持 CUDA 的 PyTorch。脚本默认使用当前环境的 `python`，可通过环境变量 `CL_PYTHON` 指定解释器。版本详见 `run/config.json`。GPU 环境报告 sm_120 兼容性警告，本轮实际完成训练。不同硬件及软件版本可能改变结果。补充脚本对应本次入选的 down16，若重跑时验证选择发生变化，会主动停止，避免错误匹配预算。

信号优先从 `../signals/数据集名/文件名` 读取，F 还可由环境变量 `CL_DATA` 下的 `seu/bearing/bearing` 提供，默认根为 `../signals`。D 使用项目 `数据集/ottawa/raw/extracted` 下的真实 MAT。只有 Git LFS 指针时先在项目根运行 `git lfs pull --include="数据集/ottawa/raw/extracted/**"`。A、B、C、F 缺少本地信号时可在上一级运行 `python fetch.py --domains ABCF`。`verified.json` 在公开版本中记录相对仓库根目录的路径和 SHA-256，`split_audit.json` 包含每个文件的划分。重建需保留原项目清单和历史分域记录。

在包含原始信号和全部检查点的训练目录执行 `python audit.py` 可完整核对输入并重新生成汇总表。重建此轮报告用 `python report.py` 和 `& .\export.ps1`，会在 `报告/` 中生成文件名含“程序重建”的初稿，保留人工修订版。需先通过 Git LFS 获取 Word 文件，未提供本地六域模板时沿用五域报告的样式。报告生成使用 python-docx、NumPy、Matplotlib 和 Microsoft Word，排版检查另需 PyMuPDF 和 Pillow。`report.py` 的文字分析对应本次固定结果，其他设置重新训练后须重新解释。
