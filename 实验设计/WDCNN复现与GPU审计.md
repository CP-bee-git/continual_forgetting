# WDCNN 复现与 GPU 审计

首次审计日期：2026-11-30  
范围：当前 `wdcnn.py`、跨数据集顺序微调入口、已有运行配置及本机 PyTorch/CUDA。此次不启动正式训练。

## 结论

当前实现可称为**WDCNN 结构基线的部分复现**，不能称为原论文完整实验复现。网络的宽首层和后续卷积分类骨架已实现；输入长度 2048 下尺寸闭合，三分类参数量为 53,803；当前五分类实验头为 54,005。2026-11-30 的 GPU 正常结论是历史状态，2026-12-05 复测时 GPU 不可用，不能据此启动正式训练。

## 逐项核对

| 项目 | 当前实现 / 实测 | 审计判断 |
|---|---|---|
| 网络输入 | 单通道 2048 点；支持 `(N,2048)`、`(N,1,2048)` | 与当前预处理契约匹配；须确认引用的 WDCNN 实验使用相同窗口长度 |
| 卷积主干 | 首层 1→16，kernel 64、stride 16、左右补零 24；后续 16→32→64→64→64，窄卷积 kernel 3；每层 BN、ReLU、池化 | 符合 WDCNN“宽首层 + 窄后续层”的结构要点；具体 padding / 层配置仍需对照论文正文和补充材料逐项冻结 |
| 尺寸 | 左右补零后长度 2096；首层卷积 128；各池化后长度 64、32、16、8；第五卷积（无 padding）后 6、末池化后 3；Flatten=192 | 2048 输入下与 `Linear(192,100)` 一致，无维度冲突 |
| 分类头 | 192→100→3；中间 BN、ReLU | 三分类任务头；类别数 3 是任务适配，不等于论文原始输出类别数 |
| 参数量 | 三分类模型历史口径：可训练参数 53,803；当前五分类头：可训练参数实测 `sum(p.numel())=54,005` | 已用运行时统计；需在正式复现报告中固定计算口径。该计数不包含 BN running buffers |
| 优化器 / 预算 | Adam，lr=0.001；每个域 100 个 optimizer steps；batch=64；每阶段重建 Adam；3 seeds 2026–2028 | 是当前小预算遗忘探索协议，不应冒称论文训练配方复现。100 steps 可能不足以收敛，必须同时报告各任务单独训练的学习曲线/上限基线 |
| 选模 | 保存最后一步 checkpoint | 可避免用目标测试集选模，但应先按验证集定义固定停止/选模规则。当前固定步数与“最后一步”仅表示协议一致，不代表最佳模型 |
| 数据标签 | 历史 ABCD 探索运行使用三类；新 ABCDEF runner 使用 normal / inner-race / outer-race / ball / combined 五类 | 固定五类标签空间的跨域顺序适配，仍不是新增类别的 class-incremental learning |
| 采样与窗口 | 统一重采样到 12 kHz；2048 点窗口、512 步长；每窗口 z-score | 方便统一张量输入，但统一采样率改变各数据集物理带宽/频率含义；必须记录重采样滤波与原始采样率。逐窗标准化会去掉幅值信息，应作为固定协议而非无害操作 |
| 切分 | CWRU/JNU/UESTC 每条连续记录按原始时间 70/15/15 切，再分别重采样和切窗；Ottawa 按 trial 1/2/3 做 train/validation/test | 前三者无跨边界窗口重叠，但同一连续记录的相邻时间段高度相关；Ottawa 的 trial 切分更接近独立试次。四域切分难度不等，不能直接把性能差异归因于域难度 |
| BatchNorm | 训练期间共享可训练模型；评估各已见域时切换该域首次训练后保存的 running buffers；未见域用当前共享 buffers | 不是标准单一共享 BN 推理。它使用了测试时已知域 ID / 域专属统计量，结果应称“域条件 BN 评估”；必须同时给共享 BN 结果，避免把统计量切换造成的变化误判为遗忘 |
| 设备 | `--device auto|cuda|cpu`；显式 cuda 不可用会失败；记录 Torch/CUDA/GPU 并断言模型、首批数据设备 | GPU 路径历史上曾 smoke-test；2026-12-05 当前 CUDA 不可用；完整数据训练入口尚未启动 |

## 参数量和层尺寸复核

按 2048 长度逐层计算：ZeroPad 2096 → Conv64/s16 得 128 → MaxPool2 得 64 → 三个 `Conv3/pad1 + MaxPool2` 得 32、16、8 → `Conv3` 得 6 → MaxPool2 得 3。展平为 `64×3=192`。

按三分类头的 PyTorch 参数量复算：五个卷积层合计 33,520；五个卷积 BatchNorm 的 affine 参数合计 480；`192→100` 为 19,300；隐藏 BatchNorm 为 200；`100→3` 为 303；合计 **53,803**。该值与运行时 `sum(p.numel() for p in model.parameters())` 一致。BN 的 running mean、running var 和 `num_batches_tracked` 是 buffers，不计入可训练参数；当前 buffers 共 686 个元素，完整 `state_dict` 共 54,489 个元素。正式结果仍应同时保存逐模块参数表和 buffer 形状。

## GPU 环境实测

解释器：`/home/w-ubuntu/python_env/Python-3.12.0/python`  
Torch：`2.14.0.dev20260803+cu130`；Torch CUDA：`13.0`；`torch.cuda.is_available() == True`。  
设备：`NVIDIA GeForce RTX 5060 Laptop GPU`。  
WDCNN smoke test：batch `(8,2048)` 前向输出 `(8,3)`，CrossEntropy 反向成功；输入、模型参数和梯度均为 `cuda:0`。  
`/home/w-ubuntu/.venvs/continual-forgetting/bin/python` 未安装 Torch。根因是运行时解释器选择不一致，不是驱动或 GPU 硬件不可用。

正式运行时固定使用上述解释器，或在项目环境中安装/配置兼容版本；运行日志必须保留 `device_diagnostics`。不要以 `auto` 作为正式实验唯一记录，应显式传 `--device cuda`。

## 正式实验前的复现门槛

1. 按原论文来源建立结构对照表：层、kernel、stride、padding、通道、BN、激活、池化、全连接、输入长度和原始类别数。将原论文结构复现与本研究三分类改造分别陈述。
2. 打印并保存每个参数张量的名称、形状和参数量，报告可训练参数、BN buffers、总量三个口径。
3. 固定源文件版本、数据源 DOI/版本、原始文件 hash、处理脚本、切分 manifest、Python/Torch/CUDA/cuDNN 版本和 GPU。
4. 对四个已有数据集逐记录检查标签、通道、采样率、长度、重采样后窗口数、各切分类别数；新增 PU/SEU 通过同一检查后才能进入六域方案。
5. 补做各域独立训练基线；同一训练预算下先确认各域能学会，再讨论顺序训练遗忘。保存每阶段测试矩阵，而不仅是末端准确率。
6. 预先决定 BN 主结果：建议报告共享 BN 为主分析，域专属 BN 作为条件评估敏感性分析；两者不能混在同一条遗忘曲线中。

## 当前状态

- GPU：此前记录的修复/验证只代表历史时点；2026-12-05 当前复测失败（`nvidia-smi` 报 GPU handle Unknown Error，PyTorch `cuda.is_available()` 为 False）。
- 网络结构 smoke test：完成。
- WDCNN 原论文逐参数复现：未完成，当前仅能判断为结构要点相符。
- 训练协议复现：未完成，当前参数是本研究自定探索协议。
- 新增两数据集下载与数据审计：未完成，见 `数据集/DATASET_DOWNLOAD_STATUS.md`。
- 正式六数据集遗忘实验：未启动。


## 2026-12-05 当前复核增补

本节优先于上文 2026-11-30 的 GPU 环境记录；上文保留为历史审计，不代表当前设备状态。

- 使用 `/home/w-ubuntu/python_env/Python-3.12.0/python`（Python 3.12.0）复核：PyTorch `2.14.0.dev20260803+cu130`，构建所用 CUDA 为 `13.0`；当前 `torch.cuda.is_available() == False`、`torch.cuda.device_count() == 0`。`nvidia-smi` 返回 `Unable to determine the device handle ... Unknown Error`。PCI 设备和 NVIDIA 模块仍可见，但 runtime power 状态为 `error`；`power/control` 为 `auto`，普通用户无权改为 `on`。桌面进程正在占用 NVIDIA DRM 模块，故未尝试卸载模块或强制 reset。正式训练保持阻断，不能让 `auto` 静默退回 CPU。
- 用当前模型实例 `WDCNN(num_classes=5)` 运行时统计：**54,005 个可训练参数**、686 个 BatchNorm state buffers、54,691 个 `state_dict` 元素。`WDCNN(num_classes=3)` 对应 53,803 个可训练参数、54,489 个 state 元素。
- 五分类头当前参数构成：五个卷积层 33,520；卷积 BatchNorm affine 参数 480；`192→100` 全连接 19,300；隐藏 BatchNorm affine 参数 200；`100→5` 输出层 505；总计 54,005。当前 Conv1d 默认启用 bias；是否与某篇指定原论文实现完全一致，仍须拿到该论文/作者代码逐层核对，不能从“WDCNN”名称推断完全复现。
- 2026-12-05 对 `程序/` 下 20 项测试全量运行通过；其中包含 CPU fixture 测试，这不是正式训练结果。
- PU 解码程序现对 HostService 时间戳以中位采样间隔估计稳健采样率，同时记录端点估计和非中位间隔比例；复核触发原因是少量时间戳间隔异常会让端点估计超出范围。当前实验输入固定标为 64 kHz 名义采样率，实测诊断保留于每条信号元数据。
- 发现并修正了 SEU manifest `time_ranges` 未由训练 runner 执行的问题：runner 现验证时间范围连续、无重叠且覆盖整条信号，然后分别切窗；新增两个回归测试。
- PU 32 个官方压缩包已下载并按来源清单校验（总计 5,357,708,539 bytes）；但 `.mat` 解码尚未完整：目前 12 个 bearing（960/2,560 条信号）完成；KA08 有一条官方 MAT 成员在 SciPy 1.18.0 上触发 `TypeError: Expecting matrix here`，仍需验证可替代解析器或作为数据源异常进行完整记录，不能静默跳过。另一个下载解码尝试中，SciPy 报告的 PU 时间戳端点采样率对某信号为 69,566 Hz，已查明其间隔分布含明显短时突发；改用中位间隔后诊断约为 64 kHz，但异常仍记录，不可把原始 HostService 时间戳描述为严格均匀。
- 完整本地 release manifest 尚未生成；不得将历史 2026-12-01 选定数据子集的 ABCDEF 日志/指标称为本次全量结果。
