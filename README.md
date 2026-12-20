# 图像置乱与分类实验平台

网页提供数据集、模型训练、识别与评估、实验结果四个模块。首次启动后，请先导入自己的数据集。

## 使用流程

1. **导入与生成数据集**：上传含 `Cat/`、`Dog/` 的 ZIP。新导入默认训练 65%、验证 15%、测试 20%。选择原图版本、置乱算法和参数，先预览，再生成。可添加多组参数或载入对照预设，每组保存为独立数据版本。
2. **保存与复用**：置乱结果保存为 PNG，保留类别、训练/验证/测试归属和文件 SHA256。后续训练直接读取这些图片，不会再次置乱。可单独下载所选数据集 ZIP；重新导入系统数据包时不缩放、不重新划分。
3. **独立训练**：选择一个或多个已保存的数据版本，设置 ResNet-18、ResNet-50 或 ViT-B/16、初始化方式、轮数、批大小、学习率、优化器、权重衰减、早停和随机种子。每个版本独立训练和保存，可同时训练对应原图基线。
4. **保存模型**：训练完成自动保存权重、输入尺寸、标准化、类别映射、置乱配置、训练参数和指标。可下载独立模型 ZIP，再导入另一套本系统继续识别或微调。
5. **识别与评估**：加载已有模型，选择单图预测或批量测试。已经置乱的输入选择“直接读取”；原图可选择“按模型训练配置先置乱”。批量只读取 `test`，不更新模型权重，可下载评估 JSON 和逐图预测 CSV。

### 千问视觉单图识别

在阿里云百炼华北 2（北京）地域创建 API Key。打开本机项目页面，在「识别与评估」选择「千问视觉单图识别」或「千问批量评估」，输入密钥并点击「接入百炼」。密钥只保存在当前后端进程的内存里，刷新页面可以继续使用，重启服务后需要重新输入。也可以点击「移除本次密钥」。 [北京地域 API Key 页面](https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key)

如果通过命令行启动，也可以预先设置环境变量。网页接入的密钥优先使用，移除后恢复使用环境变量里的密钥。

```powershell
$env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "输入百炼 API Key" -AsSecureString)).Password
.\.venv\Scripts\python.exe run_web.py
```

如需使用百炼北京地域的业务空间专属入口，启动前设置 `DASHSCOPE_WORKSPACE_ID`。默认模型为 `qwen3-vl-plus`，可通过 `QWEN_VL_MODEL` 指定百炼支持的兼容视觉模型版本。已启动的服务需要在设置环境变量后重新启动。 [百炼视觉接口文档](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai)

打开「识别与评估 → 千问视觉单图识别」，选择一张原图或已置乱图并点击「用千问识别」。服务保留输入的 RGB 像素及尺寸，将图片以 PNG 发送到百炼，以零样本方式预测「猫」「狗」或「无法判断」。页面显示返回标签和模型名。调用可能产生费用，结果和图片预览随单图任务记录保存在本地。

在「识别与评估 → 千问批量评估」中选择原图或置乱数据版本。默认从独立测试集固定抽取猫狗各 10 张，也可以调整范围或评估全部测试图。每张图片调用百炼一次，千问只选猫或狗。无效标签按错误计入，并单独统计。任务中断后点击「继续上次评估」可跳过已保存结果的图片。报告可以在「实验结果」查看，支持下载评估 JSON 和逐图预测 CSV。

旧数据集没有验证集时仍能预览、生成和测试；新独立训练要求非空验证集。需要重新导入并预留验证集。已置乱数据训练和测试时须保持生成时的输入尺寸，防止缩放改变置换结构。系统目前只支持本项目定义的猫狗分类模型包，不直接接收任意第三方大模型。

## 算法定义

| 算法 | 本项目使用的具体方案 | 可调参数 |
|---|---|---|
| Arnold | 原有整数矩阵 `[[1,1],[1,2]]` 的模 N 像素位置映射 | 迭代次数 |
| Logistic | float64 迭代 `x=r*x*(1-x)`，丢弃预热项，对后续序列稳定排序构造像素置换 | r、初值、预热步数、置换轮数 |
| Lorenz | 固定步长 RK4 求解 `dx=σ(y-x), dy=x(ρ-z)-y, dz=xy-βz`，对预热后 x 序列稳定排序 | σ、ρ、β、三个初值、积分步长、预热步数、置换轮数 |
| 元胞自动机 | 64 个二值元胞、周期边界，按 Wolfram elementary CA 规则演化；初态由 Python `Random(seed).getrandbits(64)` 确定，演化后的 64 位状态整数排序构造像素置换 | 规则编号、初态种子、预热步数、置换轮数 |

对固定参数及尺寸，同一组图片共用同一个位置置换，RGB 通道共同移动；轮数表示重复应用同一置换。稳定排序对重复值按原始序号处理，记录序列唯一值比例和置换 SHA256；退化参数会产生提示。四种方案均为位置置换，不修改像素值；内部实现支持精确逆变换，页面提供正向生成。新生成图片保存为无损 PNG，旧 JPG 版本仍可读取。

Arnold 在 224×224 上的周期为 **24**，24 次可还原原图，次数更多不保证更难识别。Logistic、Lorenz、元胞自动机是本项目明确规定的序列排序研究方案，这些名称并不代表唯一的标准图像加密算法；也没有把它们宣称为满足密码安全要求的加密系统。跨平台浮点计算若需严格复现实验，应直接复用导出的图片数据。

基础定义参考：[Logistic map](https://mathworld.wolfram.com/LogisticMap.html)、[Lorenz 微分方程示例](https://www.mathworks.com/help/optim/ug/fit-differential-equation-ode.html)、[Wolfram 元胞自动机规则](https://reference.wolfram.com/language/ref/CellularAutomaton.html)、[Sage elementary CA](https://doc.sagemath.org/html/en/reference/dynamics/sage/dynamics/cellular_automata/elementary.html)。序列转像素置换及工程参数以 `src/scrambling/registry.py` 为准。

## 训练与实验解释

- 初始化支持从零训练、ImageNet 预训练、已有系统模型。已有模型微调要求结构和输入尺寸匹配；新训练默认不额外增强，避免引入未记录的实验条件。
- 验证集用于选择最佳权重和早停；最佳权重确定后评估一次独立测试集。保存每轮训练损失及训练/验证准确率。
- 训练前检查清单是否与文件一致，并拒绝训练、验证、测试之间的精确重复。批量测试还会核对已知模型及其初始化来源的训练/验证样本，利用原图 SHA256 检查跨算法版本的数据重合。
- 精确 SHA256 检查不能识别所有近重复图片。外部导入模型的训练样本、导入数据包声明的原图关联不一定可核实，评估记录会提示来源限制。
- 二分类均衡数据随机猜测的期望准确率为 50%。低识别率只反映给定模型和实验条件；分类成功表示类别信息可学习，不表示重建原图或获得密钥。单个模型约 50% 不能证明密码安全。

## 本地启动

CPU 环境使用 Python 3.12。首次安装：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_web.py
```

打开 <http://127.0.0.1:8000/>。

Windows / NVIDIA 独立 GPU 环境：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1
.\.venv-gpu\Scripts\python.exe tools\check_runtime.py --require-cuda
.\start_gpu.cmd
```

安装脚本从 PyTorch 官方 CUDA 12.8 源安装 torch 2.11.0 / torchvision 0.26.0。已在 RTX 4060 Laptop GPU 上验证训练及推理；CPU `.venv` 与 GPU `.venv-gpu` 相互独立。

页面顶部可选自动、GPU 或 CPU。自动模式优先使用 GPU；显式选择不可用 GPU 时报错。训练使用 CUDA FP16 自动混合精度及梯度缩放，验证、测试和推理使用 FP32、禁用 TF32。CPU 训练支持可用的 BF16；保存权重统一为 CPU 张量，可以跨设备读取。显存不足时降低批大小；ViT-B/16 建议从小批大小开始，输入尺寸须为 16 的倍数，ImageNet 预训练版本固定为 224。首次使用 ImageNet 初始化可能需要下载权重，已有模型识别不下载、不重新训练。

服务单进程运行，避免同时用命令行修改同一份数据。后台任务互斥；停止会等待当前图片/批次结束，再清理该任务新建输出，保留此前完成的数据、模型和历史。提交最终结果时停止按钮暂不可用。刷新页面可恢复任务状态；重启后未完成任务标为中断，不会自动续训。

## 保存位置与包格式

### 本机批量对照

使用 GPU 环境启动服务后，可一次提交 ResNet-18 的原图与四算法对照：

```powershell
.\.venv-gpu\Scripts\python.exe tools\local_batch.py
.\.venv-gpu\Scripts\python.exe tools\local_batch.py --status
```

默认先另建去重、排除冲突标签并含独立验证集的原图版本，保存四算法 PNG；用同源的训练2000张、验证500张小样本比较三个学习率，候选训练不读取测试集。选定同架构共用学习率后，训练种子42的五个正式模型（最多15轮、早停5轮），再进行5×5测试。`--seeds 42 43 44` 可增加重复实验。原始数据保留。结果清单为 `results/batches/<批次编号>/state.json` 和 `summary.csv`，正式模型仍登记在 `models/trained_classifier/`。

批次与网页其他修改任务互斥，顶部展示阶段进度。停止整个批次会保留已完成结果和训练检查点，仅清理尚未发布的数据生成阶段；这一行为区别于普通单任务停止后的新输出清理。电脑重启后，先启动 GPU 服务，再使用相同参数恢复：

```powershell
.\.venv-gpu\Scripts\python.exe tools\local_batch.py --resume <批次编号>
```

检查点包含模型、优化器、混合精度缩放及随机数状态，在每个完整轮次结束后保存；未完成轮次恢复时重跑。已完成的候选和正式模型直接复用。批次在本机后台服务运行，关闭浏览器不影响训练；电脑关机或手动睡眠会中断训练。批次不自动关闭电脑。只操作本机，不控制 AutoDL 实例。

| 内容 | 位置 |
|---|---|
| 数据版本目录、清单与索引 | `data/datasets/<数据编号>/`、`data/catalog.json` |
| 新生成置乱 PNG | `data/datasets/<原图编号>/scrambles/<生成编号>/<参数版本>/` |
| 新独立训练模型 | `models/trained_classifier/<实验编号>/` |
| 导入的模型 | `models/imported_classifier/<模型编号>/` |
| 原有正式模型 | `models/original_classifier/`、`models/scrambled_classifier/` |
| 实验指标、历史、权重与清单 | `results/experiments/<实验编号>/` |
| 任务状态 | `data/jobs.json` |

新置乱数据版本的 `raw_dir` 指向已生成图片，目录只保存一次；目录名不是原图标志，版本 `kind` 才区分原图与置乱数据。生成新版本不改变原始划分，不覆盖旧版本。

**数据 ZIP** 包含 `DATASET_INFO.json`、相对路径 `split_manifest.json` 及 `data/{train,val,test}/{cat,dog}/图片`，导入时检查数量、尺寸、校验和与划分。**模型 ZIP** 包含 `model.pth`、`config.json`，以及存在的 `metrics.json`、`training_config.json`、说明。包内携带类别映射、预处理和置乱配置；导入只接受支持的固定结构，使用 PyTorch `weights_only=True` 加载。

下载只打包选中数据版本或模型，不带 Python 环境、安装包、其他版本及缓存。PNG 本身和权重体积较大，ZIP 使用原字节存储以保留内容；下载临时 ZIP 在传输结束后清理。

迁移到 AutoDL 等 Linux 环境时，安装适配 GPU 的 PyTorch 和项目依赖，运行 `python tools/check_runtime.py --require-cuda` 后启动项目，通过页面导入数据 ZIP 和模型 ZIP。不要直接使用带 Windows 绝对路径的旧 `catalog.json`。

## 代码入口

- `src/scrambling/registry.py`：四算法、参数校验、预设、置换与逆变换。
- `src/scrambling/batch_scramble.py`：保留划分批量输出 PNG。
- `src/modeling.py`、`src/train.py`、`src/metrics.py`、`src/runtime.py`：模型、训练、指标和设备。
- `services/pipeline.py`、`storage.py`：数据导入、生成与版本登记。
- `services/training.py`：选择保存的数据版本独立训练、保存模型包。
- `services/artifacts.py`：数据和模型的 ZIP 导入导出。
- `services/inference.py`、`saved_evaluation.py`：预览、单图预测和批量测试。
- `services/job_manager.py`：任务互斥、进度、取消与清理。
- `app/routes.py`、`app/static/`：接口和四模块页面。

主要新接口：`POST /api/scramble/preview`、`POST /api/scramble`、`POST /api/train`、`POST /api/predict`、`POST /api/evaluate/saved`、`POST /api/models/import`、`GET /api/datasets/{id}/download`、`GET /api/models/{id}/download`。数据集、模型和实验分别选择，旧 API 保留兼容。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

检查使用隔离临时目录，覆盖四算法双射与精确逆变换、数据划分及无损保存、独立训练、包往返、单图/批量识别、样本重合检查、停止清理、旧模型兼容、真实 CUDA 训练和跨设备权重读取。CUDA 专项在 CPU 环境自动跳过。`tests/test_pipeline.py` 是另外执行的端到端脚本。

仓库不包含正式数据、模型权重、虚拟环境和本地实验产物。[MIT License](./LICENSE)。
