# DiMA 阶段 2 服务器迁移

## Linux 和 CUDA 环境

在 Linux x86-64 上准备支持 RTX 4090（SM 8.9）的 NVIDIA 驱动、Python 3.11 或 3.12，以及与 PyTorch wheel 一致的 CUDA toolkit。编译 OpenMMLab 扩展时需要 `nvcc`、C++ 编译器和 Ninja。以下示例固定 PyTorch 2.6 / CUDA 12.6，方便对齐扩展 ABI。

```sh
conda create -n dima-vad python=3.11 pip -y
conda activate dima-vad
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[server,nuscenes,qlora]'
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(), torch.cuda.is_bf16_supported())'
```

官方 VADv1 的安装说明使用 Python 3.8、PyTorch 1.9 和 CUDA 11.1。DiMA 联合蒸馏需要 VAD 和 LLaVA 在同一个现代 PyTorch 进程内运行。服务器需要能在上述环境中导入的 VADv1 兼容版 OpenMMLab 栈。基础版本为 `mmcv-full` 1.x（包含编译后的 `mmcv._ext`）、`mmdet` 2.x、`mmsegmentation` 0.x 和兼容 VADv1 的 `mmdet3d`。OpenMMLab 1.x 旧发行版会限制 Torch、MMCV 或 NumPy 版本，迁移时使用已针对选定版本验证的源码构建或镜像。直接装官方旧版 wheel 会造成二进制 ABI 不匹配。Mac 上的测试覆盖接口和模拟权重，服务器上的扩展编译与 CUDA 前向、反传仍需运行下面的验收命令。[官方 VAD 安装说明](https://github.com/hustvl/VAD/blob/main/docs/install.md) · [MMCV 源码构建](https://mmcv.readthedocs.io/en/v1.7.2/get_started/build.html) · [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)

从可用的兼容源码构建时，激活相同的 Conda 环境，并将 `CUDA_HOME` 指向对应 toolkit。将示例路径替换为服务器上的源码目录。

```sh
export CUDA_HOME=/usr/local/cuda-12.6
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=4
python -m pip install ninja wheel 'mmdet==2.28.2' 'mmsegmentation==0.30.0'
MMCV_WITH_OPS=1 FORCE_CUDA=1 python -m pip install --no-build-isolation /opt/src/mmcv-vad-compatible
python -m pip install --no-build-isolation /opt/src/mmdet3d-vad-compatible
python -c 'import mmcv, mmcv._ext, mmdet, mmdet3d, mmseg; print(mmcv.__version__, mmdet3d.__version__)'
```

从 stock 源码移植时，可参考维护者提供的现代 PyTorch 构建及 `mmdet3d 0.17.1` 补丁，将 CUDA 架构调整为 8.9，并对齐实际使用的 Torch 和 toolkit。该参考项目验证的是 BEVFormer。VAD 需要通过本指南的模型初始化和一步训练后才能用于实验。[现代 PyTorch 源码构建和补丁参考](https://github.com/nabe2030/bevformer-blackwell/tree/70987cb810377ab10c60e094443c7c66dcce7885)

```sh
git clone https://github.com/hustvl/VAD.git third_party/VAD
git -C third_party/VAD checkout 1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8
python -c 'from dima.config import load_config; from dima.vision import VisualPlanner; VisualPlanner(load_config("configs/vad_tiny_4090.yaml")["vision"]).cuda(); print("VAD initialized")'
```

## 数据和权重

```text
data/nuscenes/
  v1.0-mini/                      # 调试时将 data.version 设为 v1.0-mini
  v1.0-trainval/                  # sample.json、sample_data.json、ego_pose.json 等官方表
  samples/CAM_FRONT/...          # 六个相机的关键帧
  can_bus/scene-0061_pose.json    # 可选，data.include_ego_status 控制动态状态输入
data/drivelm/v1_0_train_nus.json
data/drivelm/qa_augmented.jsonl
weights/VAD_tiny_stage_1.pth
weights/VAD_base_stage_1.pth
```

从 nuScenes 和 DriveLM 官方渠道获取数据并设置 `data.root`、`data.drivelm` 和 `data.qa_cache`。官方 `trainval` 切分通过 nuScenes devkit 提供场景名单，也可以设置 `data.train_scenes` 和 `data.eval_scenes` 指向 JSON 场景名数组。评测支持在 `data.eval_split` 中选择 `full_val`、`turning_targeted` 或 `long_tail`。后者从 `data.eval_manifest` 读取样本 token，支持每行一个 token、JSON 数组或 `{"sample_tokens":[...]}`。转弯切分默认过滤到未来 3 秒横向位移至少 2 米且六步有效的样本。打开 `data.route_from_future` 会使用 VAD 开环基准的标注导航指令。没有可用路线指令时，默认选择直行模式。[nuScenes 下载](https://www.nuscenes.org/download) · [DriveLM 数据说明](https://github.com/OpenDriveLab/DriveLM/blob/main/docs/data_prep_nus.md)

将离线 Llama 生成的 QA 转为 UTF-8 JSONL。每行包含 `sample_token`、`category`、`question` 和 `answer`。类别为 `perception`、`prediction`、`planning`、`behavior`。加载器合并去重后，按样本和 epoch 随机选择类别及问答。没有标注的训练样本使用自车轨迹与速度生成行为问答。

核对权重的模型规格、训练阶段与发布者提供的校验值。VAD README 模型表提供公开的 Tiny 和 Base **Stage 2** 完整权重，可用于检验加载和初始化。严格的 Phase 1 起点使用团队或发布者提供的对应 `stage_1.pth`，或按 VAD 的 `VAD_tiny_stage_1.py`、`VAD_base_stage_1.py` 生成。官方 Stage 1 训练感知和预测分支时将规划损失设为零，因此 DiMA Phase 2 会继续训练规划头。传入 `--phase1-checkpoint` 后跳过 DiMA 本地 Phase 1，并生成 `*.vad-load.json` 映射报告。工具默认要求各视觉主模块匹配至少 95% 的元素，另外记录规划头和所有形状冲突。只有确认来源可信且读取旧文件的元数据确实需要 pickle 时，才使用 `--trust-vad-checkpoint`。[VAD 权重表](https://github.com/hustvl/VAD#open-loop-planning-results) · [VAD 分阶段训练](https://github.com/hustvl/VAD/blob/main/docs/train_eval.md)

## 单卡、分布式和评测

先运行下面的一步 Tiny 实数据训练，确认 CUDA 算子、权重映射、LLaVA、联合损失反传及保存。根据服务器的数据路径设置 YAML。

```sh
CUDA_VISIBLE_DEVICES=0 python -m dima.train --config configs/vad_tiny_4090.yaml \
  --phase1-checkpoint weights/VAD_tiny_stage_1.pth --phase2-steps 1 \
  --output runs/tiny-preflight/joint.pt
CUDA_VISIBLE_DEVICES=0 python -m dima.eval.infer runs/tiny-preflight/joint.pt \
  --device cuda --max-samples 8
```

单卡默认使用 Tiny、BF16 计算、4-bit NF4、batch size 1 和梯度累积 8。删除 `--phase2-steps 1` 启动 YAML 中的 30 个 epoch。多卡使用标准 PyTorch DDP，每张卡各有一份模型。两卡时 Tiny 的有效 batch size 为 16。如果每张卡能容纳 Base 配置，也可以将配置和权重替换为对应 Base 文件。

```sh
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 --module dima.train \
  --config configs/vad_tiny_4090.yaml --phase1-checkpoint weights/VAD_tiny_stage_1.pth \
  --output runs/tiny-ddp/joint.pt
CUDA_VISIBLE_DEVICES=0 python -m dima.ablation --config configs/vad_tiny_4090.yaml \
  --phase1-checkpoint weights/VAD_tiny_stage_1.pth --output runs/tiny-ablation
```

如果 Base 的 BF16 教师超出显存，给训练或消融命令加上 `--qlora`。NF4 降低冻结 LLaVA 权重的存储开销，LoRA 更新仍使用 BF16 计算。进一步降显存时使用 Tiny 配置、保留 gradient checkpointing、减小图像尺寸或 BEAM 查询数。调低历史长度会改变时间上下文。需要 FP16 时设置 `train.precision: fp16`、`teacher.dtype: float16` 和 `teacher.qlora.compute_dtype: float16`。VADv1 的 legacy deformable-attention 算子仍在 FP32 中运行。用一步反传验证容量，并查看阶段结束时的 `peak_cuda_gib`。在多卡上该字段汇总各 rank 的最大 PyTorch 分配峰值。

消融报告中的 `standardized` 和 `VAD` 接收统一的自车米制轨迹，按各自的有效性、离散栅格和时间聚合规则计算 L2 与碰撞率。标准化口径需要完整片段的首帧标记。VAD 口径需要六步有效。评估器的 NumPy 碰撞栅格与原生 OpenCV 结果仍需在真数据上逐样本校对。当前真实数据训练使用预测地图 token，并屏蔽没有标注的地图回归损失。SceneEdit 使用沿已观测路径的停车和移除规则作为代理标签。
