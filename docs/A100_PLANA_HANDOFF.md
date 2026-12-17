# A100 方案 A 交接说明

**当前暂停在数据准备阶段。** 已手动停止 nuScenes `v1.0-trainval` 后台下载，下载任务不再占用带宽。DriveLM 的 `v1_0_train_nus.json` 尚未放置。已完成 mini 验证，尚未启动全量 36 小时 Pilot。

方案 A 用可信的 `VAD_tiny_stage_2.pth` 初始化视觉分支，跳过 Phase 1，直接做 Phase 2 联合训练。36 小时是首次运行的时间预算，学习率仍按完整 30 个 epoch 的计划调度。

## 本次改动

| 文件 | 行为 |
| --- | --- |
| 新增 `src/dima/checkpoint.py` | 在目标目录写临时文件，执行 `flush` 和文件 `fsync`，再用 `os.replace` 原子替换并同步父目录。通过硬链接发布同一份快照的其他文件名，清理旧编号快照。冻结的 LLaVA 基座从原模型重建。 |
| 修改 `src/dima/train.py` | 支持 `--max-hours`、`--save-every-updates`、`--resume latest` 和 `--resume <快照路径>`。在梯度累积窗口结束时保存，恢复 Phase 2 时不会重新加载 Phase 1 权重。 |
| 修改 `src/dima/data/__init__.py` | 通过 `spawn` 启动 CPU worker 异步预取，主进程搬运并归一化图像。按 `seed + epoch` 重建排列，从已消费的批次偏移继续。预取不推进快照位置。正常退出时停止派发并排空已排队批次，取数失败时回收 worker 并报告 epoch 和批次。`train.dataloader_timeout_seconds` 默认 120 秒。 |
| 修改 `src/dima/data/drivelm.py` | 指定的标注路径缺失时抛出明确错误。显式设为 `data.drivelm: null` 且无离线缓存时使用行为 QA。按种子、epoch 和样本 token 确定问答选择。 |
| 修改 `src/dima/language.py`、`src/dima/model.py` | 普通 VQA 和场景编辑 QA 的文本上限为 512 token，含 BOS 和 EOS。超长时先为答案预留空间，再截断问题与答案，仅监督保留的答案和 EOS。本地小模型还会扣除视觉前缀占用的上下文。 |
| 新增 `configs/vad_tiny_a100_planA.yaml` | 继承 `vad_tiny_4090.yaml`，关闭 `teacher.qlora.enabled`，使用原生 BF16 LoRA。单卡批量 2，累积 4 个微步，通常每次更新 8 个样本。关闭 `train.gradient_checkpointing`，启用 4 个 worker 和 `pin_memory`。设定 `phase2_steps: null`、`phase2_epochs: 30`，继承 `include_ego_status: false`。 |
| 新增 `configs/vad_tiny_a100_planA_mini.yaml` | 继承方案 A，改用 `v1.0-mini`，关闭 DriveLM，运行 4 个微步，每 2 个微步更新一次，每次更新都保存。 |

## A100 80 GB 验证结果

先设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，再按 PCI 顺序选择 A100，避免选中小显存显示卡。验证机用 `CUDA_VISIBLE_DEVICES=1`，进程内对应 `cuda:0`。换机器时重新核对编号。保持 `train.gradient_checkpointing: false`，验证环境开启该选项时曾触发 VAD 反向传播的原地张量修改错误。

| 实测模式 | 单卡批量 | 秒/样本 ↓ | 峰值显存（GiB） |
| --- | ---: | ---: | ---: |
| QLoRA | 1 | 1.159 | 11.02 |
| QLoRA | 2 | 0.974 | 16.55 |
| **原生 BF16 LoRA（方案 A）** | **2** | **0.816** | **23.27** |
| BF16 LoRA | 4 | 0.859 | 33.15 |
| 纯视觉 Phase 1 代理测试 | 4 | 0.260 | 14.11 |

联合训练中 B2 的原生 BF16 LoRA 每样本耗时最低。纯视觉测试不含教师分支，单独列作参考。全量数据的 I/O、QA 长度和保存开销会影响实际吞吐。

- 服务器 `pytest` 通过 37/37。
- `v1.0-mini` 已跑通 Phase 2 联合训练和 81 个样本的 `dima.eval.infer` 推理。
- BF16 B2 中断续训及 4-worker 跨 epoch 验证通过。恢复后采样顺序可重建，GPU 权重仍可能有微小数值差异，不能据此保证逐位一致。

## 恢复数据准备

以下命令供后续在 Linux 训练机上执行。先按[服务器迁移指南](SERVER_MIGRATION.md)准备环境、VAD 源码和可信权重，确保 Hugging Face 缓存已包含教师模型和分词器。替换所有 `/path/to/...`，在同一 Bash 会话依次执行。新开会话续训时重新执行第 1 步，沿用已生成的配置。

### 1. 设置环境并核对显卡

```bash
set -euo pipefail
cd /path/to/repo
export PATH="/path/to/conda-env/bin:$PATH"
export PYTHONPATH="$PWD/src"
export HF_HOME=/path/to/hf-cache
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total --format=csv
export CUDA_VISIBLE_DEVICES=1  # 按实际 PCI 顺序调整
python -c 'import torch; p = torch.cuda.get_device_properties(0); print(p); assert "A100" in p.name'
CFG=runs/planA_pilot/local.yaml
OUT=runs/planA_pilot/joint.pt
```

### 2. 补齐文件并检查覆盖范围

通过 [nuScenes 官方下载页](https://www.nuscenes.org/download)续取 trainval 元数据及全部样本分卷，校验并解压到同一目录。按 [DriveLM 数据说明](https://github.com/OpenDriveLab/DriveLM/blob/main/docs/data_prep_nus.md)获取训练标注。下例从已解压的目录增量同步，源目录下应直接包含 `v1.0-trainval/` 和 `samples/`。若数据已就位，可跳过同步和复制。

```bash
mkdir -p data/nuscenes data/drivelm runs/planA_pilot
rsync -a --partial --info=progress2 /path/to/extracted-nuscenes/ data/nuscenes/
cp /path/to/v1_0_train_nus.json data/drivelm/
test -s data/nuscenes/v1.0-trainval/sample.json
test -s data/drivelm/v1_0_train_nus.json
test -s weights/VAD_tiny_stage_2.pth
test -d third_party/VAD
df -h runs /dev/shm
```

用本机配置覆盖模板中的绝对路径。`runs/` 已被 Git 忽略。下列检查会读取完整训练元数据，核对六路相机关键帧及可用样本与 DriveLM 的交集。缺图时数据集会过滤样本，单看训练是否成功启动无法判断分卷是否齐全。

```bash
cat > "$CFG" <<YAML
extends: "$PWD/configs/vad_tiny_a100_planA.yaml"
vision:
  vad_repo: "$PWD/third_party/VAD"
data:
  root: "$PWD/data/nuscenes"
  drivelm: "$PWD/data/drivelm/v1_0_train_nus.json"
train:
  phase1_checkpoint: "$PWD/weights/VAD_tiny_stage_2.pth"
YAML

python - "$CFG" <<'PY'
import sys
from dima.config import load_config
from dima.data import make_dataset

ds = make_dataset(load_config(sys.argv[1]), training=True)
missing = set(ds.samples) - ds.cameras_ok
matched = sum(frame[0] in ds.drivelm.pairs for frame in ds.frames)
print("训练切分样本", len(ds.samples), "缺关键帧", len(missing),
      "可训练样本", len(ds), "命中 DriveLM", matched)
if missing or not matched:
    raise SystemExit("请核对样本分卷、关键帧元数据和 DriveLM 版本")
PY
```

若暂时没有 DriveLM，只有在明确接受行为 QA 实验时才把本机配置的 `data.drivelm` 设为 `null`，另用输出目录并跳过上述 DriveLM 检查。之后加入 DriveLM 会改变配置，不能直接沿用该实验的续训快照。

### 3. 首次启动 36 小时 Pilot

确认输出目录没有需要保留的同名训练结果。输出文件系统须支持硬链接，预留快照及临时写入空间。

```bash
python -u -m dima.train --config "$CFG" --output "$OUT" --max-hours 36 \
  2>&1 | tee runs/planA_pilot/pilot.log
```

首次启动检查 `joint.vad-load.json` 的权重映射。每 250 次成功更新保存一次，例如 `joint.phase2.update00000250.pt`。`keep_last_checkpoints: 5` 只限制编号快照，`joint.latest.pt` 始终指向最近发布的快照。达到时限后在下一个更新边界保存 `joint.pt` 并更新 latest，再清理预取任务，实际退出时间可能略晚。若进程在累积中途被强制终止，只能从最近已落盘的快照重做后续微步。

### 4. 从最近快照续训

```bash
test -s runs/planA_pilot/joint.latest.pt
python -u -m dima.train --config "$CFG" --output "$OUT" --resume latest \
  2>&1 | tee -a runs/planA_pilot/resume.log
```

保持相同的 `--output`、数据内容、训练计划和进程数。若要回退，把 `--resume latest` 换成 `--resume runs/planA_pilot/joint.phase2.update00000250.pt` 等实际存在的文件。省略 `--max-hours` 会继续到原计划结束，再加 `--max-hours 36` 则为本次进程重新计时。

续训会校验配置、阶段步数、每轮批次数和采样位置，恢复视觉与教师可训练状态、优化器、学习率调度器、启用时的梯度缩放器、阶段与全局微步、更新计数、epoch、批次偏移及各进程 Python、NumPy、PyTorch 和 CUDA 随机状态。检查日志中的 `resumed_phase`、`global_step`、`update_count` 和 `lr` 是否与快照相符。

## 方案 B 仍需补齐

- 接入真实地图标注、有效掩码与 map 损失，替换当前无有效地图监督的占位输入。
- 对齐 VAD 原生损失、匹配方式和各任务权重，按论文完成 60 个 epoch 的 Phase 1。
- 补全 DriveLM 与离线 QA 增强，配置 `data.qa_cache`，统计问答覆盖率和截断比例。
- 校对评估切分、样本过滤、导航指令、L2 与碰撞率的计算及汇总口径，再进行论文结果对比。
