# DiMA 阶段 1

基于 CVPR 2025 DiMA 的本地复现。默认配置使用 VAD-Tiny 风格的轻量场景编码器与因果 Transformer 教师，在合成数据上覆盖两阶段训练、BEAM 辅助任务、蒸馏和纯视觉推理。[论文](https://openaccess.thecvf.com/content/CVPR2025/html/Hegde_Distilling_Multi-modal_Large_Language_Models_for_Autonomous_Driving_CVPR_2025_paper.html) · [补充材料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Hegde_Distilling_Multi-modal_Large_CVPR_2025_supplemental.pdf)

## 本机快速验证

从仓库根目录执行。项目固定使用 uv 的 Python 3.12 与仓库内的 `.venv`。如果从已激活的 MuJoCo/Conda 环境进入，请使用下面的命令清除可能覆盖项目环境与动态库查找路径的变量。

```sh
env -u VIRTUAL_ENV -u CONDA_PREFIX -u DYLD_LIBRARY_PATH -u DYLD_INSERT_LIBRARIES -u PYTHONPATH uv sync --locked --python 3.12
env -u DYLD_LIBRARY_PATH -u DYLD_INSERT_LIBRARIES -u PYTHONPATH .venv/bin/python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'
.venv/bin/pytest -q
.venv/bin/python -m dima.train --device cpu --output runs/dima_joint.pt
.venv/bin/python -m dima.eval.infer runs/dima_joint.pt
```

Apple Silicon 可给最后两条命令加 `--device mps`，并用不同的输出路径保留两次结果。训练逐步输出 JSON 损失，默认各阶段四步。推理命令默认在合成批次上输出两套指标。传入 `--images path/to/images.pt` 可用自有图像张量推理并输出米制航点。

## 配置与消融

- `configs/vad_tiny_local.yaml` 配置本机替代模型。 `configs/vad_base_server.yaml` 继承该配置并启用更宽的视觉骨架与 LLaVA 教师。
- 不传 `--ablation` 时使用 YAML 内的独立开关。CLI 累积预设依次为 `baseline`、`vqa`（BEAM + VQA 和教师规划）、`kl`、`recon`、`future`、`scene-edit`。例如 `.venv/bin/python -m dima.train --ablation kl`。
- 论文提供六航点、两阶段训练、重建掩蔽区间及 KL 方向。补充材料给出 AdamW、两阶段学习率 2e-4、权重衰减 0.01 和余弦退火。YAML 标注了本项目选择的批大小、损失权重、LoRA 参数、KL 温度、归一化轴、教师梯度截断及 BEV 目标截断。默认蒸馏先把规划器自车特征线性投影到教师维度，教师分布停止梯度，学生和共享视觉编码器接收蒸馏梯度。
- 默认视觉模型用时序、相机和空间位置编码及查询池化形成 BEAM。视觉头学习自车及 agent 航点与简化地图点。重建监督完整 BEV。未来预测复制拼接当前的 BEV token，按顺序监督两个未来窗口。编辑通过可学习投影加入 agent 或屏蔽其 slot，再监督编辑后的 QA、规划轨迹和最小距离。合成距离约束使用圆形安全间距，真实编辑场景应由数据适配器提供经过地图约束的反事实轨迹。

## 双口径评估

评估器接收当前自车坐标系下绝对轨迹 `[B,6,2]`、障碍框 `[B,6,N,5]`，约定 `x` 向前、`y` 向左，单位米，框字段为 `x,y,length,width,yaw`（弧度）。VAD 逐帧位移应先用 `absolute_xy(..., offsets=True)` 累加。两套评估均支持车辆与行人，并使用未来各帧的有效障碍框。

| 口径 | 时间与有效性 | 碰撞 |
| --- | --- | --- |
| standardized | 1、2、3 秒使用单时刻统计，并报告全六步平均。通过 `sequence_start` 去掉每段首个关键帧，保留其他样本并将无效未来步按零计入。 | 细栅格与有向自车框，支持显式朝向，默认用航点差分。GT 已碰撞步从碰撞统计分母排除。 |
| VAD | 1、2、3 秒分别取从 0.5 秒到对应时刻的前缀平均。任一未来步无效时跳过整个样本。 | 0.5 m 栅格、LiDAR 轴转换和固定轴对齐自车框。GT 已碰撞步清零并保留在原分母。 |

standardized 的 0.1 m 网格是此实现的默认参数，可由调用方设置。两套实现均使用 NumPy 栅格化，斜边离散与官方 OpenCV 后端可能存在像素级差异。阶段 1 的验证范围为合成场景，nuScenes 官方结果仍需实数据与官方评估对照。[PARA-Drive §4.1](https://openaccess.thecvf.com/content/CVPR2024/html/Weng_PARA-Drive_Parallelized_Architecture_for_Real-time_Autonomous_Driving_CVPR_2024_paper.html) · [VAD 指标实现](https://github.com/hustvl/VAD/blob/main/projects/mmdet3d_plugin/VAD/planner/metric_stp3.py)

## 迁移到 Linux + CUDA

```sh
uv sync --locked --extra server
.venv/bin/python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())'
.venv/bin/python -m dima.train --config configs/vad_base_server.yaml --output runs/server_joint.pt
```

服务器配置中的命令仍使用合成数据，可用来检查 GPU、权重加载和两阶段入口。默认教师源为 `llava-hf/llava-1.5-7b-hf`，可用 `teacher.model_id` 改成本地模型目录。代码读取 LLaVA 的文本解码器和 LM head，由 BEAM Q-former 提供视觉前缀，通过 PEFT 注入 LoRA。完整模型权重加载需要足够的主机内存，阶段 2 还需要足够 CUDA 显存。联合 checkpoint 保存独立视觉权重，本机教师权重或服务器可训练教师权重，以及配置。视觉冷启动只实例化配置中的视觉组件，跳过教师初始化和教师张量存储读取。

接入真实数据时，将 `vision.encoder_factory` 设置为 `your_module:make_encoder`，返回 `nn.Module`，接收 `[batch, history, cameras, 3, H, W]` 和可选的 `metadata` 并返回 `dima.vision.BEAM`。标定、历史位姿和自车状态可通过 metadata 传入。若需使用原始规划头，可同样设置 `vision.planner_factory`，接收 BEAM 并返回 `PlanningOutput`。用自己的 `batch_factory(batch_size, step, device)` 提供 `dima.synthetic.TrainingBatch` 结构，传入 `dima.train.train_two_stages`。其中 `future_images` 的两个历史窗按时间排序，对应的标定和位姿位于 `future_metadata`。真实阶段步数由数据管道换算论文的 60 + 30 epochs。场景编辑、DriveLM 和 nuScenes 样本构建由数据适配器负责。通过 Python API 调用 `dima.eval.infer.predict` 可在视觉推理中传入标定元数据。

## 代码位置

- `src/dima/vision.py`、`language.py`、`model.py` 实现共享编码、BEAM 投影、教师与学生分支。
- `src/dima/losses.py`、`surrogates.py`、`synthetic.py` 实现蒸馏目标、代理任务及合成批次。
- `src/dima/train.py` 和 `src/dima/eval/` 实现训练、评估与冷启动。
- `tests/` 覆盖形状、因果 QA、消融、掩蔽与恢复、未来窗配对、KL 梯度、编辑碰撞、双口径指标和独立进程推理。
