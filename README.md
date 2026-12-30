# Pure-PyTorch RetinaFace（零 YAML / 零 Shell 卷积块消融平台）

专为 **学习卷积块 + 严格单变量消融 + 云 RTX 3090 (PyTorch 2.4.1 / CUDA 12.1) 训练 + 端侧 ONNX 部署** 打造的纯 Python 极简人脸检测项目。

---

## 一、核心源码地图（全项目纯 Python，零 YAML、零 Shell）

```text
/Volumes/HaifengSSD/conv/retinaface/
├── models/
│   ├── blocks.py        # 全部 11 种卷积块源码（DSConv / Bottleneck / MBConv / FusedMBConv / ShuffleV2 / C3 / C2f / RepVGG / ConvNeXt / CA）
│   ├── backbones.py     # 8 种可插拔 Backbone，统一输出 (C3, C4, C5) = (64, 128, 256)
│   ├── neck.py          # 3 种可插拔 Neck：fpn_ssh / fpn_c2f / fpn_ssh_ca
│   └── retinaface.py    # 完整检测器（纯 PyTorch forward，含 RepVGG reparameterize()）
├── layers/
│   ├── prior_box.py     # PriorBox 生成（P3/8, P4/16, P5/32）
│   ├── box_utils.py     # 框 & 5 点编解码、IoU 匹配、NMS
│   └── multibox_loss.py # OHEM 7:1 + SmoothL1 + 可选 WingLoss（FP32 防 AMP 溢出）
├── data/wider_face.py   # 直接读取原始 train/label.txt + images/（无需转 YOLO 格式！）
├── widerface_evaluate/  # 官方 WIDER FACE Easy/Medium/Hard 评测真值（自带纯 NumPy 回退）
├── train.py             # 一站式入口：变量检查卡 → AMP 训练 → 自动评测 → ONNX 导出测速 → 1v1 对比表
├── eval_widerface.py    # WIDER FACE 验证集推理 + 自动打分写入 metrics.json
├── detect.py            # 单图检测可视化（画框 + 5 个关键点）
├── export_onnx.py       # 自动 RepVGG 融合校验 + FLOPs + ONNX 导出 + CPU 延迟测速
└── scripts/
    ├── prepare_data.py  # 纯 Python 解压 ../datasets/widerface/raw/WIDER_{train,val}.zip
    └── compare.py       # 1v1 消融对比（--diff A B）+ 汇总 runs/*/metrics.json 生成 Markdown/CSV 表
```

---

## 二、上云（RTX 3090：PyTorch 2.4.1 + CUDA 12.1 + Python 3.10）运行步骤

### 1. 安装依赖 & 解压数据
先把带 5 点标注的 `train/label.txt`（[Google Drive 下载链接](https://drive.google.com/file/d/1tU_IjyOwGQfGNUvZGwWWM4SwxKp2PUQ8/view?usp=sharing)）放到 `../datasets/widerface/original/train/label.txt`，然后执行：

```bash
pip install -r requirements.txt
python3 scripts/prepare_data.py
# 可选：编译 Cython 版 IoU 加速评测
cd widerface_evaluate && python3 setup.py build_ext --inplace && cd ..
```

### 2. 训练前先测一眼任意架构的 Params / FLOPs / CPU 延迟（无需训练）
```bash
python3 export_onnx.py --backbone mobilenet025 --neck fpn_ssh --act relu --img-size 640
python3 export_onnx.py --backbone repvgg       --neck fpn_ssh --act relu --img-size 640
```

### 3. 直接用 `python3 train.py` 手动填参跑单变量消融
运行 `python3 train.py --help` 查看全部参数。每次开跑前会自动打印**消融变量检查卡**（标出改了哪个变量、锁死了哪些变量；误改多个变量会自动提醒），训练结束后自动评测、导出 ONNX 测速并打印 **1v1 对比表**（不想评测/导出可加 `--skip-eval` / `--skip-export`，只想核对变量不训练可加 `--check-only`）：

```bash
# ① 先跑基准线 A1_dsconv（想先 1-Epoch 冒烟把 --epochs 改成 1 即可）
python3 train.py \
    --name A1_dsconv \
    --backbone mobilenet025 \
    --neck fpn_ssh \
    --act relu \
    --landm-loss smooth_l1 \
    --epochs 100 --batch-size 32 \
    --baseline A1_dsconv \
    --note "基准线: DSConv"

# ② 只换 Backbone（其余变量全锁死），跑完自动弹出 A1_dsconv vs A6_repvgg 对比
# 可选 backbone: mobilenet025 | shufflev2 | csp_c3 | mbconv | fused_mbconv | repvgg | convnext | resnet50
python3 train.py \
    --name A6_repvgg \
    --backbone repvgg \
    --neck fpn_ssh \
    --act relu \
    --landm-loss smooth_l1 \
    --epochs 100 --batch-size 32 \
    --baseline A1_dsconv \
    --note "只换Backbone: RepVGG"

# ③ 固定胜出主干（如 repvgg），只换 Neck / 激活 / Loss 中的 1 个变量，对比基准改为 A6_repvgg
# 可选 neck: fpn_ssh | fpn_c2f | fpn_ssh_ca
# 可选 act : relu | relu6 | leaky_relu | silu | gelu
# 可选 landm-loss: smooth_l1 | wing
python3 train.py \
    --name A9_neck_ca \
    --backbone repvgg \
    --neck fpn_ssh_ca \
    --act relu \
    --landm-loss smooth_l1 \
    --epochs 100 --batch-size 32 \
    --baseline A6_repvgg \
    --note "只换Neck: SSH + CA"

# 中途断线续训：加上 --resume 即可
python3 train.py --name A6_repvgg --backbone repvgg --neck fpn_ssh --act relu --epochs 100 --resume runs/A6_repvgg/weights/last.pt
```

### 4. 随时对比任意两次实验 & 查看训练曲线 / 可视化
```bash
# 直接对比任意两次已完成实验（显示变化变量 + 精度/耗时差值）
python3 scripts/compare.py --diff A1_dsconv A6_repvgg

# 查看并刷新全部实验汇总表（保存在 runs/summary.md 和 runs/summary.csv）
python3 scripts/compare.py --baseline A1_dsconv

# 查看 TensorBoard 训练曲线
tensorboard --logdir runs --port 6006

# 单图画框 + 5 点可视化对比
python3 detect.py --weights runs/A1_dsconv/weights/best.pt --image data/test.jpg --out runs/detect/a1.jpg
python3 detect.py --weights runs/A6_repvgg/weights/best.pt --image data/test.jpg --out runs/detect/a6.jpg
```
