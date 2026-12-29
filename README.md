# Pure-PyTorch RetinaFace（零 YAML 卷积块消融平台）

专为 **学习卷积块 + 严格单变量消融 + 云 RTX 3090 (PyTorch 2.4.1 / CUDA 12.1) 训练 + 端侧 ONNX 部署** 打造的极简人脸检测项目。

---

## 一、核心源码地图（只有 5 个核心文件，零 YAML）

```text
/Volumes/HaifengSSD/conv/retinaface/
├── models/
│   ├── blocks.py        # 全部 11 种卷积块源码（DSConv / Bottleneck / MBConv / FusedMBConv / ShuffleV2 / C3 / C2f / RepVGG / ConvNeXt / CA）
│   ├── backbones.py     # 8 种可插拔 Backbone，统一输出 (C3, C4, C5) = (64, 128, 256)
│   ├── neck.py          # 3 种可插拔 Neck：fpn_ssh / fpn_c2f / fpn_ssh_ca
│   └── retinaface.py    # 完整检测器（60 行纯 PyTorch forward，含 RepVGG reparameterize()）
├── layers/
│   ├── prior_box.py     # PriorBox 生成（P3/8, P4/16, P5/32）
│   ├── box_utils.py     # 框 & 5 点编解码、IoU 匹配、NMS
│   └── multibox_loss.py # OHEM 7:1 + SmoothL1 + 可选 WingLoss（FP32 防 AMP 溢出）
├── data/wider_face.py   # 直接读取原始 train/label.txt + images/（无需转 YOLO 格式！）
├── widerface_evaluate/  # 官方 WIDER FACE Easy/Medium/Hard 评测真值（自带纯 NumPy 回退）
├── train.py             # PyTorch 2.4.1 AMP 训练 + Cosine LR + TensorBoard
├── eval_widerface.py    # WIDER FACE 验证集推理 + 自动打分写入 metrics.json
├── detect.py            # 单图检测可视化（画框 + 5 个关键点）
├── export_onnx.py       # 自动 RepVGG 融合校验 + FLOPs + ONNX 导出 + CPU 延迟测速
└── scripts/
    ├── prepare_data.sh  # 解压 ../datasets/widerface/raw/WIDER_{train,val}.zip
    ├── run_exp.sh       # 单实验全自动流水线（训练→评测→导出→测速→刷新对比表）
    ├── run_ablations.sh # 一键消融队列（smoke / backbone / neck_act / all）
    └── compare.py       # 汇总 runs/*/metrics.json 生成 Markdown/CSV 对比表
```

---

## 二、上云（RTX 3090：PyTorch 2.4.1 + CUDA 12.1 + Python 3.10）运行步骤

### 1. 安装依赖 & 解压数据
先把带 5 点标注的 `train/label.txt`（[Google Drive 下载链接](https://drive.google.com/file/d/1tU_IjyOwGQfGNUvZGwWWM4SwxKp2PUQ8/view?usp=sharing)）放到 `../datasets/widerface/original/train/label.txt`，然后执行：

```bash
pip install -r requirements.txt
bash scripts/prepare_data.sh
# 可选：编译 Cython 版 IoU 加速评测
cd widerface_evaluate && python3 setup.py build_ext --inplace && cd ..
```

### 2. 训练前先测一眼所有卷积块的 Params / FLOPs / CPU 延迟（无需训练，1 分钟看清量级）
```bash
for bb in mobilenet025 shufflev2 csp_c3 mbconv fused_mbconv repvgg convnext; do
    python3 export_onnx.py --backbone "$bb" --neck fpn_ssh --act relu --img-size 640
done
```

### 3. 1-Epoch 冒烟测试（验证训练 + RepVGG 融合 + 评测 + 导出 + 对比表全通）
```bash
EPOCHS=1 GROUP=smoke bash scripts/run_ablations.sh
```

### 4. 正式跑消融实验（在 `tmux` 中运行）
```bash
# 第一批：严格单变量对比 7 种 Backbone 卷积块（Neck/Head/Loss/Seed 全锁死）
EPOCHS=100 BATCH=32 GROUP=backbone bash scripts/run_ablations.sh

# 第二批：在胜出的 Backbone 上消融 Neck(C2f/CA)、激活函数(SiLU) 与 WingLoss
EPOCHS=100 BATCH=32 BASE_BB=csp_c3 GROUP=neck_act bash scripts/run_ablations.sh

# 随时查看自动生成的对比表（同时保存在 runs/summary.md 和 runs/summary.csv）
python3 scripts/compare.py
```

### 5. 查看训练曲线 & 单图可视化对比
```bash
tensorboard --logdir runs --port 6006
python3 detect.py --weights runs/A1_dsconv/weights/best.pt --image data/test.jpg --out runs/detect/a1.jpg
python3 detect.py --weights runs/A6_repvgg/weights/best.pt --image data/test.jpg --out runs/detect/a6.jpg
```
