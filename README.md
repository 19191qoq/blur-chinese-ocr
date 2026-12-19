# 连续模糊中文截图识别模型

本仓库开源两个连续模糊中文单字识别模型及最小使用方法：

1. **`similar3_blur`** — `experiments/stage3_similar3/blur.safetensors`，通用连续模糊模型（general r2，step 9000）。
2. **`heavy_run3`** — `连续模糊识别/重度模糊专项/runs/heavy_run3/best_page.safetensors`，重度模糊专项模型（step 4000）。

两者共用 3796 类词表（GB2312 汉字 + 标点、常用语气词及少量扩展字）、同一个 3,509,972 参数的小型卷积网络 `Net`，只做**单字分类**：输入 16×16 灰度块，输出 3796 类概率。仅针对连续模糊（高斯/运动模糊、缩小放大、JPEG 等），不包含方块马赛克训练。

## 模型文件

| 模型 | 权重文件 | 来源/检查点 | 参数量 | 大小 | SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `similar3_blur` | `models/similar3_blur/model.safetensors` | stage3_similar3 general r2, step 9000（原 `blur.safetensors`） | 3,509,972 | 7,028,512 B | `30b8a30bca20a51ecac45b940a9d64dfbaa725f74967dff1c2d89129b242e92e` |
| `heavy_run3` | `models/heavy_run3/model.safetensors` | 重度模糊专项 heavy_run3, `best_page` step 4000 | 3,509,972 | 7,028,512 B | `6857d5b586333ce8aa58ba1910e18de25702bcd139296988e357dfe6a6e9da2b` |

每个模型目录下的 `model.json` 含 3796 类词表和元信息。

### 输入格式

模型输入为 `(N, 1, 16, 16)`：在原图上按字格中心 `(cx, cy)` 与字距 `pitch` 用 `grid_sample` 采样 16×16 网格，再取反灰度 `(255 - gray) / 255`；模型内部会做逐样本标准化。`infer.py` 已按训练时的预处理封装好。

## 评估结果

以下均为**合成留出页/单字集**上的指标，不代表真实截图的识别率。

### similar3_blur（stage3_similar3 general r2）

留出页评估（n=16000 字格）：**Top-1 73.47%，Top-5 87.50%**。

分字体 Top-1 差异较大，约 45.09%（simkai.ttf）到 96.23%（Noto Sans SC Regular）；STSONG 53.66%、STFANGSO 52.54%、simhei 80.66%、msyh 88.57%。

### heavy_run3（重度模糊专项）

- 训练：从 heavy_run2 `best_page`（step 5400）继续，4000 步，batch 1024，`lr_max=1e-4`；训练页 2160、留出页 240，仅连续模糊。
- `best_page`（step 4000）评估：合成单字留出 Top-1 **87.20%**、Top-5 **98.16%**；留出页 Top-1 **45.80%**、Top-5 **61.43%**（n=4000）。
- 另存 `best_holdout`（step 3800）：合成单字留出 Top-1 90.23%、Top-5 98.97%，留出页 Top-1 38.45%、Top-5 54.38%。

## 文件

| 路径 | 说明 |
| --- | --- |
| `models/similar3_blur/` | 通用连续模糊模型权重 + `model.json` |
| `models/heavy_run3/` | 重度模糊专项模型权重 + `model.json` |
| `net.py` | 网络定义 `Net` |
| `infer.py` | `Reader`：字格采样、单图/单字推理 |
| `predict.py` | 命令行示例 |
| `requirements.txt` | Python 依赖 |
| `LICENSE` | MIT 许可 |

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使用方法

### 1. Python：整图 + 字格坐标

模型是单字分类器，需要自行提供每个字格的中心坐标和字距（单位：原图像素）。

```python
import numpy as np
from infer import Reader, read_gray

# 选择模型："similar3_blur"（通用连续模糊）或 "heavy_run3"（重度模糊）
reader = Reader("similar3_blur")

gray = read_gray("screenshot.png")    # H×W uint8 灰度图

# 每个字格中心 [x, y]
centers = np.array([
    [123.4, 43.5],
    [153.3, 43.5],
    [183.2, 43.5],
], dtype=np.float32)
pitch = 29.9                          # 字距，标量或每个字一个值的数组

cands = reader.predict(gray, centers, pitch, topk=5)
text = "".join(c[0][0] for c in cands)
print(text)
for c in cands:
    print(c)                          # [(字, 概率), ...]
```

需要所有对齐假设的原始对数概率时用 `scores(gray, centers, pitch)`，返回形状 `(T, N, 3796)`（`T` 为 `transforms` 个数，默认 1）。

### 2. Python：单字裁剪图

输入浅色背景、深色文字的单个字裁剪图，程序会缩放到 16×16、取反后分类：

```python
from infer import Reader, read_gray

reader = Reader("heavy_run3")
print(reader.predict_patch(read_gray("char.png"), topk=5))
```

裁剪对齐会明显影响结果，建议优先用上面的字格坐标模式。

### 3. 命令行

```bash
# 单字裁剪图，默认 similar3_blur
python predict.py char.png --topk 5

# 重度模糊专项模型
python predict.py char.png --model heavy_run3 --topk 5

# 整图 + centers.json（[[x, y], ...]）+ 字距
python predict.py screenshot.png --centers centers.json --pitch 30 --topk 5

# 重度模糊模型整图
python predict.py screenshot.png --model heavy_run3 --centers centers.json --pitch 30 --json result.json
```

输出示例：

```text
000 (123.4,43.5)  抑:0.999 仰:0.000 ...
top1: 抑郁、焦虑...
```

## 局限

- 本仓库不包含文字定位/切行代码，`centers` 与 `pitch` 需要调用方给出（可从原图按等距字格估算）。
- 两个模型的指标都来自合成留出数据；真实截图的准确率未知。
- 对齐敏感，`centers`/`pitch` 偏差会造成明显错字；单字裁剪模式的近似缩放与训练时的 `grid_sample` 并非完全一致。
- `heavy_run3` 是重度模糊专项微调；`similar3_blur` 是通用连续模糊版本，两者留出集不同，指标不能直接横向比较。
- 仅针对浅底深字、等距汉字排版训练；其它场景效果会下降。

## 许可

代码与权重按 [MIT License](LICENSE) 发布。
