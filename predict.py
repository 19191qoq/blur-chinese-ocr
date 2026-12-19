#!/usr/bin/env python3
"""CLI for the continuous-blur Chinese character classifiers.

Examples:
  # 单字裁剪图（浅色背景、深色字）
  python predict.py char.png --topk 5

  # 指定重度模糊专项模型
  python predict.py char.png --model heavy_run3 --topk 5

  # 整图 + 字格中心（像素坐标）+ 字距；centers.json 为 [[x, y], ...]
  python predict.py page.png --centers centers.json --pitch 30 --topk 5
"""
import argparse
import json
from pathlib import Path

import numpy as np

from infer import MODELS, Reader, read_gray


def main():
    ap = argparse.ArgumentParser(description="continuous-blur Chinese character classifier")
    ap.add_argument("image", type=Path, help="grayscale/color screenshot or single-character crop")
    ap.add_argument("--model", choices=list(MODELS), default="similar3_blur",
                    help="similar3_blur = general continuous blur; heavy_run3 = heavy blur specialist")
    ap.add_argument("--centers", type=Path, help="JSON list of [x, y] character cell centers (pixels)")
    ap.add_argument("--pitch", type=float, default=30.0, help="character pitch in pixels (default 30)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", type=Path, help="optional output JSON path")
    args = ap.parse_args()

    reader = Reader(weights=args.model, device=args.device)
    gray = read_gray(args.image)

    if args.centers:
        centers = np.asarray(json.loads(args.centers.read_text(encoding="utf-8")), dtype=np.float32)
        if centers.ndim == 1:
            centers = centers[None, :]
        cands = reader.predict(gray, centers, args.pitch, topk=args.topk)
        text = "".join(c[0][0] for c in cands)
        for i, ((x, y), c) in enumerate(zip(centers, cands)):
            s = " ".join(f"{ch}:{p:.3f}" for ch, p in c)
            print(f"{i:03d} ({x:.1f},{y:.1f})  {s}")
        print("top1:", text)
        data = {
            "image": str(args.image),
            "model": args.model,
            "pitch": args.pitch,
            "top1_text": text,
            "cells": [
                {"index": i, "center": [float(x), float(y)],
                 "candidates": [[ch, p] for ch, p in c]}
                for i, ((x, y), c) in enumerate(zip(centers, cands))
            ],
        }
    else:
        c = reader.predict_patch(gray, topk=args.topk)
        print(" ".join(f"{ch}:{p:.3f}" for ch, p in c))
        data = {
            "image": str(args.image),
            "model": args.model,
            "mode": "single_patch",
            "candidates": [[ch, p] for ch, p in c],
        }

    if args.json:
        args.json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
