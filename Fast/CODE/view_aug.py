"""Просмотр аугментации: для нескольких формул слева оригинал, правее варианты после GPUAugment.
Сохраняет debug_images/aug_preview.png. Сначала посмотрите глазами, потом запускайте обучение."""
import os
import random

import numpy as np
import torch
from PIL import Image

from MultyDataset import IMG_H, IMG_W
from fast_data import CachedMathWriting, DEFAULT_CACHE_DIR
from augment import GPUAugment

N_SAMPLES = 8
N_VARIANTS = 4
STRENGTH = 1.0
SEED = 0
CACHE_DIR = DEFAULT_CACHE_DIR
OUT = "debug_images/aug_preview.png"


def to_pil(t):   # [1, H, W] (штрихи=1) -> картинка с чёрными штрихами на белом
    arr = ((1.0 - t[0].clamp(0, 1).cpu().numpy()) * 255).astype(np.uint8)
    return Image.fromarray(arr, "L")


def main():
    torch.manual_seed(SEED)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ds = CachedMathWriting("train", cache_dir=CACHE_DIR)
    aug = GPUAugment(strength=STRENGTH)

    gap = 6
    cols = 1 + N_VARIANTS
    sheet = Image.new("L", (cols * (IMG_W + gap) + gap, N_SAMPLES * (IMG_H + gap) + gap), 190)
    for r, i in enumerate(random.Random(SEED).sample(range(len(ds)), N_SAMPLES)):
        x, _ = ds[i]
        out = aug(x.unsqueeze(0).repeat(N_VARIANTS, 1, 1, 1))
        for c, tile in enumerate([x] + [out[k] for k in range(N_VARIANTS)]):
            sheet.paste(to_pil(tile), (gap + c * (IMG_W + gap), gap + r * (IMG_H + gap)))
    sheet.save(OUT)
    print(f"Сохранено: {OUT} (слева оригинал, правее {N_VARIANTS} аугментированных варианта)")


if __name__ == "__main__":
    main()
