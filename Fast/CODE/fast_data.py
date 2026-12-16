"""Быстрый конвейер данных: картинки обрабатываются ОДИН раз и кладутся в uint8-memmap на диске.

Дальше обучение читает готовые 128x512 из кэша (никакого PNG-декодирования, trim и resize в
каждой эпохе), а аугментация считается на GPU (augment.py).
Формат кэша: [N, 128, 512] uint8, значение = 255 - серый (штрихи яркие, фон 0), как в тензорах модели.
"""
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time

import numpy as np
import torch

import MultyDataset as md
from MultyDataset import Base_dataset, IMG_H, IMG_W

CACHE_VERSION = 1
_worker_data = None



def _local_cache_dir():
    return "/content/cache" if os.path.isdir("/content") else os.path.join(tempfile.gettempdir(), "formula_cache")


# Кэш по умолчанию всегда на ЛОКАЛЬНОМ диске (в Colab это /content/cache), а не рядом с кодом
DEFAULT_CACHE_DIR = _local_cache_dir()


def resolve_cache_dir(cache_dir):
    """Гарантирует, что кэш (~15 ГБ) не окажется на Google Диске.

    Относительный путь вроде "cache" считается от текущей папки, а если вы сделали %cd в папку проекта
    на Диске, кэш попадал бы на Диск и забивал его (на Диске тогда не хватает места для весов).
    Поэтому любой путь на Диске подменяется локальным.
    """
    path = os.path.realpath(os.path.abspath(os.path.expanduser(cache_dir)))
    markers = ("/content/drive", "/content/gdrive", "/mydrive/", "/shareddrives/")
    if any(m in (path.lower() + "/") for m in markers):
        local = _local_cache_dir()
        print(f"! Кэш не должен лежать на Google Диске ({path}). Использую локальный диск: {local}")
        return local
    return path


def cache_paths(cache_dir, split):
    cache_dir = resolve_cache_dir(cache_dir)
    tag = f"{split}_{IMG_H}x{IMG_W}_s{md.MAX_STRETCH}_p{md.PAD_PX}_v{CACHE_VERSION}"
    return os.path.join(cache_dir, tag + ".u8"), os.path.join(cache_dir, tag + ".json")


def _init_worker(split):
    global _worker_data
    from datasets import load_dataset
    _worker_data = load_dataset("deepcopy/MathWriting-Human")[split]


def _process_chunk(args):
    path, n, start, stop = args
    mm = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, IMG_H, IMG_W))
    for i in range(start, stop):
        img = _worker_data[i]["image"]
        canvas = Base_dataset.fit_to_canvas(Base_dataset.trim(Base_dataset.to_gray(img)))
        mm[i] = 255 - np.asarray(canvas, dtype=np.uint8)
    mm.flush()
    return stop - start


def build_cache(split, cache_dir=DEFAULT_CACHE_DIR, workers=None, chunk=500):
    cache_dir = resolve_cache_dir(cache_dir)
    path, meta = cache_paths(cache_dir, split)
    from datasets import load_dataset
    n = len(load_dataset("deepcopy/MathWriting-Human")[split])

    if os.path.exists(path) and os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            if json.load(f).get("n") == n:
                return path

    os.makedirs(cache_dir, exist_ok=True)
    need = n * IMG_H * IMG_W
    free = shutil.disk_usage(cache_dir).free
    print(f"Кэш '{split}': {n} картинок, {need / 1e9:.1f} ГБ (свободно {free / 1e9:.0f} ГБ)")
    if free < need * 1.05:
        raise RuntimeError("Не хватает места на диске для кэша")

    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, IMG_H, IMG_W))
    del mm
    workers = workers or os.cpu_count() or 1
    tasks = [(path, n, a, min(a + chunk, n)) for a in range(0, n, chunk)]

    t0, done = time.time(), 0
    with mp.Pool(workers, initializer=_init_worker, initargs=(split,)) as pool:
        for k in pool.imap_unordered(_process_chunk, tasks):
            done += k
            if (done // chunk) % 40 == 0 or done == n:
                print(f"  {done}/{n}  ({done / (time.time() - t0):.0f} картинок/с)")

    with open(meta, "w", encoding="utf-8") as f:
        json.dump({"n": n, "h": IMG_H, "w": IMG_W, "max_stretch": md.MAX_STRETCH,
                   "pad_px": md.PAD_PX, "version": CACHE_VERSION}, f)
    return path


class CachedMathWriting(Base_dataset):
    """MathWriting из кэша. Возвращает (картинка float [1,H,W] в [0,1], список токенов).
    Аугментации здесь нет (она делается на GPU в Trainer)."""

    def __init__(self, mode="train", cache_dir=DEFAULT_CACHE_DIR, vocab_path="mathwriting_vocab.json", workers=None):
        super().__init__(mode, aug=False)
        from datasets import load_dataset
        ds = load_dataset("deepcopy/MathWriting-Human")

        split = {"validate": "val"}.get(mode, mode)
        if split not in ds:
            raise ValueError(f"Unsupported mode '{mode}', доступны: {list(ds.keys())}")

        self._init_vocab(self.load_or_build_vocab(
            vocab_path, lambda: [self.tokenizer(f) for f in ds["train"]["latex"]]))

        self.formulas = ds[split]["latex"]
        self.targets = [self.encode(self.tokenizer(f)) for f in self.formulas]
        self.n = len(self.formulas)
        self.path = build_cache(split, cache_dir, workers)
        self._mm = None

    def _mmap(self):   # открываем лениво: отдельно в каждом процессе DataLoader
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(self.n, IMG_H, IMG_W))
        return self._mm

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        arr = np.array(self._mmap()[idx])                       # копия 128x512 uint8
        return torch.from_numpy(arr).unsqueeze(0).float().div_(255.0), self.targets[idx]
