"""Быстрое обучение на MathWriting. Все настройки меняются в блоке ниже, аргументы не нужны.

Первый запуск: один раз строится кэш картинок (десятки минут на CPU, ~15 ГБ на диске Colab),
дальше эпохи идут без декодирования PNG; аугментация считается на GPU.
Чекпоинты пишутся на Google Диск (если запуск в Colab).
"""
import glob
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from amp_utils import device
from augment import GPUAugment
from fast_data import CachedMathWriting, DEFAULT_CACHE_DIR
from Model import Model, Trainer

# ===================== НАСТРОЙКИ =====================
# --- сохранение ---
USE_DRIVE = True                                          # в Colab: смонтировать Google Диск и писать туда
DRIVE_DIR = "/content/drive/MyDrive/formula_checkpoints"  # папка с чекпоинтами на Диске
LOCAL_DIR = "checkpoints"                                 # куда писать, если Диска нет
CACHE_DIR = DEFAULT_CACHE_DIR   # кэш картинок (~15 ГБ) ВСЕГДА на локальном диске (/content/cache), не на Google Диске
RESUME = "auto"      # "auto" = продолжить с самого нового last.pth этой архитектуры; None = с нуля;
                     # или путь к конкретному last.pth

# --- данные ---
N_TRAIN = None       # сколько обучающих картинок брать (None = весь train; для проверки: 3200)
N_VAL = 1000         # val-примеров для проверки каждую эпоху (loss и метрики генерации)
WORKERS = 4          # процессов загрузки данных (картинки теперь читаются из кэша, 2-4 достаточно)

# --- обучение ---
EPOCHS = 20          # ОБЩЕЕ число эпох (по нему строится косинусное расписание LR)
BATCH = 32
LR = 2e-4            # пиковый LR (после прогрева 500 шагов затухает косинусом)
WARMUP_STEPS = 500
PATIENCE = 10        # эпох без улучшения метрики выбора до early stopping
SELECT_BY = "ed"     # по какой метрике выбирать best.pth: "ed", "em" или "loss"
COMPILE = True       # torch.compile энкодера (быстрее; при проблемах поставьте False)

# --- аугментация (на GPU) ---
AUGMENT = True
AUG_STRENGTH = 1.0   # 0 = выкл., 1 = обычная, >1 = сильнее

# --- модель ---
ARCH = "fast"        # "fast" (~34 млн), "large" (~50 млн, медленнее) или "small" (~8,5 млн)
ENC_DIM = 256
BLOCKS = (1, 2, 2)   # число residual-блоков в трёх стадиях CNN (для "large" было (1, 2, 4))
LSTM_LAYERS = 2
TF_LAYERS = 4        # слоёв Transformer в энкодере (для "large" было 6)
ENC_DROPOUT = 0.1
DROPOUT = 0.25       # dropout декодера
# =====================================================


def mount_drive():
    try:
        from google.colab import drive
    except ImportError:
        print("Это не Colab: Google Диск не монтируется, чекпоинты пишутся локально")
        return False
    if not os.path.isdir("/content/drive/MyDrive"):
        drive.mount("/content/drive")
    return True


def main():
    print(f"Device: {device}")
    on_drive = mount_drive() if USE_DRIVE else False
    ckpt_root = DRIVE_DIR if on_drive else LOCAL_DIR

    train_ds = CachedMathWriting(mode="train", cache_dir=CACHE_DIR)
    val_ds = CachedMathWriting(mode="val", cache_dir=CACHE_DIR)

    n_train = min(N_TRAIN or len(train_ds), len(train_ds))
    n_val = min(N_VAL or len(val_ds), len(val_ds))

    common = dict(collate_fn=train_ds.collate_fn, num_workers=WORKERS,
                  pin_memory=device.type == "cuda", persistent_workers=WORKERS > 0)
    if WORKERS > 0:
        common["prefetch_factor"] = 4
    train_loader = DataLoader(Subset(train_ds, range(n_train)), batch_size=BATCH,
                              shuffle=True, drop_last=True, **common)   # drop_last: фиксированные формы
    val_loader = DataLoader(Subset(val_ds, range(n_val)), batch_size=BATCH, shuffle=False, **common)

    print(f"Train: {n_train}, Val: {n_val}, Словарь: {len(train_ds.vocab)}, "
          f"шагов за эпоху: {len(train_loader)}")

    model = Model(vocab_size=len(train_ds.vocab), enc_dim=ENC_DIM, dropout=DROPOUT, arch=ARCH,
                  blocks=BLOCKS, lstm_layers=LSTM_LAYERS, tf_layers=TF_LAYERS,
                  enc_dropout=ENC_DROPOUT)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Параметров: {n_params:,} ({n_params / 1e6:.1f} млн), архитектура: {ARCH}")

    resume = RESUME
    if resume == "auto":
        found = sorted(glob.glob(os.path.join(ckpt_root, f"*_{ARCH}", "last.pth")), key=os.path.getmtime)
        resume = found[-1] if found else None
    ckpt_dir = (os.path.dirname(resume) if resume
                else os.path.join(ckpt_root, f"{time.strftime('%Y%m%d_%H%M%S')}_{ARCH}"))
    print(f"Чекпоинты: {ckpt_dir}" + (f" (продолжаем с {resume})" if resume else " (новый прогон)"))

    augment = GPUAugment(strength=AUG_STRENGTH).to(device) if AUGMENT else None

    trainer = Trainer(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, patience=PATIENCE,
                      ckpt_dir=ckpt_dir, vocab=train_ds.vocab, select_by=SELECT_BY,
                      augment=augment, schedule="cosine", warmup_steps=WARMUP_STEPS,
                      compile_encoder=COMPILE)

    print("\n--- Обучение ---")
    trainer.train(resume=resume)

    best = os.path.join(ckpt_dir, "best.pth")
    if os.path.exists(best):
        ckpt = torch.load(best, map_location="cpu")
        print(f"\nbest.pth: epoch={ckpt['epoch']}, критерий {ckpt.get('select_by')}: {ckpt.get('best_score')}")
        print(f"Путь для проверок: {best}")


if __name__ == "__main__":
    main()
