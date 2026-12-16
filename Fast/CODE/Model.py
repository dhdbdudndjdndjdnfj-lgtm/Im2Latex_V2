import math
import os
import shutil
import tempfile
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from amp_utils import device, autocast, USE_SCALER
from Encoder import CNN_encoder
from Encoder_large import CNN_encoder_large
from Encoder_fast import CNN_encoder_fast
from Decoder import Decoder
from loss import loss_fn
from validate import validate, evaluate_generation
from early_stoping import early_stop
from checkpoints import save_checkpoint, load_checkpoint


# Если на Диске не удалось записать чекпоинт (нет места, обрыв), копия пишется сюда
FALLBACK_DIR = "/content/checkpoints_local" if os.path.isdir("/content") \
    else os.path.join(tempfile.gettempdir(), "checkpoints_local")


class Model(nn.Module):
    def __init__(self, vocab_size, enc_dim, dropout=0.25, arch="small",
                 blocks=(1, 2, 4), lstm_layers=2, tf_layers=6, enc_dropout=0.1):
        """arch="small": первый энкодер (старые чекпоинты); "large": тяжёлый ResNet+BiLSTM+Transformer;
        "fast": облегчённый вариант large (рекомендуется). dropout это dropout декодера."""
        super().__init__()
        self.config = {"vocab_size": vocab_size, "enc_dim": enc_dim, "dropout": dropout}

        if arch == "small":
            self.encoder = CNN_encoder(enc_dim=enc_dim)
        elif arch in ("large", "fast"):
            self.config.update(arch=arch, blocks=list(blocks), lstm_layers=lstm_layers,
                               tf_layers=tf_layers, enc_dropout=enc_dropout)
            cls = CNN_encoder_large if arch == "large" else CNN_encoder_fast
            self.encoder = cls(enc_dim, blocks=tuple(blocks), lstm_layers=lstm_layers,
                               tf_layers=tf_layers, dropout=enc_dropout)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.decoder = Decoder(enc_dim * 2, vocab_size=vocab_size, dropout=dropout)

    def forward(self, image, x_tokens):
        x_enc = self.encoder(image)
        return self.decoder(x_tokens, x_enc)

    def predict(self, image, max_len=200, beam_size=1, alpha=0.7):
        """image [B, 1, H, W] -> список списков id токенов (без <start>/<end>).
        beam_size=1: жадная генерация, >1: beam search (alpha: нормировка на длину)."""
        was_training = self.training
        self.eval()
        with torch.inference_mode():
            x_enc = self.encoder(image)
            if beam_size > 1:
                tokens = self.decoder.generate_beam(x_enc, beam_size=beam_size,
                                                    max_len=max_len, alpha=alpha)
            else:
                tokens = self.decoder.generate(x_enc, max_len=max_len)
        if was_training:
            self.train()
        return tokens


class Trainer:
    def __init__(self, model, train_loader, val_loader=None, epochs=100, lr=1e-4,
                 weight_decay=1e-2, clip_norm=1.0, patience=5, ckpt_dir=None, vocab=None,
                 select_by="ed", gen_batch=128, gen_max_len=150, augment=None,
                 schedule="cosine", warmup_steps=500, min_lr_ratio=0.02, compile_encoder=False):
        """select_by: по какой метрике выбирать лучший чекпоинт и останавливать обучение:
            "ed" (норм. edit distance), "em" (exact match), "loss" (val loss).
        schedule: "cosine" (прогрев + плавное снижение до min_lr_ratio*lr за все epochs, шаг на батч)
                  или "plateau" (снижение вдвое при застое val loss).
        augment: модуль аугментации на GPU (например GPUAugment) или None.
        compile_encoder: torch.compile для энкодера (ускорение; первая итерация долгая)."""
        # channels_last: свёртки в смешанной точности на GPU считаются быстрее
        self.model = model.to(device=device, memory_format=torch.channels_last)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.clip_norm = clip_norm
        self.ckpt_dir = ckpt_dir
        self.vocab = vocab
        self.select_by = select_by
        self.gen_max_len = gen_max_len
        self.patience = patience
        self.augment = augment
        self.schedule = schedule
        self.best_val_loss = float("inf")
        self.best_score = float("inf")
        self.val_size = len(val_loader.dataset) if val_loader is not None else 0
        self.total_steps = epochs * len(train_loader)
        # размер чекпоинта: веса + 2 состояния Adam в fp32 (с запасом)
        self.ckpt_size_est = sum(p.numel() for p in model.parameters()) * 12 * 1.1

        if compile_encoder and device.type == "cuda" and hasattr(self.model.encoder, "compile"):
            import torch._dynamo as dynamo   # именно «as dynamo»: иначе имя torch станет локальным
            dynamo.config.suppress_errors = True   # при сбое компиляции работаем без неё
            self.model.encoder.compile()                  # in-place: ключи state_dict не меняются

        # weight decay не применяем к bias, нормализациям и эмбеддингам
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "embed" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, fused=(device.type == "cuda"),
        )

        self.scheduler = None
        if schedule == "cosine":
            total = max(1, epochs * len(train_loader))

            def lr_lambda(step):
                if step < warmup_steps:
                    return (step + 1) / warmup_steps
                t = min(1.0, (step - warmup_steps) / max(1, total - warmup_steps))
                return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        elif schedule == "plateau" and val_loader is not None:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=2)

        self.gen_loader = None
        if val_loader is not None:   # отдельный loader с большим батчем для быстрой генерации
            self.gen_loader = DataLoader(val_loader.dataset, batch_size=gen_batch, shuffle=False,
                                         collate_fn=val_loader.collate_fn)
        self.early = early_stop(patience=patience)

    def _score(self, val_loss, m):
        """Меньше = лучше."""
        if self.select_by == "loss":
            return val_loss
        if self.select_by == "em":
            return -m["exact_match"]
        return m["norm_edit_distance"]

    def train_epoch(self, scaler):
        self.model.train()
        total_loss = torch.zeros((), device=device)
        count, skipped, n_img = 0, 0, 0

        for image, formula in self.train_loader:
            image = image.to(device, non_blocking=True)
            formula = formula.to(device, non_blocking=True)
            if self.augment is not None:
                image = self.augment(image)

            x_tokens = formula[:, :-1]
            y_tokens = formula[:, 1:]

            self.optimizer.zero_grad(set_to_none=True)

            with autocast():
                logits = self.model(image, x_tokens)
                loss = loss_fn(logits, y_tokens)

            if not torch.isfinite(loss):
                skipped += 1
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
            scaler.step(self.optimizer)
            scaler.update()
            if self.schedule == "cosine":
                self.scheduler.step()

            total_loss += loss.detach()
            count += 1
            n_img += image.size(0)

        if skipped:
            print(f"  ! пропущено батчей с нечисловым loss: {skipped}")
        self.last_n_img = n_img
        return (total_loss / max(count, 1)).item()

    def _save(self, name, scaler, epoch):
        """Сохраняет чекпоинт. Ошибка записи (нет места на Диске, обрыв) НЕ роняет обучение:
        печатается предупреждение и пишется копия на локальный диск. Возвращает путь или None."""
        if self.ckpt_dir is None:
            return None
        extra = {"best_score": self.best_score, "select_by": self.select_by,
                 "val_size": self.val_size, "total_steps": self.total_steps}

        def write(directory):
            path = os.path.join(directory, name)
            save_checkpoint(path, self.model, self.optimizer, scaler, epoch, self.best_val_loss,
                            vocab=self.vocab, scheduler=self.scheduler, early=self.early,
                            config=getattr(self.model, "config", None), extra=extra)
            return path

        try:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            free = shutil.disk_usage(self.ckpt_dir).free
            if free < self.ckpt_size_est * 2.2:   # во время замены нужны старый файл и временный
                print(f"  ! Мало места для чекпоинта: свободно {free / 1e9:.1f} ГБ, "
                      f"нужно около {self.ckpt_size_est * 2.2 / 1e9:.1f} ГБ ({self.ckpt_dir})")
            return write(self.ckpt_dir)
        except Exception as ex:
            print(f"  ! НЕ УДАЛОСЬ сохранить {name} в {self.ckpt_dir}: {ex}")
            try:
                path = write(os.path.join(FALLBACK_DIR, os.path.basename(self.ckpt_dir)))
                print(f"  Копия записана локально: {path} (потом перенесите её на Диск)")
                return path
            except Exception as ex2:
                print(f"  ! Не удалось сохранить и локально: {ex2}")
                return None

    def train(self, resume=None):
        scaler = torch.amp.GradScaler(device.type, enabled=USE_SCALER)
        start_epoch = 0

        if resume:
            ckpt = load_checkpoint(resume, self.model, self.optimizer, scaler,
                                   self.scheduler, self.early, device)
            start_epoch = ckpt["epoch"] + 1
            self.best_val_loss = ckpt["best_val_loss"]
            if ckpt.get("select_by") == self.select_by and ckpt.get("val_size") == self.val_size:
                self.best_score = ckpt.get("best_score", float("inf"))
            else:   # другая метрика или другой размер val: прежние оценки несравнимы, начинаем отсчёт заново
                print("  Метрика выбора или размер val изменились: рекорд best.pth и early stopping сброшены")
                self.best_score = float("inf")
                self.early = early_stop(patience=self.patience)
            if ckpt.get("total_steps") not in (None, self.total_steps):
                print(f"  ! Расписание LR строилось на {ckpt.get('total_steps')} шагов, сейчас {self.total_steps}: "
                      f"LR продолжится с чужой точки расписания")
            print(f"Возобновление с эпохи {start_epoch}")

        for epoch in range(start_epoch, self.epochs):
            t0 = time.time()
            train_loss = self.train_epoch(scaler)
            t_train = time.time() - t0
            msg = f"Epoch {epoch}: train={train_loss:.4f}"
            stop = False

            if self.val_loader is not None:
                val_loss = validate(self.model, self.val_loader, device)
                m = evaluate_generation(self.model, self.gen_loader, device, max_len=self.gen_max_len)
                score = self._score(val_loss, m)
                msg += (f", val={val_loss:.4f}, EM={m['exact_match']:.3f}, "
                        f"ED={m['norm_edit_distance']:.3f}")

                if self.schedule == "plateau":
                    self.scheduler.step(val_loss)
                self.best_val_loss = min(self.best_val_loss, val_loss)

                if score < self.best_score:
                    self.best_score = score
                    self._save("best.pth", scaler, epoch)
                    msg += f"  [saved best by {self.select_by}]"

                stop = self.early.step(score)

            msg += (f", lr={self.optimizer.param_groups[0]['lr']:.1e}, "
                    f"{self.last_n_img / max(t_train, 1e-9):.0f} img/s, {time.time() - t0:.0f}s")
            print(msg)

            saved = self._save("last.pth", scaler, epoch)
            if saved:
                print(f"  last.pth сохранён ({os.path.getsize(saved) / 1e6:.0f} МБ): {saved}")

            if stop:
                print(f"Early stopping at epoch {epoch}")
                break

        return self.best_val_loss