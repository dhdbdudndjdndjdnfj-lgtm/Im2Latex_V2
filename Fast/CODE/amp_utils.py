"""Общие настройки устройства и смешанной точности."""
import torch

PREFER_BF16 = False   # True: bf16 вместо fp16 на A100/H100 (GradScaler не нужен). По умолчанию fp16, он проверен.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
AMP_DTYPE = torch.bfloat16 if (USE_AMP and PREFER_BF16 and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16

if USE_AMP:
    torch.backends.cudnn.benchmark = True            # вход фиксирован: cudnn подбирает быстрые алгоритмы
    torch.backends.cuda.matmul.allow_tf32 = True     # TF32 там, где остаётся fp32
    torch.backends.cudnn.allow_tf32 = True


def autocast():
    return torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=USE_AMP)
