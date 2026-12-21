"""Общие настройки устройства и смешанной точности."""
import torch

PREFER_BF16 = False   

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
AMP_DTYPE = torch.bfloat16 if (USE_AMP and PREFER_BF16 and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16

if USE_AMP:
    torch.backends.cudnn.benchmark = True            
    torch.backends.cuda.matmul.allow_tf32 = True     
    torch.backends.cudnn.allow_tf32 = True


def autocast():
    return torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=USE_AMP)
