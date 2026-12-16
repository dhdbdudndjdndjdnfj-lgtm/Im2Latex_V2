import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GPUAugment(nn.Module):
    """Батчевая аугментация на GPU (нет нагрузки на CPU).

    Вход x: [B, 1, H, W] float в [0, 1], штрихи = 1, фон = 0.
    Геометрия (одно преобразование за раз): масштаб, лёгкая анизотропия, поворот, наклон (shear),
    сдвиг и плавные упругие искажения. Преобразование считается вокруг центра чернил и
    ограничивается так, чтобы формула целиком оставалась в кадре (штрихи не обрезаются).
    Затем: утолщение штрихов, размытие, яркость и шум. Часть примеров остаётся чистой.
    strength: общий множитель силы (0 = без аугментации).
    """

    def __init__(self, strength=1.0, margin=6, p_clean=0.1):
        super().__init__()
        self.strength = strength
        self.margin = margin
        self.p_clean = p_clean
        k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.0
        self.register_buffer("blur_kernel", k.view(1, 1, 3, 3), persistent=False)

    @torch.no_grad()
    def forward(self, x):
        B, _, H, W = x.shape
        dev = x.device
        s = self.strength
        m = float(self.margin)
        orig = x

        def U(lo, hi):
            return lo + (hi - lo) * torch.rand(B, device=dev)

        # ---------- прямоугольник чернил ----------
        ink = x[:, 0] > 0.1
        cols, rows = ink.any(dim=1), ink.any(dim=2)           # [B, W], [B, H]

        def extent(mask, n):
            idx = torch.arange(n, device=dev).expand(B, n)
            lo = torch.where(mask, idx, torch.full_like(idx, n)).min(dim=1).values
            hi = torch.where(mask, idx, torch.full_like(idx, -1)).max(dim=1).values
            has = mask.any(dim=1)                              # пустая картинка: берём весь кадр
            lo = torch.where(has, lo, torch.zeros_like(lo))
            hi = torch.where(has, hi, torch.full_like(hi, n - 1))
            return lo.float(), hi.float()

        x0, x1 = extent(cols, W)
        y0, y1 = extent(rows, H)
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

        # ---------- матрица M = R * Shear * Scale ----------
        sc = 1 + (U(0.85, 1.15) - 1) * s
        sx = sc * (1 + U(-0.08, 0.08) * s)
        sy = sc * (1 + U(-0.08, 0.08) * s)
        ang = U(-3.0, 3.0) * s * math.pi / 180
        shear = U(-0.2, 0.2) * s
        cos, sin = torch.cos(ang), torch.sin(ang)
        m00 = cos * sx
        m01 = (cos * shear - sin) * sy
        m10 = sin * sx
        m11 = (sin * shear + cos) * sy

        # размеры преобразованного прямоугольника; при необходимости уменьшаем, чтобы влез в кадр
        ew = m00.abs() * bw + m01.abs() * bh
        eh = m10.abs() * bw + m11.abs() * bh
        r = torch.minimum(torch.ones_like(ew),
                          torch.minimum((W - 2 * m) / ew.clamp(min=1.0), (H - 2 * m) / eh.clamp(min=1.0)))
        m00, m01, m10, m11 = m00 * r, m01 * r, m10 * r, m11 * r
        ew, eh = ew * r, eh * r

        # ---------- новое положение центра (сдвиг), не выходя за кадр ----------
        dx = U(-0.03, 0.03) * W * s
        dy = U(-0.08, 0.08) * H * s
        dcx = torch.maximum(torch.minimum(cx + dx, (W - 1) - m - ew / 2), m + ew / 2)
        dcy = torch.maximum(torch.minimum(cy + dy, (H - 1) - m - eh / 2), m + eh / 2)

        # ---------- обратное отображение (выход -> вход) в пикселях ----------
        det = m00 * m11 - m01 * m10
        i00, i01, i10, i11 = m11 / det, -m01 / det, -m10 / det, m00 / det
        t0 = cx - (i00 * dcx + i01 * dcy)
        t1 = cy - (i10 * dcx + i11 * dcy)

        one, zero = torch.ones(B, device=dev), torch.zeros(B, device=dev)
        A = torch.stack([torch.stack([i00, i01, t0], dim=1),
                         torch.stack([i10, i11, t1], dim=1),
                         torch.stack([zero, zero, one], dim=1)], dim=1)          # [B, 3, 3]
        Tp = torch.tensor([[W / 2, 0, W / 2 - 0.5], [0, H / 2, H / 2 - 0.5], [0, 0, 1]], device=dev)
        Tn = torch.tensor([[2 / W, 0, 1 / W - 1], [0, 2 / H, 1 / H - 1], [0, 0, 1]], device=dev)
        theta = (Tn @ A @ Tp)[:, :2, :]                                          # [B, 2, 3]
        grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)

        # ---------- плавные упругие искажения ----------
        amp = 2.0 * s
        if amp > 0:
            flow = torch.randn(B, 2, 3, 9, device=dev) * amp
            flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=True)
            flow = torch.stack([flow[:, 0] * (2.0 / W), flow[:, 1] * (2.0 / H)], dim=-1)
            grid = grid + flow

        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        # ---------- «фотометрия» ----------
        def flag(p):
            return (torch.rand(B, device=dev) < min(1.0, p * s)).view(B, 1, 1, 1)

        x = torch.where(flag(0.25), F.max_pool2d(x, 3, 1, 1), x)                       # утолщение штрихов
        x = torch.where(flag(0.15), F.conv2d(x, self.blur_kernel, padding=1), x)       # лёгкое размытие
        factor = torch.where(flag(0.5), U(0.75, 1.0).view(B, 1, 1, 1), torch.ones(B, 1, 1, 1, device=dev))
        x = x * factor                                                                  # слабее чернила
        sigma = U(0.005, 0.04).view(B, 1, 1, 1) * flag(0.3).float()
        x = (x + torch.randn_like(x) * sigma).clamp(0.0, 1.0)                          # шум

        keep = (torch.rand(B, device=dev) < self.p_clean).view(B, 1, 1, 1)
        return torch.where(keep, orig, x)
