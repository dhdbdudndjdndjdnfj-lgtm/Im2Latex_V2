import torch
import torch.nn as nn
import torch.nn.functional as F


class Self_CrossAttention(nn.Module):
    """Single-head self- и cross-attention.

    Используется F.scaled_dot_product_attention: масштабирование идёт внутри ядра
    (нет переполнения fp16), каузальная маска строится сама (is_causal).
    """

    def __init__(self, enc_dim, dropout=0.25):
        super().__init__()

        self.Q_self = nn.Linear(enc_dim, enc_dim)
        self.K_self = nn.Linear(enc_dim, enc_dim)
        self.V_self = nn.Linear(enc_dim, enc_dim)

        self.Q_cross = nn.Linear(enc_dim, enc_dim)
        self.K_cross = nn.Linear(enc_dim, enc_dim)
        self.V_cross = nn.Linear(enc_dim, enc_dim)

        self.enc_dim = enc_dim
        self.dropout_p = dropout

    def forward_self(self, x):
        """Каузальный self-attention для обучения: x [B, L, D]."""
        q, k, v = self.Q_self(x), self.K_self(x), self.V_self(x)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def forward_self_step(self, x, cache=None):
        """Один шаг генерации с кэшем K, V. x [B, 1, D], cache = (K, V) или None."""
        q, k, v = self.Q_self(x), self.K_self(x), self.V_self(x)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=1)
            v = torch.cat([cache[1], v], dim=1)
        out = F.scaled_dot_product_attention(q, k, v)
        return out, (k, v)

    def cross_kv(self, x_enc):
        """K и V для cross-attention. При генерации считаются один раз, а не на каждом шаге."""
        return self.K_cross(x_enc), self.V_cross(x_enc)

    def forward_cross(self, x_dec, x_enc=None, kv=None):
        q = self.Q_cross(x_dec)
        k, v = kv if kv is not None else self.cross_kv(x_enc)
        p = self.dropout_p if self.training else 0.0
        return F.scaled_dot_product_attention(q, k, v, dropout_p=p)
