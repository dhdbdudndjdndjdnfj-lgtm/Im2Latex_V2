import torch
import torch.nn as nn

from Encoder_large import conv_block, ResBlock


class CNN_encoder_fast(nn.Module):
    """Облегчённый энкодер: ResBlock'и работают на уменьшенных картах (в разы дешевле по операциям).

    Вход 1x128x512: /2 (32 кан.) -> /4 (64) -> /8 (128 + Res) -> 16x64 (256 + Res) -> 8x64 (512 + Res)
    Затем построчный BiLSTM, 2D позиции и Transformer по 512 токенам.
    """

    def __init__(self, enc_dim, blocks=(1, 2, 2), lstm_layers=2, tf_layers=4, n_heads=8,
                 dropout=0.1, max_h=32, max_w=128):
        super().__init__()
        b1, b2, b3 = blocks

        layers = conv_block(1, 32) + [nn.MaxPool2d(2, 2)]                                                 # 64x256
        layers += conv_block(32, 64) + [nn.MaxPool2d(2, 2)]                                               # 32x128
        layers += conv_block(64, 128) + [ResBlock(128, dropout) for _ in range(b1)] + [nn.MaxPool2d(2, 2)]  # 16x64
        layers += conv_block(128, 256) + [ResBlock(256, dropout) for _ in range(b2)] \
                  + [nn.MaxPool2d((2, 1), (2, 1))]                                                        # 8x64
        layers += conv_block(256, 512) + [ResBlock(512, dropout) for _ in range(b3)]
        layers += conv_block(512, enc_dim)
        self.cnn = nn.Sequential(*layers)

        D = enc_dim * 2
        self.enc_dim = D
        self.row_lstm = nn.LSTM(enc_dim, enc_dim, num_layers=lstm_layers, batch_first=True,
                                bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.row_embed = nn.Embedding(max_h, D)
        self.col_embed = nn.Embedding(max_w, D)

        if tf_layers > 0:
            layer = nn.TransformerEncoderLayer(d_model=D, nhead=n_heads, dim_feedforward=4 * D,
                                               dropout=dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=tf_layers,
                                                     norm=nn.LayerNorm(D), enable_nested_tensor=False)
        else:
            self.transformer = nn.Identity()

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.cnn(x)                      # [B, C, H, W]
        x = x.permute(0, 2, 3, 1)            # [B, H, W, C]
        B, H, W, C = x.shape

        x, _ = self.row_lstm(x.reshape(B * H, W, C))
        x = x.reshape(B, H, W, -1)

        rows = torch.arange(H, device=x.device)
        cols = torch.arange(W, device=x.device)
        x = x + self.row_embed(rows)[None, :, None, :] + self.col_embed(cols)[None, None, :, :]

        x = x.reshape(B, H * W, -1)
        return self.transformer(x)
