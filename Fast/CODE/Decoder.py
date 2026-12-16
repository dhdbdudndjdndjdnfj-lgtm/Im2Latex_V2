import torch
import torch.nn as nn
from Attention import Self_CrossAttention

PAD_ID, START_ID, END_ID = 0, 1, 2


class Decoder(nn.Module):

    def __init__(self, embed_dim, vocab_size=2227, dropout=0.25):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embed_dim, embed_dim, batch_first=True)
        self.attention = Self_CrossAttention(embed_dim, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(2 * embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.embed_dim = embed_dim

    def forward(self, x_tokens, x_enc):
        emb = self.embedding(x_tokens)
        out, _ = self.lstm(emb)

        # residual + LayerNorm вокруг каузального self-attention
        self_out = self.norm(out + self.attention.forward_self(out))
        context = self.attention.forward_cross(self_out, x_enc)

        combined = self.dropout(torch.cat([self_out, context], dim=-1))
        return self.fc(combined)

    # Для инференса (жадная генерация, поддерживает batch > 1)
    def generate(self, x_enc, max_len=200):
        """Возвращает список списков id токенов без <start> и <end>."""
        B = x_enc.size(0)
        device = x_enc.device
        kv = self.attention.cross_kv(x_enc)   # K, V энкодера считаем один раз

        token = torch.full((B, 1), START_ID, dtype=torch.long, device=device)
        hidden = None   # (h, c) LSTM переносится между шагами
        cache = None    # K, V self-attention
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated = []

        for _ in range(max_len):
            emb = self.embedding(token)
            out, hidden = self.lstm(emb, hidden)

            sa, cache = self.attention.forward_self_step(out, cache)
            self_out = self.norm(out + sa)
            context = self.attention.forward_cross(self_out, kv=kv)

            logits = self.fc(torch.cat([self_out, context], dim=-1))
            next_token = logits[:, -1].argmax(dim=-1)
            next_token = next_token.masked_fill(finished, PAD_ID)
            generated.append(next_token)

            finished = finished | (next_token == END_ID)
            if finished.all():
                break
            token = next_token.unsqueeze(1)

        seqs = torch.stack(generated, dim=1).tolist()
        result = []
        for s in seqs:
            if END_ID in s:
                s = s[:s.index(END_ID)]
            result.append(s)
        return result

    @torch.no_grad()
    def generate_beam(self, x_enc, beam_size=5, max_len=200, alpha=0.7):
        """Beam search с батчем. Возвращает список списков id (без <start>/<end>), формат как у generate.

        Оценка луча = сумма log-вероятностей. Для отбора и финального выбора она делится на
        длина**alpha (alpha=0 без нормировки, 1 среднее по токенам). Завершённые лучи остаются
        в наборе с неизменной оценкой (дальше продолжаются только токеном PAD).
        beam_size=1 даёт жадную генерацию (с запретом PAD).
        """
        B = x_enc.size(0)
        K = beam_size
        device = x_enc.device

        # K, V энкодера считаем один раз и размножаем на K лучей
        kv = tuple(t.repeat_interleave(K, dim=0) for t in self.attention.cross_kv(x_enc))

        token = torch.full((B * K, 1), START_ID, dtype=torch.long, device=device)
        scores = torch.zeros(B, K, device=device)
        scores[:, 1:] = float("-inf")            # в начале активен только первый луч
        scores = scores.view(B * K)
        lengths = torch.zeros(B * K, dtype=torch.long, device=device)
        finished = torch.zeros(B * K, dtype=torch.bool, device=device)
        seqs = torch.zeros(B * K, 0, dtype=torch.long, device=device)
        hidden, cache = None, None
        batch_offset = (torch.arange(B, device=device) * K).unsqueeze(1)   # [B, 1]

        for _ in range(max_len):
            emb = self.embedding(token)
            out, hidden = self.lstm(emb, hidden)
            sa, cache = self.attention.forward_self_step(out, cache)
            self_out = self.norm(out + sa)
            context = self.attention.forward_cross(self_out, kv=kv)
            logits = self.fc(torch.cat([self_out, context], dim=-1))[:, -1]

            logp = torch.log_softmax(logits.float(), dim=-1)      # [B*K, V]
            V = logp.size(-1)
            logp[:, PAD_ID] = float("-inf")                       # PAD не бывает «настоящим» токеном
            if finished.any():
                logp[finished] = float("-inf")                    # завершённый луч: только PAD, оценка не меняется
                logp[finished, PAD_ID] = 0.0

            cand = scores.unsqueeze(1) + logp                     # [B*K, V] суммы log-вероятностей
            new_len = lengths + (~finished).long()                # длина после этого шага
            cand_norm = cand / new_len.clamp(min=1).float().pow(alpha).unsqueeze(1)

            top_norm, top_idx = cand_norm.view(B, K * V).topk(K, dim=-1)     # [B, K]
            beam_idx = torch.div(top_idx, V, rounding_mode="floor")          # из какого луча
            tok_idx = top_idx % V                                            # какой токен
            parent = (beam_idx + batch_offset).view(-1)                      # индекс родителя в [B*K]
            token_next = tok_idx.view(-1)

            scores = cand.view(B, K * V).gather(1, top_idx).view(-1)         # сырые суммы
            seqs = torch.cat([seqs[parent], token_next.unsqueeze(1)], dim=1)
            lengths = new_len[parent]
            finished = finished[parent] | (token_next == END_ID)

            h, c = hidden                                                    # состояния родителей
            hidden = (h[:, parent].contiguous(), c[:, parent].contiguous())
            cache = (cache[0][parent], cache[1][parent])
            token = token_next.unsqueeze(1)

            if finished.all():
                break

        final = scores / lengths.clamp(min=1).float().pow(alpha)
        best = final.view(B, K).argmax(dim=1) + torch.arange(B, device=device) * K
        result = []
        for s in seqs[best].tolist():
            if END_ID in s:
                s = s[:s.index(END_ID)]
            result.append([t for t in s if t != PAD_ID])
        return result
