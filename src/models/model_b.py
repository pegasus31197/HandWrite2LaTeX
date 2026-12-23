"""DenseNet + GRU with spatial coverage attention."""

import torch
from torch import nn

from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID
from src.models.base import Recognizer
from src.models.beam_search import beam_search
from src.models.encoder import DenseNetEncoder


class AttentionGRURecognizer(Recognizer):
    @classmethod
    def from_config(cls, config, vocab):
        return cls(vocab, **{k: v for k, v in config.items() if k != "name"})

    def __init__(
        self, vocab, embed_dim=256, hidden_dim=256, attn_dim=256, coverage_kernel=5, dropout=0.3
    ):
        super().__init__()
        if coverage_kernel < 1 or coverage_kernel % 2 == 0:
            raise ValueError("coverage_kernel must be positive and odd")
        self.vocab = vocab
        self.encoder = DenseNetEncoder()
        c = self.encoder.out_channels
        self.embedding = nn.Embedding(len(vocab), embed_dim, padding_idx=PAD_ID)
        self.init_h = nn.Linear(c, hidden_dim)
        self.gru = nn.GRUCell(embed_dim + c, hidden_dim)
        self.key = nn.Linear(c, attn_dim)
        self.query = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.cover = nn.Conv2d(
            1, attn_dim, coverage_kernel, padding=coverage_kernel // 2, bias=False
        )
        self.score = nn.Linear(attn_dim, 1, bias=False)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(c + hidden_dim + embed_dim, len(vocab))
        )

    def encode(self, img, img_mask):
        feat, mask = self.encoder(img, img_mask)
        # Keep the coverage grid with this batch, including when beam search slices it.
        return feat.movedim(1, -1), mask

    def _start(self, memory, memory_mask):
        if memory_mask.ndim != 3 or memory.shape[:-1] != memory_mask.shape:
            raise ValueError("expected matching spatial memory and mask from encode")
        grid = memory_mask.shape[1:]
        m = memory.flatten(1, 2)
        mask = memory_mask.flatten(1)
        valid = (~mask).float()
        mean = (m.float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        h = self.init_h(mean).float().tanh()
        state = (h, torch.zeros_like(mean), valid.new_zeros(len(m), 1, *grid))
        return m, mask, self.key(m), state

    def _step(self, token, m, mask, key, state):
        h, ctx, cov = state
        emb = self.embedding(token)
        h = self.gru(torch.cat([emb, ctx], 1), h).float()
        features = key + self.query(h)[:, None] + self.cover(cov).flatten(2).transpose(1, 2)
        energy = self.score(features.tanh()).squeeze(-1).float()
        alpha = energy.masked_fill(mask, -torch.inf).softmax(1)
        ctx = torch.bmm(alpha[:, None], m).squeeze(1).float()
        att = alpha.reshape_as(cov)
        return self.head(torch.cat([h, ctx, emb], 1)), (h, ctx, cov + att), att[:, 0]

    def decode(self, tgt_in, memory, memory_mask):
        memory, memory_mask, key, state = self._start(memory, memory_mask)
        outputs = []
        for token in tgt_in.unbind(1):
            logits, state, _ = self._step(token, memory, memory_mask, key, state)
            outputs.append(logits)
        return torch.stack(outputs, 1)

    def forward(self, img, img_mask, tgt_in):
        return self.decode(tgt_in, *self.encode(img, img_mask))

    @staticmethod
    def _allowed(logits):
        scores = logits.float().clone()
        scores[:, [PAD_ID, SOS_ID, UNK_ID]] = -torch.inf
        return scores

    def next_token_logprobs(self, prefix, memory, memory_mask):
        # 共用 beam search 每步只多 1 個 token，memory 是同一張圖 expand 出來的（stride 0）。
        # 快取上一步每條 prefix 的 GRU／coverage 狀態，每步只算最後 1 個 token，不重跑整段。
        n = len(prefix)
        if n > 1 and (memory.stride(0) or memory_mask.stride(0)):  # 一般 batch：不快取
            return self._allowed(self.decode(prefix, memory, memory_mask)[:, -1]).log_softmax(1)
        # 快取持有 memory 的參照，所以 data_ptr 不會被別的張量重用。
        ident = (memory.data_ptr(), memory_mask.data_ptr(), memory.shape[1:], memory.dtype)
        cache = getattr(self, "_beam_cache", None)
        if cache is None or cache["ident"] != ident:
            m, mask, key, init = self._start(memory[:1], memory_mask[:1])
            cache = {"ident": ident, "refs": (memory, memory_mask), "start": (m, mask, key, init)}
            cache["states"] = {}
        m, mask, key = (t.expand(n, *t.shape[1:]) for t in cache["start"][:3])
        init = cache["start"][3]
        parents = [tuple(p) for p in prefix[:, :-1].tolist()]
        if all(p in cache["states"] for p in parents):
            state = tuple(
                torch.cat(s) for s in zip(*(cache["states"][p] for p in parents), strict=True)
            )
        else:  # 第一次看到的 prefix：從頭算一次
            state = tuple(s.expand(n, *s.shape[1:]) for s in init)
            for token in prefix[:, :-1].unbind(1):
                _, state, _ = self._step(token, m, mask, key, state)
        logits, state, _ = self._step(prefix[:, -1], m, mask, key, state)
        rows = [tuple(p) for p in prefix.tolist()]
        cache["states"] = {r: tuple(s[i : i + 1] for s in state) for i, r in enumerate(rows)}
        self._beam_cache = cache
        return self._allowed(logits).log_softmax(1)

    @torch.no_grad()
    def generate_with_attention(self, img, img_mask, max_len=200):
        if max_len < 1:
            raise ValueError("max_len must be positive")
        m, mask, key, state = self._start(*self.encode(img, img_mask))
        token = torch.full((len(img),), SOS_ID, device=img.device)
        done = torch.zeros_like(token, dtype=torch.bool)
        ids, maps = [], []
        for _ in range(max_len):
            logits, state, att = self._step(token, m, mask, key, state)
            token = self._allowed(logits).argmax(1).masked_fill(done, PAD_ID)
            ids.append(token)
            maps.append(att)
            done |= token == EOS_ID
            if done.all():
                break
        rows = torch.stack(ids, 1).tolist()
        heat = torch.stack(maps, 1)
        return [" ".join(self.vocab.decode(row)) for row in rows], [
            a[: row.index(EOS_ID) + 1] if EOS_ID in row else a
            for a, row in zip(heat, rows, strict=True)
        ]

    @torch.no_grad()
    def generate(self, img, img_mask, beam_size=5, max_len=200):
        if beam_size == 1:
            return self.generate_with_attention(img, img_mask, max_len)[0]
        try:
            return beam_search(self, img, img_mask, beam_size, max_len)
        finally:
            self._beam_cache = None  # 快取握著整個 batch 的 encoder 輸出，用完就放掉
