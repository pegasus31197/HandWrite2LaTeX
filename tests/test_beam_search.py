"""A–C 共用的 beam search；沒有安裝 torch 的環境會 skip。"""

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.data.vocab import EOS_ID, SOS_ID, Vocab  # noqa: E402
from src.models.beam_search import beam_search, beam_search_ids  # noqa: E402
from src.models.model_c import TransformerRecognizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "dropout": 0.0}


@pytest.fixture(scope="module")
def vocab():
    return Vocab.from_file(REPO_ROOT / "vocab.txt")


class TableModel:
    """假模型：依「第幾張圖 + 前綴」查寫死的機率表。

    表裡沒有的前綴用 ``default``（預設產生 ``<eos>``）。

    ``tables[i]`` 是第 i 張圖的表：``{前綴 token tuple: {token: 機率}}``，token 用字串寫。
    encode 把圖的編號放進 memory，用來確認 beam 展開後 memory 仍對應到正確的圖。
    """

    def __init__(self, vocab, tables, default=None):
        self.vocab = vocab
        default = default or {"<eos>": 1.0}
        self.default = {vocab.encode([t])[0]: p for t, p in default.items()}
        self.tables = [
            {
                tuple(vocab.encode(prefix)): {vocab.encode([t])[0]: p for t, p in dist.items()}
                for prefix, dist in table.items()
            }
            for table in tables
        ]
        self.calls = 0

    def encode(self, img, img_mask):
        b = img.shape[0]
        memory = torch.arange(b, dtype=torch.float32).reshape(b, 1, 1)
        return memory, torch.zeros(b, 1, dtype=torch.bool)

    def next_token_logprobs(self, prefix, memory, memory_mask):
        self.calls += 1
        assert prefix.shape[0] == memory.shape[0] == memory_mask.shape[0]
        assert (prefix[:, 0] == SOS_ID).all()
        out = torch.full((prefix.shape[0], len(self.vocab)), float("-inf"))
        for n, row in enumerate(prefix.tolist()):
            table = self.tables[int(memory[n, 0, 0])]
            for token, p in table.get(tuple(row[1:]), self.default).items():
                out[n, token] = math.log(p)
        return out


def greedy(model, img, mask, max_len=200):
    memory, memory_mask = model.encode(img, mask)
    out = []
    for i in range(img.shape[0]):
        seq = torch.tensor([[SOS_ID]])
        for _ in range(max_len):
            nxt = int(
                model.next_token_logprobs(seq, memory[i : i + 1], memory_mask[i : i + 1])[
                    0
                ].argmax()
            )
            seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)
            if nxt == EOS_ID:
                break
        out.append(" ".join(model.vocab.decode(seq[0, 1:].tolist())))
    return out


# 手寫的是「\times 2」，但 \times 寫得像 x：greedy 第一步選 x 之後就回不去了。
#   greedy：x ^ y <eos>，機率 0.55 × 0.4 × 0.4 = 0.088
#   最佳：  \times 2 <eos>，機率 0.45 × 0.9 = 0.405
TIMES = {
    (): {"x": 0.55, "\\times": 0.45},
    ("x",): {"^": 0.4, "2": 0.35, "y": 0.25},
    ("x", "^"): {"y": 0.4, "2": 0.3, "3": 0.3},
    ("\\times",): {"2": 0.9, "3": 0.1},
}


def one_image():
    return torch.zeros(1, 1, 16, 16), torch.zeros(1, 16, 16, dtype=torch.bool)


def test_beam_finds_sequence_greedy_misses(vocab):
    model = TableModel(vocab, [TIMES])
    img, mask = one_image()
    assert greedy(model, img, mask) == ["x ^ y"]
    assert beam_search(model, img, mask, beam_size=1) == ["x ^ y"]
    for k in (2, 5):
        assert beam_search(model, img, mask, beam_size=k) == ["\\times 2"]


def test_score_is_length_normalized(vocab):
    # 直接結束：log 0.45 ≈ -0.80，總和較高；
    # 「a b」：log(0.55 × 0.7) ≈ -0.95，但 ÷ 3 ≈ -0.32 → 正規化後選「a b」
    table = {(): {"a": 0.55, "<eos>": 0.45}, ("a",): {"b": 0.7, "<eos>": 0.3}}
    model = TableModel(vocab, [table])
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    ids, score = beam_search_ids(model, memory, memory_mask, beam_size=2)
    assert vocab.decode(ids) == ["a", "b"] and ids[-1] == EOS_ID
    assert score == pytest.approx(math.log(0.55 * 0.7) / 3)
    assert math.log(0.45) > math.log(0.55 * 0.7)


def test_stops_only_when_unfinished_cannot_catch_up(vocab):
    """模型很有把握時，前幾步就會有雜訊候選產生 <eos>；不能因為湊滿 beam_size 條就停。"""
    confident = {
        (): {"x": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
        ("x",): {"^": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
        ("x", "^"): {"{": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
        ("x", "^", "{"): {"2": 0.9, "<eos>": 0.04, "1": 0.03, "}": 0.03},
        ("x", "^", "{", "2"): {"}": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
    }
    model = TableModel(vocab, [confident])
    img, mask = one_image()
    for k in (1, 3, 5):
        assert beam_search(model, img, mask, beam_size=k) == ["x ^ { 2 }"]


def test_max_len_without_eos_returns_best_unfinished(vocab):
    # 永遠不產生 <eos>：到 max_len 時回傳目前最好的未完成候選
    model = TableModel(vocab, [{}], default={"x": 0.7, "y": 0.3})
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    ids, score = beam_search_ids(model, memory, memory_mask, beam_size=3, max_len=4)
    assert vocab.decode(ids) == ["x"] * 4 and EOS_ID not in ids
    assert score == pytest.approx(math.log(0.7))
    assert model.calls == 4  # 每一步只呼叫一次（所有候選一起算）


def test_max_len_counts_eos(vocab):
    # 「a b <eos>」需要 3 個 token；max_len=2 時只能回傳未完成的「a b」
    table = {(): {"a": 1.0}, ("a",): {"b": 1.0}}
    model = TableModel(vocab, [table])
    img, mask = one_image()
    assert beam_search(model, img, mask, beam_size=2, max_len=3) == ["a b"]
    memory, memory_mask = model.encode(img, mask)
    ids, _ = beam_search_ids(model, memory, memory_mask, beam_size=2, max_len=3)
    assert ids[-1] == EOS_ID
    ids, _ = beam_search_ids(model, memory, memory_mask, beam_size=2, max_len=2)
    assert ids == vocab.encode(["a", "b"])


def test_batch_keeps_each_image_separate(vocab):
    other = {(): {"1": 0.6, "7": 0.4}, ("1",): {"<eos>": 0.2, "1": 0.8}}
    model = TableModel(vocab, [TIMES, other, TIMES])
    img = torch.zeros(3, 1, 16, 16)
    mask = torch.zeros(3, 16, 16, dtype=torch.bool)
    out = beam_search(model, img, mask, beam_size=3)
    assert out == ["\\times 2", "1 1", "\\times 2"]


def test_invalid_arguments(vocab):
    model = TableModel(vocab, [TIMES])
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    with pytest.raises(ValueError):
        beam_search_ids(model, memory, memory_mask, beam_size=0)
    with pytest.raises(ValueError):
        beam_search_ids(model, memory, memory_mask, max_len=0)
    with pytest.raises(ValueError):
        beam_search_ids(model, memory.expand(2, -1, -1), memory_mask.expand(2, -1))


# ----------------------------------------------------------------------
# 模型 C 的小模型
# ----------------------------------------------------------------------


@pytest.fixture
def model_c(vocab):
    torch.manual_seed(0)
    return TransformerRecognizer(vocab, **SMALL).eval()


def make_images(widths, height=32):
    torch.manual_seed(1)
    w_max = -(-max(widths) // 16) * 16
    img = torch.zeros(len(widths), 1, height, w_max)
    mask = torch.ones(len(widths), height, w_max, dtype=torch.bool)
    for i, w in enumerate(widths):
        img[i, 0, :, :w] = (torch.rand(height, w) > 0.8).float()
        mask[i, :, :w] = False
    return img, mask


def test_model_c_beam_size_1_matches_greedy(model_c):
    img, mask = make_images([64, 48, 32])
    greedy_out = model_c.generate(img, mask, beam_size=1, max_len=12)
    assert beam_search(model_c, img, mask, beam_size=1, max_len=12) == greedy_out


def test_model_c_generate_uses_beam_search(model_c, vocab):
    img, mask = make_images([64, 40])
    out = model_c.generate(img, mask, beam_size=4, max_len=10)
    assert out == beam_search(model_c, img, mask, beam_size=4, max_len=10)  # 可重現
    assert len(out) == 2
    for s in out:
        tokens = s.split()
        assert len(tokens) <= 10
        assert all(t in vocab and not t.startswith("<") for t in tokens)
    with pytest.raises(ValueError):
        model_c.generate(img, mask, beam_size=0)


@torch.no_grad()
def test_model_c_beam_score_matches_logprobs(model_c):
    """回傳的分數 = 逐步 log-prob 總和 ÷ 長度；這張圖上 beam 找到的序列不比 greedy 差。"""
    img, mask = make_images([64])
    memory, memory_mask = model_c.encode(img, mask)

    def normalized_score(ids):
        seq = torch.tensor([[SOS_ID, *ids]])
        total = 0.0
        for t in range(len(ids)):
            lp = model_c.next_token_logprobs(seq[:, : t + 1], memory, memory_mask)
            total += float(lp[0, ids[t]])
        return total / len(ids)

    greedy_ids, _ = beam_search_ids(model_c, memory, memory_mask, beam_size=1, max_len=15)
    beam_ids, beam_score = beam_search_ids(model_c, memory, memory_mask, beam_size=5, max_len=15)
    assert beam_score == pytest.approx(normalized_score(beam_ids), abs=1e-4)
    assert beam_score >= normalized_score(greedy_ids) - 1e-4
