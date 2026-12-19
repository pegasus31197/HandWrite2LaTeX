"""模型 B 的訓練、attention 與共用 beam search。"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocab  # noqa: E402
from src.models.base import Recognizer  # noqa: E402
from src.models.beam_search import beam_search  # noqa: E402
from src.train.registry import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"name": "b", "embed_dim": 32, "hidden_dim": 64, "attn_dim": 32, "dropout": 0.0}


@pytest.fixture
def vocab():
    return Vocab.from_file(ROOT / "vocab.txt")


def samples():
    x = (torch.rand(2, 1, 32, 64) > 0.8).float()
    mask = torch.zeros_like(x[:, 0], dtype=torch.bool)
    mask[1, :, 48:] = True
    x[1, :, :, 48:] = 0
    return x, mask


def test_model_b_configs(vocab):
    yaml = pytest.importorskip("yaml")
    configs = [
        yaml.safe_load((ROOT / f"configs/model_b{s}.yaml").read_text(encoding="utf-8"))
        for s in ("", "_pt", "_ft")
    ]
    base, pt, ft = configs
    assert base["model"] == pt["model"] == ft["model"]
    assert [cfg["train"]["epochs"] for cfg in configs] == [200, 20, 100]
    assert ft["train"]["init_from"] == "runs/b_pt/last.pt"
    model = build_model(base["model"], vocab)
    assert isinstance(model, Recognizer)
    assert model.gru.hidden_size == model.embedding.embedding_dim == 256


def test_model_b_forward_and_attention(vocab):
    torch.manual_seed(0)
    model = build_model(SMALL, vocab)
    x, mask = samples()
    t = torch.tensor([[SOS_ID, 4, 5], [SOS_ID, 6, 7]])
    y = model(x, mask, t)
    assert y.shape == (2, 3, len(vocab))
    y.square().mean().backward()
    assert model.cover.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        mem, pad = model.encode(x, mask)
        logits = model(x, mask, t)
        extra = torch.full((2, 2), PAD_ID)
        torch.testing.assert_close(logits, model(x, mask, torch.cat((t, extra), 1))[:, :3])
        changed = mem.clone()
        changed[pad] = 100
        torch.testing.assert_close(model.decode(t, changed, pad), logits)
        lp = model.next_token_logprobs(t, mem, pad)
        expected = logits[:, -1].clone()
        expected[:, [PAD_ID, SOS_ID, UNK_ID]] = -torch.inf
        torch.testing.assert_close(lp, expected.log_softmax(1))
        text, maps = model.generate_with_attention(x, mask, 4)
        assert text == model.generate(x, mask, 1, 4)
        assert text == beam_search(model, x, mask, beam_size=1, max_len=4)
        assert all(len(s.split()) <= 4 for s in text)
        assert maps[1].shape[1:] == (2, 4) and maps[1][:, :, 3:].count_nonzero() == 0
        for a in maps:
            torch.testing.assert_close(a.sum((1, 2)), torch.ones(len(a)))


def test_model_b_overfits_with_greedy_and_beam(vocab):
    torch.manual_seed(42)
    model = build_model(SMALL, vocab)
    # 僅在兩筆的測試內關閉 dropout，包含 encoder，讓 BatchNorm 統計量穩定。
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    x, mask = samples()
    labels = ["x + 2", "y - 3"]
    seq = torch.tensor([[SOS_ID, *vocab.encode(s.split()), EOS_ID] for s in labels])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(120):
        logits = model(x, mask, seq[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for beam in (1, 5):
        assert model.generate(x, mask, beam_size=beam, max_len=8) == labels
