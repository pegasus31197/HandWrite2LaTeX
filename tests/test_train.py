"""共用訓練框架（src/train/）；沒有 torch 時 skip。"""

import json
import math
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")
pytest.importorskip("tensorboard")

import yaml  # noqa: E402

from scripts.prepare_crohme import main as prepare  # noqa: E402
from src.train import checkpoint  # noqa: E402
from src.train.registry import build_model  # noqa: E402
from src.train.train import TRAIN_DEFAULTS, load_config, lr_factor, train  # noqa: E402
from tests.conftest import make_inkml  # noqa: E402

SMALL_MODEL = {
    "name": "c",
    "d_model": 32,
    "nhead": 4,
    "num_layers": 1,
    "dim_feedforward": 64,
    "dropout": 0.1,
}


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("crohme")
    for i in range(20):
        make_inkml(root / "raw" / "train" / f"t{i:02d}.inkml", truth=f"x^{i}+\\frac{{a}}{{b}}")
    make_inkml(root / "raw" / "test" / "e0.inkml", truth="x")
    out = root / "processed"
    args = ["--train", str(root / "raw" / "train"), "--test", str(root / "raw" / "test")]
    assert prepare([*args, "--out", str(out)]) == 0
    return out


def write_config(path, processed, **train_overrides):
    train_cfg = {
        "epochs": 3,
        "batch_size": 4,
        "val_batch_size": 4,
        "num_workers": 0,
        "warmup_steps": 2,
        "log_every": 1,
        "val_max_len": 20,
        **train_overrides,
    }
    config = {"model": SMALL_MODEL, "train": train_cfg, "data": {"root": str(processed)}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_lr_factor():
    assert lr_factor(0, 10, 100, 0.01) == pytest.approx(0.1)
    assert lr_factor(9, 10, 100, 0.01) == pytest.approx(1.0)
    assert lr_factor(10, 10, 100, 0.01) == pytest.approx(1.0)
    assert lr_factor(55, 10, 100, 0.01) == pytest.approx(0.01 + 0.99 * 0.5)
    assert lr_factor(100, 10, 100, 0.01) == pytest.approx(0.01)
    assert lr_factor(500, 10, 100, 0.01) == pytest.approx(0.01)  # 超過總步數維持最低值
    factors = [lr_factor(s, 10, 100, 0.01) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(factors, factors[1:], strict=False))
    assert not any(math.isnan(f) for f in factors)


def test_load_config_defaults_and_typos(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model: {name: c}\ntrain: {lr: 0.001}\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["train"]["lr"] == 0.001
    assert cfg["train"]["seed"] == TRAIN_DEFAULTS["seed"] == 42
    assert cfg["data"] == {"root": "data/processed", "name": "crohme", "val_root": None}
    assert cfg["train"]["init_from"] is None

    path.write_text("model: {name: c}\ntrain: {learning_rate: 0.001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(path)
    path.write_text("train: {lr: 0.001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model.name"):
        load_config(path)


def test_repo_configs_load():
    cfg = load_config("configs/model_c.yaml")
    assert cfg["model"]["name"] == "c"
    assert cfg["train"]["warmup_steps"] > 0


def test_mathwriting_configs_share_model():
    """預訓練與微調的 model 區段必須與 model_c.yaml 相同，權重才接得上。"""
    base = load_config("configs/model_c.yaml")
    pre = load_config("configs/model_c_mwpt.yaml")
    ft = load_config("configs/model_c_mwft.yaml")
    assert base["model"] == pre["model"] == ft["model"]
    assert pre["data"]["val_root"] == base["data"]["root"]
    assert ft["train"]["init_from"] == "runs/c_mwpt/last.pt"
    assert ft["data"]["root"] == base["data"]["root"]


def test_build_model_unknown():
    from src.data.vocab import Vocab

    with pytest.raises(ValueError, match="未知的模型"):
        build_model({"name": "z"}, Vocab.from_file("vocab.txt"))


def test_checkpoint_helpers(tmp_path):
    assert checkpoint.best_name("c", "crohme", 37, 0.43214) == "c_crohme_ep37_exp43.21.pt"

    random.seed(1)
    torch.manual_seed(1)
    state = checkpoint.capture_rng()
    expected = (random.random(), torch.rand(3))
    checkpoint.save({"rng": state, "x": torch.arange(3)}, tmp_path / "a.pt")
    loaded = checkpoint.load(tmp_path / "a.pt")
    assert torch.equal(loaded["x"], torch.arange(3))
    assert not (tmp_path / "a.pt.tmp").exists()
    random.random()
    checkpoint.restore_rng(loaded["rng"])
    assert random.random() == expected[0]
    assert torch.equal(torch.rand(3), expected[1])

    torch.save({"model": {}}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="format"):
        checkpoint.load(tmp_path / "other.pt")


def test_train_outputs_and_resume_matches_uninterrupted(processed, tmp_path):
    config = write_config(tmp_path / "c.yaml", processed)

    # 一次跑完 3 個 epoch
    full = tmp_path / "full"
    result = train(config, full, device="cpu")
    assert result["epoch"] == 3
    best = result["best"]
    assert best is not None and (full / best["file"]).exists()
    assert best["file"].startswith("c_crohme_ep") and best["file"].endswith(".pt")
    assert len(list(full.glob("c_crohme_ep*.pt"))) == 1  # 只留最佳的一份
    records = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == [1, 2, 3]
    metric_keys = {"exp_rate", "within_1", "within_2", "ser"}
    assert metric_keys | {"unseen_n"} | {f"unseen_{k}" for k in metric_keys} == set(
        records[0]["val"]
    )
    # 測試資料每筆標註都不同，所以 val 全部都是 unseen
    val = records[0]["val"]
    assert val["unseen_n"] == 1 and val["unseen_exp_rate"] == val["exp_rate"]
    assert (full / "config.yaml").exists() and any((full / "tb").iterdir())

    # 最佳模型檔：weights_only 可載入，能重建模型
    saved = checkpoint.load(full / best["file"])
    assert set(saved) == {"format", "model", "config", "epoch", "val"}
    from src.data.vocab import Vocab

    rebuilt = build_model(saved["config"]["model"], Vocab.from_file("vocab.txt"))
    rebuilt.load_state_dict(saved["model"])

    # 已有 last.pt 時沒加 resume 要拒絕
    with pytest.raises(FileExistsError):
        train(config, full, device="cpu")

    # 跑 2 個 epoch 中斷，再續訓 1 個：結果要與一次跑完完全相同
    split = tmp_path / "split"
    assert train(config, split, device="cpu", stop_after=2)["epoch"] == 2
    assert checkpoint.load(split / "last.pt")["epoch"] == 2
    assert train(config, split, device="cpu", resume=True)["epoch"] == 3
    a = checkpoint.load(full / "last.pt")
    b = checkpoint.load(split / "last.pt")
    assert a["step"] == b["step"]
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k
    split_records = [
        json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["loss"] for r in split_records] == [r["loss"] for r in records]


def test_resume_rejects_changed_model(processed, tmp_path):
    config = write_config(tmp_path / "c.yaml", processed, epochs=1)
    train(config, tmp_path / "run", device="cpu")
    changed = yaml.safe_load(config.read_text())
    changed["model"]["d_model"] = 64
    changed["train"]["epochs"] = 2
    config.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        train(config, tmp_path / "run", device="cpu", resume=True)
    with pytest.raises(FileNotFoundError):
        train(config, tmp_path / "nothing", device="cpu", resume=True)


def test_preflight_runs_on_cpu(processed, tmp_path, capsys):
    from src.train.preflight import main as preflight

    config = write_config(tmp_path / "c.yaml", processed)
    args = ["--config", str(config), "--device", "cpu", "--batch-sizes", "2"]
    args += ["--steps", "1", "--throughput-samples", "8", "--val-samples", "2"]
    assert preflight(args) == 0
    out = capsys.readouterr().out
    assert "開訓前檢查摘要" in out
    assert "！應為 8,392" in out  # 測試資料只有 19 筆 train
    assert "推估 3 個 epoch" in out


def test_score_checkpoint_on_test_split(processed, tmp_path):
    from src.train.score_checkpoint import main as score_main
    from src.train.score_checkpoint import score_checkpoint

    cfg = write_config(tmp_path / "c.yaml", processed, epochs=1)
    result = train(cfg, tmp_path / "run", device="cpu")
    best = tmp_path / "run" / result["best"]["file"]
    r = score_checkpoint(best, split="test", device="cpu", num_workers=0, max_len=10)
    assert r["n"] == 1  # test 一律不剔除
    assert set(r["metrics"]) >= {"exp_rate", "within_1", "within_2", "ser"}
    rows = (tmp_path / "run" / f"{best.stem}_test_greedy.tsv").read_text("utf-8").splitlines()
    assert len(rows) == 1 and rows[0].split("\t")[:2] == ["e0", "x"]
    assert sum(b["n"] for b in r["by_length"]) == 1
    assert r["unseen"]["n"] == 1  # test 的 "x" 不在 train 裡
    args = ["--checkpoint", str(best), "--device", "cpu", "--num-workers", "0", "--max-len", "10"]
    assert score_main([*args, "--split", "val", "--out", str(tmp_path / "v.tsv")]) == 0
    assert (tmp_path / "v.tsv").exists()


def test_evaluate_unseen_subset(processed):
    from torch.utils.data import DataLoader

    from src.data.dataset import CrohmeDataset, collate
    from src.data.vocab import Vocab
    from src.train.train import evaluate

    vocab = Vocab.from_file("vocab.txt")
    torch.manual_seed(0)
    model = build_model(SMALL_MODEL, vocab)
    ds = CrohmeDataset(processed, "train", vocab)
    loader = DataLoader(ds, batch_size=8, collate_fn=collate)
    labels = [latex for _, latex in ds.rows]
    m = evaluate(model, loader, torch.device("cpu"), amp=False, max_len=5, seen=set(labels[:5]))
    assert m["unseen_n"] == len(labels) - 5
    assert 0 <= m["unseen_exp_rate"] <= 1
    m = evaluate(model, loader, torch.device("cpu"), amp=False, max_len=5, seen=set(labels))
    assert m["unseen_n"] == 0 and "unseen_exp_rate" not in m
    assert "unseen_n" not in evaluate(model, loader, torch.device("cpu"), amp=False, max_len=5)


def test_init_from_and_val_root(processed, tmp_path):
    """init_from 只載入權重；val_root 讓 val 從另一個資料夾讀。"""
    pre = train(write_config(tmp_path / "pre.yaml", processed, epochs=1), tmp_path / "pre")
    init_path = tmp_path / "pre" / pre["best"]["file"]

    # lr = 0、weight decay = 0：參數不會動，last.pt 的參數應與 init_from 相同
    other = tmp_path / "other"
    other.mkdir()
    (other / "val.tsv").write_text((processed / "val.tsv").read_text("utf-8"), "utf-8")
    (other / "val_ink.jsonl.gz").write_bytes((processed / "val_ink.jsonl.gz").read_bytes())
    for png in (processed / "val").glob("*.png"):
        (other / "val").mkdir(exist_ok=True)
        (other / "val" / png.name).write_bytes(png.read_bytes())
    config = write_config(
        tmp_path / "ft.yaml",
        processed,
        epochs=1,
        lr=0.0,
        weight_decay=0.0,
        init_from=str(init_path),
    )
    cfg = yaml.safe_load(config.read_text("utf-8"))
    cfg["data"]["val_root"] = str(other)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    train(config, tmp_path / "ft", device="cpu")

    init = checkpoint.load(init_path)["model"]
    last = checkpoint.load(tmp_path / "ft" / "last.pt")["model"]
    from src.data.vocab import Vocab

    names = {
        n for n, _ in build_model(SMALL_MODEL, Vocab.from_file("vocab.txt")).named_parameters()
    }
    for name in names:
        assert torch.equal(init[name], last[name]), name
