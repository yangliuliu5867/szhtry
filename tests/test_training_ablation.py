import json
import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dima.ablation import LABELS, run_ablation
from dima.config import ABLATIONS, DEFAULT_CONFIG
from dima.language import LlavaLanguage
from dima.train import train_stage


class Regression(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1, bias=False)
        self.layer.weight.data.fill_(0.25)
        self.dtypes = []

    def forward(self, batch, *, joint):
        x, y = batch
        prediction = self.layer(x)
        self.dtypes.append(prediction.dtype)
        return {"total": (prediction.float() - y).square().mean()}


def test_accumulation_and_cosine_match_full_batch_with_partial_tail():
    settings = {"weight_decay": 0.01, "phase2_lr": 0.1, "scheduler": "cosine",
                "min_lr": 0.01, "batch_size": 1, "gradient_accumulation_steps": 2}
    examples = torch.arange(1., 6.)[:, None]
    micro = Regression()
    macro = Regression()
    logs = []

    def batches(size, step, device):
        x = examples[step:step + size]
        return x, -x

    train_stage(2, micro, settings, batches, torch.device("cpu"), 5, log=logs.append)
    train_stage(2, macro, {**settings, "batch_size": 2, "gradient_accumulation_steps": 1},
                lambda size, step, device: batches(size, step * size, device),
                torch.device("cpu"), 3, log=lambda _: None)
    torch.testing.assert_close(micro.layer.weight, macro.layer.weight)
    events = [json.loads(line) for line in logs]
    assert [event["optimizer_update"] for event in events] == [False, True, False, True, True]
    expected = [0.01 + 0.045 * (1 + math.cos(math.pi * i / 3)) for i in (0, 0, 1, 1, 2)]
    assert [event["lr"] for event in events] == pytest.approx(expected)


@pytest.mark.parametrize(("precision", "dtype"), (("bf16", torch.bfloat16), ("fp16", torch.float16)))
def test_cpu_autocast_runs_optimizer(precision, dtype):
    model = Regression()
    features = torch.ones(1, 1)
    settings = {"precision": precision, "weight_decay": 0.0, "phase2_lr": 0.01, "batch_size": 1}
    train_stage(2, model, settings, lambda *_: (features, features), torch.device("cpu"), 1, log=lambda _: None)
    assert model.dtypes == [dtype]
    assert model.layer.weight.item() > 0.25


def test_qlora_passes_quantization_and_checkpointing_to_decoder(monkeypatch):
    calls = {}
    text_config = SimpleNamespace(hidden_size=16)
    pretrained_llava = SimpleNamespace(
        config=SimpleNamespace(text_config=text_config),
        model=SimpleNamespace(language_model=nn.Linear(16, 16)),
        lm_head=nn.Linear(16, 20),
    )

    class Decoder(nn.Module):
        def gradient_checkpointing_enable(self, **options):
            calls["checkpointing"] = options

    def load(model_id, **options):
        calls["load"] = model_id, options
        return pretrained_llava

    def prepare(decoder, **options):
        assert decoder.is_loaded_in_4bit
        calls["prepare"] = options
        return decoder

    monkeypatch.setitem(sys.modules, "accelerate", SimpleNamespace(init_empty_weights=nullcontext))
    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_config=lambda _: Decoder()),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: object()),
        BitsAndBytesConfig=lambda **options: options,
        LlavaForConditionalGeneration=SimpleNamespace(from_pretrained=load),
    ))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=lambda **options: options, TaskType=SimpleNamespace(CAUSAL_LM="CAUSAL_LM"),
        get_peft_model=lambda decoder, options: decoder, prepare_model_for_kbit_training=prepare,
    ))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    config = {"model_id": "mock", "dtype": "bfloat16", "device": "cuda:2", "gradient_checkpointing": True,
              "qlora": {"enabled": True},
              "lora": {"rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj"]}}
    language = LlavaLanguage(config)
    assert language.decoder.model is pretrained_llava.model.language_model
    assert calls["load"][1]["device_map"] == {"": 2}
    assert calls["load"][1]["quantization_config"] == {
        "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": torch.bfloat16,
    }
    assert calls["prepare"] == {"use_gradient_checkpointing": False}
    assert calls["checkpointing"] == {"gradient_checkpointing_kwargs": {"use_reentrant": False}}


def test_full_ablation_smoke_writes_both_reports(tmp_path):
    logs = []
    report = run_ablation(DEFAULT_CONFIG, tmp_path, smoke=True, max_samples=3, log=logs.append)
    assert report == json.loads((tmp_path / "ablation.json").read_text())
    assert report["sample_count"] == 3
    assert [row["id"] for row in report["experiments"]] == list(ABLATIONS)
    assert [row["label"] for row in report["experiments"]] == list(LABELS)
    md = (tmp_path / "ablation.md").read_text()
    for i, row in enumerate(report["experiments"]):
        assert (tmp_path / row["checkpoint"]).is_file()
        assert sum(row["tasks"].values()) == i
        assert f"| {row['label']} | standardized |" in md
        assert f"| {row['label']} | VAD |" in md
        assert row["metrics"]["standardized"]["1s"]["l2_count"] == 3
        assert row["metrics"]["vad"]["3s"]["l2_count"] == 18
        assert all(row["metrics"][metric]["avg"]["collision_pct"] is not None
                   for metric in ("standardized", "vad"))
    assert any('"edit_collision"' in line for line in logs)
