import importlib.util
import json
from pathlib import Path

import pytest

from clinical_eval.runner import run
from clinical_eval.systems.echo import EchoSystem

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


def test_systems_override_and_meta(tmp_path):
    report = run(
        SMOKE,
        tmp_path,
        systems=[EchoSystem("ckpt", constant="C")],  # a built system, reused as is
        meta={"step": 40, "stage": "sft"},
    )
    assert list(report["systems"]) == ["ckpt"]
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["meta"] == {"step": 40, "stage": "sft"}
    assert saved["config"]["systems"] == [{"kind": "EchoSystem", "name": "ckpt"}]


def test_batched_system_matches_single(tmp_path):
    class Batched(EchoSystem):
        calls = 0

        def answer_batch(self, prompts, *, seed):
            Batched.calls += 1
            return [self.answer(p, seed=seed) for p in prompts]

    a = run(SMOKE, tmp_path / "a", systems=[Batched("m")])
    b = run(SMOKE, tmp_path / "b", systems=[EchoSystem("m")])
    assert Batched.calls == 3  # one call per seed
    assert a["systems"]["m"]["score"] == b["systems"]["m"]["score"]


@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("torch", "transformers", "tokenizers")),
    reason="hf extra",
)
def test_hf_local_system_on_tiny_model(tmp_path):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(
        ["A B C D Answer the question", "<|end|>"],
        trainers.WordLevelTrainer(special_tokens=["<pad>", "<unk>", "<|end|>"]),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", eos_token="<|end|>"
    )
    fast.save_pretrained(tmp_path / "m")
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=fast.pad_token_id,
        eos_token_id=fast.eos_token_id,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmp_path / "m")

    report = run(
        SMOKE,
        tmp_path / "out",
        systems=[
            {
                "kind": "hf",
                "name": "tiny",
                "path": str(tmp_path / "m"),
                "device": "cpu",
                "max_new_tokens": 2,
                "temperature": 0,
            }
        ],
    )
    seeds = report["systems"]["tiny"]["seeds"]
    assert seeds["std"] == 0.0  # greedy: every seed gives the same answers
    assert len(report["items"]["tiny"]) == 12 * 3
