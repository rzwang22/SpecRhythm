import csv
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

from specrhythm.phase4.serial import greedy_acceptance
from specrhythm.serving import acceptance as a
from specrhythm.serving import acceptance_hf as hf
from specrhythm.serving.common import DataError


def row(rid="a", task="chat", cap=20):
    return SimpleNamespace(
        request_id=rid,
        task_class=task,
        prompt_token_ids=[1, 2],
        prompt_length=2,
        maximum_new_tokens=cap,
    )


class Scripted:
    def __init__(self, next_tokens):
        self.tokens = []
        self.next_tokens = next_tokens

    def predict(self, tokens, keep=1):
        predictions = []
        for token in tokens:
            self.tokens.append(token)
            predictions.append(self.next_tokens.get(token, 100))
        return predictions[-keep:]

    def rewind(self, n):
        del self.tokens[n:]
        return len(self.tokens)


def test_partial_reject_bonus_and_accepted_eos():
    target = Scripted({i: i + 1 for i in range(1, 15)})
    draft = Scripted({i: i + 1 for i in range(1, 15)})
    draft.next_tokens[4] = 90
    actual, rounds = hf.decode(row(), draft, target, {12}, 4)
    assert actual == list(range(3, 13))
    assert rounds == [[4, 1, 2], [4, 4, 5], [2, 2, 2]]
    assert draft.tokens == list(range(1, 12))
    assert target.tokens == list(range(1, 13))


def test_bootstrap_eos_rejected_eos_and_no_proposal_tail():
    assert hf.decode(row(), Scripted({}), Scripted({2: 9}), {9}, 4) == ([9], [])
    output, rounds = hf.decode(row(cap=3), Scripted({3: 9}), Scripted({2: 3, 3: 4, 4: 5}), {9}, 4)
    assert output == [3, 4, 5]
    assert rounds == [[1, 0, 1], [0, 0, 1]]
    assert hf.decode(row(), Scripted({3: 9}), Scripted({2: 3, 3: 8, 8: 9}), {9}, 4)[1] == [
        [1, 0, 1],
        [4, 0, 1],
    ]


def test_distinct_means_missing_and_no_proposals(tmp_path):
    rows = [row(r) for r in "abcd"]
    records = {
        "a": dict(rounds=[[4, 0, 1], [4, 2, 3]], finish_reason="eos"),
        "b": dict(rounds=[[1, 1, 1]], finish_reason="eos"),
        "c": dict(rounds=[], finish_reason="eos"),
    }
    result = a.report(rows, records, tmp_path)
    assert not result["complete"]
    chat = result["by_task"][0]
    assert chat["mean_request_acceptance"] == 0.625
    assert chat["token_acceptance"] == 3 / 9
    assert chat["missing"] == chat["no_proposals"] == 1
    with (tmp_path / "per_request.csv").open() as f:
        assert [r["acceptance_rate"] for r in csv.DictReader(f)] == ["0.25", "1.0", "", ""]
    assert result["by_task"][1]["token_acceptance"] is None
    with pytest.raises(DataError):
        a.request_stats(rows[0], dict(rounds=[[1, 2, 3]], finish_reason="eos"))


def test_serial_import_and_errors(tmp_path):
    path = tmp_path / "events.jsonl"
    decision = greedy_acceptance([3, 4], [3, 9], terminal=True)
    event = dict(
        request_id="a",
        round_id=0,
        terminal=True,
        proposal_token_ids=[3, 4],
        accepted_draft_token_ids=[3],
        rejected_draft_token_ids=[4],
        committed_token_ids=[3, 9],
        **decision.accounting,
    )
    path.write_text(json.dumps(event))
    assert a.serial_records([row()], path)["a"]["rounds"] == [[2, 1, 2]]
    for edits in (
        dict(round_id=1),
        dict(request_id="other"),
        dict(terminal=False),
        dict(accepted_draft_tokens=2),
    ):
        path.write_text(json.dumps({**event, **edits}))
        with pytest.raises(DataError):
            a.serial_records([row()], path)
    path.write_text((json.dumps(event) + "\n") * 2)
    with pytest.raises(DataError):
        a.serial_records([row()], path)


def test_smoke_resume_and_config_isolation(monkeypatch, tmp_path):
    rows = [row(str(i), t) for i, t in enumerate((*a.TASKS, "chat"))]
    calls = []

    def measure(todo, config):
        for r in todo:
            calls.append(r.request_id)
            yield r, dict(rounds=[[3, 0, 1]], finish_reason="eos")

    monkeypatch.setattr(hf, "setup", lambda d, t, rs, k: {"k": k})
    monkeypatch.setattr(hf, "measure", measure)
    args = SimpleNamespace(
        command="measure", output=tmp_path, smoke=True, draft=None, target=None, k=4
    )
    assert not a.run(args, rows)["complete"]
    args.smoke = False
    assert a.run(args, rows)["complete"]
    assert a.run(args, rows)["complete"]
    assert calls == ["0", "1", "2", "3", "4"]
    args.k = 3
    with pytest.raises(DataError, match="different experiment"):
        a.run(args, rows)
    args.command = "report"
    assert a.run(args, rows)["complete"]
    checkpoint = tmp_path / "requests/0.json"
    checkpoint.write_text(json.dumps(dict(request_id="0", run="other")))
    with pytest.raises(DataError, match="checkpoint"):
        a.run(args, rows)


def test_tiny_qwen_cached_decoding_matches_full_prefix():
    if not find_spec("torch") or not find_spec("transformers"):
        pytest.skip("optional Transformers CPU check")
    # S1's CPU contract also checks that the pytest process never imports torch.
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
        OMP_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    subprocess.run([sys.executable, __file__], env=env, check=True, timeout=120)


if __name__ == "__main__":
    import torch
    import transformers

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(1664)
        config = transformers.Qwen3Config(
            vocab_size=31,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
        target = transformers.Qwen3ForCausalLM(config).eval()
        other = transformers.Qwen3ForCausalLM(config).eval()
        sample = row(cap=13)
        prefix = sample.prompt_token_ids.copy()
        for _ in range(sample.maximum_new_tokens):
            logits = target(torch.tensor([prefix]), use_cache=False).logits[0, -1]
            prefix.append(int(logits.argmax()))
        for draft in (target, other):
            output, rounds = hf.decode(
                sample, hf.CachedGreedy(draft), hf.CachedGreedy(target), set(), 4
            )
            assert output == prefix[sample.prompt_length :]
            if draft is target:
                assert rounds == [[4, 4, 5], [4, 4, 5], [1, 1, 2]]
            else:
                assert any(a < p for p, a, _ in rounds)
