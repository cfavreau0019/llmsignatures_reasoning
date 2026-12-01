"""The Pydantic schemas must accept what each real loader yields, and reject drift."""
import copy
import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
from pydantic import ValidationError  # noqa: E402

from reasoning_trajectories.datasets import OpenBookQA, PairedCorruption  # noqa: E402
from reasoning_trajectories.datasets.entailmentbank import EntailmentBank  # noqa: E402
from reasoning_trajectories.schemas import (  # noqa: E402
    Corruption,
    EntailmentBankExample,
    OpenBookQAExample,
    PairedCorruptionExample,
)

SAMPLE = Path(__file__).parent / "data" / "entailmentbank_task_1_dev.jsonl"


def _eb(tmp_path, task=1, **kw):
    d = tmp_path / "dataset" / f"task_{task}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "dev.jsonl").write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    return EntailmentBank(task=task, split="validation", local_dir=tmp_path, shuffle_seed=None, **kw)


# --------------------------------------------------------------------------- #
# EntailmentBank
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["natural", "structured", "raw"])
def test_entailmentbank_output_validates(tmp_path, fmt):
    exs = list(_eb(tmp_path, reasoning_format=fmt))
    assert exs
    for ex in exs:
        parsed = EntailmentBankExample.from_example(ex)
        assert parsed.meta.reasoning_format == fmt
        assert parsed.meta.entailment_steps[-1].is_final
        assert parsed.answer_index == 0


def test_entailmentbank_question_prompt_variant_validates(tmp_path):
    for ex in _eb(tmp_path, use_question=True):
        EntailmentBankExample.from_example(ex)


def test_entailmentbank_rejects_unknown_meta_key_and_bad_steps(tmp_path):
    good = dataclasses.asdict(next(iter(_eb(tmp_path))))

    extra = copy.deepcopy(good)
    extra["meta"]["surprise"] = 1
    with pytest.raises(ValidationError):
        EntailmentBankExample.model_validate(extra)

    renumbered = copy.deepcopy(good)
    renumbered["meta"]["entailment_steps"][0]["step"] = 5
    with pytest.raises(ValidationError, match="numbered 1..n"):
        EntailmentBankExample.model_validate(renumbered)

    ragged = copy.deepcopy(good)
    ragged["meta"]["entailment_steps"][0]["premise_ids"] = ["sent1"]
    with pytest.raises(ValidationError, match="premise_ids"):
        EntailmentBankExample.model_validate(ragged)


def test_envelope_checks():
    base = dict(id="x", question="q", choices=["a"], choice_labels=["A"], answer_key="A",
                prompt="...\n\nReasoning:", context=None, meta={})
    from reasoning_trajectories.schemas import ExampleBase

    ExampleBase.model_validate(base)
    with pytest.raises(ValidationError):
        ExampleBase.model_validate({**base, "answer_key": "B"})
    with pytest.raises(ValidationError):
        ExampleBase.model_validate({**base, "choice_labels": ["A", "B"]})
    with pytest.raises(ValidationError):
        ExampleBase.model_validate({**base, "prompt": "no trailing marker"})


# --------------------------------------------------------------------------- #
# PairedCorruption
# --------------------------------------------------------------------------- #
def test_paired_corruption_output_validates(tmp_path):
    pairs = list(PairedCorruption(_eb(tmp_path), min_steps=2, seed=0))
    assert pairs
    kinds = set()
    for ex in pairs:
        parsed = PairedCorruptionExample.from_example(ex)
        if parsed.meta.condition == "corrupted":
            kinds.add(parsed.meta.corruption.kind)
            assert parsed.id == f"{parsed.meta.pair_id}__{parsed.meta.corruption.kind}"
        else:
            assert parsed.meta.corruption is None and parsed.id == parsed.meta.pair_id
    assert len(kinds) >= 2     # round-robin cycle exercised more than one family


def test_paired_rejects_inconsistent_condition(tmp_path):
    ex = next(iter(PairedCorruption(_eb(tmp_path), min_steps=2, emit="corrupted")))
    d = dataclasses.asdict(ex)

    no_record = copy.deepcopy(d)
    no_record["meta"]["corruption"] = None
    with pytest.raises(ValidationError, match="corruption record"):
        PairedCorruptionExample.model_validate(no_record)

    wrong_id = copy.deepcopy(d)
    wrong_id["id"] = "something_else"
    with pytest.raises(ValidationError, match="id should be"):
        PairedCorruptionExample.model_validate(wrong_id)


def test_corruption_record_shapes():
    Corruption(kind="step_shuffle", permutation=[1, 0, 2])
    Corruption(kind="step_shuffle", skipped="fewer than 2 steps")
    Corruption(kind="premise_substitution", step=1, premise_index=0, old="a", new="b")
    Corruption(kind="conclusion_substitution", step=2, old="a", new="b", propagated_to=1)
    with pytest.raises(ValidationError):
        Corruption(kind="step_shuffle", permutation=[0, 0, 2])        # not a permutation
    with pytest.raises(ValidationError):
        Corruption(kind="conclusion_substitution", step=2, old="a", new="b")   # missing propagated_to
    with pytest.raises(ValidationError):
        Corruption(kind="step_shuffle", skipped="no steps", permutation=[1, 0])


# --------------------------------------------------------------------------- #
# OpenBookQA (HF download stubbed out)
# --------------------------------------------------------------------------- #
def _obqa_rows():
    return [
        {"id": "7-980", "question_stem": "The sun is responsible for",
         "choices": {"text": ["puppies learning new tricks", "children growing up and getting old",
                              "flowers wilting in a vase", "plants sprouting, blooming and wilting"],
                     "label": ["A", "B", "C", "D"]},
         "answerKey": "D", "fact1": "the sun is the source of energy for physical cycles on Earth"},
        {"id": "x-1", "question_stem": "No answer key here",
         "choices": {"text": ["one", "two"], "label": ["A", "B"]}, "answerKey": ""},
    ]


@pytest.mark.parametrize("include_fact", [False, True])
def test_openbookqa_output_validates(monkeypatch, include_fact):
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _obqa_rows()
    monkeypatch.setitem(sys.modules, "datasets", fake)

    exs = list(OpenBookQA(shuffle_seed=None, include_fact=include_fact))
    parsed = [OpenBookQAExample.from_example(ex) for ex in exs]
    assert parsed[0].answer_index == 3
    assert (parsed[0].context is not None) == include_fact
    assert parsed[1].answer_key is None and parsed[1].meta.hf_config == "main"


def test_openbookqa_rejects_fact_missing_from_prompt():
    d = dict(id="a", question="q", choices=["x", "y"], choice_labels=["A", "B"], answer_key="A",
             prompt="Question: q\nA. x\nB. y\n\nReasoning:", context="a fact",
             meta={"dataset": "openbookqa", "hf_config": "main"})
    with pytest.raises(ValidationError, match="Fact"):
        OpenBookQAExample.model_validate(d)


def test_json_schema_export():
    for model in (OpenBookQAExample, EntailmentBankExample, PairedCorruptionExample):
        json.dumps(model.model_json_schema())
