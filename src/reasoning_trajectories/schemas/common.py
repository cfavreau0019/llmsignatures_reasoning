"""Building blocks shared by the per-dataset output schemas.

Every dataset loader yields :class:`reasoning_trajectories.datasets.base.Example`
objects; what differs between datasets is the contents of ``Example.meta``.
:class:`ExampleBase` mirrors the ``Example`` dataclass field-for-field and each
dataset schema narrows ``meta`` to a typed model.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- #
# entailment steps (``meta["entailment_steps"]``, i.e. ``ReasoningChain.to_dicts()``)
# --------------------------------------------------------------------------- #
PREMISE_ID_PATTERN = r"^(sent[0-9]+|int[0-9]+|SUB)$"
CONCLUSION_ID_PATTERN = r"^(int[0-9]+|hypothesis|SUB)?$"

ReasoningFormat = Literal["natural", "structured", "raw"]
CorruptionKind = Literal[
    "step_shuffle",
    "premise_substitution",
    "premise_substitution_other_tree",
    "conclusion_substitution",
]


class StrictModel(BaseModel):
    """Unknown keys are errors, so loader drift is caught instead of ignored."""

    model_config = ConfigDict(extra="forbid")


class EntailmentStep(StrictModel):
    """One step of a chain: ``premises`` jointly entail ``conclusion``."""

    step: int = Field(ge=1, description="1-based position in the chain (renumbered after a shuffle).")
    premise_ids: list[str] = Field(
        description="Parallel to `premises`: `sentN` (leaf fact), `intN` (earlier conclusion) or `SUB` "
                    "(slot replaced by a corruption). May be empty for chains built without ids.",
    )
    premises: list[str] = Field(min_length=1)
    conclusion_id: str = Field(
        pattern=CONCLUSION_ID_PATTERN,
        description="`intN`, `hypothesis` (the final step), `SUB` (replaced by a corruption) or ''.",
    )
    conclusion: str = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_parallel_to_premises(self) -> "EntailmentStep":
        if self.premise_ids:
            if len(self.premise_ids) != len(self.premises):
                raise ValueError(
                    f"premise_ids has {len(self.premise_ids)} entries but premises has {len(self.premises)}"
                )
            bad = [p for p in self.premise_ids if not re.match(PREMISE_ID_PATTERN, p)]
            if bad:
                raise ValueError(f"premise_ids must match {PREMISE_ID_PATTERN}; got {bad}")
        return self

    @property
    def is_final(self) -> bool:
        return self.conclusion_id == "hypothesis"


class Corruption(StrictModel):
    """Change record written to ``meta["corruption"]`` by ``ReasoningChain.corrupt``.

    Which fields are set depends on ``kind`` (see :meth:`_fields_match_kind`);
    a corruption that could not be applied carries only ``kind`` + ``skipped``.
    ``kind`` is the *applied* kind: a ``step_shuffle`` on a chain that is too
    short is recorded as ``premise_substitution``.
    """

    kind: CorruptionKind
    skipped: str | None = Field(default=None, description="Reason, when the corruption was a no-op.")
    permutation: list[int] | None = Field(
        default=None, description="step_shuffle: new order as 0-based indices into the original steps."
    )
    step: int | None = Field(default=None, ge=1, description="Substitutions: 1-based step that was altered.")
    premise_index: int | None = Field(default=None, ge=0, description="premise_substitution*: index in the step.")
    old: str | None = None
    new: str | None = None
    propagated_to: int | None = Field(
        default=None, ge=0, description="conclusion_substitution: later premises rewritten to the new text."
    )

    @model_validator(mode="after")
    def _fields_match_kind(self) -> "Corruption":
        present = {k for k in ("permutation", "step", "premise_index", "old", "new", "propagated_to")
                   if getattr(self, k) is not None}
        if self.skipped is not None:
            if present:
                raise ValueError(f"a skipped corruption carries no change details; got {sorted(present)}")
            return self
        required = {
            "step_shuffle": {"permutation"},
            "premise_substitution": {"step", "premise_index", "old", "new"},
            "premise_substitution_other_tree": {"step", "premise_index", "old", "new"},
            "conclusion_substitution": {"step", "old", "new", "propagated_to"},
        }[self.kind]
        if present != required:
            raise ValueError(f"{self.kind} requires exactly {sorted(required)}; got {sorted(present)}")
        if self.permutation is not None and sorted(self.permutation) != list(range(len(self.permutation))):
            raise ValueError(f"permutation must be a permutation of 0..n-1; got {self.permutation}")
        return self


# --------------------------------------------------------------------------- #
# the Example envelope
# --------------------------------------------------------------------------- #
class ExampleBase(StrictModel):
    """Field-for-field mirror of :class:`~reasoning_trajectories.datasets.base.Example`.

    Subclasses override ``meta`` with a dataset-specific model.
    """

    id: str = Field(min_length=1)
    question: str
    choices: list[str] = Field(description="Answer options, in order.")
    choice_labels: list[str] = Field(description='Labels parallel to `choices`, e.g. ["A", "B", "C", "D"].')
    answer_key: str | None = Field(description="Gold label (one of `choice_labels`), or None if unknown.")
    prompt: str = Field(description='Fully formatted model input, ending in "Reasoning:".')
    context: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent_envelope(self) -> "ExampleBase":
        if len(self.choices) != len(self.choice_labels):
            raise ValueError(
                f"choices ({len(self.choices)}) and choice_labels ({len(self.choice_labels)}) differ in length"
            )
        if self.answer_key is not None and self.answer_key not in self.choice_labels:
            raise ValueError(f"answer_key {self.answer_key!r} is not in choice_labels {self.choice_labels}")
        if not self.prompt.rstrip().endswith("Reasoning:"):
            raise ValueError('prompt must end with "Reasoning:"')
        return self

    @property
    def answer_index(self) -> int | None:
        return None if self.answer_key is None else self.choice_labels.index(self.answer_key)

    @classmethod
    def from_example(cls, example: Any):
        """Validate a loader's ``Example`` (or an ``asdict`` dict) against this schema."""
        data = dataclasses.asdict(example) if dataclasses.is_dataclass(example) else dict(example)
        return cls.model_validate(data)
