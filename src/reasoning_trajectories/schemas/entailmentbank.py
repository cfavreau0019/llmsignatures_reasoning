"""Output schema of :class:`reasoning_trajectories.datasets.EntailmentBank`.

EntailmentBank ships gold multi-step reasoning, so ``meta`` carries the proof as
resolved, id-annotated ``entailment_steps`` plus the rendered ``reasoning`` text.
The "choices" are degenerate: a single short answer (label ``A``) or none.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .common import EntailmentStep, ExampleBase, ReasoningFormat, StrictModel


class EntailmentBankMeta(StrictModel):
    dataset: Literal["entailmentbank"]
    task: Literal[1, 2, 3] = Field(description="1 = gold leaves only, 2 = + distractors, 3 = full corpus.")
    split: Literal["train", "dev", "test"] = Field(description="`validation` is normalised to `dev`.")
    hypothesis: str
    answer_text: str
    reasoning: str = Field(description="`ReasoningChain.text`, rendered in `reasoning_format`.")
    reasoning_format: ReasoningFormat
    entailment_steps: list[EntailmentStep]
    proof_raw: str = Field(description="Raw proof string (task-1 numbering for task 3), `$proof$ =` prefix removed.")
    proof_borrowed_from_task1: bool = Field(description="True when the proof came from the matching task-1 record.")
    depth_of_proof: int | None = None
    length_of_proof: int = Field(ge=0, description="Raw `length_of_proof`, falling back to the step count.")
    n_distractors: int = Field(ge=0, description="Distractors marked in the raw record (0 for task 3).")

    @model_validator(mode="after")
    def _steps_are_numbered_in_order(self) -> "EntailmentBankMeta":
        got = [s.step for s in self.entailment_steps]
        if got != list(range(1, len(got) + 1)):
            raise ValueError(f"entailment_steps must be numbered 1..n in order; got {got}")
        return self


class EntailmentBankExample(ExampleBase):
    """One EntailmentBank item.

    * ``question``     -- the raw question, or the hypothesis if the question is empty.
    * ``choices``      -- ``[answer]`` (label ``A``) or ``[]`` when there is no answer.
    * ``context``      -- the numbered fact list (``"1. fact\\n2. fact"``), also embedded in ``prompt``.
    """

    meta: EntailmentBankMeta
    choices: list[str] = Field(max_length=1)

    @model_validator(mode="after")
    def _single_answer_envelope(self) -> "EntailmentBankExample":
        if self.choices:
            if self.choice_labels != ["A"] or self.answer_key != "A":
                raise ValueError("a single answer must use choice_labels ['A'] and answer_key 'A'")
        elif self.answer_key is not None:
            raise ValueError("answer_key must be None when there are no choices")
        return self
