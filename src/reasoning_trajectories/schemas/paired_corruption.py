"""Output schema of :class:`reasoning_trajectories.datasets.PairedCorruption`.

``PairedCorruption`` wraps a dataset and yields, per valid chain, a ``valid``
and a ``corrupted`` :class:`Example`. Each is the wrapped example (here
EntailmentBank, the only dataset that carries ``entailment_steps``) with three
extra ``meta`` keys: ``condition``, ``pair_id`` and ``corruption``.
"""
from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from .common import Corruption
from .entailmentbank import EntailmentBankExample, EntailmentBankMeta


class PairedCorruptionMeta(EntailmentBankMeta):
    condition: Literal["valid", "corrupted"]
    pair_id: str
    corruption: Corruption | None = None

    @model_validator(mode="after")
    def _corruption_matches_condition(self) -> "PairedCorruptionMeta":
        if self.condition == "valid" and self.corruption is not None:
            raise ValueError("a valid example must have corruption=None")
        if self.condition == "corrupted" and self.corruption is None:
            raise ValueError("a corrupted example must carry a corruption record")
        return self


class PairedCorruptionExample(EntailmentBankExample):
    """One member of a (valid, corrupted) pair.

    * valid member     -- ``id == meta.pair_id`` (the original id), ``entailment_steps`` unchanged.
    * corrupted member -- ``id == "<pair_id>__<corruption.kind>"``; ``entailment_steps`` and
      ``reasoning`` reflect the corruption (corrupted slots carry id ``SUB``). ``prompt`` and
      ``context`` are those of the original.
    """

    meta: PairedCorruptionMeta

    @model_validator(mode="after")
    def _id_follows_pair_convention(self) -> "PairedCorruptionExample":
        m = self.meta
        expected = m.pair_id if m.condition == "valid" else f"{m.pair_id}__{m.corruption.kind}"
        if self.id != expected:
            raise ValueError(f"id should be {expected!r} for a {m.condition} example; got {self.id!r}")
        return self
