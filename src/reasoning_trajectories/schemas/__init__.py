"""Pydantic schemas for what each dataset loader outputs.

One schema per loader in :mod:`reasoning_trajectories.datasets`::

    OpenBookQA        -> OpenBookQAExample
    EntailmentBank    -> EntailmentBankExample
    PairedCorruption  -> PairedCorruptionExample

Each mirrors the ``Example`` dataclass and types its ``meta``::

    from reasoning_trajectories.schemas import EntailmentBankExample
    ex = EntailmentBankExample.from_example(next(iter(dataset)))
    ex.meta.entailment_steps[0].premises
    EntailmentBankExample.model_json_schema()      # JSON Schema

Requires ``pydantic>=2``. Not imported by the package root, so the core pipeline
does not depend on it.
"""
from .common import Corruption, CorruptionKind, EntailmentStep, ExampleBase, ReasoningFormat
from .entailmentbank import EntailmentBankExample, EntailmentBankMeta
from .openbookqa import OpenBookQAExample, OpenBookQAMeta
from .paired_corruption import PairedCorruptionExample, PairedCorruptionMeta

__all__ = [
    "ExampleBase",
    "EntailmentStep",
    "Corruption",
    "CorruptionKind",
    "ReasoningFormat",
    "OpenBookQAExample",
    "OpenBookQAMeta",
    "EntailmentBankExample",
    "EntailmentBankMeta",
    "PairedCorruptionExample",
    "PairedCorruptionMeta",
]
