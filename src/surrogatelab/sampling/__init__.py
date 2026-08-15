"""Design-of-experiments samplers on the unit cube.

Two families share the :class:`Sampler` interface:
  * Space-filling (one-shot, non-adaptive):
        :class:`RandomSampler`, :class:`LHSSampler`, :class:`HaltonSampler`.
  * Greedy adaptive (extend an existing design one point at a time,
    refitting the surrogate at each step):
        :class:`PGreedySampler`, :class:`FGreedySampler`,
        :class:`BetaGreedySampler`, :class:`MEPESampler`,
        :class:`EIGFSampler`, :class:`SequentialMaximinSampler`.

Importing this package registers every concrete sampler into
:data:`SAMPLER_REGISTRY`; instantiate by name with :func:`get_sampler`.
The flat ``surrogatelab.sampling`` import paths are preserved here.
"""
from __future__ import annotations

from .base import (
    GreedyContext,
    GreedySampler,
    SAMPLER_REGISTRY,
    Sampler,
    get_sampler,
    list_samplers,
    register_sampler,
    _membership_mask,
    _nearest_index,
    _parse_beta,
)
from .spacefilling import (
    HaltonSampler,
    LHSSampler,
    RandomSampler,
    SpaceFillingSampler,
)
from .greedy import (
    BetaGreedySampler,
    EIGFSampler,
    FGreedySampler,
    MEPESampler,
    PGreedySampler,
    SequentialMaximinSampler,
)

__all__ = [
    "Sampler",
    "SpaceFillingSampler",
    "GreedySampler",
    "GreedyContext",
    "RandomSampler",
    "LHSSampler",
    "HaltonSampler",
    "PGreedySampler",
    "FGreedySampler",
    "BetaGreedySampler",
    "MEPESampler",
    "EIGFSampler",
    "SequentialMaximinSampler",
    "SAMPLER_REGISTRY",
    "register_sampler",
    "get_sampler",
    "list_samplers",
]
