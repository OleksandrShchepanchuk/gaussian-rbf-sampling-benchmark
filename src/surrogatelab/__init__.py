"""Library components shared by the adaptive-sampling experiments.

Subpackages (lazily imported via ``__getattr__``):
  * :mod:`.problems`   - parametric forward models with scalar QoIs
    (Branin, the boundary-layer Heat/Graetz pair, the two-species
    reaction-diffusion system in its 2- and 4-parameter variants).
  * :mod:`.surrogates` - `RBFSurrogate` (the study surrogate) and
    `KrigingSurrogate` (the diagnostic backbone) behind one interface.
  * :mod:`.sampling`   - space-filling (Random/LHS/Halton), sequential
    maximin and response-informed greedy samplers.
  * :mod:`.metrics`    - error metrics (NRMSE, MAE, MRE, max errors).
  * :mod:`.pipeline`   - equal-budget benchmark driver.
  * :mod:`.paper`      - the paper's tables, figures and campaigns.
  * :mod:`.fem`        - P1 finite elements on 1D uniform meshes.
  * :mod:`.plotting`   - shared figure primitives.
"""
from __future__ import annotations

from importlib import import_module

__version__ = "1.0.0"

_SYMBOL_MODULES = {
    "Metrics": ".metrics",
    "compute_metrics": ".metrics",
    "KERNELS": ".surrogates",
    "RBFSurrogate": ".surrogates",
    "KrigingSurrogate": ".surrogates",
    "get_kernel": ".surrogates",
    "pairwise_distances": ".surrogates",
    "GreedyContext": ".sampling",
    "GreedySampler": ".sampling",
    "BetaGreedySampler": ".sampling",
    "Sampler": ".sampling",
    "SpaceFillingSampler": ".sampling",
    "SAMPLER_REGISTRY": ".sampling",
    "get_sampler": ".sampling",
    "list_samplers": ".sampling",
    "register_sampler": ".sampling",
    "AdvDiffAMICon_FD": ".problems",
    "BraninProblem": ".problems",
    "HeatAMICon_FD": ".problems",
    "Problem": ".problems",
    "ReactionDiffusionProblem": ".problems",
    "ExperimentConfig": ".pipeline",
    "RunSpec": ".pipeline",
    "make_test_set": ".pipeline",
    "run_comparison": ".pipeline",
    "samples_to_tolerance": ".pipeline",
    "summarise": ".pipeline",
}

_SUBMODULES = {"fem", "plotting"}

__all__ = [
    *sorted(_SYMBOL_MODULES),
    *sorted(_SUBMODULES),
    "__version__",
]


def __getattr__(name: str):
    if name in _SUBMODULES:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _SYMBOL_MODULES:
        module = import_module(_SYMBOL_MODULES[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
