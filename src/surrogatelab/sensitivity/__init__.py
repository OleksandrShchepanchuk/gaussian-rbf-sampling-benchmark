"""The Heat scoring-parameter and target-transform sensitivity campaigns.

Both campaigns are additive: they write only under ``<results>/sensitivity`` and
read the frozen primary records read-only. Production refuses to start until
the protocol audit and the isolated smoke gate both pass against the active
scientific code.
"""

from .analysis import run_heat_attainment
from .audit import run_protocol_audit, run_smoke_tests
from .runner import run_production_campaign

__all__ = [
    "run_protocol_audit",
    "run_smoke_tests",
    "run_production_campaign",
    "run_heat_attainment",
]
