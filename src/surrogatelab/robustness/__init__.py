"""Independent robustness analyses supporting the paper's tables and figures.

  * :mod:`.unpaired`        - the independent two-sample permutation analysis
    (the second Holm family behind Tables 6.1, 6.2 and A.2).
  * :mod:`.attainment`      - tolerance attainment by budget and the conditional
    first attaining budget (Table 6.3, Figure 6.2).
  * :mod:`.rd4d_validation` - the 8192-point scrambled-Sobol 2S-RD-4P validation
    robustness campaign (Figure B.1).

Every artefact is written under ``<results>/robustness/``.
"""
from __future__ import annotations

from .common import ANALYSIS_DIRNAME, analysis_dir

__all__ = ["ANALYSIS_DIRNAME", "analysis_dir"]
