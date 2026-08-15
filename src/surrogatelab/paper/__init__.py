"""The paper's experiments, statistics tables and figures.

Four entry points, one per CLI subcommand:

  * :mod:`.runner`    - ``run``: one problem x QoI x strategy over a seed range.
  * :mod:`.campaigns` - ``campaign``: the four sensitivity campaigns.
  * :mod:`.tables`    - ``analyze``: every numbered table, from stored CSVs.
  * :mod:`.figures`   - ``figures``: all ten publication figures, from stored CSVs.

:mod:`.naming` holds the single mapping between the command-line names used in
the paper (``rd_4p``, ``psi1``, ``nn_loo``) and the internal identifiers that
key every stored CSV (``RD-4D``, ``J``, ``f-greedy``).
:mod:`.workspace` stages the frozen ``data/`` tree into the writable
``results/`` tree that the analyses read and write.
"""
