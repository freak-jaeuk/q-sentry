"""``python -m qsentry``: the command line of :mod:`qsentry.cli`.

Importing the CLI loads no third-party package; each command imports what it needs. So
``python -m qsentry eval`` is the same stdlib-only tool as ``python -m qsentry.eval`` (17장).
"""

from .cli import main

raise SystemExit(main())
