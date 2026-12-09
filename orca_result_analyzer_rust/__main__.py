"""Entry point for ``moleditpy -r orca_result_analyzer_rust`` and ``python -m``."""

import sys

from .cli import main

sys.exit(main())
