"""Backward-compatible alias for the renamed submission analysis entry point.

New documentation and replication packages use ``eval.scripts.paper_analysis``.
This module remains only so older commands and notebooks do not break.
"""

from eval.scripts.paper_analysis import *  # noqa: F401,F403
from eval.scripts.paper_analysis import main


if __name__ == "__main__":
    main()
