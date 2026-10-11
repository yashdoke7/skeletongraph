"""Backward-compatible alias for the renamed submission figure generator.

New documentation and replication packages use
``eval.scripts.make_submission_figures``.
"""

from eval.scripts.make_submission_figures import *  # noqa: F401,F403
from eval.scripts.make_submission_figures import main


if __name__ == "__main__":
    main()
