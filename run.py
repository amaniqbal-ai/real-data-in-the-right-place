#!/usr/bin/env python
"""Entry point.

    python run.py                 stage 1: data, smoke test, generator screening
    python run.py --continue      stage 2: main experiment and analysis
    python run.py --export        results ZIP and full release ZIP
    python run.py --samples       PDF with generated images of every screened model
    python run.py --stop-stage2   stop a running experiment

Run the same command again after an interruption: finished steps are skipped.
"""
from recaug.cli import main

if __name__ == "__main__":
    main()
