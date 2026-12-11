"""Recursive synthetic augmentation of rare plant-disease classes.

The pipeline fine-tunes text-to-image diffusion models (LoRA) on a few real images of rare disease
classes, samples synthetic images, retrains the generator on its own output for several generations
and measures how classifiers trained with these images perform on real test images.

Stages (each step is cached in work/state, so an interrupted run continues where it stopped):
  1  data: download PlantDoc and PlantVillage, inspect, verify, de-duplicate, build repeated splits
  2  GPU self-test and model downloads
  3  smoke test: the whole pipeline in miniature
  4  generator screening at generation 1 (validation split only)
  5  main experiment: all arms x generations x replicates x classifiers
  6  analysis: tables, bootstrap intervals, mixed-effects models, figures, report

Jobs run as separate worker processes, one GPU per worker.
"""
from .config import PIPELINE_VERSION as __version__  # noqa: F401
