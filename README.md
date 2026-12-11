# Real data in the right place

Code for the paper **"Real data in the right place: recursive generative augmentation and rare disease recognition in fruit and horticultural crops"** (Sayyed, Jan, Jan, Iqbal, Anwar, Ahmad).

The study asks what happens when synthetic images of rare plant diseases are reused recursively: a diffusion model is fine-tuned on a few real images, its synthetic images are used to train both a disease classifier and the next generator, and so on for five generations. The pipeline runs the whole experiment and the analysis with one command.

**Main findings**

- A purely self-consuming loop drives rare-class recall to zero within five generations. A no-recursion control shows that the recursion itself causes the loss.
- Real images help only where they enter training. Adding them to the generator does not stop the degradation. Keeping them in the classifier's training data keeps recall at the real-only level.
- With 30 real images per class, synthetic images give no measurable gain. With 5–10 real images, they raise recall by 0.13–0.20 at generation 1, but recursion removes almost all of that gain.

## What the pipeline does

| Step | Details |
|---|---|
| Data | Downloads PlantDoc and PlantVillage, inspects the archives, verifies every image, removes exact and near duplicates and images with conflicting labels, and builds 3 repeated train/val/test splits |
| Screening | Seven text-to-image models get LoRA fine-tuning on the real seed images. They are ranked by validation recall gain, KID and near-copy rate. |
| Generators | LoRA (rank 16, 1200 steps); DPM-Solver++ sampling (25 steps, guidance 7.0); 100 images per class and generation |
| Arms | A (synthetic only), B (real anchor in generator and classifier), C (classifier anchor), D (generator anchor), NR (no recursion), ACC (accumulate), anchor sweep 5/10/20, real-only controls |
| Classifiers | ResNet-50, EfficientNet-B0, ViT-Small (timm); 3 seeds each; 40 epochs |
| Metrics | Rare-class recall, macro-F1; KID (DINOv2 and Inception features) with a real-vs-real floor; FID; diversity; near-copy rate |
| Statistics | Bootstrap intervals stratified by class; paired differences; linear mixed models on generations 2–5 |

Every step is cached in `work/state`. If a run stops, starting it again skips the finished jobs. Jobs run as separate processes, one GPU each, and the batch size is halved and the job retried after an out-of-memory error.

## Requirements

- Python 3.11
- An NVIDIA GPU. The study ran on one RTX 5090 (32 GB); the SDXL-based screening models need about 32 GB.
- About 200 GB of free disk space
- Run time: about 61 GPU-hours on one RTX 5090 for the full study

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

On Windows, `windows\RUN.bat` installs Python 3.11, creates a virtual environment, installs the packages and starts the pipeline.

## Running

```bash
python run.py               # stage 1: data, smoke test, generator screening
python run.py --continue    # stage 2: main experiment and analysis
```

The run stops after stage 1 so that the generated images can be checked visually. Use `python run.py --samples` to get a PDF of them before continuing. The generators used in the main experiment are set in `recaug/config.py` (`force_generators`). Leave that list empty to use the automatic ranking.

Other commands:

| Command | Purpose |
|---|---|
| `python run.py --samples` | PDF with generated images of every screened model |
| `python run.py --export` | `PAPER_RESULTS_<date>.zip` (tables, figures, splits) and `FULL_RELEASE_<date>.zip` (adds all images and LoRA weights) |
| `python run.py --stop-stage2` | Stops a running experiment; finished work is kept |
| `python scripts/collect_images.py` | Collects only the synthetic images, with a per-image index |
| `python paper/make_paper_tables.py --results work/results` | Table 5, Figure 5 and the supplementary workbook of the paper |

Settings can be changed in `recaug/config.py`, or overridden without editing the code in a `config_override.json` in the repository folder. For example:

```json
{"generations": 3, "replicates": 1, "classifier": {"epochs": 20}}
```

**Optional extras**

- **Phone notifications:** copy `notify.example.txt` to `notify.txt` and set an [ntfy](https://ntfy.sh) topic.
- **Google Drive upload:** put an `rclone.conf` with a remote called `gdrive` in the repository folder. Results are then copied every 10 minutes.

Neither file should be committed; both are listed in `.gitignore`.

For a quick test of the pipeline on a CPU, with tiny random models and a small part of the data:

```bash
PDC_TINY=1 python run.py --continue
```

## Outputs

```
work/results/
  REPORT.md                     summary of all results
  tables/                       summary_by_condition.csv, classifier_runs.csv, per_class_recall.csv,
                                generator_metrics.csv, generator_screening.csv, anchor_sweep.csv,
                                auc_and_time_to_failure.csv, mixed_model.txt, confusion_*.csv
  figures/                      recall and generator-metric curves, anchor sweep, sample grids
  samples_stage1/               sample PDF of the screened generators
  expert_packet/                blinded images and rating sheet for an expert check
work/jobs/<ds>/<rep>/<generator>/<chain>/S<n>/img/   generated images (c<k>_<index>.png)
```

Chains: `root` = generation 1, trained on the real seed images; `gs` = retrained on its own images only; `ga<b>` = retrained with b real images per class; `nr` = no recursion; `acc` = all earlier images kept.

## Repository layout

```
run.py                  entry point
recaug/
  config.py             all settings
  data.py               dataset download, cleaning and splits
  plan.py               job graph (chains, arms, classifier runs)
  scheduler.py          multi-GPU scheduler with resume and retries
  worker.py             worker process entry point
  jobs_lora.py          LoRA fine-tuning
  jobs_sample.py        image sampling
  jobs_classifier.py    classifier training and evaluation
  jobs_metrics.py       KID, FID, diversity, near-copy rate
  selection.py          generator selection after screening
  analysis.py           tables, bootstrap intervals, mixed models, figures
  pipeline.py           orchestration of the stages
  samples.py, tools.py  sample PDF, export
  env.py, notify.py, upload.py, utils.py, context.py
paper/make_paper_tables.py   paper-specific table, figure and supplementary workbook
scripts/collect_images.py    image collection for data release
windows/                     one-click launchers for Windows
```

## Data

PlantDoc (Singh et al., 2020) and PlantVillage (Hughes & Salathé, 2015) are downloaded from their original GitHub repositories and are not redistributed here. Please follow their licences. The generated images and LoRA weights are archived separately: [Zenodo DOI to be added].

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

MIT
