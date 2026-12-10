# Masked Training and Teacher-Guided Ranking for Video Person Re-Identification

Research code and experiment records by Sadaf Abdullah.

The repository name BUSH-ReID and legacy checkpoint identifiers are retained for reproducibility.

The student learns a video retrieval embedding with a DINOv3 ViT-S/16 student and a frozen PSTA teacher. The student processes 256 × 128 frames and averages their class-token features over time. A single backbone serves the clean and masked training branches. Clean retrieval uses the student alone.

## Repository contents

- [MARS E100 training](training/mars_e100.py) and [Duke E100 training](training/duke_e100.py) adapt the original experiment programs for local storage. Both retain the training loop, evaluation schedule and optimizer recovery.
- [MARS E150](training/mars_e150.py) continues from E100. [Duke E120](training/duke_e120.py) and [Duke E150](training/duke_e150.py) run the eight-frame continuations. Pass the preceding checkpoint with `--source` and use a fresh output directory for each stage. The MARS continuation also takes a separate `--exports` directory.
- [The 06C pilot](training/mars_06c.py) runs all five baseline and ablation variants with the MARS E100 command-line inputs. [Step-23 merging](merging/mars_step23.py) rebuilds the MARS blend from the four source checkpoints. [Tracklet inference](evaluation/embed.py) embeds a sequence of local images at four or eight frames.
- [Model operations](models/student.py), [distillation objective](losses/bush.py) and [retrieval metrics](evaluation/retrieval.py) expose the method independently of the training scripts.
- [Experiment configurations](configs), [official test results](results/official.csv) and [ablation measurements](ablation/mars_06c_validation.csv) accompany the code.

## Reproduce an E100 run

Use Linux, Python 3.11 or later with fork-based data-loader workers, a CUDA-capable PyTorch installation and a dedicated output directory. Use the same command and output directory to resume. The program checks the saved recipe when reopening a run.

~~~bash
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3.git /work/dinov3
git -C /work/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
python training/mars_e100.py --inputs /data/research --frames-root /scratch/MARS --backbone /work/dinov3 --output /runs/mars-e100
python training/duke_e100.py --inputs /data/research --duke-root /data/DukeMTMC-VideoReID --teacher-cache /data/duke_teacher_cache.pt --backbone /work/dinov3 --output /runs/duke-e100
~~~

The [input guide](docs/inputs.md) specifies the authorized datasets, splits, teacher embeddings and pretrained weights these commands require. The dependency list records imports. The [environment record](configs/environment.md) distinguishes versions present in the research archive from the CPU validation environment. A fresh full-length training reproduction is pending.

## MARS results in the paper

With four frames per tracklet, the longer-trained student achieved **90.15% Rank-1 and 84.16% mAP** on clean MARS. The [Step-23 merge](merging/mars_step23.py) combines parameters from epochs 70, 100, 105 and 150 into one inference model. Under 25% patch masking it retained 89.55% Rank-1 and 82.35% mAP.

The separate 20-epoch experiment compares training objectives at a fixed budget. Values below are test mAP (%) over 1,980 MARS queries. Each masked evaluation hides 25% of patch positions on both query and gallery clips.

| Training objective | Seed 468 clean | Seed 468 masked | Seed 469 clean | Seed 469 masked |
|---|---:|---:|---:|---:|
| M0, masked supervision | 70.04 | 66.87 | 68.29 | 65.10 |
| E3, full objective | 71.50 | 68.30 | 70.54 | 67.37 |

E3 seed 469 is taken from the retained evaluation log summary. The paper includes the component ablations, seed-468 ranking diagnostic and cross-dataset results on iLIDS-VID.

## Reported retrieval accuracy

Values are percentages from the original experiment reports. MARS used 1,980 valid queries and Duke used 702. The eight-frame Duke E145 checkpoint reached the highest Rank-1 in this table. E150 reached the highest mAP.

| Dataset | Checkpoint | Frames | Rank-1 | mAP |
|---|---|---:|---:|---:|
| MARS | E100 | 4 | 89.65 | 84.13 |
| MARS | E150 | 4 | 89.49 | 83.33 |
| MARS | Step-23 merge, clean | 4 | 90.15 | 84.16 |
| MARS | Step-23 merge, 25% masked | 4 | 89.55 | 82.35 |
| Duke | E100 | 4 | 92.88 | 92.17 |
| Duke | E120 | 8 | 93.87 | 93.52 |
| Duke | E145 | 8 | 94.16 | 93.78 |
| Duke | E150 | 8 | 94.02 | 93.84 |
| Duke | V2 merge, step 200 | 8 | 93.87 | 93.77 |

The [protocol notes](docs/protocols.md) describe masking, split conventions and the limits of cross-dataset comparisons. [Checkpoint verification](checkpoints/README.md) lists the locally validated merge weights.

To score a local checkpoint, use [official evaluation](evaluation/official.py). For example, `python evaluation/official.py mars --root /data/MARS/bbox_test --info /data/MARS/info --backbone /work/dinov3 --checkpoint /runs/mars-e100/resume.pt --frames 4 --output mars-e100.json` writes Rank-1, Rank-5, Rank-10, mAP and the number of valid queries. Duke uses its dataset root containing `query` and `gallery`.

## Tests

~~~bash
python -m unittest discover -s tests -v
~~~

Sadaf Abdullah is the citation author. The release draft awaits license selection and approval to distribute the repository and weights. [Upstream software and dataset access](docs/upstream.md)
