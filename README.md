# labelforge

Measuring how the quality of automatically generated annotations affects the accuracy of a lightweight object detector.

Open-vocabulary detectors such as Grounding DINO and OWLv2 can annotate images from class names alone, but they are too slow for real-time use. This project uses them as annotator models to pseudo-label Pascal VOC and trains a YOLO11n target detector on the result. The pipeline itself is established; the contribution is a controlled study of the annotation decisions behind it:

| ID | Research question |
| --- | --- |
| Q1 | How does the annotator's confidence threshold trade label precision against recall, and how does that propagate to detector mAP? |
| Q2 | Do per-class thresholds outperform a single global threshold? |
| Q3 | Does keeping only the boxes both annotators agree on remove more incorrect labels than correct ones? |
| Q4 | How much accuracy does replacing 5 / 10 / 25 % of the pseudo-labels with human annotations recover? |

## Related work

Griffin et al. [6] is the closest study: it auto-labels VOC with foundation models and trains YOLO11 on the result, reporting 0.718 mAP@0.5 for YOLO11n against 0.756 with human labels. Popp et al. [7] combine human labels on selected images with auto-labels. This project adds a controlled comparison of missing boxes and false positives, and selects images by the disagreement between two annotators. Absolute mAP values are not directly comparable because the training setups differ.

## Models

| Role | Model |
| --- | --- |
| Annotator | [Grounding DINO (Swin-T)](https://huggingface.co/IDEA-Research/grounding-dino-tiny) |
| Annotator | [OWLv2 (base, patch16, ensemble)](https://huggingface.co/google/owlv2-base-patch16-ensemble) |
| Target detector | [YOLO11n](https://docs.ultralytics.com/models/yolo11/) |

## Data and protocol

Pascal VOC 2007+2012 `trainval` forms the training pool; VOC2007 `test` is the held-out test set.

| Split | Content | Used for |
| --- | --- | --- |
| train | pool minus validation (~15.7k images) | detector training; manual subsets are drawn from here |
| val | 800 random pool images | annotator suitability check, prompt and threshold selection |
| test | VOC2007 test (4,952 images) | final evaluation only, never used for any decision |

- Test images are checked against the training pool by MD5 hash.
- Manual subsets are image-level, seeded, nested (5 % ⊂ 10 % ⊂ 25 %) and contain at least 20 images per class.
- Every detector run uses identical images, initial weights, seed and hyper-parameters; only the labels change.
- The last-epoch checkpoint is evaluated, so no ground truth is used for model selection.

**Metrics.** VOC-style AP@0.5 (difficult objects ignored) for annotators and label sets; detector mAP@0.5 and mAP@0.5:0.95 on the test set; for consensus labels, the share of incorrect labels removed and of correct labels retained.

## Results so far

**Annotator suitability** (800 val images, [`results/01_pilot`](results/01_pilot)):

| Annotator | mAP@0.5 | Threshold | Precision | Recall | F1 | ms / image (T4) |
| --- | --- | --- | --- | --- | --- | --- |
| Grounding DINO | 0.818 | 0.45 | 0.78 | 0.80 | 0.79 | 511 |
| OWLv2 | 0.865 | 0.20 | 0.58 | 0.70 | 0.63 | 416 |

Both annotators rank VOC objects well, but a single global threshold fails on individual classes: OWLv2 never scores `person` above 0.32 (recall 0.28 at its threshold despite 0.84 AP), and Grounding DINO keeps only 18 of 193 `dining table` boxes. This motivates the per-class thresholds of Q2.

![Per-class AP of both annotators](results/01_pilot/pilot_sinif_ap.png)

![Sample predictions: ground truth (green), Grounding DINO (red), OWLv2 (blue)](results/01_pilot/pilot_ornekler.png)

**Consensus labels** (15,751 train images, [`results/02_labeling`](results/02_labeling)): agreement between the annotators removes 70 % of Grounding DINO's and 86 % of OWLv2's incorrect boxes, while retaining 63 % of correct boxes (precision 0.90, recall 0.58, F1 0.71).

![Label precision and recall versus confidence threshold](results/02_labeling/etiket_kalitesi.png)

**Detector trained on pseudo-labels** (YOLO11n, 50 epochs, VOC2007 test, [`results/03_phase1`](results/03_phase1)):

| Run | Train images | Label precision | Label recall | Test mAP@0.5 | Test mAP@0.5:0.95 | % of upper bound |
| --- | --- | --- | --- | --- | --- | --- |
| `ust_sinir` (human labels) | 15,751 | 1.00 | 1.00 | 0.819 | 0.621 | 100 |
| `karisik_p10` (OWLv2 + 10 % human) | 15,751 | 0.64 | 0.73 | **0.771** | **0.576** | **94.2** |
| `owlv2` | 15,751 | 0.60 | 0.69 | 0.754 | 0.563 | 92.1 |
| `gdino` | 15,751 | 0.79 | 0.80 | 0.731 | 0.547 | 89.3 |
| `ortak` (consensus) | 15,751 | 0.90 | 0.58 | 0.730 | 0.539 | 89.1 |
| `sadece_p10` (10 % human only) | 1,575 | 1.00 | 1.00 | 0.717 | 0.512 | 87.6 |

![Phase 1 test mAP@0.5](results/03_phase1/asama1_sonuclar.png)

Without any human annotation the detector recovers ~90 % of the supervised result. Label F1 does not predict detector accuracy: OWLv2 has the noisiest labels yet the best detector, and the high-precision consensus set is not better than either source. The remaining gap is concentrated in the classes the pilot flagged — Grounding DINO labels drop `dining table` to 0.10 AP and `boat` to 0.46, OWLv2 labels drop `person` to 0.53 — while most other classes stay within a few points of the upper bound.

Replacing 10 % of the OWLv2 labels with human annotations (Q4) raises test mAP@0.5 from 0.754 to 0.771, closing 27 % of the gap to the upper bound; most of the gain comes from `person` (0.53 → 0.70). Those 1,575 human-labelled images alone reach only 0.717, below every pseudo-label run, so the full pseudo-labelled pool contributes more than the human subset on its own.

**Phase 2** ([`results/03_phase2`](results/03_phase2)):

| Run | Train images | Label precision | Label recall | Test mAP@0.5 | Test mAP@0.5:0.95 | % of upper bound |
| --- | --- | --- | --- | --- | --- | --- |
| `karisik_p25` (OWLv2 + 25 % human) | 15,751 | 0.70 | 0.77 | **0.786** | **0.589** | **96.0** |
| `sadece_p25` (25 % human only) | 3,938 | 1.00 | 1.00 | 0.771 | 0.566 | 94.2 |
| `karisik_p5` (OWLv2 + 5 % human) | 15,751 | 0.62 | 0.71 | 0.763 | 0.570 | 93.2 |
| `owlv2_sinif` (per-class thresholds) | 15,751 | 0.83 | 0.74 | 0.762 | 0.562 | 93.1 |
| `gdino_sinif` (per-class thresholds) | 15,751 | 0.80 | 0.77 | 0.737 | 0.547 | 90.0 |
| `sadece_p5` (5 % human only) | 788 | 1.00 | 1.00 | 0.690 | 0.485 | 84.3 |

![Phase 2 test mAP@0.5](results/03_phase2/asama2_sonuclar.png)

Per-class thresholds (Q2) help only slightly: +0.8 points for OWLv2 and +0.5 for Grounding DINO. For OWLv2 they raise label precision from 0.60 to 0.83 and recall from 0.69 to 0.74, yet the detector gains less than one point, which again shows that label quality and detector accuracy are only loosely coupled. The per-class AP shows why the average moves so little: `person` rises from 0.53 to 0.75, but `boat` falls from 0.67 to 0.37.

Human annotations (Q4) close 13 / 27 / 49 % of the gap between OWLv2 and the upper bound at 5 / 10 / 25 %. Combining them with the pseudo-labelled pool always beats the human subset alone, but the margin shrinks as the human share grows: +7.2 points at 5 %, +5.5 at 10 %, +1.4 at 25 %. Pseudo-labels are therefore most valuable when the annotation budget is small.

**Seed repeats** ([`results/05_repeats`](results/05_repeats)): the five main runs were trained twice more with different detector seeds (43, 44); labels, data split and thresholds are unchanged.

| Run | Seed 42 | Seed 43 | Seed 44 | Mean mAP@0.5 | Std | % of upper bound |
| --- | --- | --- | --- | --- | --- | --- |
| `ust_sinir` | 0.819 | 0.820 | 0.821 | 0.820 | 0.001 | 100.0 |
| `karisik_p10` | 0.771 | 0.770 | 0.770 | 0.770 | 0.001 | 94.0 |
| `owlv2` | 0.754 | 0.760 | 0.755 | 0.756 | 0.003 | 92.2 |
| `gdino` | 0.731 | 0.740 | 0.736 | 0.736 | 0.004 | 89.7 |
| `ortak` | 0.730 | 0.730 | 0.731 | 0.730 | 0.001 | 89.1 |

![Seed repeats: mean and standard deviation](results/05_repeats/tekrar_ozet.png)

The standard deviation across seeds is at most 0.4 points and no two seeds of the same run differ by more than 0.9, well below the gaps the conclusions rest on; the seed ranges of neighbouring runs do not overlap: OWLv2 beats Grounding DINO by 2.0 points, 10 % human labels add 1.4 points over OWLv2, and the upper bound stays 5 points ahead. The ranking is identical for every seed except that Grounding DINO and consensus labels, tied at seed 42, separate slightly on average (0.736 vs 0.730), so consensus filtering is at best neutral.

**Active selection** ([`results/07_selection`](results/07_selection)): the human-labelled images are chosen by the annotator models instead of at random; the budget in images and everything else is unchanged. Selection uses only model predictions, no ground truth.

| Budget | Selection | Human images | Human boxes | Test mAP@0.5 | % of upper bound |
| --- | --- | --- | --- | --- | --- |
| 5 % | random (`karisik_p5`) | 788 | 2,027 | 0.763 | 93.2 |
| 5 % | near-threshold OWLv2 boxes (`belirsiz_p5`) | 788 | 4,870 | 0.777 | 94.9 |
| 5 % | annotator disagreement (`anlasmazlik_p5`) | 788 | 5,464 | 0.774 | 94.6 |
| 10 % | random (`karisik_p10`) | 1,575 | 3,922 | 0.771 | 94.2 |
| 10 % | near-threshold OWLv2 boxes (`belirsiz_p10`) | 1,575 | 8,728 | 0.781 | 95.4 |
| 10 % | annotator disagreement (`anlasmazlik_p10`) | 1,575 | 9,228 | **0.786** | **96.1** |
| 25 % | random (`karisik_p25`) | 3,938 | 9,532 | 0.786 | 96.0 |

![Active selection test mAP@0.5](results/07_selection/secim_sonuclar.png)

Both selection rules beat random selection at the same image budget, by 1.1–1.4 points at 5 % and 1.0–1.5 points at 10 %, several times the seed spread (std ≤ 0.4). Disagreement-based selection at 10 % matches random selection at 25 % with 2.5 times fewer images. The selected images are, however, much more crowded: they hold 2.3–2.7 times as many boxes as random ones, and per human box the gain disappears (`anlasmazlik_p10` and `karisik_p25` reach the same mAP with about the same number of boxes). Selection therefore helps when the cost is counted per image reviewed, not per box drawn. Each selection run was trained with one seed.

**All runs together** ([`results/ozet.csv`](results/ozet.csv), per class in [`results/ozet_sinif.csv`](results/ozet_sinif.csv)): over the 17 seed-42 runs that use the full image set, test mAP@0.5 follows label recall (Spearman 0.75) and not label precision (−0.05). This is descriptive, since several runs share the same OWLv2 labels, but it agrees with the controlled label-noise study below.

## Experiments

| Run | Training labels | Question |
| --- | --- | --- |
| `ust_sinir` | 100 % human annotations | upper bound |
| `gdino`, `owlv2` | pseudo-labels, one global threshold tuned on val | Q1 |
| `ortak` | boxes both annotators agree on (IoU ≥ 0.5) | Q3 |
| `karisik_p10` | best pseudo-labels + 10 % human annotations | Q4 |
| `sadece_p10` | the same 10 % human annotations only | Q4 control |
| `gdino_sinif`, `owlv2_sinif` | pseudo-labels, per-class thresholds tuned on val | Q2 (Phase 2) |
| `karisik_p5`, `karisik_p25` | best pseudo-labels + 5 / 25 % human annotations | Q4 (Phase 2) |
| `sadece_p5`, `sadece_p25` | the same human subsets only | Q4 control (Phase 2) |
| `eksik_25`, `eksik_50` | human annotations with 25 / 50 % of boxes removed | label-noise study |
| `yanlis_25`, `yanlis_50` | human annotations plus OWLv2 false positives equal to 25 / 50 % of the box count | label-noise study |
| `belirsiz_p5`, `belirsiz_p10` | OWLv2 pseudo-labels + human labels on the images with the most near-threshold OWLv2 boxes | active selection vs `karisik_pN` |
| `anlasmazlik_p5`, `anlasmazlik_p10` | OWLv2 pseudo-labels + human labels on the images where the two annotators disagree most | active selection vs `karisik_pN` |
| `<run>_s1`, `<run>_s2` | same labels as `<run>`, detector trained with seed 43 / 44 | seed repeats of `ust_sinir`, `owlv2`, `gdino`, `ortak`, `karisik_p10` |

The label-noise study (`kaggle/04`) tests the Phase 1 observation that the detector tolerates false positives better than missing boxes. Injected false positives are OWLv2's most confident unmatched predictions on the training pool, so the noise matches what an annotator model actually produces. For reference, OWLv2 pseudo-labels miss ~31 % of objects and add false positives equal to ~46 % of the true box count.

| Run | Label precision | Label recall | Test mAP@0.5 | % of upper bound |
|---|---|---|---|---|
| upper bound | 1.00 | 1.00 | 0.819 | 100.0 |
| `yanlis_25` | 0.80 | 1.00 | 0.807 | 98.6 |
| `yanlis_50` | 0.67 | 1.00 | 0.798 | 97.5 |
| `eksik_25` | 1.00 | 0.75 | 0.785 | 95.9 |
| `eksik_50` | 1.00 | 0.50 | 0.729 | 89.0 |

Missing boxes cost three to four times more than the same share of false positives: removing half of the boxes drops mAP by 9 points, while adding as many false positives costs 2 points. This matches Phase 1, where the high-recall OWLv2 labels beat the cleaner consensus labels. Results are in `results/04_noise/`.

## Repository layout

```
src/                 notebook sources (percent format); common.py is shared by all notebooks,
                     experiments.py by the detector-training notebooks (03 to 07)
notebooks/           built notebooks
kaggle/<nn>/         Kaggle kernel metadata (GPU, internet, chained inputs)
tools/               notebook build script, results summary
demo/                live webcam demo of a trained detector
tests/               unit tests for evaluation, consensus and label building
results/             metrics and figures of every run
docs/                run guide, optimizer and loss notes (Turkish)
```

## Running

All compute runs on Kaggle (T4 GPU). Edit `src/`, then rebuild and push:

```bash
node tools/build_notebooks.js
kaggle kernels push -p kaggle/01     # annotator pilot + upper bound
kaggle kernels push -p kaggle/02     # pseudo-label the full pool
kaggle kernels push -p kaggle/03     # detector runs on pseudo-labels (Phase 1 and 2)
kaggle kernels push -p kaggle/04     # label-noise study
kaggle kernels push -p kaggle/05     # seed repeat 1
kaggle kernels push -p kaggle/06     # seed repeat 2
kaggle kernels push -p kaggle/07     # active selection
kaggle kernels status noutrex/voc-01-pilot-ve-ust-sinir
kaggle kernels output noutrex/voc-01-pilot-ve-ust-sinir -p outputs/01
```

`kaggle/03` to `kaggle/07` receive the outputs of 01 and 02 as inputs. Finished runs are skipped on re-runs, so interrupted sessions resume.

The evaluation and label-building code can be checked locally without a GPU or the dataset (needs `numpy` and `pytest`), and the summary tables are rebuilt from the committed results:

```bash
python -m pytest tests
python tools/summarize_results.py
```

To try a trained detector on a webcam, download its weights from the Kaggle output (needs `ultralytics` and `pillow`; press `q` to quit):

```bash
python demo/live.py last.pt
```

## References

1. Liu et al., *Grounding DINO*, arXiv:2303.05499, 2023.
2. Minderer et al., *Scaling Open-Vocabulary Object Detection*, NeurIPS 2023.
3. Everingham et al., *The Pascal Visual Object Classes (VOC) Challenge*, IJCV 2010.
4. Solovyev et al., *Weighted Boxes Fusion*, Image and Vision Computing, 2021.
5. Hinton et al., *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531, 2015.
6. Griffin et al., *Auto-Labeling Data for Object Detection*, arXiv:2506.02359, 2025.
7. Popp et al., *Single-Pass Object-Focused Data Selection*, arXiv:2412.10032, 2024.
