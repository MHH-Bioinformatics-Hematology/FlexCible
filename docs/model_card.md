---
language: en
license: mit
library_name: pytorch
tags:
  - hi-c
  - 3d-genome
  - chromatin
  - epigenomics
  - u-net
datasets:
  - ENCODE
  - 4D Nucleome
  - GEO GSE152136
metrics:
  - pearson
  - stratum-adjusted correlation coefficient
---

# Model card: FlexCible released model (all12one_fullrd, version 0.1.0)

This card follows the Hugging Face model card template (https://huggingface.co/docs/hub/model-cards). It describes the one released checkpoint of the article "FlexCible: flexible-input prediction of chromatin architecture from chromatin marks and a consensus matrix" (J. Wolff, submitted).

## Model details

- **Developed by:** Joachim Wolff, Department of Hematology, Hemostasis, Oncology, and Cell Therapy, Hannover Medical School.
- **Model type:** convolutional U-Net (32,091,281 parameters, four levels, 48 base channels) with FiLM conditioning on the bin size. Input planes are built from pairs of bins: three planes per 1D track, two directed planes per DNA motif, the consensus contact map and the genomic distance. Output is the log observed/expected contact map of a window.
- **Inputs:** up to 13 chromatin marks as bigWig tracks (CTCF, RAD21, SMC3, H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me2, H3K4me3, H3K79me2, H3K9ac, H3K9me3, H4K20me1), DNA methylation (optional), the GC and CpG content of the genome, the positions of CTCF, YY1, ZNF143 and MAZ motifs (JASPAR 2024) and, optionally, a consensus map (mean of other cells). Any subset of the marks may be given; absent marks are declared by a presence mask.
- **Outputs:** a whole-chromosome contact map in cool format at 25, 10, 5 or 2 kb (log observed/expected within 2 Mb of the diagonal).
- **Genome:** GRCh38. Mouse (mm10) is supported through the same model with mouse tracks, motifs and consensus.
- **Licence:** MIT (code), CC BY 4.0 (released weights, consensus maps and tables).
- **Code:** https://github.com/MHH-Bioinformatics-Hematology/FlexCible (archived at https://doi.org/10.5281/zenodo.23982219).
- **Weights and data:** https://doi.org/10.5281/zenodo.23922797 (`flexcible_released_model.zip`, `consensus12_maps.zip`).

## Intended use

- Predicting the contact map of a human cell type or sample from its chromatin marks, with or without a consensus of other cells, at 25 to 2 kb.
- Samples profiled by CUT&Tag for a few marks (for example CTCF, H3K27ac and H3K27me3 in leukaemia patients), where Hi-C is not available.
- In silico perturbation of a binding site or of cohesin levels, and attribution of predicted structure to marks.

Out of scope: prediction of structural variants, of trans contacts, of contacts beyond 2 Mb, of absolute contact counts, and use as a substitute for measured Hi-C where measurement is possible.

## Training data

Thirteen samples: GM12878, IMR-90, HCT116 (untreated and RAD21-depleted), HFF, H1, HepG2, A549, NHEK, GM23248, MCF-7, CD14-positive monocytes and PC-9, with their Hi-C or Micro-C maps from ENCODE and 4D Nucleome, ENCODE fold-change-over-control ChIP-seq, WGBS or RRBS methylation where available, and the leave-one-out consensus of the other cells. K562, HMEC and HUVEC were held out entirely. Every accession is listed in Supplementary Table S18 and Supplementary Data 1 of the article and in `SOURCES.csv` of the Zenodo record.

## Training procedure

Windows of 512, 384, 192 and 80 bins at 2, 5, 10 and 25 kb from the training chromosomes (odd chromosomes; validation on even chromosomes, no overlap between training and validation windows). Loss L1 + MSE on the log observed/expected map; Adam, learning rate 3e-4, batch size 3 per GPU on two GPUs, bf16; early stopping on the mean validation Pearson across bin sizes (patience 10 epochs). Augmentation: random removal of marks (track dropout 0.5, uniform count), withholding of the consensus plane in 30% of the windows (reference dropout), reverse-strand flips, and cohesin-depletion augmentation at fractions 0 to 0.75 with learned depletion operators. Training took about 14.5 hours for 67 epochs on two NVIDIA RTX 4090.

## Evaluation

Reported in the article; all numbers are median per-window Pearson correlation of log observed/expected maps unless stated.

- Test windows of the twelve training cells (2 / 5 / 10 / 25 kb): 0.761 / 0.862 / 0.915 / 0.941 with the consensus; the consensus alone scores 0.718 / 0.815 / 0.864 / 0.894; without the consensus plane 0.630 / 0.742 / 0.799 / 0.810.
- Held-out cells K562, HMEC and HUVEC on the 413 Akita test regions (mean of three cells): 0.422 / 0.643 / 0.828 / 0.899 with the consensus (consensus alone 0.418 / 0.632 / 0.812 / 0.894).
- Whole chromosomes withheld from every model: more accurate than the consensus and the best published predictor in 80 to 92 percent of 800 kb windows in IMR-90, GM12878 and K562.
- Four cell types fixed in a pre-registration: above the consensus in three of four.
- Ten AML patients profiled by CUT&Tag for three marks: 49 percent of the AML-specific loops and 69 percent of the stripes of Xu et al. detected (measured maps 61 and 76 percent).
- Mouse: 68 to 79 percent of the replicate agreement.

The comparison with Akita, C.Origami, Epiphany, Hi-cGAN and HiC-Reg uses their released weights or predictions only.

## Limitations and biases

- The gain over the consensus is near zero where a cell matches the consensus; the model adds most where a cell departs from the others.
- Loops private to one AML patient were rarely detected by any predictor, including this one.
- Cohesin perturbation is learned from RAD21 depletion in HCT116; the STAG2 knockout response of U-937 is not reproduced.
- Training cells are cell lines and a few primary cells from ENCODE and 4D Nucleome; tissues, rare cell types and non-ENCODE signal scales are covered only through the presence mask and `--renormalize-tracks`.
- The model has seen every chromosome of the training cells; the chromosome-held-out twin (`all12one_fullrd_chrho`, same record) is the checkpoint for benchmarks on chromosomes 2, 3, 11, 14 and 17.
- One training run, no seed spread for the released checkpoint.

## How to use

```bash
export FLEXCIBLE_GENOME=data/genome/hg38.fa FLEXCIBLE_MOTIFS=data/motifs \
       FLEXCIBLE_CACHE=cache FLEXCIBLE_MAPS=consensus12
flexcible predict --config flexcible_release/flexcible_10kb.yaml \
    --checkpoint flexcible_release/flexcible_10kb/checkpoint-best \
    --bigwig-dir tracks/mycell --cell mycell --chroms all --tta \
    --absent-track RAD21 --absent-track SMC3 --out mycell_10kb.cool
```

See [Predicting with the released models](pretrained.md) for the options.

## Environmental impact

Training of the released checkpoint: about 14.5 hours on two NVIDIA RTX 4090. Prediction of a chromosome takes seconds on a GPU and about a minute on eight CPU threads.

## Citation

Wolff J. FlexCible: flexible-input prediction of chromatin architecture from chromatin marks and a consensus matrix. Submitted. Code: https://doi.org/10.5281/zenodo.23982219. Model and data: https://doi.org/10.5281/zenodo.23922797.

## Contact

wolff.joachim@mh-hannover.de
