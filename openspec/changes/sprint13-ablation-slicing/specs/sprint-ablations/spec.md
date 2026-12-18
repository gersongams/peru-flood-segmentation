# Spec Delta

## Purpose

The week-13/14 course experiments: ablations M4 (spectral indices as U-Net inputs) and M2
(full-resolution branch on the foundation models), each against the Peru-only reference.

## ADDED Requirements

### Requirement: One change per variant
Each variant SHALL differ from its reference config in one component only.
- **M4:** two appended index channels (with their normalization statistics).
- **M2:** the branch and fusion head after the decoder.

Data, splits, loss, optimizer, learning rate, batch size, augmentation, early stopping and the
epoch cap SHALL match the reference. Each variant SHALL be trained with seeds 0, 1 and 2 on
`peru-train`, selected on `peru-dev`.

#### Scenario: Config diff
- **WHEN** a variant config is compared with its reference config
- **THEN** the only differences are those listed for that variant, and the write-up shows the diff

### Requirement: Index statistics from peru-train only
The mean and std of MNDWI and NDWI SHALL be computed from `peru-train` chips only and written to a
tracked file with the chip count.

#### Scenario: Leakage guard
- **WHEN** `scripts/index_stats.py` runs
- **THEN** it reads the chips of `splits/train.txt` only and fails if that list contains a held-out chip (`floodseg.peru.check_train_split`)

### Requirement: Pre-registered adoption rule
A variant SHALL be adopted only if its 3-seed mean dev water IoU exceeds the reference mean by
more than max(0.0047, 2 × the larger seed std of the two groups). The rule and the explanatory
slices SHALL be written in `docs/METHODS_NOTES.md` before any variant result is read.

#### Scenario: Null result
- **WHEN** the gain does not pass the threshold
- **THEN** the variant is reported as not adopted, with its slice tables, and the conclusion says so

### Requirement: Provenance and documentation
Every run SHALL log config, seed, commit, pod and cost in `docs/EXPERIMENT_LOG.md`. The
experiments SHALL be written up in `docs/sprint13_ablacion_slicing.md` (Spanish), with tables,
figures, links to code, logs and evidence of execution, and a minimal deployment plan for week 14.

#### Scenario: No test data
- **WHEN** any script of this change runs
- **THEN** it reads no `peru-test`, `peru-2017-test` or EMSR936 file
