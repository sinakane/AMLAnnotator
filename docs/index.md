---
layout: default
title: AMLAnnotator
---

# AMLAnnotator

**Hierarchical annotation of malignant cells, blast groups, and LSC types in paediatric AML (and, for malignant/normal calling, B-ALL) single-cell RNA-seq data.**

AMLAnnotator is a Python tool that provides automated classification of cells in AML/B-ALL scRNA-seq datasets using an ensemble of pre-trained classifiers. It takes an AnnData object as input and returns cell-level annotations with confidence scores. Two separate model bundles are available, selected via `AMLAnnotator(model="...")`:

| `model=` | Diseases | Levels available | Notes |
|----------|----------|-------------------|-------|
| `"full"` (default) | AML | L1 malignant/normal → L2 blast group → L3 LSC type | The original three-level hierarchy. |
| `"pan_leukemia"` | AML + B-ALL | L1 malignant/normal only | Blast group and LSC type for this track are planned for a future release. |

Call `AMLAnnotator.list_models()` at any time to see this list without downloading anything.

---

## Overview

### `model="full"`

Three sequential classification steps, trained on a paediatric AML cohort:

| Level | Task | Classes |
|-------|------|---------|
| **1** | Malignant vs Normal | `malignant`, `normal` |
| **2** | Blast Group | `Primitive_blasts`, `GMP_like_blasts`, `Erythroid_like_blasts`, `Mature_myeloid_like_blasts`, `High_LSC_score_shared` |
| **3** | LSC Type | `P-LSC`, `M-LSC`, `E-LSC`, `Patient Specific` |

Only cells classified as malignant at Level 1 proceed to Level 2, and only cells classified as `High_LSC_score_shared` at Level 2 proceed to Level 3.

### `model="pan_leukemia"`

A single classification step, trained across a much larger, multi-study cohort spanning both AML and B-ALL:

| Level | Task | Classes |
|-------|------|---------|
| **1** | Malignant vs Normal | `malignant`, `normal` |

Blast group and LSC type are not available for this model yet.

Each available level, in either bundle, uses an **ensemble of three classifiers** (Random Forest, Extra Trees, Logistic Regression) with majority voting and averaged probability scores.

---

## Installation

```bash
pip install git+https://github.com/sinakane/AMLAnnotator.git
```

---

## Quick Start

```python
import scanpy as sc
from amlannotator import AMLAnnotator

# See what's available before picking one (no download needed for this call)
AMLAnnotator.list_models()

adata = sc.read_h5ad("my_data.h5ad")

# Full AML hierarchy (malignant/normal -> blast group -> LSC type)
annotator = AMLAnnotator(model="full")
adata = annotator.annotate(adata, layer="raw_counts")
print(adata.obs[["aml_malignant_normal", "aml_blast_group", "aml_lsc_type"]])

# Malignant/normal only, works on AML or B-ALL data
annotator = AMLAnnotator(model="pan_leukemia")
adata = annotator.annotate(adata, layer="raw_counts")
print(adata.obs[["aml_malignant_normal"]])
```

Model files for the bundle you request are **downloaded automatically** the first time you instantiate `AMLAnnotator(model=...)` — see [Model hosting](#model-hosting) below.

---

## Parameters

The `annotate()` method accepts the following parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `adata` | `AnnData` | — | Input AnnData object with raw or normalised counts. Must contain standard gene symbols in `var_names`. |
| `layer` | `str` or `None` | `None` | Layer containing raw counts. If `None`, uses `adata.X`. Common choices: `'raw_counts'`, `'counts'`. |
| `copy` | `bool` | `False` | If `True`, return a copy of the AnnData object instead of modifying in place. |
| `malignant_prob_threshold` | `float` | `0.3` | Cells initially classified as normal but with an averaged malignant probability above this threshold are reclassified as malignant. This catches borderline cells that sit near the decision boundary — for example, malignant cells that transcriptionally resemble healthy progenitors. Set to `0.5` to disable reclassification entirely. Applies to Level 1 of both model bundles. |

For `model="pan_leukemia"`, `annotate()` runs Level 1 only and prints a note that Level 2/3 are skipped, rather than raising an error.

### Adjusting the malignant probability threshold

The default threshold of `0.3` was chosen to recover borderline malignant cells that the classifier assigns to normal with low confidence. In practice, these are cells with intermediate malignant probabilities (e.g. 0.30–0.49) that often correspond to leukaemic cells resembling healthy progenitors.

```python
# More aggressive reclassification — recovers more borderline cells
adata = annotator.annotate(adata, layer="raw_counts", malignant_prob_threshold=0.2)

# Conservative — only reclassify cells with high malignant probability
adata = annotator.annotate(adata, layer="raw_counts", malignant_prob_threshold=0.4)

# Disable reclassification entirely
adata = annotator.annotate(adata, layer="raw_counts", malignant_prob_threshold=0.5)
```

---

## Output Columns

Which columns are populated depends on which levels the selected `model=` supports.

### Annotations
- `aml_malignant_normal` — `'malignant'` or `'normal'` (both bundles)
- `aml_blast_group` — blast group label (malignant cells only; `'N/A'` for normal) — `full` only
- `aml_lsc_type` — LSC type label (High_LSC_score_shared cells only; `'N/A'` otherwise) — `full` only

### Confidence Scores
- `aml_malignant_confidence` — ensemble confidence for Level 1 (0–1) (both bundles)
- `aml_blast_confidence` — ensemble confidence for Level 2 (0–1) — `full` only
- `aml_lsc_confidence` — ensemble confidence for Level 3 (0–1) — `full` only

### Per-class Probabilities
- `aml_prob_malignant`, `aml_prob_normal` (both bundles)
- `aml_prob_Primitive_blasts`, `aml_prob_GMP_like_blasts`, etc. — `full` only
- `aml_prob_P-LSC`, `aml_prob_M-LSC`, `aml_prob_E-LSC`, `aml_prob_Patient Specific` — `full` only

---

## How It Works

### Preprocessing
The tool normalises your expression matrix internally: raw counts are total-count normalised to 10,000 per cell and log1p-transformed. No prior normalisation is required — provide raw counts.

### Feature Selection
- **`full`, Levels 1 & 2**: The top 500 genes were selected by **mutual information** between gene expression and the target labels from 3,000 highly variable genes.
- **`full`, Level 3**: The top 80 differentially expressed genes per class were selected using the **Wilcoxon rank-sum test** via `scanpy.tl.rank_genes_groups`, yielding 308 unique genes.
- **`pan_leukemia`, Level 1**: The top 500 genes were selected by **mutual information** on precomputed highly variable genes from the source object.

Only these selected genes are used at prediction time.

### Ensemble Classification
Each level uses three classifiers trained on the selected features:

1. **Random Forest** (300 trees, max depth 25, balanced class weights)
2. **Extra Trees** (300 trees, max depth 25, balanced class weights)
3. **Logistic Regression** (L2 regularisation, SAGA solver, balanced class weights)

The final prediction is determined by **majority vote** across the three classifiers. The confidence score is the **maximum of the averaged probability vector** across models.

### Hierarchical Flow (`model="full"`)

```
All cells
  │
  ├─ Level 1: Malignant vs Normal
  │     │
  │     ├─ normal → done
  │     │
  │     └─ malignant
  │           │
  │           ├─ Level 2: Blast Group
  │           │     │
  │           │     ├─ Primitive_blasts → done
  │           │     ├─ GMP_like_blasts → done
  │           │     ├─ Erythroid_like_blasts → done
  │           │     ├─ Mature_myeloid_like_blasts → done
  │           │     │
  │           │     └─ High_LSC_score_shared
  │           │           │
  │           │           └─ Level 3: LSC Type
  │           │                 ├─ P-LSC
  │           │                 ├─ M-LSC
  │           │                 ├─ E-LSC
  │           │                 └─ Patient Specific
```

`model="pan_leukemia"` currently stops after Level 1.

---

## Protein prediction

`ProteinPredictor` predicts 69 surface proteins (ADT) from RNA counts. It is independent of the annotation models and needs no download.

```python
from amlannotator import ProteinPredictor

pp = ProteinPredictor()
adata = pp.predict(adata, layer="raw_counts")

adata.obsm["predicted_adt"]            # cells x 69 proteins, scale of measured ADT (CLR)
adata.obsm["predicted_adt_positive"]   # True where the prediction is above the protein's threshold
```

The model is a ridge regression trained on our paediatric AML CITE-seq cohort (92,951 cells from 31 samples; 3,000 variable genes plus the genes encoding the proteins). Input must be raw counts with gene symbols in `var_names`. `pp.proteins` lists the proteins and `pp.encoding_genes` the gene behind each one.

On held-out patients the median within-sample Spearman correlation with measured ADT is 0.34 (0.24 on the external CITE-seq data of Lasry et al.), and it varies between proteins: CD371 and CD117 are predicted well, CD84 and IL1RAP less so. Use the predictions for fractions of positive cells per population rather than for single cells.

## Training Data

### `model="full"`

Models were trained on a paediatric AML cohort:

- **Level 1**: 259,817 cells × 3,000 HVGs → 500 MI-selected features — **99.1% accuracy**
- **Level 2**: 160,295 malignant cells × 3,000 HVGs → 500 MI-selected features — **98.9% accuracy**
- **Level 3**: 19,659 High_LSC_score_shared cells × 36,601 genes → 308 DE genes — **96.6% accuracy**

### `model="pan_leukemia"`

- **Level 1**: 1,744,555 cells across a multi-study AML + B-ALL cohort → 500 MI-selected features — **95.6% accuracy**

`pan_leukemia`'s Level 1 is trained on a much larger, more heterogeneous cohort than `full`'s AML-only Level 1 — the lower accuracy reflects the harder, cross-disease task, not a worse model for either disease individually.

All metrics are from a held-out 20% test set (stratified split).

---

## Model hosting

Model files are too large for GitHub (the largest single file exceeds GitHub's 2GB release-asset limit) and are hosted on the [Hugging Face Hub](https://huggingface.co/AgSin/AMLAnnotator-models) instead, one subfolder per `model=` bundle (`full/`, `pan_leukemia/`). Only the files for the bundle you actually request are downloaded automatically the first time you instantiate `AMLAnnotator(model=...)` — no manual steps needed, just an internet connection on first use per bundle (cached locally afterwards).

---

## Requirements

- Python ≥ 3.8
- numpy ≥ 1.21
- scikit-learn ≥ 1.0
- anndata ≥ 0.8
- scanpy ≥ 1.9
- scipy ≥ 1.7
- joblib ≥ 1.1
- huggingface_hub ≥ 0.20 (for automatic model download)

---

## Citation

If you use AMLAnnotator in your research, please cite:

> Kanannejad, S. et al. (2026). AMLAnnotator: Hierarchical annotation of malignant cells in paediatric AML and B-ALL single-cell data. GitHub. https://github.com/sinakane/AMLAnnotator

---

## License

MIT License. See [LICENSE](https://github.com/sinakane/AMLAnnotator/blob/main/LICENSE).
