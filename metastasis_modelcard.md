---
license: cc-by-nc-nd-4.0
tags:
  - radiomics
  - lung-cancer
  - metastasis-prediction
  - medical-imaging
  - svm
  - classification
  - ct-imaging
language: []
---

# Model Card for Metastasis Risk Prediction in Lung Cancer

A radiomics-based machine learning model for predicting the occurrence of metastasis within two years of the initial lung cancer diagnosis, combining information from the tumor, the peritumoral area, and clinical information of the patient.

## Model Details

### Model Description

This model uses radiomic features extracted from two regions of interest — the tumor volume and a 3mm tumor rim (covering peri- and extra-tumoral regions) — combined with clinical staging data, to predict the risk of metastasis within 24 months of initial lung cancer diagnosis. A Support Vector Machine (SVM) with a linear kernel was trained on the NSCLC Radiogenomics (TCIA) dataset and validated on an external dataset from the INCISIVE repository acquired from two different clinical sites.

- **Developed by:** Aristotle University of Thessaloniki
- **Funded by [optional]:** This work was co-funded by EUCAIM project, under Grant Agreement 101100633, and EU H2020 project INCISIVE under grant agreement No 952179.
- **Shared by [optional]:** [More Information Needed]
- **Model type:** Support Vector Machine (SVM) with linear kernel — radiomics-based binary classification
- **Language(s) (NLP):** N/A (medical imaging and clinical tabular data model)
- **License:** CC-BY-NC-ND-4.0
- **Finetuned from model [optional]:** N/A

### Model Sources [optional]

- **Repository:** [TO ADD]
- **Paper [optional]:** https://doi.org/10.1016/j.cmpb.2025.109029
- **Demo [optional]:** [More Information Needed]

## Uses

### Direct Use

Classification of lung cancer patients using CT images and clinical data to predict the probability of metastasis occurrence within two years of initial diagnosis. The model accepts:
- Clinical staging data in `.xls` format
- CT imaging in DICOM format
- Segmentation mask of the primary lung tumor in NIfTI format

Output: a JSON object describing the probability of the patient belonging to each class (metastasis / no metastasis).

### Downstream Use [optional]

The model can be integrated into distributed analysis pipelines or clinical decision support systems for lung cancer patient stratification and risk assessment. It is designed for batch-based processing and is containerized via Docker, making it suitable for deployment in federated or distributed environments.

### Out-of-Scope Use

- Not intended for use outside of lung cancer metastasis risk prediction.
- Does not account for the effect of specific treatment choices (assumes treatment follows clinical guidelines).
- Should not be used as a sole clinical decision-making tool without clinical oversight.
- Not validated for populations significantly different from the TCIA NSCLC Radiogenomics training cohort.

## Bias, Risks, and Limitations

- **Small and imbalanced dataset:** Training was performed on 93 patients (77 no-metastasis, 16 metastasis). Class imbalance was partially addressed using SMOTE augmentation, but results may not generalise to all populations.
- **Treatment effect not investigated:** The model assumes all patients followed appropriate treatment plans per clinical guidelines. The effect of specific treatments on metastasis outcomes was not modelled.
- **Scanner variability:** Feature harmonisation (ComBat/neurocombat) was applied to address inter-scanner variability, but residual batch effects may remain.
- **Input format sensitivity:** The most common errors occur when input data is not in the correct format or when mask alignment is incorrect, which directly affects radiomics calculation quality.

### Recommendations

Users (both direct and downstream) should be made aware that:
- This model is intended as a decision-support tool, not a replacement for clinical judgement.
- Input data must strictly follow the required formats (xls, DICOM, NIfTI) and correct mask alignment is critical for reliable predictions.
- The model has been validated on external data from two clinical sites via the INCISIVE repository, but further validation on diverse populations is recommended before any clinical deployment.

## How to Get Started with the Model

The model is containerized using Docker

Use the code below to get started with the model.

{{ get_started_code | default("[More Information Needed]", true)}}
```bash
docker pull harbor.eucaim.cancerimage.eu/processing-tools/lung-metastasis-inference-model
docker-compose -f docker-compose.platform.yml up # (change paths and image name properly)
curl -X POST -H 'Content-Type: application/json' -d '{}' "http://localhost:8080/api/run?use_case=inferencing_from_pretrained_model"
# The results may be collected in the output folder.
```

## Training Details

### Training Data

Data from the publicly available **NSCLC Radiogenomics database (TCIA)** was used for training. Inclusion criteria:
1. CT examination available at baseline
2. Segmentation mask of the primary lung tumour available
3. Staging information available at baseline
4. No metastasis at baseline
5. Metastasis status available within a 24-month follow-up period

**Dataset composition:** 77 patients in the no-metastasis class, 16 patients in the metastasis class (93 total).

### Training Procedure

#### Preprocessing [optional]

Radiomic features were extracted from two regions of interest:
- **Tumour volume**
- **Tumour rim** — 3mm inside and 3mm outside the tumour edge, covering peri- and extra-tumoral regions

Feature harmonisation using **ComBat (neurocombat)** was applied to account for inter-scanner variability.

Feature selection followed a **voting-based strategy** repeated 100 times per iteration:
1. Data augmentation with **SMOTE** to balance class distribution
2. Removal of highly correlated features
3. **Kruskal-Wallis test** with Bonferroni correction to retain statistically significant features
4. **Recursive Feature Elimination (RFE)** applied

#### Training Hyperparameters

- **Training regime:** SVM with linear kernel; hyperparameter tuning via 5-fold cross-validation

#### Speeds, Sizes, Times [optional]

- Processing time per case: ~10 minutes without GPU; < 2 minutes with GPU (lungmask segmentation step)
- Running mode: batch-based
- Software version: 1.0 (Linux)

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

External testing dataset from the **INCISIVE repository**, acquired from two different clinical sites.

#### Factors

- Tumour rim size configurations (the 3mm inside / 3mm outside configuration was the best-performing variant)
- Combination of radiomic and clinical features

#### Metrics

- **Balanced Accuracy (BA)** — primary metric, preferred for imbalanced datasets
- **Accuracy**
- **Sensitivity**
- **Specificity**

### Results

Best model (tumour rim: 3mm inside / 3mm outside):

| Metric | Value |
|---|---|
| Balanced Accuracy | 77.5% |
| Accuracy | 80.0% |
| Sensitivity | 80.86% |
| Specificity | 74.2% |

#### Summary

The model with a tumour rim of 3mm inside and 3mm outside the tumour borders achieved the best balanced accuracy (BA = 77.5%), with 80% overall accuracy, 80.86% sensitivity, and 74.2% specificity on the external INCISIVE test set.

## Model Examination [optional]

The software dependencies include `alibi` and `lime`, indicating that model interpretability analysis was performed. [More Information Needed — details of feature importance / LIME/ALIBI results to be added here.]

## Environmental Impact

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** Multi-core processor (8+ cores recommended); at least 4 GB GPU for lungmask
- **Hours used:** [More Information Needed]
- **Cloud Provider:** N/A (on-premise / Docker-based deployment)
- **Compute Region:** N/A
- **Carbon Emitted:** [More Information Needed]

## Technical Specifications [optional]

### Model Architecture and Objective

- **Architecture:** Support Vector Machine (SVM) with a linear kernel
- **Objective:** Binary classification — predict metastasis occurrence within 24 months of lung cancer diagnosis
- **Input features:** Radiomic features from tumour volume and 3mm tumour rim, combined with clinical staging data
- **Feature harmonisation:** ComBat (neurocombat)
- **Validation strategy:** 5-fold cross-validation (training set); external validation on INCISIVE dataset

### Compute Infrastructure

Docker-based containerisation on Linux. REST API via Flask/flask_restful.

#### Hardware

- **CPU:** Multi-core processor (8+ cores recommended)
- **GPU:** At least 4 GB VRAM (required for lungmask)
- **RAM:** 16 GB minimum

#### Software

- **OS:** Linux
- **Version:** 1.0
- **R packages:** RRF, e1071, caret, DMwR, randomForest, ROSE, neurocombat
- **Python packages:** docopt, fastremap, fill-voids, imageio, importlib-resources, joblib, lungmask, networkx, nibabel, nptyping, numpy, packaging, pandas, Pillow, pydicom, pykwalify, pynrrd, pyparsing, pyradiomics, python-dateutil, pytz, PyWavelets, ruamel.yaml, ruamel.yaml.clib, scikit-image, scikit-learn, scipy, SimpleITK, six, tifffile, torch, tqdm, typing_extensions, tzdata, xlrd, zipp, Flask, flask_restful, Requests, opencv-python, matplotlib, alibi, lime, openpyxl

## Citation [optional]

**BibTeX:**

```
[More Information Needed — full BibTeX entry from https://doi.org/10.1016/j.cmpb.2025.109029]
```

**APA:**

[More Information Needed — full APA citation from https://doi.org/10.1016/j.cmpb.2025.109029]

## Glossary [optional]

- **Radiomics:** Extraction of large numbers of quantitative features from medical images using data-characterisation algorithms.
- **SMOTE:** Synthetic Minority Over-sampling Technique — used to balance class distributions in imbalanced datasets.
- **RFE:** Recursive Feature Elimination — an iterative feature selection method.
- **ComBat / neurocombat:** Batch-effect correction method used to harmonise radiomic features across different CT scanners.
- **BA (Balanced Accuracy):** Average of sensitivity and specificity; the preferred metric for imbalanced datasets.
- **TCIA:** The Cancer Imaging Archive — a publicly available cancer imaging database.
- **INCISIVE:** EU-funded project providing a federated repository of cancer imaging data.
- **NIfTI:** Neuroimaging Informatics Technology Initiative — a file format for medical imaging.
- **EUCAIM:** European Cancer Imaging Initiative.

## More Information [optional]

- **Publication:** https://doi.org/10.1016/j.cmpb.2025.109029
- **Containerisation:** Yes, using Docker
- **Traceability and monitoring:** Docker logfile
- **Security measures:** None currently implemented
- **EUCAIM compliance:** The developer is aware of EUCAIM CDM, EUCAIM FS, and the WP6 (INRIA) library. The software does not currently read data following EUCAIM FS and EUCAIM CDM.
- **Common errors:** Input data not in the correct format; mask misalignment affecting radiomics calculation.
- **FAQs:**
  - *What is the purpose of the tool?* Classification of lung cancer patients using CT images to predict metastasis risk.
  - *Which imaging format is accepted?* DICOM imaging.
  - *What output does the tool generate?* A JSON object describing the probability of the patient belonging to each class.
  - *How long does processing take?* About 10 minutes without GPU; less than 2 minutes with GPU.

## Model Card Authors [optional]

Aristotle University of Thessaloniki — Prof. Ioanna Chouvarda (ioannach@auth.gr)

## Model Card Contact

dimfilos@auth.gr
