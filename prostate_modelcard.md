---
license: cc-by-nc-nd-4.0
tags:
  - radiomics
  - prostate-cancer
  - cancer-detection
  - medical-imaging
  - svm
  - classification
  - mri
  - bpmri
language: []
---

# Model Card for Whole Gland Radiomics Based Model for Prostate Cancer Classification

An AI pipeline for the detection of clinically significant prostate cancer (csPCa) from multiparametric MRI images combined with routine clinical data, using whole-gland and sub-region radiomics with machine learning classification.

## Model Details

### Model Description

This software implements an AI pipeline for the detection of clinically significant prostate cancer (csPCa) from multiparametric MRI (mpMRI) images combined with routine clinical data. The specific tasks performed by the pipeline include:
- Radiomics extraction from the whole-gland prostate and anatomical sub-regions (transition and peripheral zones), based on T2-weighted and diffusion-weighted imaging (DWI) MRI sequences
- Data harmonisation at both image and feature levels to correct for vendor and acquisition batch effects
- Classification using machine learning models to stratify patients according to the likelihood of clinically significant prostate cancer

The inference model is available.

- **Developed by:** Aristotle University of Thessaloniki
- **Funded by [optional]:** This work was co-funded by EUCAIM project, under Grant Agreement 101100633, and EU H2020 project INCISIVE under grant agreement No 952179.
- **Shared by [optional]:** [More Information Needed]
- **Model type:** Support Vector Machine (SVM) and Balanced Random Forest (BRF) — whole-gland radiomics-based binary classification
- **Language(s) (NLP):** N/A (medical imaging and clinical tabular data model)
- **License:** CC-BY-NC-ND-4.0
- **Finetuned from model [optional]:** N/A

### Model Sources [optional]

- **Repository:** [TO ADD]
- **Paper [optional]:** https://doi.org/10.1109/ISBI56570.2024.10635588
- **Demo [optional]:** [More Information Needed]

## Uses

### Direct Use

Classification of patients suspected of clinically significant prostate cancer using multiparametric MRI and clinical data. The model accepts:
- T2-weighted (T2W) and diffusion-weighted (DWI) MRI images in axial projection from bpMRI in DICOM format
- Prostate gland segmentation masks in NIfTI format
- Clinical data (PSA levels, Gleason score, patient age) in `.xlsx` format

Output: classification of the patient according to the likelihood of clinically significant prostate cancer (csPCa).

### Downstream Use [optional]

The model can be integrated into distributed analysis pipelines or clinical decision support systems for prostate cancer patient stratification, risk scoring, and triage. It is designed for batch-based processing.

### Out-of-Scope Use

- Not intended for use outside of prostate cancer detection from bpMRI.
- Should not be used as a sole clinical decision-making tool without clinical oversight.
- Not validated for MRI scanners or acquisition protocols substantially different from the PICAI challenge dataset (Siemens and Philips scanners).
- Not validated for use with imaging planes other than axial projection.

## Bias, Risks, and Limitations

- **Class imbalance:** The training dataset comprised 425 csPCa patients vs. 1,075 clinically insignificant cases. Balanced Random Forest (BRF) was employed to address this, but predictions may still reflect dataset distribution biases.
- **Scanner/vendor dependency:** Radiomic features are sensitive to acquisition protocol and scanner configuration. ComBat-based harmonisation was applied to address vendor and site batch effects, but residual effects may remain for unseen scanner types.
- **Input format sensitivity:** The most common error is mask misalignment, which directly affects radiomics calculation quality.
- **No containerisation yet:** The model is not yet containerised, which may limit reproducibility across environments.

### Recommendations

Users (both direct and downstream) should be made aware that:
- Correct mask alignment is critical for reliable radiomics extraction and predictions.
- The model has been validated using a 5-fold repeated train/test split (1:3 ratio) on the PICAI dataset; external validation on independent clinical datasets is recommended before clinical deployment.
- Input data must conform to the required formats (DICOM, NIfTI, xlsx).

## How to Get Started with the Model

[More Information Needed — containerisation is not yet available. Usage instructions, API details, and Docker commands will be added once containerisation is complete.]

For support, contact: dimfilos@auth.gr

## Training Details

### Training Data

Data from the publicly available **Prostate Imaging: Cancer AI (PICAI) challenge** public training and development dataset was used for model development. The dataset comprises **1,500 patients** suspected of clinically significant prostate cancer based on elevated PSA levels or abnormal digital rectal exam (DRE) findings, acquired across different hospitals using **Siemens and Philips MRI scanners**.

- **425 patients** confirmed as csPCa
- **1,075 patients** classified as clinically insignificant

The dataset includes multiparametric MRI images (T2-weighted and diffusion-weighted) captured from axial, coronal, and sagittal planes, along with clinical information such as Gleason score, age, and PSA levels, and segmentation masks.

### Training Procedure

#### Preprocessing [optional]

- **Automated whole-gland segmentation:** State-of-the-art deep learning models employed for automated whole-gland prostate delineation.
- **Sub-region segmentation:** Established algorithms used to delineate the transition zone and peripheral zone.
- **Radiomic feature extraction (pyradiomics):** Features extracted from:
  - Whole prostate gland volume
  - Gland core (transition zone)
  - Gland periphery (peripheral zone)
  - Using both T2-weighted and diffusion-weighted images
- **Harmonisation:** ComBat pipeline (neurocombat) applied to address vendor and site batch effects, rendering the dataset vendor-agnostic without inclusion of additional covariates.
- **Feature selection:** Repeated elastic net method applied for robust feature selection.
- **Clinical data integration:** PSA levels, Gleason score, and patient age included to improve model performance.

#### Training Hyperparameters

- **Training regime:** SVM and Balanced Random Forest (BRF); validation repeated 5 times with 1:3 train/test splits

#### Speeds, Sizes, Times [optional]

- No GPU required for inference (CPU-only pipeline)
- CPU: Multi-core processor (8+ cores recommended)
- RAM: 16 GB minimum
- Running mode: batch-based
- Software version: 1.0 (Linux)

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

Distinct data subsets from the **PICAI challenge dataset**, using a repeated 5-fold validation strategy (1:3 train/test split ratio per iteration).

#### Factors

- Radiomic region: whole gland vs. sub-regions (transition zone, peripheral zone)
- MRI sequence: T2-weighted vs. diffusion-weighted
- Model type: SVM vs. Balanced Random Forest (BRF)
- Clinical data inclusion

#### Metrics

- **Balanced Accuracy (BA)** — primary metric, preferred for imbalanced datasets
- **Accuracy**
- **Precision**
- **Sensitivity**
- **Specificity**

### Results

Best model (SVM, whole prostate gland radiomics):

| Metric | Value |
|---|---|
| Balanced Accuracy | 79% |
| Accuracy | 79% |
| Precision | 61% |
| Sensitivity | 79% |
| Specificity | 79% |

#### Summary

A balanced accuracy of 79% was achieved for the SVM model using radiomics extracted from the whole prostate gland. The good performance of the final model highlights the value of whole-gland radiomics for the identification of clinically significant prostate cancer (csPCa). Model performance was evaluated on distinct data subsets with the validation step repeated 5 times to ensure robustness and generalisability.

## Model Examination [optional]

[More Information Needed — feature importance analysis results to be added here. Details of the most discriminative radiomic features selected by the repeated elastic net method can be included.]

## Environmental Impact

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** Multi-core processor (8+ cores recommended); no GPU required
- **Hours used:** [More Information Needed]
- **Cloud Provider:** N/A (on-premise deployment)
- **Compute Region:** N/A
- **Carbon Emitted:** [More Information Needed]

## Technical Specifications [optional]

### Model Architecture and Objective

- **Architecture:** Support Vector Machine (SVM) with radiomics features; Balanced Random Forest (BRF) as alternative
- **Objective:** Binary classification — detect clinically significant prostate cancer (csPCa) vs. clinically insignificant cancer
- **Input features:** Radiomic features from whole gland, transition zone, and peripheral zone (T2W + DWI), combined with clinical data (PSA, Gleason score, age)
- **Feature harmonisation:** ComBat (neurocombat)
- **Feature selection:** Repeated elastic net
- **Validation strategy:** 5-fold repeated train/test split (1:3 ratio)

### Compute Infrastructure

Linux OS. Containerisation not yet available.

#### Hardware

- **CPU:** Multi-core processor (8+ cores recommended)
- **GPU:** Not required
- **RAM:** 16 GB minimum

#### Software

- **OS:** Linux
- **Version:** 1.0
- **Python packages:** docopt, fastremap, fill-voids, imageio, importlib-resources, joblib, lungmask, networkx, nibabel, nptyping, numpy, packaging, pandas, Pillow, pydicom, pykwalify, pynrrd, pyparsing, pyradiomics, python-dateutil, pytz, PyWavelets, ruamel.yaml, ruamel.yaml.clib, scikit-image, scikit-learn, scipy, SimpleITK, six, tifffile, torch, tqdm, typing_extensions, tzdata, xlrd, zipp, Flask, flask_restful, Requests, opencv-python, matplotlib, alibi, lime, openpyxl, neurocombat

## Citation [optional]

**BibTeX:**

```
@inproceedings{isbi2024prostate,
  title     = {[More Information Needed — title from DOI 10.1109/ISBI56570.2024.10635588]},
  booktitle = {2024 IEEE International Symposium on Biomedical Imaging (ISBI)},
  year      = {2024},
  doi       = {10.1109/ISBI56570.2024.10635588}
}
```

**APA:**

[More Information Needed — full author list and title from https://doi.org/10.1109/ISBI56570.2024.10635588]. *2024 IEEE International Symposium on Biomedical Imaging (ISBI)*. https://doi.org/10.1109/ISBI56570.2024.10635588

## Glossary [optional]

- **Radiomics:** Extraction of large numbers of quantitative features from medical images using data-characterisation algorithms.
- **csPCa:** Clinically significant prostate cancer.
- **bpMRI:** biparametric MRI — comprising T2-weighted and diffusion-weighted imaging sequences.
- **T2W:** T2-weighted MRI — provides anatomical detail of the prostate gland.
- **DWI:** Diffusion-weighted imaging — highlights areas of restricted water diffusion, indicative of malignancy.
- **ComBat / neurocombat:** Batch-effect correction method used to harmonise radiomic features across different scanners and vendors.
- **Elastic net:** A regularised regression method combining L1 and L2 penalties, used here for feature selection.
- **SVM:** Support Vector Machine — a supervised machine learning classifier.
- **BRF:** Balanced Random Forest — a variant of Random Forest designed to handle class imbalance.
- **BA (Balanced Accuracy):** Average of sensitivity and specificity; the preferred metric for imbalanced datasets.
- **PICAI:** Prostate Imaging: Cancer AI — a public challenge dataset for prostate cancer detection.
- **EUCAIM:** European Cancer Imaging Initiative.
- **NIfTI:** Neuroimaging Informatics Technology Initiative — a file format for medical imaging.
- **ROI:** Region of Interest.

## More Information [optional]

- **Publication:** https://doi.org/10.1109/ISBI56570.2024.10635588
- **Containerisation:** Not yet available
- **Traceability and monitoring:** Docker logfile
- **Security measures:** None currently implemented
- **EUCAIM compliance:** The developer is aware of EUCAIM CDM, EUCAIM FS, and the WP6 (INRIA) library. The software does not currently read data following EUCAIM FS and EUCAIM CDM.
- **Common errors:** Mask misalignment affecting radiomics calculation.
- **FAQs:** Not yet available.
- **User Manual:** Not yet available.

## Model Card Authors [optional]

Aristotle University of Thessaloniki — Prof. Ioanna Chouvarda (ioannach@auth.gr)

## Model Card Contact

dimfilos@auth.gr