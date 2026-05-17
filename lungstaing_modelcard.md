---
license: cc-by-nc-nd-4.0
tags:
  - radiomics
  - lung-cancer
  - cancer-staging
  - medical-imaging
  - random-forest
  - classification
  - ct-imaging
language: []
---

# Model Card for Radiomics Based Lung Cancer Staging

A radiomics-based machine learning model for binary classification of lung cancer stage from CT images, stratifying patients into early-stage (I–II) and advanced-stage (III–IV) groups according to NCCN guidelines.

## Model Details

### Model Description

This model performs binary classification of lung cancer patients using CT images and clinical data. The classification is based on National Comprehensive Cancer Network (NCCN) guidelines and provides two classes:
- **Class 0:** Patients with overall stage I and II (less severe, standard treatment)
- **Class 1:** Patients with overall stage III and IV (more severe, different treatment required)

The model uses radiomic features extracted from multiple lung volumes (tumour, left lobe, right lobe) combined with feature-level harmonisation and a Random Forest Classifier.

- **Developed by:** Aristotle University of Thessaloniki
- **Funded by:** This work was co-funded by the EUCAIM project, under Grant Agreement 101100633, and EU H2020 project INCISIVE under grant agreement No 952179.
- **Shared by [optional]:** Aristotle University of Thessaloniki
- **Model type:** Random Forest Classifier — radiomics-based binary classification
- **Language(s) (NLP):** N/A (medical imaging and clinical tabular data model)
- **License:** CC-BY-NC-ND-4.0
- **Finetuned from model [optional]:** N/A

### Model Sources [optional]

- **Repository:** [TO ADD]
- **Paper [optional]:** https://www.scitepress.org/PublishedPapers/2023/117815/117815.pdf
- **Demo [optional]:** [More Information Needed]

## Uses

### Direct Use

Classification of lung cancer patients into early-stage (I–II) or advanced-stage (III–IV) groups using CT images and clinical data. The model accepts:
- Clinical data (cancer staging information) in `.xls` format
- CT imaging in DICOM format
- Tumour segmentation mask in NIfTI format

Output: a JSON object describing the probability of the patient belonging to each class (stage I–II vs. stage III–IV).

### Downstream Use [optional]

The model can be integrated into clinical decision support systems or distributed analysis pipelines for lung cancer patient stratification, treatment planning support, and triage workflows. It operates in case-based mode, processing one patient at a time.

### Out-of-Scope Use

- Not intended for use outside of lung cancer staging classification from CT imaging.
- Should not be used as a sole clinical decision-making tool without clinical oversight.
- Not validated for populations substantially different from the two public training databases used.
- The model classifies staging severity (I–II vs. III–IV) and does not provide tumour detection or precise TNM staging.

## Bias, Risks, and Limitations

- **Moderate training set size:** 434 patients from two publicly available databases were used for training. Generalisability to other populations or imaging protocols may be limited.
- **Scanner/site variability:** Data were acquired using scanners from different vendors and clinical sites. Feature-level harmonisation was applied to reduce unwanted variation, but residual effects may remain.
- **Input format sensitivity:** The most common error is input data not being in the correct format; the pipeline expects strict compliance with xls/DICOM/NIfTI formats.
- **External validation limited:** The model was validated on 55 patients from the INCISIVE repository; broader external validation is recommended before clinical deployment.

### Recommendations

Users (both direct and downstream) should be made aware that:
- Input data must strictly comply with the required formats (xls, DICOM, NIfTI).
- The model provides probabilistic class scores, not a clinical diagnosis; results should be interpreted by qualified clinicians.
- Validation was performed on a limited external cohort (n=55); further validation on diverse populations is recommended before clinical use.

## How to Get Started with the Model

The model is containerised using Docker and exposes a REST API (Flask/flask_restful).

```bash
docker pull harbor.eucaim.cancerimage.eu/processing-tools/lung-staging-inference-model
docker-compose -f docker-compose.platform.yml up # (change paths and image name properly)
curl -X POST -H 'Content-Type: application/json' -d '{}' "http://localhost:8080/api/run?use_case=inferencing_from_pretrained_model"
# The results may be collected in the output folder.
```

Once running, submit input data via the API:
- Clinical data (`.xls`)
- CT imaging (DICOM)
- Tumour segmentation mask (NIfTI)

The API returns a JSON object with class probabilities.

**User Manual:**
- https://drive.google.com/file/d/1BEAC9RoXIS8mMPuNRLqScJXQZVAFzZlz/view
- https://drive.google.com/open?id=1BEAC9RoXIS8mMPuNRLqScJXQZVAFzZlz

For support, contact: difoto@auth.gr

## Training Details

### Training Data

Data from **two publicly available databases** were used for training. In total, **434 patients** were used for model training.

Data were acquired using scanners from different vendors and from different clinical sites, necessitating feature-level harmonisation to remove unwanted variation when combining data across scanners and sites.

### Training Procedure

#### Preprocessing [optional]

Radiomic features were extracted using the **pyradiomics pipeline** (van Griethuysen et al., 2017) from 3D CT volumes, resulting in **1,218 features** per patient. Features were calculated for multiple volumes:
- Tumour volume
- Left lobe volume
- Right lobe volume

Additional features were extracted to express the tumour in contrast to background and capture differences between the two lobes.

**Feature-level harmonisation** was applied to remove unwanted variation across different scanners and clinical sites.

Pre-processing steps:
1. Removal of linearly correlated features
2. Removal of non-statistically significant features
3. **Recursive Feature Elimination (RFE)** for selection of the most informative features

#### Training Hyperparameters

- **Training regime:** Random Forest Classifier trained on RFE-selected radiomic and clinical features

#### Speeds, Sizes, Times [optional]

- Processing time per case: ~10 minutes without GPU; < 2 minutes with GPU (lungmask segmentation step)
- Running mode: case-based
- Software version: 1.0 (Linux)

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

External validation was performed on **55 patients from the INCISIVE repository**.

#### Factors

- Radiomic volume: tumour volume, left lobe volume, right lobe volume, and inter-lobe contrast features
- Feature harmonisation across scanners and clinical sites

#### Metrics

- **Balanced Accuracy (BA)** — primary metric for imbalanced datasets
- **Sensitivity (Recall)**
- **Specificity**
- **Precision**
- **F1 Score**

### Results

Best model (Random Forest, RFE-selected radiomic features):

| Metric | Value |
|---|---|
| Balanced Accuracy | 75.37% |
| Sensitivity / Recall | 78.72% |
| Specificity | 74.36% |
| Precision | 77.55% |
| F1 Score | 77.49% |

#### Summary

The Random Forest Classifier achieved a balanced accuracy of 75.37% on the external INCISIVE validation set (55 patients), with sensitivity of 78.72%, specificity of 74.36%, precision of 77.55%, and F1 score of 77.49%. The model was validated externally on patients from the INCISIVE repository, acquired from different clinical sites.

## Model Examination [optional]

[More Information Needed — feature importance analysis from the Random Forest model. Details of the most discriminative radiomic features selected by RFE can be included here. The `alibi` and `lime` libraries are included in the software dependencies, suggesting interpretability analysis was performed.]

## Environmental Impact

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** Multi-core processor (8+ cores recommended); at least 4 GB GPU for lungmask
- **Hours used:** [More Information Needed]
- **Cloud Provider:** N/A (on-premise / Docker-based deployment)
- **Compute Region:** N/A
- **Carbon Emitted:** [More Information Needed]

## Technical Specifications [optional]

### Model Architecture and Objective

- **Architecture:** Random Forest Classifier
- **Objective:** Binary classification — lung cancer staging: early (stage I–II, class 0) vs. advanced (stage III–IV, class 1) per NCCN guidelines
- **Input features:** 1,218 radiomic features from tumour volume, left lobe, right lobe, and inter-lobe contrast features; feature selection via RFE; clinical staging data
- **Feature harmonisation:** Feature-level harmonisation across scanners and clinical sites
- **Feature selection:** Recursive Feature Elimination (RFE)
- **Validation:** External validation on 55 patients from the INCISIVE repository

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
[More Information Needed — full BibTeX entry from https://www.scitepress.org/PublishedPapers/2023/117815/117815.pdf]
```

**APA:**

[More Information Needed — full APA citation from https://www.scitepress.org/PublishedPapers/2023/117815/117815.pdf]

## Glossary [optional]

- **Radiomics:** Extraction of large numbers of quantitative features from medical images using data-characterisation algorithms.
- **NCCN:** National Comprehensive Cancer Network — provides clinical practice guidelines for cancer staging and treatment.
- **RFE:** Recursive Feature Elimination — an iterative feature selection method.
- **Random Forest:** An ensemble machine learning method based on multiple decision trees.
- **BA (Balanced Accuracy):** Average of sensitivity and specificity; preferred metric for imbalanced datasets.
- **INCISIVE:** EU-funded project providing a federated repository of cancer imaging data.
- **TCIA:** The Cancer Imaging Archive — publicly available cancer imaging database.
- **NIfTI:** Neuroimaging Informatics Technology Initiative — a file format for medical imaging.
- **EUCAIM:** European Cancer Imaging Initiative.
- **pyradiomics:** Open-source Python package for the extraction of radiomic features from medical images (van Griethuysen et al., 2017).

## More Information [optional]

- **Publication:** https://www.scitepress.org/PublishedPapers/2023/117815/117815.pdf
- **User Manual:** https://drive.google.com/file/d/1BEAC9RoXIS8mMPuNRLqScJXQZVAFzZlz/view
- **Funding:** Co-funded by the EUCAIM project (Grant Agreement 101100633) and EU H2020 project INCISIVE (Grant Agreement No 952179).
- **Containerisation:** Yes, using Docker
- **Traceability and monitoring:** Try-and-catch error mechanisms; logging mechanism
- **Security measures:** None currently implemented
- **EUCAIM compliance:** The developer is aware of EUCAIM CDM, EUCAIM FS, and the WP6 (INRIA) library. The software does not currently read data following EUCAIM FS and EUCAIM CDM.
- **Common errors:** Input data not in the correct format.
- **FAQs:**
  - *What is the purpose of the tool?* Classification of lung cancer patients using CT images for cancer staging (stage I–II vs. III–IV).
  - *Which imaging format is accepted?* DICOM imaging.
  - *What output does the tool generate?* A JSON object describing the probability of the patient belonging to each class.
  - *How long does processing take?* About 10 minutes without GPU; less than 2 minutes with GPU.

## Model Card Authors [optional]

Aristotle University of Thessaloniki — Prof. Ioanna Chouvarda (ioannach@auth.gr)

## Model Card Contact

difoto@auth.gr
