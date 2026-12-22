# OncoSense: Project, Methodology, and System Structure

## 1. Project Title

**OncoSense: AI-Assisted Breast Cancer Detection and Explainable Mammogram Analysis**

## 2. Abstract for the Research Paper

This project develops an AI-assisted web application for binary classification of mammographic findings as benign or malignant. The system uses the CBIS-DDSM medical imaging dataset, deep transfer learning, patient-wise data splitting, data augmentation, and Grad-CAM explainability. It also includes an input-quality checker, dataset-bias analysis, robustness testing, screening reports, patient and doctor portals, and an educational breast-health assistant.

The primary reported full-mammogram model is ResNet18 trained with an improved fine-tuning strategy. On the held-out test set, it achieved 66.20% accuracy and 0.734 ROC-AUC. The output contains a larger number of false positives and false negatives, so accuracy alone should not be presented as a clinical outcome. The system is a research prototype and is not a clinically validated diagnostic device.

## 3. Research Problem

Breast cancer diagnosis using mammography requires clinicians to identify subtle masses or calcifications in large medical images. Manual interpretation can be affected by image quality, experience, fatigue, and interpretation variability. The project investigates whether a convolutional neural network can classify mammographic findings and provide a spatial explanation of each prediction.

The project also addresses the risks of:

- Patient-level data leakage
- Class imbalance
- Shortcut learning from background or scanner information
- Poor generalization under image degradation
- Lack of interpretability
- Use of accuracy alone without sensitivity, specificity, F1, or ROC-AUC

## 4. Research Objectives

1. Prepare and normalize CBIS-DDSM mammogram images.
2. Split data without placing images from the same patient in multiple subsets.
3. Train and compare CNN architectures for benign-versus-malignant classification.
4. Use validation data for model selection and threshold analysis.
5. Evaluate the final model on a held-out test set.
6. Generate Grad-CAM explanations for model decisions.
7. Check uploaded images for quality problems before inference.
8. Analyze subgroup and robustness performance.
9. Present results through an accessible Streamlit web application.

## 5. Dataset

### 5.1 Primary Dataset

The primary dataset is **CBIS-DDSM (Curated Breast Imaging Subset of the Digital Database for Screening Mammography)**.

The project joins:

- TCIA DICOM mammogram images
- CBIS-DDSM case-description CSV files
- `pathology` labels for benign and malignant findings
- Patient and image metadata

The two target classes are:

- Benign
- Malignant

The official test cache contains 645 full-mammogram test images:

- 381 benign
- 264 malignant

CBIS-DDSM also contains mass and calcification abnormalities. The project can identify these using the source CSV filenames and metadata.

### 5.2 Additional Supported Datasets

The repository also contains preparation pipelines for:

- **IDC Breast Histopathology Images:** 50x50 tissue patches labeled IDC positive or IDC negative.
- **BreakHis:** microscope images classified as benign or malignant at magnifications including 40X, 100X, 200X, and 400X.

These are modular dataset extensions. The primary reported clinical mammography evaluation uses CBIS-DDSM.

## 6. System and Experimental Methodology

### 6.1 Research Design

The methodology follows a supervised image-classification workflow:

1. Acquire DICOM and CSV data.
2. Match case records to downloaded DICOM studies.
3. Normalize DICOM pixel values.
4. Correct MONOCHROME1 orientation where required.
5. Remove or reduce black background and scanner borders.
6. Resize images to the configured model input size.
7. Split records by patient.
8. Apply training augmentations.
9. Train with AdamW and mixed precision.
10. Select checkpoints using validation ROC-AUC.
11. Apply early stopping.
12. Evaluate on a held-out test set.
13. Produce Grad-CAM attribution maps.
14. Evaluate quality, fairness, and robustness.

### 6.2 Data Preprocessing

The DICOM preparation pipeline uses the following steps:

- Read DICOM pixels with `pydicom`
- Correct MONOCHROME1 photometric interpretation
- Normalize pixel values to an 8-bit range
- Apply Otsu thresholding
- Perform morphological opening
- Detect and retain the largest breast-tissue connected component
- Remove excessive image borders
- Convert to RGB
- Resize without zero-padding

The project avoids fixed padding because padded borders could become shortcut features. It instead crops the breast region and stretches the remaining region to a square input.

For the full-mammogram experiment, the input size is 384x384. RGB ImageNet normalization is applied before model inference.

### 6.3 Patient-Level Dataset Splitting

For IDC and BreakHis, patients are divided before copying image patches, preventing multiple images from the same patient from crossing subsets.

For CBIS-DDSM:

- Training CSV abnormalities are pooled.
- Patients are divided into training and validation sets.
- The official test CSV records remain in the test set.
- Multiple abnormalities in the same image are resolved using malignant-wins labeling.
- A random seed of 42 is used for repeatable splitting.
- The training-to-validation split is 85%/15% for the full-mammogram preparation script.

This reduces patient-level leakage and makes the official test evaluation more comparable to published CBIS-DDSM studies.

### 6.4 Training Augmentation

The training transform includes:

- Random resized crop
- Scale range of 80%-100%
- Aspect-ratio variation
- Random horizontal flip
- Random rotation up to 10 degrees
- Brightness and contrast jitter
- Tensor conversion
- ImageNet normalization
- Random erasing

Validation and test images use resizing and normalization only. No augmentation is applied during test-time evaluation.

### 6.5 Architectures Used

The project implements:

1. **SimpleCNN:** a small three-convolutional-block network for IDC patches.
2. **ResNet18:** a transfer-learning backbone with an added dropout and linear classification head.
3. **EfficientNet-B0:** a transfer-learning backbone with an added dropout and linear classification head.

The primary final full-mammogram configuration uses pretrained **ResNet18**.

An EfficientNet-B0 configuration was also tested on lesion-ROI patches.

### 6.6 Training Strategy

The primary ResNet18 configuration uses:

- Optimizer: AdamW
- Learning rate: 0.0003
- Weight decay: 0.0002
- Batch size: 16
- Maximum epochs: 50
- Seed: 42
- Dropout: 0.4
- Label smoothing: 0.05
- Mixed-precision training on CUDA
- Class-weighted cross-entropy
- Validation-ROC-AUC checkpoint selection
- Early stopping after 12 epochs without improvement
- Three-epoch classifier-head warm-up
- Discriminative fine-tuning of the backbone at 0.1x the head learning rate

The backbone is frozen during the initial warm-up, after which it is unfrozen and fine-tuned with the lower learning rate.

Validation ROC-AUC is used for selecting the best checkpoint instead of test-set accuracy.

### 6.7 Evaluation Method

The project reports:

- Accuracy
- Precision
- Recall/Sensitivity
- Specificity
- F1-score
- ROC-AUC
- Confusion matrix
- Per-class precision, recall, F1, and support
- Decision-threshold analysis

Malignant is treated as the positive class. Sensitivity measures malignant recall and specificity measures benign recall.

The default malignant decision threshold is 0.50. Threshold tuning is described as validation-only and must not be performed on test data.

## 7. Recorded Full-Mammogram Results

The primary recorded held-out test result is from `configs/cbis_ddsm_v3.yaml`:

| Metric | Result |
|---|---:|
| Test images | 645 |
| Accuracy | 66.20% |
| Precision for malignant | 57.47% |
| Sensitivity/Recall for malignant | 67.05% |
| Specificity | 65.62% |
| Malignant F1-score | 61.89% |
| ROC-AUC | 0.734 |

Confusion matrix:

|  | Predicted Benign | Predicted Malignant |
|---|---:|---:|
| Actual Benign | 250 | 131 |
| Actual Malignant | 87 | 177 |

The model correctly identifies 177 of 264 malignant cases and 250 of 381 benign cases.

These values should be quoted together because the false-positive and false-negative rates are clinically important.

## 8. Subgroup and Fairness Analysis

The project analyzes:

- Lesion type: mass versus calcification
- Mammographic view: CC versus MLO
- Breast laterality: left versus right
- Age tiers based on synthetic demographic metadata

The implementation calculates 95% Wilson score confidence intervals for accuracy, sensitivity, and specificity.

Recorded CBIS-DDSM subgroup results include:

| Subgroup | Samples | Accuracy | Sensitivity | Specificity | AUC |
|---|---:|---:|---:|---:|---:|
| Calcification | 284 | 64.44% | 55.46% | 70.91% | 0.6856 |
| Mass | 361 | 67.59% | 76.55% | 61.57% | 0.7831 |
| CC view | 300 | 70.67% | 71.07% | 70.39% | 0.7644 |
| MLO view | 345 | 62.32% | 63.64% | 61.39% | 0.7075 |
| Left breast | 339 | 64.60% | 65.15% | 64.25% | 0.7228 |
| Right breast | 306 | 67.97% | 68.94% | 67.24% | 0.7470 |

The demographic age values in the implementation are derived deterministically from patient identifiers and are not real patient age data. Therefore, age findings should not be presented as clinical demographic validation. The lesion, view, and laterality subgroup values are more suitable for study, but still require independent confirmation.

## 9. Explainable AI Methodology

### 9.1 Grad-CAM

The project implements Gradient-weighted Class Activation Mapping on:

- ResNet18: `model.layer4[-1]`
- EfficientNet-B0: `model.features[-1]`
- SimpleCNN: the final convolutional feature block

Grad-CAM:

1. Performs a forward pass.
2. Computes gradients for the selected class.
3. Averages gradients spatially.
4. Weights convolutional feature maps.
5. Applies ReLU.
6. Upsamples the map to input resolution.
7. Min-max normalizes the map.

The user can generate explanations for the predicted class or for benign/malignant classes.

### 9.2 Tissue-Correspondence Analysis

The Grad-CAM module:

- Segments breast tissue using Otsu thresholding
- Removes small artifacts
- Keeps the largest tissue component
- Calculates peak location, mean activation, focal ratio, and salient area
- Compares the heatmap with a tissue mask
- Computes border-edge exposure
- Produces a tissue-alignment risk score

This analysis does not prove correctness. High confidence or visually plausible heatmaps can still result from shortcut features.

## 10. Robustness Testing

A perturbation experiment evaluates model sensitivity to:

- Brightness shifts
- Contrast changes
- Gaussian detector noise
- Gaussian optical blur

For every perturbation, the project measures:

- Accuracy
- Sensitivity
- Mean probability shift
- Prediction flips
- Flip rate

The cache includes a 100-image robustness sample. The project reports that the perturbation results in this cache should not be interpreted as a stable independent clinical validation because the baseline and sensitivity values vary and the sample is limited.

## 11. Mammogram Input Quality Checker

Before inference, the system evaluates:

- File readability and decoding
- DICOM/PNG/JPG validity
- Image dimensions
- Aspect ratio
- Dynamic range and contrast
- Laplacian sharpness
- Breast-tissue coverage
- Pixel saturation and clipping
- Corrupted or malformed files

Outputs are categorized as:

- PASSED
- WARNING
- REJECTED

The quality stage can prevent severely unsuitable inputs from reaching the prediction model.

## 12. Web Application Structure

### 12.1 Main Technology Stack

- Python
- PyTorch
- torchvision
- NumPy
- pandas
- scikit-learn
- OpenCV
- pydicom
- Pillow
- PyYAML
- Streamlit
- Matplotlib
- Google Gemini API for the optional breast-health assistant

### 12.2 Project Structure

```text
Oncosense/
├── app.py                       # Public landing page
├── oncosense_common.py          # Shared constants, CSS, login, reports, AI assistant
├── requirements.txt             # Python dependencies
├── README.md                    # Setup and dataset instructions
├── PROJECT_RESEARCH_SUMMARY.md  # Research-paper summary
├── configs/
│   ├── cbis_ddsm.yaml
│   ├── cbis_ddsm_v3.yaml        # Primary full-mammogram experiment
│   ├── cbis_ddsm_roi_effnet.yaml
│   ├── breakhis.yaml
│   └── idc.yaml
├── src/
│   ├── prepare_cbis_ddsm.py     # DICOM-to-PNG full-mammogram preparation
│   ├── prepare_cbis_ddsm_roi.py # Lesion patch preparation
│   ├── prepare_idc.py           # IDC patient-wise splitting
│   ├── prepare_breakhis.py      # BreakHis patient-wise splitting
│   ├── datasets.py              # Data loading and augmentation
│   ├── model.py                 # CNN, ResNet18, EfficientNet-B0
│   ├── train.py                 # Training loop and early stopping
│   ├── evaluate.py              # Test-set metrics
│   ├── evaluation_engine.py     # Cached research metrics
│   ├── gradcam.py               # Grad-CAM and correspondence analysis
│   ├── quality.py               # Input quality assurance
│   ├── robustness.py            # Perturbation stress testing
│   ├── bias_analysis.py         # Subgroup fairness analysis
│   └── utils.py                 # Seed, device, and checkpoint helpers
├── pages/
│   ├── Screening.py             # Upload, prediction, Grad-CAM, report
│   ├── AI_Assistant.py          # Breast-health education chat
│   ├── Education.py             # Educational information
│   ├── Research.py              # Research dashboard
│   ├── History.py               # Screening history
│   ├── Appointments.py
│   ├── Patient_Login.py
│   └── Patient_Dashboard.py
├── assets/
├── data/
│   ├── raw/
│   └── processed/
└── outputs/
    ├── checkpoints/
    ├── logs/
    ├── gradcam/
    ├── reports/
    ├── images/
    ├── evaluation_cache.json
    ├── subgroup_bias_cache.json
    └── robustness_cache.json
```

### 12.3 Application Workflow

The clinician workflow is:

```text
Landing Page
  -> Clinician Login
  -> Upload DICOM or PNG/JPG
  -> Quality Validation
  -> DICOM Preprocessing
  -> ResNet18/EfficientNet-B0 Inference
  -> Benign/Malignant Probability
  -> Grad-CAM Explanation
  -> Lesion and Risk Information
  -> Screening Report
  -> CSV and HTML History Storage
```

The patient workflow is:

```text
Patient Login
  -> Link Clinic Patient ID
  -> View Reports
  -> View Screening Images
  -> Use Educational AI Assistant
  -> Manage Appointments
```

### 12.4 User Interface Features

- Landing page
- Doctor login
- Patient login and registration
- Mammogram upload
- DICOM support
- Quality feedback
- Prediction probability
- Grad-CAM visualization
- Multiple heatmap colormaps
- Screening report export
- Screening history
- Patient dashboard
- Appointment management
- Education center
- Research analytics dashboard

## 13. Ethical and Clinical Limitations

The project must not be described as a complete or clinically approved breast-cancer diagnosis system.

Limitations include:

- The model is trained on a curated retrospective dataset.
- Performance may not generalize to another hospital or scanner.
- Full-mammogram preprocessing and ROI preparation are different tasks.
- CBIS-DDSM labels describe findings and are not equivalent to real-time pathology diagnosis.
- The test set may contain distribution differences.
- The system is affected by partial or missing TCIA downloads.
- Grad-CAM explains model attention but does not establish pathology.
- The AI assistant must not diagnose or prescribe treatment.
- The implementation does not contain clinical-grade validation, external testing, prospective trials, or regulatory approval.
- Some demographic analysis uses synthetic age values and is not real fairness validation.

Any research paper should include a statement such as:

> “OncoSense is an educational and research prototype. It is not intended to replace radiologists or provide standalone clinical diagnosis.”

## 14. Suggested Research-Paper Methodology Paragraph

> OncoSense was implemented as a supervised binary image-classification system for distinguishing benign and malignant mammographic findings. DICOM images were matched with CBIS-DDSM pathology metadata, normalized, breast-tissue cropped, converted to RGB PNG or PIL format, and resized to model input dimensions. Patient-level train-validation-test separation was performed to prevent images from the same patient appearing in multiple subsets. Training images underwent randomized resizing, horizontal flipping, rotation, brightness and contrast variation, and random erasing. A pretrained ResNet18 with a dropout-adjusted classifier head was trained using AdamW, class-weighted cross-entropy, label smoothing, mixed-precision optimization, and early stopping. The checkpoint was selected according to validation ROC-AUC and evaluated on an official held-out CBIS-DDSM test set using accuracy, sensitivity, specificity, precision, F1-score, ROC-AUC, and a confusion matrix. Grad-CAM was used to visualize the final convolutional layer's contribution to each prediction, while quality, robustness, and subgroup analysis modules examined model safety and generalization limitations.

## 15. Paper Result Section Template

The primary experiment can be reported as:

> The ResNet18 full-mammogram model was evaluated on 645 held-out CBIS-DDSM test images containing 381 benign and 264 malignant findings. The model achieved 66.20% accuracy, 57.47% malignant precision, 67.05% malignant sensitivity, 65.62% specificity, 61.89% malignant F1-score, and 0.734 ROC-AUC. The confusion matrix contained 250 true negatives, 177 true positives, 131 false positives, and 87 false negatives.

A compact table can be produced from these values.

## 16. Important Reporting Notes

- Do not report the 66.20% accuracy and the 70%-72% ROI claim as if they describe the same experiment.
- State clearly whether the reported result is full mammogram or lesion-cropped ROI.
- State that the 645 test images, 381 benign/264 malignant counts, and 66.20%/0.734 values come from the cached full-mammogram v3 evaluation.
- Report the test threshold used.
- Report patient-level splitting rather than image-level splitting.
- Treat thresholds tuned on validation data as separate from test-set evaluation.
- Do not describe Grad-CAM alone as proof of diagnostic correctness.
- Do not present the patient-age subgroup results as real demographic validation.
- Add the educational and non-clinical disclaimer to the abstract or limitations.
