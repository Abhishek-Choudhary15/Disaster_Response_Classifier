# Disaster Response Classifier
## Deployment Package — final_ensemble_v1

A ten-class disaster-related social media text classification system using transformer-based NLP models.

This package supports two inference modes:
1. Three-model weighted ensemble (primary).
2. Original BERTweet standalone (fallback).

---

## 1. Model Architecture

### Primary: Three-model weighted ensemble

The ensemble combines class-probability distributions from three models:

| Model | Architecture | Weight |
|---|---|---:|
| Original | BERTweet | 0.51 |
| B8 | BERTweet | 0.08 |
| B11 | Cardiff RoBERTa | 0.41 |

The weights sum to 1.00. The ensemble achieved the best recorded
HumAID validation Macro-F1 among the evaluated configurations.

### Fallback: Original BERTweet

The original standalone BERTweet model can be loaded independently.
It is a lower-compute alternative to the three-model ensemble.

## 2. Directory Structure

```text
final_ensemble_v1/
├── inference.py
├── preprocessing.py
├── requirements.txt
├── README.md
├── ensemble_config.json
├── deployment_config.json
├── deployment_verification_report.json
├── models/
│   ├── original_bertweet/
│   ├── b8_bertweet/
│   └── b11_cardiff_roberta/
├── tokenizers/
│   ├── bertweet/
│   └── cardiff_roberta/
└── labels/
    └── label_mapping.json
```

All required model checkpoints, tokenizers, configuration files and
label mappings must be included. The three model checkpoints together
occupy approximately 1.5 GB.

Do not rename or move artifact directories without updating the
deployment configuration.

## 3. Installation and Environment Setup

### Prerequisites

- Python 3.10 or a compatible version.
- Adequate RAM and disk space.
- GPU recommended for ensemble inference.
- CPU inference is supported but may be considerably slower.

### Step 1: Open the deployment directory

Open a terminal in the directory containing this README.

### Step 2: Create a virtual environment

Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux or macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install PyTorch

Install PyTorch separately using the official instructions for your
hardware and operating system:

https://pytorch.org/get-started/locally/

Choose the appropriate CPU or CUDA installation.

Verify PyTorch:
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### Step 4: Install the remaining dependencies

```bash
pip install -r requirements.txt
```

The requirements file contains the inference dependencies.
PyTorch is installed separately to support different hardware setups.

## 4. Running Inference

Run Python from the final_ensemble_v1 deployment directory.

### Option A: Primary three-model ensemble

```python
from inference import DisasterResponseClassifier

classifier = DisasterResponseClassifier(model_type="ensemble")

message = "Heavy flooding has damaged several houses. Residents are requesting emergency rescue assistance."
result = classifier.predict(message)

print("Predicted class:", result["predicted_label"])
print("Class ID:", result["predicted_class_id"])
print("Confidence:", result["confidence"])
print("Probabilities:", result["probabilities"])
```

### Option B: Original BERTweet standalone

```python
from inference import DisasterResponseClassifier

classifier = DisasterResponseClassifier(model_type="original")

result = classifier.predict("Emergency medical assistance is required.")

print("Predicted class:", result["predicted_label"])
print("Confidence:", result["confidence"])
```

### Batch inference

Both modes support predict_batch().

```python
messages = [
    "Flood water has entered residential areas.",
    "Emergency medical assistance is required.",
    "Volunteers are distributing food and water."
]

results = classifier.predict_batch(messages)

for result in results:
    print(result["predicted_label"], result["confidence"])
```

The prediction result contains the predicted class ID, class label,
confidence score and probability distribution across the ten classes.

## 5. Text Preprocessing

The deployment uses the project's original transformer preprocessing logic.

Common preprocessing operations:
- HTML entity decoding.
- Mojibake correction.
- Whitespace normalization.
- Removal of leading retweet prefixes.

The BERTweet path preserves casing, hashtags, mentions, URLs, emojis
and punctuation for tokenizer-level normalization.

The Cardiff RoBERTa path additionally:
- Replaces user mentions with @user.
- Replaces URLs with http.

Maximum sequence length: 128 tokens.
Padding: fixed-length padding.
Truncation: enabled.
Implementation: preprocessing.py.

## 6. Label Mapping

The classifier predicts ten predefined classes.
The authoritative class ID and class name mappings are stored in:

labels/label_mapping.json

Do not reorder the classes or independently modify their IDs.
Model output indices must remain aligned with this mapping.

## 7. HumAID Validation Results

| Configuration | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Original BERTweet | 78.33% | 76.19% | 77.97% |
| B8 - best Macro-F1 checkpoint | 78.07% | 76.29% | 77.67% |
| B11 - best Macro-F1 checkpoint | 77.98% | 76.03% | 77.55% |
| R-Drop | 78.29% | 76.55% | 77.79% |
| B6 - inverse square-root weighting | 77.57% | 75.63% | 77.20% |
| B7 - balanced sampling | 77.66% | 75.68% | 77.28% |
| **Three-model ensemble** | **78.85%** | **76.84%** | **78.50%** |

The three-model ensemble achieved the best recorded validation
Macro-F1 among the evaluated configurations.

Compared with original BERTweet validation, the ensemble improved:
- Accuracy by approximately 0.52 percentage points.
- Macro-F1 by approximately 0.65 percentage points.
- Weighted-F1 by approximately 0.53 percentage points.

These are validation improvements, not test-set improvements.

## 8. Original BERTweet HumAID Test Results

| Metric | Result |
|---|---:|
| Accuracy | 79.23% |
| Macro precision | 77.39% |
| Macro recall | 77.34% |
| Macro-F1 | 77.26% |
| Weighted precision | 78.65% |
| Weighted recall | 79.23% |
| Weighted-F1 | 78.82% |
| Test samples | 15,160 |

**Important:** These test metrics belong exclusively to the original
standalone BERTweet model.

The three-model ensemble has NOT been evaluated on the HumAID test set.
Do not report the standalone test metrics as ensemble test performance.

## 9. External-Domain Evaluation: CrisisLex

A preliminary Original+B8 two-model blend produced:

| Metric | Result |
|---|---:|
| Accuracy | 30.64% |
| Macro-F1 | 10.27% |
| Weighted-F1 | 16.08% |

This preliminary external-domain stress test indicates poor
cross-dataset performance.

Potential contributing factors include domain shift, differences
in class taxonomy, preprocessing differences and label alignment.

This was NOT an evaluation of the final three-model ensemble.

## 10. Deployment Verification

The following checks have been completed:
- Model checkpoint presence and file verification.
- Tokenizer loading tests.
- Ten-class label mapping consistency checks.
- Original BERTweet inference smoke test.
- Three-model ensemble inference smoke test.
- Preprocessing regression tests: 6/6 passed.
- Import tests for inference.py and preprocessing.py.

Smoke tests verify execution, not full-dataset accuracy.
See deployment_verification_report.json for verification details.

## 11. Limitations

1. The final ensemble has not been evaluated on the HumAID test set.
2. Preliminary CrisisLex results indicate cross-dataset generalization limitations.
3. Ensemble inference requires loading three large transformer models.
4. CPU inference may be considerably slower than GPU inference.
5. Model predictions may be incorrect or overconfident.
6. The system does not verify the authenticity or current status of emergency reports.
7. The classifier is an assistive categorization tool, not an autonomous
   emergency decision-making system.

## 12. Future Scope

- Full HumAID test evaluation of the final ensemble.
- Domain adaptation using additional disaster-related datasets.
- Improved handling of class imbalance.
- Prediction confidence calibration.
- Explainability and class-level error analysis.
- API integration with a frontend application.
- Human-in-the-loop review for uncertain predictions.
- Optimization for resource-constrained environments.

## 13. Reproducibility and Handover Notes

- Use the supplied model checkpoints; retraining is not required for inference.
- Preserve the supplied ten-class label mapping.
- Keep each tokenizer paired with its corresponding model.
- Preserve ensemble weights in ensemble_config.json.
- Run inference from the final_ensemble_v1 deployment directory.
- Include all three model checkpoints when transferring the complete package.
- Do not interpret smoke-test predictions as evaluation metrics.
- Do not attribute standalone BERTweet test results to the ensemble.

## 14. Important Deployment Files

| File | Purpose |
|---|---|
| inference.py | Model loading and prediction |
| preprocessing.py | Text cleaning and preprocessing |
| requirements.txt | Inference dependencies |
| ensemble_config.json | Ensemble weights and validation information |
| deployment_config.json | Model, tokenizer and label paths |
| deployment_verification_report.json | Verification record |
| labels/label_mapping.json | Ten-class label mapping |

---

**Package:** final_ensemble_v1

**Primary configuration:** Three-model weighted ensemble

**Fallback configuration:** Original BERTweet standalone
