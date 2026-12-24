# AgriScan

A plant disease classifier that hit 98% in the lab, collapsed to 29% in the field — and the diagnostic work to figure out why.

## What this project does

AgriScan is a computer vision system that identifies 10 crop disease classes across corn, potato, and tomato from a leaf photo, aimed at a low-cost, phone-accessible diagnostic tool for Pakistani farmers. It classifies the disease and generates a Grad-CAM heatmap so the prediction isn't a black box. Treatment advice in Urdu and English is planned. The core engineering problem this project actually became about isn't the classifier itself — it's the gap between benchmark accuracy and real-world accuracy, and what it takes to close it honestly.

## Key result

- **98.17%** test accuracy on held-out PlantVillage data (lab-conditioned, uniform backgrounds) — the number that looks good on a slide and means almost nothing about field performance.
- **29.44% / 35.01%** accuracy on two independent field-collected datasets (PlantWild, PlantDoc) using that same model — the number that matters, and the one most portfolio projects don't check for.
- **65.65% field validation accuracy** after retraining on a lab and field mix (v3), with lab validation accuracy still at 97.2%. This is a validation score that was also used to pick the checkpoint, so expect the test score to be a little lower.

> **v3's field test accuracy is not confirmed.** An earlier version of this README claimed 68.5%, and about 70% with test-time augmentation. The saved notebook does not support those numbers: its v3 test cell shows 31.95%, almost certainly because the v1 checkpoint was loaded by mistake. [`Evaluate_field_model.ipynb`](Evaluate_field_model.ipynb) scores both checkpoints on the same images. This section will be updated with its result.

## How it works

- **Data**: PlantVillage (10 classes: 3 corn, 3 potato, 4 tomato — common rust, blight variants, leaf mold, healthy), heavily imbalanced (152 images for Potato Healthy vs. 1,900+ for the largest class).
- **Model**: MobileNetV2 backbone (3.4M params, pretrained on ImageNet) chosen specifically for CPU-only deployment on free hosting tiers over VGG16 (138M params) or ResNet50 (25M) — trained in two phases: frozen-backbone warmup, then fine-tuning the last 30–60 layers at a low learning rate.
- **Explainability**: Grad-CAM heatmaps generated from the final conv block so predictions are visually auditable rather than opaque.
- **Output**: disease class, confidence score and heatmap overlay.
- **Pipeline**: image → resize/normalize → MobileNetV2 feature extraction → dense classifier head → softmax → Grad-CAM explanation.

## The interesting part

The lab number (98.17%) was real, but it was also the easy part. The harder and more useful work started after evaluating the same model on two field-collected datasets it had never seen, and watching accuracy fall off a cliff — 29.44% on PlantWild, 35.01% on PlantDoc. Two independently sourced datasets showing the same order-of-magnitude collapse ruled out a labeling artifact in either one; this was a genuine generalization failure.

Rather than retraining blindly against the accuracy drop, five candidate hypotheses were tested individually, in order of how cheap and decisive they were to check:

1. **Classifier bias toward the majority class?** Ruled out. L2 weight norms on the final Dense layer clustered tightly (1.43–1.77) with near-zero biases, showing no correlation with class size — `class_weight='balanced'` was doing its job. The failure lives in the feature extractor, not the decision boundary.
2. **Backbone conflating visually similar classes in embedding space?** Not supported as the main cause. Potato and Tomato Late Blight centroids sit at a cosine distance of 0.509, but different diseases on the same crop are closer still on average (0.450).
3. **A brown-hue shortcut?** This is where it got interesting. Grad-CAM attention maps combined with HSV-space brown-hue quantification showed the model's attention over-indexing on brown/dark pixel regions specifically for the blight classes. To move past correlation, I ran a **causal intervention**: painting synthetic brown lesion patches onto healthy leaf images flipped the prediction from Healthy to Diseased in **25.9%** of cases (n=27) — direct evidence the model was using localized brown texture as a decision feature, not incidental correlation. The reverse test, removing real lesions, flipped **24.8%** of diseased predictions to healthy (n=234) when the lesion was inpainted with matching texture. An earlier version with a flat color fill gave only 6.7% (n=30), because the fill itself pushes the image out of distribution.
4. **Background uniformity as a shortcut on healthy classes?** Not supported. Corn Healthy kept 64.1% recall under domain shift while Tomato and Potato Healthy collapsed to 5.8% and 1.6%, but background variance is similar across the three crops. The asymmetry is still unexplained.
5. **Early vs. Late Blight confusion within the same crop?** An earlier run suggested this was the largest error source, but its output was not saved, so it needs to be regenerated on v3.

That diagnosis directly shaped the fix: retraining v3 mixed real field images (37% of every batch) into training, monitored field-domain validation accuracy instead of lab accuracy for early stopping, recomputed class weights against the effective mixed distribution, and added shortcut-breaking augmentation — random erasing (40% probability, filled with noise rather than a flat block so the model can't learn "ignore flat patches") and random grayscale (15%) to reduce color dependence. Field validation accuracy reached 65.65% by the last saved epoch.

Two follow-up experiments:

- **Potato-specific classifier:** 67.9% three-way accuracy on 280 test images, below the 75% target set beforehand. More likely a data limit than a model-structure problem.
- **Background removal (rembg/U2Net) at inference:** 37.1% accuracy. Inconclusive, because the saved output does not show which checkpoint it used.

## Results

**PlantVillage (in-domain, held-out test set, n=1,092):**

| Class                       | Precision | Recall | F1    | Support |
| --------------------------- | --------- | ------ | ----- | ------- |
| Corn — Common Rust          | 1.000     | 1.000  | 1.000 | 119     |
| Corn — Northern Leaf Blight | 1.000     | 1.000  | 1.000 | 98      |
| Corn — Healthy              | 1.000     | 1.000  | 1.000 | 116     |
| Potato — Early Blight       | 1.000     | 0.990  | 0.995 | 100     |
| Potato — Late Blight        | 1.000     | 0.950  | 0.974 | 100     |
| Potato — Healthy            | 0.833     | 1.000  | 0.909 | 15      |
| Tomato — Early Blight       | 0.950     | 0.950  | 0.950 | 100     |
| Tomato — Late Blight        | 0.973     | 0.963  | 0.968 | 190     |
| Tomato — Leaf Mold          | 0.939     | 0.979  | 0.959 | 95      |
| Tomato — Healthy            | 0.994     | 1.000  | 0.997 | 159     |

Macro F1: 0.975 | Weighted F1: 0.982 | Accuracy: 98.17%

**Field-domain accuracy:**

| Version                  | Dataset                    | Accuracy | Status                           |
| ------------------------ | -------------------------- | -------- | -------------------------------- |
| v1 (lab-only training)   | PlantWild (n=2,439)        | 29.44%   | In saved output                  |
| v1 (lab-only training)   | PlantDoc (n=877)           | 35.01%   | In saved output                  |
| v3 (field-aware retrain) | Field validation (n=492)   | 65.65%   | In saved training log            |
| v3 (field-aware retrain) | Held-out field test (n=989) | —       | To be measured, see note above   |

Calibration is also pending: the temperature and confidence threshold in the notebook were fitted on predictions from the wrong checkpoint. The evaluation script refits the temperature on v3.

## Tech stack

- **Data**: PlantVillage, PlantWild, PlantDoc (via HuggingFace Hub / Kaggle Hub)
- **Modeling**: TensorFlow / Keras, MobileNetV2 (transfer learning, two-phase fine-tuning)
- **Diagnostics**: Grad-CAM, OpenCV (HSV-space hue analysis, causal patch intervention, background-uniformity metrics), cosine-distance embedding analysis
- **Evaluation**: scikit-learn (classification reports, confusion matrices), scipy (temperature scaling optimization)
- **Data handling**: pandas, NumPy
- **Explored**: rembg / onnxruntime (background removal)
- **Environment**: Google Colab / Kaggle, Google Drive for artifact versioning

## Repository

| Path | What it holds |
| ---- | ------------- |
| `AgriScan .ipynb` | Training, domain-shift diagnosis and retraining |
| `Evaluate_field_model.ipynb` | Colab notebook that re-runs the field evaluation |
| `evaluate_field.py` | Evaluation code: v1 vs. v3, test-time augmentation, calibration |
| `tests/` | Tests for the evaluation code |

```bash
pip install -r requirements.txt
pytest
```

## Current status & next steps

1. Run `Evaluate_field_model.ipynb` and publish v3's test accuracy, whatever it is.
2. Repeat the error analysis and the background-removal test on v3.
3. Build a Gradio demo with the Grad-CAM overlay and a calibrated confidence threshold.
