# AgriScan

A plant disease classifier that hit 98% in the lab, collapsed to 29% in the field — and the diagnostic work to figure out why and claw most of it back.

## What this project does

AgriScan is a computer vision system that identifies 10 crop disease classes across corn, potato, and tomato from a leaf photo, built for Pakistani farmers as a low-cost, phone-accessible diagnostic tool. It classifies the disease, generates a Grad-CAM heatmap so the prediction isn't a black box, and returns a treatment recommendation in Urdu and English. The core engineering problem this project actually became about isn't the classifier itself — it's the gap between benchmark accuracy and real-world accuracy, and what it takes to close it honestly.

## Key result

- **98.17%** test accuracy on held-out PlantVillage data (lab-conditioned, uniform backgrounds) — the number that looks good on a slide and means almost nothing about field performance.
- **29.44% / 35.01%** accuracy on two independent field-collected datasets (PlantWild, PlantDoc) using that same model — the number that matters, and the one most portfolio projects don't check for.
- **68.5%** field-domain accuracy after diagnosing the failure and retraining on a fixed pipeline, rising to **~70%** with test-time augmentation — recovered without touching the lab-domain performance.

## How it works

- **Data**: PlantVillage (10 classes: 3 corn, 3 potato, 4 tomato — common rust, blight variants, leaf mold, healthy), heavily imbalanced (152 images for Potato Healthy vs. 1,900+ for the largest class).
- **Model**: MobileNetV2 backbone (3.4M params, pretrained on ImageNet) chosen specifically for CPU-only deployment on free hosting tiers over VGG16 (138M params) or ResNet50 (25M) — trained in two phases: frozen-backbone warmup, then fine-tuning the last 30–60 layers at a low learning rate.
- **Explainability**: Grad-CAM heatmaps generated from the final conv block so predictions are visually auditable rather than opaque.
- **Output**: disease class, confidence score, heatmap overlay, and a treatment recommendation localized to Urdu.
- **Pipeline**: image → resize/normalize → MobileNetV2 feature extraction → dense classifier head → softmax → Grad-CAM explanation → localized output.

## The interesting part

The lab number (98.17%) was real, but it was also the easy part. The harder and more useful work started after evaluating the same model on two field-collected datasets it had never seen, and watching accuracy fall off a cliff — 29.44% on PlantWild, 35.01% on PlantDoc. Two independently sourced datasets showing the same order-of-magnitude collapse ruled out a labeling artifact in either one; this was a genuine generalization failure.

Rather than retraining blindly against the accuracy drop, five candidate hypotheses were tested individually, in order of how cheap and decisive they were to check:

1. **Classifier bias toward the majority class?** Ruled out. L2 weight norms on the final Dense layer clustered tightly (1.43–1.77) with near-zero biases, showing no correlation with class size — `class_weight='balanced'` was doing its job. The failure lives in the feature extractor, not the decision boundary.
2. **Backbone conflating visually similar classes in embedding space?** Partially supported, but not dominant — cosine distance between Potato and Tomato Late Blight centroids was close, but not the largest effect once the full picture came in.
3. **A brown-hue shortcut?** This is where it got interesting. Grad-CAM attention maps combined with HSV-space brown-hue quantification showed the model's attention over-indexing on brown/dark pixel regions specifically for the blight classes. To move past correlation, I ran a **causal intervention**: painting synthetic brown lesion patches onto healthy leaf images flipped the prediction from Healthy to Diseased in **18.5%** of cases (n=27) — direct evidence the model was using localized brown texture as a decision feature, not incidental correlation. The reverse test (masking real lesions) showed a much weaker effect, but I flagged that as a methodological limitation of the test itself (a flat-color fill destroys leaf morphology and pushes the image out-of-distribution in its own right) rather than overstating it as a null result.
4. **Background uniformity as an unlearned shortcut** on healthy classes, which showed a stark asymmetry — Corn Healthy retained 64.1% recall under domain shift while Tomato and Potato Healthy collapsed to 5.8% and 1.6%.
5. Once the full confusion matrix was broken down, the dominant error source turned out to be neither of the original hypotheses cleanly: **Early-vs-Late Blight confusion within the same crop** (roughly 2x the size of the cross-crop, same-disease confusion I'd originally suspected). I revised the write-up to reflect this rather than keeping the more elegant but less accurate original story.

That diagnosis directly shaped the fix: retraining v3 mixed real field images (37% of every batch) into training, monitored field-domain validation accuracy instead of lab accuracy for early stopping, recomputed class weights against the effective mixed distribution, and added shortcut-breaking augmentation — random erasing (40% probability, filled with noise rather than a flat block so the model can't learn "ignore flat patches") and random grayscale (15%) to reduce color dependence. That took field accuracy from 29–35% to 68.5%, and test-time augmentation (5 augmented views averaged at inference) pushed it to ~70%.

Two follow-up experiments were run and explicitly closed as negative results rather than left unresolved: a hierarchical potato-specific classification head hit a hard ceiling of 61–65% accuracy across three different architectures and freeze depths, which pointed to a data/biological-ambiguity bottleneck rather than a model-structure problem — so I stopped there instead of continuing to tune a dead end. Background removal (rembg/U2Net) as an inference-time fix for the background shortcut was also tested and made things worse, collapsing accuracy to 37.1%, because a model never trained on flat-fill backgrounds treated the processed images as a novel and more severe out-of-distribution input rather than a cleaner one.

I also caught and corrected several integrity issues in the notebook during this process — fabricated statistics, AI-generated commentary pasted into technical cells without verification, and non-reproducible image ordering — and rebuilt the affected analysis with explicit seeding and verified numbers before drawing conclusions from it.

## Results

**PlantVillage (in-domain, held-out test set, n=1,092):**

| Class                       | Precision | Recall | F1    | Support |
| --------------------------- | --------- | ------ | ----- | ------- |
| Corn — Common Rust          | 1.000     | 1.000  | 1.000 | 119     |
| Corn — Northern Leaf Blight | 1.000     | 1.000  | 1.000 | 98      |
| Corn — Healthy              | 1.000     | 1.000  | 1.000 | 116     |
| Potato — Early Blight       | 0.980     | 0.990  | 0.985 | 100     |
| Potato — Late Blight        | 0.990     | 0.960  | 0.975 | 100     |
| Potato — Healthy            | 0.833     | 1.000  | 0.909 | 15      |
| Tomato — Early Blight       | 0.941     | 0.950  | 0.945 | 100     |
| Tomato — Late Blight        | 0.995     | 0.958  | 0.976 | 190     |
| Tomato — Leaf Mold          | 0.930     | 0.979  | 0.954 | 95      |
| Tomato — Healthy            | 1.000     | 1.000  | 1.000 | 159     |

Macro F1: 0.974 | Weighted F1: 0.982 | Accuracy: 98.17%

**Field-domain accuracy, before and after the fix:**

| Version                     | PlantWild | PlantDoc | Notes                                                      |
| --------------------------- | --------- | -------- | ---------------------------------------------------------- |
| v1 (lab-only training)      | 29.44%    | 35.01%   | Original model, brown-hue + background shortcuts confirmed |
| v2 (intermediate retrain)   | —         | —        | 44.79% on combined held-out field test                     |
| v3 (field-aware retrain)    | —         | —        | 68.5% on combined held-out field test, macro F1 0.704      |
| v3 + test-time augmentation | —         | —        | ~70%                                                       |

**Calibration:** temperature scaling fit on held-out field validation data (T ≈ 6.245) brought expected calibration error down to 0.03; a 0.45 confidence threshold was selected from the resulting reliability curve to gate low-confidence predictions before they're shown to a user.

**Negative results (tested and closed, not left open):**

- Hierarchical potato-specific classifier: ceiling of 61–65% across 3 configurations — bottlenecked by data/biological ambiguity, not architecture.
- Background removal (rembg) at inference time: 67.3% → 37.1% — made the out-of-distribution problem worse, not better.

## Tech stack

- **Data**: PlantVillage, PlantWild, PlantDoc (via HuggingFace Hub / Kaggle Hub)
- **Modeling**: TensorFlow / Keras, MobileNetV2 (transfer learning, two-phase fine-tuning)
- **Diagnostics**: Grad-CAM, OpenCV (HSV-space hue analysis, causal patch intervention, background-uniformity metrics), cosine-distance embedding analysis
- **Evaluation**: scikit-learn (classification reports, confusion matrices), scipy (temperature scaling optimization)
- **Data handling**: pandas, NumPy
- **Explored and rejected**: rembg / onnxruntime (background removal)
- **Environment**: Google Colab / Kaggle, Google Drive for artifact versioning

## Current status & next steps

v3 (field-aware retraining + TTA + temperature scaling) is the final documented model, at ~70% field-domain accuracy against a 98.17% lab-domain ceiling. The diagnostic and retraining work is complete and the negative results are closed out rather than left dangling. What's not yet built is the deployment layer: a Gradio interface on Hugging Face Spaces with the Grad-CAM overlay and confidence-threshold gating wired in, packaged as modular production code with test coverage. That's the concrete next step if this is picked back up — the modeling and diagnostic work is done; what remains is turning the trained pipeline into something a farmer can actually open on a phone.
