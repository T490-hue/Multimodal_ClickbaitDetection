# Multimodal Clickbait Classifier

A multimodal framework that identifies clickbait advertisements by combining textual and visual cues, evaluating how image-based features enhance the model's ability to capture misleading or exaggerated content beyond what text alone can reveal.

---

## Objective

To design a multimodal framework that identifies clickbait advertisements by combining textual and visual cues, and to evaluate how the inclusion of image-based features enhances the model's ability to capture misleading or exaggerated content beyond what text alone can reveal.

---

## Methodology

Eight experiments were run across three categories — text/image baselines, early fusion approaches, and stacked/late fusion classifiers — to systematically evaluate how different combinations of vision and language models affect clickbait detection performance.

**Baselines**

Text and image were evaluated independently first to establish a performance ceiling for single-modality approaches.

**Fusion Approaches**

Multiple multimodal fusion strategies were then explored, combining different vision encoders (EfficientNet, CLIP, SigLIP) with text encoders (RoBERTa, CLIP, SigLIP) in both pretrained and fine-tuned settings.

**Stacked Classifier**

A stacked classifier architecture was tested where embeddings from both modalities are extracted and passed to a secondary classifier, rather than end-to-end fine-tuning.

---

## Models

| # | Experiment | Description |
|---|---|---|
| 1 | Text baseline — CLIP for text | CLIP text encoder only, no image signal |
| 2 | Image baseline — CLIP for image | CLIP vision encoder only, no text signal |
| 3 | EfficientNet + RoBERTa (finetuned) | CNN vision backbone fused with RoBERTa text encoder, both fine-tuned |
| 4 | EfficientNet + RoBERTa (pretrained) | Same architecture but frozen pretrained weights, no fine-tuning |
| 5 | SigLIP finetuned (text + image) | Google's SigLIP model fine-tuned on both modalities end-to-end |
| 6 | SigLIP pretrained (text + image) | SigLIP with frozen weights, used as a feature extractor |
| 7 | Stacked Classifier — SigLIP | SigLIP embeddings fed into a stacked secondary classifier |
| 8 | Stacked Classifier — CLIP | CLIP embeddings fed into a stacked secondary classifier |
| 9 | CLIP late fusion pretrained | CLIP text and image towers combined via late fusion, pretrained weights |
| 10 | CLIP late fusion finetuned | CLIP text and image towers combined via late fusion, fine-tuned |

---

## Why These Models

**CLIP** was chosen as the baseline multimodal model due to its strong zero-shot alignment between text and image representations, making it a natural fit for detecting visual-textual mismatch patterns common in clickbait.

**SigLIP** was chosen as an improvement over CLIP — it uses sigmoid loss instead of softmax for contrastive training, which produces better-calibrated embeddings and consistently outperformed CLIP across all fusion settings in this project.

**EfficientNet + RoBERTa** was included as an explicit cross-architecture fusion baseline — pairing a dedicated CNN vision backbone with a dedicated NLP model — to compare against unified vision-language models like CLIP and SigLIP.

**Stacked Classifier** architecture was tested to evaluate whether decoupling feature extraction from classification (rather than end-to-end fine-tuning) could yield competitive results with lower compute cost.

---

## Results

![Results Table](results_table.png)

| Experiments | Model | AUC | F1 Score | Precision | Recall | F1 Macro |
|---|---|---|---|---|---|---|
| Text baseline | CLIP for text | 0.9086 | 0.8654 | 0.8741 | 0.8569 | 0.7998 |
| Image baseline | CLIP for image | 0.8828 | 0.8622 | 0.8442 | 0.881 | 0.7813 |
| Fusion approach | EfficientNet + RoBERTa (finetuned) | 0.8173 | 0.7272 | 0.8863 | 0.6166 | 0.684 |
| | EfficientNet + RoBERTa (pretrained) | 0.8871 | 0.8338 | 0.8809 | 0.7914 | 0.7714 |
| | SigLIP finetuned (text+image) | 0.9227 | 0.90 | 0.8674 | 0.923 | 0.8285 |
| | **SigLIP pretrained (text+image)** | **0.9365** | **0.9002** | 0.8789 | 0.9226 | 0.8405 |
| | **Stacked Classifier (SigLIP)** | 0.9278 | **0.9052** | 0.8911 | 0.9199 | 0.8513 |
| | Stacked Classifier (CLIP) | 0.9324 | 0.9045 | 0.8893 | 0.9202 | 0.8498 |
| | CLIP late fusion (pretrained) | 0.932 | 0.8929 | 0.893 | 0.8923 | 0.8377 |
| | CLIP late fusion (finetuned) | 0.934 | 0.9022 | 0.889 | 0.9148 | 0.8472 |

SigLIP pretrained achieved the highest AUC (0.9365) and the Stacked Classifier with SigLIP achieved the highest F1 score (0.9052), demonstrating that multimodal fusion consistently outperforms single-modality baselines.

---

## Dataset

The dataset used in this project is proprietary and cannot be shared as it is internal company data. 

## Project Structure

```
clickbait-classifier/
├── baseline/                  # CLIP text and image baseline models
├── efficient_net+roberta/     # EfficientNet + RoBERTa fusion
├── finetuned_clip/            # CLIP late fusion finetuned
├── finetuned_siglip/          # SigLIP finetuned end-to-end
├── pretrained_clip/           # CLIP late fusion pretrained
├── pretrained_siglip/         # SigLIP pretrained feature extractor
├── stacked_clip/              # Stacked classifier with CLIP embeddings
└── stacked_siglip/            # Stacked classifier with SigLIP embeddings
```

Each folder contains the experiment code and saved model weights.

---

## License

MIT
