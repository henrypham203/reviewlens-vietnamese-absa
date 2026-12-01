# PhoBERT Two-Head Architecture for Vietnamese Aspect-Based Sentiment Analysis

## 1. Problem Formulation and Model Architecture

### 1.1. Task Definition and Label Space
The task is formulated as joint multi-label aspect detection and aspect-level sentiment polarity classification on the **UIT-ViSFD** Vietnamese smartphone review dataset. The target schema comprises:
* **10 Product Aspects ($\mathcal{A}$):** `SCREEN`, `CAMERA`, `FEATURES`, `BATTERY`, `PERFORMANCE`, `STORAGE`, `DESIGN`, `PRICE`, `GENERAL`, and `SER&ACC`.
* **3 Sentiment Polarities ($\mathcal{S}$):** `Positive`, `Negative`, and `Neutral` (forming $10 \times 3 = 30$ `{Aspect#Sentiment}` pairs).
* **Out-of-Scope Handling (`{OTHERS}`):** Reviews containing only `{OTHERS}` (non-product or off-topic comments) are mapped to an all-zero binary aspect target $\mathbf{y}_{\text{asp}} = \mathbf{0} \in \{0, 1\}^{10}$ and masked out (`-100`) in the sentiment target vector so that absent aspects do not contribute noise to sentiment optimization.

### 1.2. Text Preprocessing and Tokenization
1. **Vietnamese Word Segmentation:** Raw review text is pre-segmented using `pyvi.ViTokenizer.tokenize` to preserve multi-syllable Vietnamese lexical units (e.g., *"màn_hình"*, *"pin_trâu"*, *"nhân_viên"*) aligned with the pretraining vocabulary of PhoBERT.
2. **Subword Encoding:** Segmented sequences are tokenized with `AutoTokenizer.from_pretrained("vinai/phobert-base-v2")` using static batch padding and truncation at `max_length = 256`.

### 1.3. `PhoBERT_TwoHead_ABSA` Network Design
Given an input token sequence $\mathbf{x} = (x_1, \dots, x_L)$, the pretrained `vinai/phobert-base-v2` encoder produces contextualized hidden states $\mathbf{H} \in \mathbb{R}^{L \times 768}$. The first-token `[CLS]` representation $h_{\text{[CLS]}} = \mathbf{H}_{0, :} \in \mathbb{R}^{768}$ is passed through a `Dropout(0.1)` layer and fed into two parallel task-specific heads:

1. **Head 1 – Multi-Label Aspect Detection:**
   $$\hat{\mathbf{p}}_{\text{asp}} = \sigma\left(W_{\text{asp}} h_{\text{[CLS]}} + b_{\text{asp}}\right) \in [0, 1]^{10}$$
   Trained with positive-weighted binary cross-entropy (`BCEWithLogitsLoss(pos_weight=w_pos)`) to counteract severe class imbalance across aspects (e.g., `STORAGE` vs. `GENERAL`). Positive class weights are computed from the training split as $w_k = \min\left(\frac{N - N_k^+}{N_k^+},\, 10.0\right)$, capping at `10.0` to prevent gradient instability on ultra-sparse aspects.

2. **Head 2 – Masked 3-Class Sentiment Classification:**
   $$\mathbf{Z}_{\text{sent}} = \text{reshape}\left(W_{\text{sent}} h_{\text{[CLS]}} + b_{\text{sent}},\, (10, 3)\right) \in \mathbb{R}^{10 \times 3}$$
   Trained with `CrossEntropyLoss(ignore_index=-100)` conditioned strictly on ground-truth present aspects ($y_{\text{asp}, k} = 1$). The joint training objective is:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{aspect}} + \lambda_{\text{sent}} \mathcal{L}_{\text{sentiment}} \quad (\lambda_{\text{sent}} = 1.0)$$

---

## 2. Experimental Setup and Training Dynamics

### 2.1. Hyperparameter Configuration
Fine-tuning was conducted on an NVIDIA Tesla T4 GPU using mixed precision (`torch.amp.autocast`). Model checkpoint selection was governed by the composite validation criterion $\text{F1}_{\text{combined}} = 0.5 \cdot \text{F1}_{\text{aspect-macro}} + 0.5 \cdot \text{F1}_{\text{sent-macro}}$ on the `Dev` split, peaking at **Epoch 5** (`0.8273`). Following checkpoint selection, per-aspect decision thresholds $\tau_k \in [0.30, 0.80]$ (step size `0.05`) were calibrated exclusively on the `Dev` set to maximize per-aspect F1 prior to freezing all parameters for single-pass `Test` evaluation.

| Component | Hyperparameter | Value / Specification |
| :--- | :--- | :--- |
| **Encoder & Pooling** | Pretrained Backbone | `vinai/phobert-base-v2` ($d = 768$) |
| | Sequence Pooling | First-token `[CLS]` (`last_hidden_state[:, 0, :]`) |
| | Dropout Probability | `0.1` |
| **Input Pipeline** | Word Segmenter | `pyvi` (`ViTokenizer`) |
| | Max Sequence Length | `256` |
| | Batch Size | `16` |
| | Dataset Splits | Train: `7,786` \| Dev: `1,112` \| Test: `2,224` |
| **Optimization** | Optimizer | `AdamW` ($\text{lr} = 2 \times 10^{-5}$, $\text{weight\_decay} = 0.01$) |
| | Learning Rate Schedule | Linear decay with `warmup_ratio = 0.1` |
| | Training Epochs | `5` (Selected checkpoint: **Epoch 5**) |
| | Gradient Clipping & Precision | `max_grad_norm = 1.0`, FP16 Mixed Precision |
| | Random Seed | `42` |
| **Loss & Thresholding** | Aspect Positive Weighting | `BCEWithLogitsLoss` (`pos_weight_cap = 10.0`) |
| | Sentiment Loss Weight ($\lambda_{\text{sent}}$) | `1.0` (`ignore_index = -100`) |
| | Dev-Tuned Thresholds ($\tau_k$) | `SCREEN: 0.75`, `PRICE: 0.70`, `DESIGN: 0.65`, `CAMERA: 0.60`, `STORAGE: 0.60`, `FEATURES: 0.55`, `BATTERY: 0.55`, `PERFORMANCE: 0.55`, `GENERAL: 0.50`, `SER&ACC: 0.50` |

### 2.2. Training and Validation Progression

| Epoch | Train Loss | Dev Loss | Dev Aspect Macro-F1 ($\tau=0.5$) | Dev Aspect Micro-F1 ($\tau=0.5$) | Dev Masked Sent Macro-F1 | Dev Combined Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.4879 | 1.1387 | 0.6479 | 0.7351 | 0.7344 | 0.6911 |
| 2 | 1.0446 | 0.8986 | 0.8169 | 0.8505 | 0.7715 | 0.7942 |
| 3 | 0.8629 | 0.7958 | 0.8357 | 0.8727 | 0.7811 | 0.8084 |
| 4 | 0.7648 | 0.7454 | 0.8577 | 0.8823 | 0.7888 | 0.8233 |
| **5** | **0.7110** | **0.7253** | **0.8624** | **0.8887** | **0.7921** | **0.8273** |

Both training loss (`1.4879 -> 0.7110`) and validation loss (`1.1387 -> 0.7253`) decrease monotonically across all 5 epochs without divergence, indicating stable convergence without overfitting.

---

## 3. Empirical Evaluation on Dev and Test Splits

### 3.1. Summary Metrics Across Evaluation Levels

| Evaluation Metric | Dev Precision | Dev Recall | Dev F1 | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aspect Detection – Macro ($\tau = 0.50$)** | 0.8165 | 0.9164 | 0.8624 | 0.8299 | 0.9190 | 0.8707 |
| **Aspect Detection – Micro ($\tau = 0.50$)** | 0.8482 | 0.9334 | 0.8887 | 0.8535 | 0.9216 | 0.8863 |
| **Aspect Detection – Macro (Tuned $\tau_k$)** | 0.8650 | 0.8845 | **0.8741** | 0.8669 | 0.8877 | **0.8762** |
| **Aspect Detection – Micro (Tuned $\tau_k$)** | 0.8791 | 0.9119 | **0.8952** | 0.8786 | 0.8990 | **0.8887** |
| **Masked Sentiment – Macro (Gold Aspects)** | 0.8590 | 0.7676 | **0.7921** | 0.8744 | 0.7778 | **0.8028** |
| **Masked Sentiment – Micro (Gold Aspects)** | — | — | **0.8899** | — | — | **0.8938** |
| **End-to-End Pair `{Aspect#Sentiment}` (Micro-F1)** | 0.7910 | 0.8206 | **0.8055** | 0.7962 | 0.8146 | **0.8053** |
| **Joint 30-Pair `{Aspect#Sentiment}` (Macro-F1)** | 0.5771 | 0.5590 | **0.5483** | 0.6078 | 0.5787 | **0.5702** |

**Generalization Analysis:**
* **Threshold Calibration Impact:** Per-aspect thresholding increases Dev Aspect Macro-F1 by **+1.17%** (`86.24% -> 87.41%`) and Test Aspect Macro-F1 by **+0.55%** (`87.07% -> 87.62%`), trading a minor reduction in recall for a substantial gain in precision (`+4.85%` on Dev, `+3.70%` on Test).
* **Cross-Split Stability:** End-to-End Pair Micro-F1 remains virtually invariant between Dev (**80.55%**) and Test (**80.53%**), while Joint 30-Pair Macro-F1 improves from **54.83%** (Dev) to **57.02%** (Test), confirming strong out-of-sample generalization.

### 3.2. Per-Aspect Detection Performance on Dev and Test

| Aspect | Threshold ($\tau_k$) | Dev Support | Dev F1 | Test Support | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BATTERY** | 0.55 | 504 | 0.9628 | 1,014 | 0.9487 | 0.9665 | **0.9575** |
| **CAMERA** | 0.60 | 296 | 0.9505 | 588 | 0.9434 | 0.9643 | **0.9537** |
| **PRICE** | 0.70 | 252 | 0.9323 | 569 | 0.9201 | 0.9315 | **0.9258** |
| **FEATURES** | 0.55 | 381 | 0.8910 | 711 | 0.8859 | 0.8847 | **0.8853** |
| **DESIGN** | 0.65 | 187 | 0.9037 | 398 | 0.9053 | 0.8643 | **0.8843** |
| **SCREEN** | 0.75 | 121 | 0.8455 | 269 | 0.8906 | 0.8773 | **0.8839** |
| **PERFORMANCE** | 0.55 | 582 | 0.8728 | 1,172 | 0.9052 | 0.8473 | **0.8753** |
| **SER&ACC** | 0.50 | 290 | 0.8586 | 593 | 0.8270 | 0.8786 | **0.8520** |
| **GENERAL** | 0.50 | 689 | 0.8571 | 1,381 | 0.7864 | 0.8849 | **0.8327** |
| **STORAGE** | 0.60 | 14 | 0.6667 | 27 | 0.6562 | 0.7778 | **0.7119** |

---

## 4. Technical Limitations and Error Summary

Evaluation across all **2,224** test reviews yields **885** exact-match reviews (**39.79%**) and **2,081** pair-level errors (`FP_Aspect`: **835**, `FN_Aspect`: **679**, `Sentiment_Mismatch`: **567**), highlighting three architectural and data-level limitations:

1. **Majority-Polarity Bias in `Neutral` Pairs:** While `Positive` and `Negative` pairs achieve mean Test F1 scores of **84.48%** and **69.94%** respectively, `Neutral` pairs average **16.65%** (with 5 ultra-sparse pairs scoring `0.0000`), as the unweighted sentiment head collapses ambiguous or mild mentions into `Positive` or `Negative`.
2. **Global `[CLS]` Bottleneck in Multi-Aspect Sentences:** Relying on a single pooled `[CLS]` vector for all 10 aspects causes cross-aspect sentiment spillover in complex reviews containing $\ge 3$ aspects (**69.39%** of total errors) or contrastive conjunctions (*"nhưng"*, *"tuy"*, *"chỉ có"*).
3. **Orthographic Noise and Rare-Class Sparsity:** Frequent Vietnamese teencode/abbreviations (**92.41%** of error cases) degrade `ViTokenizer` word segmentation, while extreme scarcity in `STORAGE` ($n = 27$ in Test) limits fine-grained polarity discrimination (`STORAGE#Negative`: `F1 = 0.2857`; `STORAGE#Neutral`: `F1 = 0.0000`).