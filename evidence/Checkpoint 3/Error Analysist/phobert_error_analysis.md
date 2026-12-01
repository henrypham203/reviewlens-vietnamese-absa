# Error Analysis of PhoBERT Two-Head ABSA on the UIT-ViSFD Test Set

## 1. Error Overview and Macro Distribution

The `PhoBERT_TwoHead_ABSA` model (`vinai/phobert-base-v2`), locked with per-aspect decision thresholds calibrated on the development split, was evaluated on the hold-out `Test` split comprising **2,224 Vietnamese smartphone reviews** and **6,722 ground-truth `{Aspect#Sentiment}` pairs**:

* **Exact-Match Reviews (0 errors):** **885 / 2,224** reviews (**39.79%**)
* **Reviews with $\ge 1$ Error:** **1,339 / 2,224** reviews (**60.21%**)
* **Total Pair-Level Errors:** **2,081 errors**, categorized into three primary failure modes:
  1. **False Positive Aspect (`FP_Aspect` – Hallucinated Aspect):** **835 errors** (**40.13%**) — an aspect is predicted above threshold when absent from the ground-truth annotation.
  2. **False Negative Aspect (`FN_Aspect` – Missed Aspect):** **679 errors** (**32.63%**) — a ground-truth aspect receives a probability score below its decision threshold.
  3. **Polarity Misclassification (`Sentiment_Mismatch`):** **567 errors** (**27.25%**) — the aspect is correctly detected, but the predicted sentiment polarity diverges from the ground truth.

---

## 2. Error Breakdown by Aspect and Sentiment Polarity

### 2.1. Per-Aspect Error Distribution on the Test Set

| Aspect | Support | Threshold ($\tau_k$) | Aspect Precision | Aspect Recall | Aspect F1 | Total Pair Errors (`FP + FN + Sent`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BATTERY** | 1,014 | 0.55 | 0.9487 | 0.9665 | **0.9575** | 199 |
| **CAMERA** | 588 | 0.60 | 0.9434 | 0.9643 | **0.9537** | 124 |
| **PRICE** | 569 | 0.70 | 0.9201 | 0.9315 | **0.9258** | 163 |
| **FEATURES** | 711 | 0.55 | 0.8859 | 0.8847 | **0.8853** | 224 |
| **DESIGN** | 398 | 0.65 | 0.9053 | 0.8643 | **0.8843** | 120 |
| **SCREEN** | 269 | 0.75 | 0.8906 | 0.8773 | **0.8839** | 84 |
| **PERFORMANCE** | 1,172 | 0.55 | 0.9052 | 0.8473 | **0.8753** | 393 |
| **SER&ACC** | 593 | 0.50 | 0.8270 | 0.8786 | **0.8520** | 210 |
| **GENERAL** | 1,381 | 0.50 | 0.7864 | 0.8849 | **0.8327** | 542 |
| **STORAGE** | 27 | 0.60 | 0.6562 | 0.7778 | **0.7119** | 22 |

### 2.2. Sentiment Confusion Matrix Across 6,722 Ground-Truth Aspects

| Ground-Truth Sentiment | Predicted `Positive` | Predicted `Negative` | Predicted `Neutral` | Missed Aspect (`FN_Aspect`) |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** ($n = 3,695$) | **3,446** (93.26%) | 51 (1.38%) | 31 (0.84%) | 167 (4.52%) |
| **Negative** ($n = 2,210$) | 76 (3.44%) | **1,717** (77.69%) | 21 (0.95%) | 396 (17.92%) |
| **Neutral** ($n = 817$) | **227** (27.78%) | **161** (19.71%) | **313** (38.31%) | 116 (14.20%) |

---

## 3. Root-Cause Analysis of Key Error Patterns

### 3.1. Severe Bottleneck on the `Neutral` Polarity (`28.69%` of All Errors)
* **Observation:** Across the 30 `{Aspect#Sentiment}` pairs on the Test set, mean pair F1 is **84.48%** for `Positive` (10 pairs) and **69.94%** for `Negative` (10 pairs), but drops sharply to **16.65%** for `Neutral` (10 pairs). Excluding `PRICE#Neutral` (`support = 328`, `F1 = 0.8146`, where objective pricing expressions such as *"tầm giá"* or *"giá 4tr"* provide strong lexical cues), the remaining 9 aspects contain **489** `Neutral` instances in total, of which only **45** are correctly identified.
* **Zero-Recall Pairs:** Five pairs achieve `F1 = 0.0000` on the Test set: `FEATURES#Neutral` (0/52), `DESIGN#Neutral` (0/28), `SER&ACC#Neutral` (0/27), `SCREEN#Neutral` (0/17), and `STORAGE#Neutral` (0/3). In the sentiment head, unmasked `CrossEntropyLoss` without polarity-level class weighting biases predictions toward majority polarities (`Neutral -> Positive`: 227 cases; `Neutral -> Negative`: 161 cases, together accounting for **68.43%** of all sentiment mismatches).
* **Representative Example (`id=2`):**
  > *"Xấu đẹp gì ko biết nhưng rất ưng TGdđ phục vụ rất tuyệt vời, mua ở TGdđ mòn đít và sẽ mua dài dài ủng hộ TGDđ"*
  * **Gold:** `{DESIGN#Neutral};{SER&ACC#Positive}` | **Predicted:** `{DESIGN#Positive};{GENERAL#Positive};{SER&ACC#Positive}`
  * **Diagnosis:** The non-committal phrase *"Xấu đẹp gì ko biết"* expresses a neutral stance toward aesthetics (`DESIGN#Neutral`), but strong positive sentiment tokens (*"rất ưng"*, *"rất tuyệt vời"*) dominate the shared sequence representation and pull `DESIGN` toward `Positive`.

### 3.2. Sentiment Spillover in Multi-Aspect Reviews (`69.39%` of All Errors)
* **Observation:** Reviews containing $\ge 3$ ground-truth aspects account for **69.39%** of all pair-level errors. Because `PhoBERT_TwoHead_ABSA` projects a single global `[CLS]` embedding ($h_{\text{[CLS]}} \in \mathbb{R}^{768}$) into all 10 aspect logits and 30 sentiment logits simultaneously, dominant sentiment signals from adjacent clauses frequently bleed into secondary aspects.
* **Representative Example (`id=48`):**
  > *"Đt không xứng với giá tiền. Cam tệ, chụp bị vỡ... Pin tụt rất nhanh... Loa không hay và nhỏ. Được cái cảm biến vân tay và gương mặt khá nhạy..."*
  * **Gold:** `{FEATURES#Neutral}` (mixed evaluation of speaker quality vs. biometric sensors) | **Predicted:** `{FEATURES#Negative}` (`prob = 0.8496`)
  * **Diagnosis:** Surrounding negative clauses overwhelm the localized positive clause (*"cảm biến vân tay và gương mặt khá nhạy"*), causing Head 2 to assign `Negative` rather than aggregating opposing sub-aspects into `Neutral`.

### 3.3. Negation, Contrastive Conjunctions, and Polarity Reversal (`76.12%` of All Errors)
* **Observation:** Contrastive discourse markers (*"nhưng"*, *"tuy"*, *"được cái"*, *"chỉ có"*, *"tiếc là"*) and comparative constructions appear in **76.12%** of erroneous instances, contributing to **127** direct `Positive <-> Negative` polarity flips.
* **Representative Examples:**
  * **`id=34` (`Positive -> Negative`):** *"Mình mua 3 ngày về xài thấy rất tốt. Do công việc nên hầu như xài suốt ngày, 4g mình bật 24/24 nhưng pin xài chỉ 70% ( 6 giờ sáng đến 20 giờ) . Trong khi những dt khác mình xài phải sạt 2 lần..."* — The surface pattern *"nhưng pin xài chỉ 70%"* triggers a negative battery prior, failing to capture the positive contextual meaning (only 30% battery drain over 14 hours of continuous 4G usage).
  * **`id=41` (`Negative -> Positive`):** *"Pin 5000 nhưng dùng trong 1 ngày anh nhân viên cute cam chụp đẹp. Nhưng xem vd trên Youtube chỉ 720p là căng"* — The high-capacity token *"Pin 5000"* activates positive battery associations despite the user's complaint about single-day endurance.

### 3.4. Hallucinated Aspects (`FP_Aspect = 835`) and Underspecified Ground Truth
* **Observation:** False positive aspect detections represent the largest error category (**40.13%**), concentrated in `GENERAL#Positive` (287 cases), `PERFORMANCE#Positive` (138 cases), and `FEATURES#Negative` (109 cases). These errors stem from both overly broad lexical triggers (e.g., general praise words activating `GENERAL`) and implicit mentions that are semantically valid in text but unannotated in the gold standard:
  * **`id=0`:** *"Điện thoải ổn. Facelock cực nhanh, vân tay ôk , màn hình lớn, pin trâu ( liên quân , Zalo, YouTube ) một ngày mất khoảng 45 % )..."* — The model predicts `{BATTERY#Positive}` (`prob = 0.8649`) directly from *"pin trâu"*, although `BATTERY` is omitted in `gold_label`.
  * **`id=4`:** *"Nói chung máy đẹp với màn amoled, ổn trong tầm giá, hơi tiếc là thời lượng PIN k cao như quảng cáo"* — *"ổn trong tầm giá"* triggers `{PRICE#Neutral}` (`prob = 0.8172`) and `{GENERAL#Positive}`.

### 3.5. Data Sparsity in `STORAGE`, Informal Orthography, and `{OTHERS}` Noise
* **Rare Aspect Sparsity:** `STORAGE` has only **27** test instances (`F1 = 0.7119`), resulting in fragile boundary estimation for minority polarities (`STORAGE#Negative`: `support = 6`, `F1 = 0.2857`; `STORAGE#Neutral`: `support = 3`, `F1 = 0.0000`) and semantic overlap with `PERFORMANCE` (e.g., `id=30`: *"32gb bộ nhớ thật sự khó đủ với mình"* predicted as `STORAGE#Negative` while unannotated for `STORAGE`).
* **Informal Vietnamese & Word Segmentation:** Non-standard abbreviations and teencode (*"ko/k/kg/hok"*, *"đc/dc"*, *"sài"*, *"lác"*) occur in **92.41%** of error cases, degrading `ViTokenizer` compound-word segmentation prior to subword encoding.
* **Out-of-Scope `{OTHERS}` Comments:** **493** pair errors occur in reviews containing the `{OTHERS}` tag (off-topic or non-product remarks such as `id=1` and `id=3`), where incidental keywords occasionally push Head 1 probabilities past threshold.

---

## 4. Technical Directions for Mitigation

1. **Aspect-Specific Representation Pooling:** Replace the single shared `[CLS]` bottleneck with aspect-conditioned attention (10 learnable aspect queries attending over token-level hidden states $\mathbf{H} \in \mathbb{R}^{L \times 768}$) to isolate clause-level sentiment in multi-aspect reviews.
2. **Polarity-Balanced Loss & Targeted Data Augmentation:** Introduce inverse-frequency class weights or Focal Loss in Head 2 (`Sentiment`) to penalize `Neutral -> Positive/Negative` collapses, paired with targeted training samples for `Neutral` polarities and `STORAGE`.
3. **Domain-Specific Orthographic Normalization:** Apply a lightweight Vietnamese e-commerce normalization layer (*"ko/k/kg/hok" $\rightarrow$ "không"*, *"đc/dc" $\rightarrow$ "được"*, *"sài" $\rightarrow$ "xài"*, *"lác" $\rightarrow$ "lag"*) prior to `ViTokenizer` segmentation.