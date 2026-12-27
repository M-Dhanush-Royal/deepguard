# DeepGuard — Final Advanced Deepfake Model Freeze Report

**Project:** Real-Time Deepfake Detection for Secure Video Communication  
**Document:** Step 3 — Final Research Model Freeze  
**Model Name:** `DeepGuard_Advanced_Attention_Spatial`  
**Status:** **FROZEN — RESEARCH BENCHMARK COMPLETED**  
**Timestamp:** `2026-09-05T15:26:00+05:30`  

---

## 1. Executive Summary & Selection Justification

The **DeepGuard Advanced Attention Spatial Model** has been selected as the official primary deepfake detection model following rigorous validation (Step M2) and independent test evaluation (Step M3) on untouched datasets.

### Primary Selection Drivers:
1. **Dramatic Discrimination Improvement:** ROC-AUC increased from $0.894360 \rightarrow \mathbf{0.982136}$ ($+9.81\%$), and PR-AUC increased from $0.902084 \rightarrow \mathbf{0.982962}$ ($+8.97\%$) on the independent test set.
2. **Substantial Reduction in Undetected Deepfakes:** Specificity on unseen manipulated faces jumped from $47.46\% \rightarrow \mathbf{71.19\%}$ ($+23.73\%$), reducing missed deepfakes from 93 to 51 (a **$45.16\%$ reduction in critical security errors**).
3. **Flawless Human Face Preservation:** Maintained **$100.00\%$ Recall** across all $179$ pristine test frames ($0$ false alarms).
4. **Resolution of Single-Source Collapse:** On source `253_183`, accuracy reached **$100.00\%$** (up from $83.17\%$). On the historically failing manipulation `183_253` (where baseline was $0.0\%$), detection accuracy improved to **$32.89\%$**, reducing mean source variance from $41.45\% \rightarrow 29.06\%$.
5. **Real-Time Efficiency:** Single-frame CPU inference latency measured at **$20.78\text{ ms/frame}$**, fully satisfying live video communication constraints ($>30\text{ FPS}$ throughput capability).

---

## 2. Frozen Model Identifiers & Integrity

| Property | Value |
| :--- | :--- |
| **Model Filename** | `advanced_attention_best.keras` |
| **Absolute Path** | `d:/royal/my projects/realtimedeepfake/models/saved/advanced/advanced_attention_best.keras` |
| **SHA-256 Checksum** | `686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79` |
| **Model Format** | Native Keras 3 (`.keras`) archive |
| **Input Dimensions** | $224 \times 224 \times 3$ RGB (Pixel values in $[0.0, 255.0]$) |
| **Output Interpretation** | Scalar float representing $\mathcal{P}(\text{Real}) \in [0.0, 1.0]$. $\mathcal{P}(\text{Fake}) = 1.0 - \mathcal{P}(\text{Real})$. |
| **Frozen Operating Threshold** | **$\tau = 0.080$** (Classified as REAL if $\mathcal{P}(\text{Real}) \ge 0.080$, FAKE otherwise) |
| **Total Parameter Count** | $4,971,986$ (Trainable in Stage 1: $921,775$, Trainable in Stage 2: $1,475,763$) |
| **Disk Storage Footprint** | $46.07\text{ MB}$ |

---

## 3. Step M2 Validation Evidence

During Step M2, the model was evaluated exclusively on the unseen validation partition (`dataset/split_v2/validation`, $N=500$):

- **Validation ROC-AUC:** $0.795568$ (vs. Baseline: $0.715088$, $+8.05\%$)
- **Validation PR-AUC:** $0.830834$ (vs. Baseline: $0.765332$, $+6.55\%$)
- **Validation Threshold Selection:** Sweep across candidate thresholds ($0.005$ to $0.50$) revealed peak balanced accuracy ($72.60\%$) and optimal fake specificity ($94.00\%$) at **$\tau = 0.080$**.
- **Empirical Robustness:** The model demonstrated high resistance to JPEG compression at $Q=60$ ($\text{ROC-AUC} = 0.791040$) and sensor noise injection ($\text{ROC-AUC} = 0.906480$).

---

## 4. Step M3 Independent Test Evidence

Evaluated on the frozen, untouched test partition (`dataset/split_v2/test`, $N=356$, $179$ Real, $177$ Fake) without threshold re-tuning:

### Performance Matrix
| Metric | Baseline ($\tau=0.034$) | Advanced Model ($\tau=0.080$) | Absolute Difference |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | 0.894360 | **0.982136** | **+0.087776** |
| **PR-AUC** | 0.902084 | **0.982962** | **+0.080878** |
| **Accuracy** | 73.88% | **85.67%** | **+11.79%** |
| **Balanced Accuracy** | 73.73% | **85.59%** | **+11.86%** |
| **Specificity** | 47.46% | **71.19%** | **+23.73%** |
| **Recall (Real)** | 100.00% | **100.00%** | 0.00% |
| **Precision** | 65.81% | **77.83%** | **+12.02%** |
| **F1-Score** | 0.793792 | **0.875306** | **+0.081514** |
| **Missed Deepfakes (FP)** | 93 frames | **51 frames** | **-42 frames (-45.16%)** |
| **False Alarms (FN)** | 0 frames | **0 frames** | 0 frames |

### Independent Source-Wise Test Accuracy
- **Subject 183 (Real, N=78):** $100.00\%$
- **Subject 253 (Real, N=101):** $100.00\%$
- **Manipulation 253_183 (Fake, N=101):** $100.00\%$ (All 101 fake frames detected)
- **Manipulation 183_253 (Fake, N=76):** $32.89\%$ (25 detected, 51 missed)
- **Mean Source Accuracy:** $83.22\%$ (vs. Baseline: $70.79\%$)
- **Source Accuracy Standard Deviation:** $29.06\%$ (vs. Baseline: $41.45\%$)

---

## 5. Known Limitations & Forensic Caveats

1. **Specific Sequence Artifact Retention (`183_253`):**  
   The remaining 51 false-positive errors on the test set occur exclusively in the `183_253` sequence. For this sequence, the blending boundary matches the target body's lighting closely, causing predicted real probabilities ($0.0805 - 0.2813$) to exceed the $0.080$ threshold.
2. **Boundary of Generalization:**  
   The model does NOT possess universal detection across all possible generative models (e.g., diffusion models or unconstrained 3D head avatars). Its validation is specific to FaceForensics++ deepfake manipulations.
3. **Sequence Result vs. Overall Accuracy:**  
   While sequence `253_183` achieved $100.00\%$ frame accuracy, this is a sequence-level result and must not be conflated with the overall model test accuracy ($85.67\%$).

---

## 6. Baseline Verification Check

The pre-existing production baseline remains completely intact and unmodified:
- **Path:** `models/saved/deepfake_efficientnetb0_phase8c_source_generalized_fixed_best.keras`
- **SHA-256:** `B790CB138B9217B0BDC2FAFD613D86333DA0F0A2F7CE59F985E4A34DEFCE7BF6` *(Verified)*

---

## 7. Freeze Declaration

As of this report:
- Model weights, graph definitions, and operating threshold ($\tau = 0.080$) are strictly **FROZEN**.
- No additional training or weight tuning will be executed.
- The production application code (`config.py`, `models/detector.py`, routes, APIs, WebRTC, and UI) remains decoupled and unchanged until formal integration authorization.
