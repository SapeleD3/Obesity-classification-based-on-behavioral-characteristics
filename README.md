# 🏥 Obesity Classification Based on Behavioral Characteristics

Multi-class classification of obesity levels using **K-Nearest Neighbors (KNN)** and a **Feedforward Neural Network**, trained on lifestyle and eating habit data from individuals in Colombia, Mexico, and Peru. The Neural Network achieved **93.6% accuracy** (396/423 correct), a 9% improvement over KNN's 86.0%, demonstrating that the relationship between behavior and weight status is too complex for simple distance-based methods.

> **TL;DR** — Can everyday habits predict obesity? Yes. A 2-layer neural network correctly classifies 7 obesity categories from 16 behavioral features with 93.6% accuracy. KNN works as a strong baseline (86%) but struggles with boundary classes like Normal Weight. The hardest class to predict across both models is Normal Weight — it sits between underweight and overweight with no distinct behavioral signature.

---

## 📂 Repo Structure

```
├── dataset/
│   └── ObesityDataSet_raw_and_data_sinthetic.csv   # 2,111 observations × 17 features (UCI)
├── assets/                                          # README images
├── classification.ipynb                             # Full Python implementation
└── README.md
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Source** | [UCI — Estimation of Obesity Levels](https://doi.org/10.24432/C5H31Z) |
| **Authors** | Palechor & De la Hoz Manotas (2019) |
| **Rows** | 2,111 observations |
| **Columns** | 17 features (8 numeric, 9 categorical) |
| **Missing Values** | None |
| **Real vs Synthetic** | 23% real (485 obs from web survey) · 77% SMOTE-generated |
| **Countries** | Colombia, Mexico, Peru |

### Target Variable: `NObeyesdad` — 7 Obesity Categories

| Class | Label | Description |
|-------|-------|-------------|
| 0 | Insufficient Weight | Underweight |
| 1 | Normal Weight | Healthy range |
| 2 | Overweight Level I | Mildly overweight |
| 3 | Overweight Level II | Moderately overweight |
| 4 | Obesity Type I | Obese |
| 5 | Obesity Type II | Severely obese |
| 6 | Obesity Type III | Extreme obesity |

### Independent Variables

| Feature | Type | Description |
|---------|------|-------------|
| `Gender` | Categorical | Self-identified gender |
| `Age` | Numerical | Age of individual |
| `Height` | Numerical | Standing height (meters) |
| `Weight` | Numerical | Body weight (kg) |
| `family_history_with_overweight` | Categorical | Family history of being overweight |
| `FAVC` | Categorical | Frequent high-calorie food consumption |
| `FCVC` | Numerical | Vegetable consumption frequency |
| `NCP` | Numerical | Meals per day |
| `CAEC` | Categorical | Eating between meals pattern |
| `SMOKE` | Categorical | Current smoker |
| `CH2O` | Numerical | Daily water intake (liters) |
| `SCC` | Categorical | Calorie monitoring |
| `FAF` | Numerical | Physical activity frequency |
| `TUE` | Numerical | Daily technology usage (hours) |
| `CALC` | Categorical | Alcohol consumption frequency |
| `MTRANS` | Categorical | Primary transportation mode |

![Original survey questions](assets/01-survey-questions.png)

### Data Imbalance & SMOTE

The original 485 real-world observations had a **massive class imbalance and right skew**. The dataset authors applied SMOTE (Synthetic Minority Over-sampling Technique) using Weka to generate synthetic samples, bringing the total to 2,111 balanced observations.

> **Why does this matter?** Training on imbalanced data would cause the model to overfit to the majority class. SMOTE generates synthetic samples via interpolation of real data points rather than creating entirely artificial patterns, preserving the underlying behavioral relationships.

![Class imbalance before SMOTE](assets/02-class-imbalance-before.png)

![Class balance after SMOTE](assets/03-class-balance-after-smote.png)

---

## 🔧 Setup & Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow keras
```

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
```

---

## 🔍 Exploratory Data Analysis (EDA)

### Dataset Overview

No missing values across all 2,111 observations — no imputation needed. The dataset contains 8 numeric features and 9 categorical features.

![Dataset shape](assets/04-dataset-shape.png)

![Dataset info](assets/05-dataset-info.png)

### Numerical Feature Distributions

![Descriptive statistics](assets/06-descriptive-stats.png)

#### Age — Right-Skewed, Young Adult Concentrated

Mean age of 24.3 years with a standard deviation of 6.35. The dataset is heavily concentrated around young adults (~23), with a visible right skew.

> **Why this matters:** The model's predictions are most reliable for young adults (20–30). Generalization to older populations should be treated with caution.

![Age distribution](assets/07-age-distribution.png)

#### Height — Normally Distributed ✅

Mean of 1.70m, std of 0.09m, ranging from 1.45m to 1.98m. This follows general population height patterns and requires no transformation.

![Height distribution](assets/08-height-distribution.png)

#### Weight — Normally Distributed ✅

Mean of 86.6kg, std of 26.2kg, ranging from 39kg to 173kg. Normal distribution — no transformation needed.

![Weight distribution](assets/09-weight-distribution.png)

#### Behavioral Features Summary

| Feature | Mean | Interpretation |
|---------|------|---------------|
| `FCVC` | 2.42 | Most participants eat vegetables 2–3 times daily |
| `NCP` | 2.69 | Most people eat 2–3 meals per day |
| `CH2O` | 2.01 | ~2 liters of water daily |
| `FAF` | 1.01 | Low to moderate physical activity |
| `TUE` | 0.66 | Moderate daily technology usage |

### Target Variable — Excellent Class Balance

Post-SMOTE, all 7 obesity classes are well-balanced with ~300 observations each. This eliminates class imbalance as a concern for model training.

![Target variable histogram](assets/10-target-variable-histogram.png)

![Target variable counts](assets/11-target-variable-counts.png)

### Categorical Feature Analysis

![Categorical features breakdown](assets/12-categorical-features.png)

**Key observations and why they matter for modeling:**

| Feature | Finding | Implication |
|---------|---------|-------------|
| **Gender** | 50.6% Male, 49.4% Female | Near-perfect balance — no gender bias risk in predictions |
| **Family History** | 81.8% Yes | Strong genetic/environmental factor dominates the dataset; model may over-rely on this feature |
| **FAVC (High-Cal Food)** | 88.4% Yes | Over 80% have poor dietary habits — limited discriminative power between classes |
| **SMOKE** | 97.9% No | Almost no smokers — this feature contributes very little signal |
| **SCC (Calorie Monitoring)** | 95.5% No | Very few track calories — low dietary awareness across the board |
| **MTRANS** | 74.8% Public Transit | Small minority walk/bike — most use passive transportation |

> **Why these distributions matter:** Features with extreme class imbalance (SMOKE at 97.9% No, SCC at 95.5% No) provide minimal discriminative signal. They're retained for completeness, but the model's predictions are primarily driven by the more balanced features like Weight, Age, family history, and eating habits.

---

## 🛠️ Data Preprocessing

### Train-Test Split

80/20 split — 1,688 training samples, 423 test samples.

![Train-test split](assets/13-train-test-split.png)

### Feature Encoding

Different encoding strategies were applied based on the nature of each categorical variable:

| Strategy | Features | Rationale |
|----------|----------|-----------|
| **One-Hot Encoding** | `Gender`, `MTRANS` | No ordinal relationship exists — one-hot prevents the model from inferring false ordering |
| **Ordinal Encoding** | `CALC`, `SCC`, `SMOKE`, `FAVC`, `family_history`, `CAEC` | These have natural ordering (e.g., alcohol: Never → Always) or are binary |
| **Ordinal Encoding** | `NObeyesdad` (target) | 7 ordered obesity classes |

![One-hot and ordinal encoding](assets/14-encoding.png)

![Target variable encoding](assets/15-target-encoding.png)

### Feature Scaling

`StandardScaler` applied to all 8 numerical features (mean=0, std=1). This is **critical for KNN** because it classifies based on distance — unscaled features with larger ranges would dominate neighbor calculations. It also helps neural network training converge faster.

![Feature scaling](assets/16-feature-scaling.png)

### Final Feature Vector (19 dimensions)

| Group | Count | Features |
|-------|-------|----------|
| One-hot encoded | 5 | 1 from Gender + 4 from MTRANS |
| Ordinal encoded | 6 | CALC, SCC, SMOKE, FAVC, family_history, CAEC |
| Scaled numerical | 8 | Age, Height, Weight, FCVC, NCP, CH2O, FAF, TUE |
| **Total** | **19** | |

---

## 🤖 Implementation

### Why These Algorithms?

| Algorithm | Strengths | Weaknesses | Why Selected |
|-----------|-----------|------------|-------------|
| **KNN** | Simple, non-parametric, adapts to local patterns | Sensitive to scaling (handled), depends on K | Ideal for mid-sized datasets (2,111 obs); local pattern recognition suits multi-class obesity data where different feature combos matter per class |
| **Neural Network** | Captures complex non-linear relationships, fast inference after training | Requires more data, harder to interpret | Cross-validates KNN; can learn the intricate behavioral-to-obesity mappings that distance-based methods miss |

### Model 1: K-Nearest Neighbors

#### Finding Optimal K

KNN was tested with K values from 1 to 31 using Euclidean distance. Both K=2 and K=3 achieved the highest accuracy at **86.05%**, with performance degrading as K increased (72% at K=30).

> **Why K degrades with higher values:** As K increases, the neighborhood becomes too large and includes samples from other classes, blurring the decision boundaries. For this dataset with 7 closely-related classes, a small neighborhood preserves the local patterns that distinguish adjacent obesity levels.

![Finding optimal K](assets/17-knn-optimal-k.png)

**Final KNN configuration:** `n_neighbors=2`, `metric='minkowski'`, `p=2` (Euclidean distance)

> KNN is a **lazy learner** — it stores the training data during "training" and only computes distances at prediction time, calculating distance to all 1,688 training samples to find the 2 nearest neighbors.

![KNN training](assets/18-knn-training.png)

### Model 2: Feedforward Neural Network

A 3-layer feedforward neural network with progressive dimensionality reduction:

| Layer | Neurons | Activation | Purpose |
|-------|---------|------------|---------|
| **Input** | 19 | — | One per preprocessed feature |
| **Hidden 1** | 16 | ReLU | Sufficient capacity for complex patterns without overfitting |
| **Hidden 2** | 8 | ReLU | Progressive abstraction — forces network to learn compressed representations |
| **Output** | 7 | Softmax | One probability per obesity class |

**Optimizer:** Adam · **Loss:** Sparse Categorical Cross-Entropy · **Metric:** Accuracy

![Neural network architecture](assets/19-nn-architecture.png)

![Model summary — 467 total parameters](assets/20-nn-model-summary.png)

---

## 📈 Results & Analysis

### KNN — 86.0% Accuracy (364/423 correct)

![KNN classification report](assets/21-knn-results.png)

![KNN confusion matrix](assets/22-knn-confusion-matrix.png)

#### Per-Class Breakdown

| Class | P | R | F1 | Analysis |
|-------|---|---|-----|----------|
| **Obesity Type I** | 1.00 | 1.00 | **1.00** | Perfect — 69/69 correct. Highly distinctive feature combinations clearly separate this class |
| **Overweight Level II** | 0.96 | 0.98 | **0.97** | 52/53 correct. Only 1 misclassified as Overweight Level I |
| **Overweight Level I** | 0.84 | 0.96 | **0.90** | High recall (64/67) but lower precision — this moderate category shares features with both normal and overweight |
| **Insufficient Weight** | 0.75 | 0.95 | **0.84** | Nearly all underweight found, but 20 false positives from Normal Weight — unclear boundary |
| **Obesity Type III** | 0.93 | 0.75 | **0.83** | High precision but misses 25% of extreme obesity — misclassifies them into adjacent obesity types |
| **Obesity Type II** | 0.80 | 0.77 | **0.79** | Most confusion with adjacent Types I and III — the "middle obesity" problem |
| **Normal Weight** 🔴 | 0.76 | 0.56 | **0.65** | **Weakest class** — only 32/57 correct. 25 scattered elsewhere (17 as Insufficient Weight) |

> **Why Normal Weight fails:** Normal weight sits between underweight and overweight in the feature space, creating boundary ambiguity. People with normal weight have the most diverse eating habits and activity levels — there's no single behavioral pattern that defines "normal."

### Neural Network — 93.6% Accuracy (396/423 correct) ⭐

![NN classification report](assets/23-nn-results.png)

![NN confusion matrix](assets/24-nn-confusion-matrix.png)

#### Per-Class Breakdown

| Class | P | R | F1 | vs KNN |
|-------|---|---|-----|--------|
| **Overweight Level II** | 1.00 | 1.00 | **1.00** | Improved from 0.97 to perfect |
| **Obesity Type I** | 1.00 | 1.00 | **1.00** | Matched KNN's perfect score |
| **Overweight Level I** | 0.98 | 0.97 | **0.98** | +0.08 F1 improvement |
| **Obesity Type III** | 0.93 | 0.95 | **0.94** | +0.11 F1 — recall jumped from 0.75 → 0.95 |
| **Obesity Type II** | 0.85 | 0.95 | **0.94** | +0.15 F1 — biggest improvement |
| **Insufficient Weight** | 0.87 | 0.95 | **0.91** | +0.07 F1 — precision up 0.75 → 0.87 |
| **Normal Weight** | 0.91 | 0.72 | **0.80** | +0.15 F1 — still weakest, but 41/57 vs KNN's 32/57 |

> **Why the Neural Network wins:** The 9% accuracy jump (32 additional correct predictions) is not due to chance — it reflects the NN's ability to learn **non-linear decision boundaries** between adjacent obesity classes. KNN draws circular neighborhoods in feature space; the NN can draw arbitrary curved boundaries that better separate overlapping classes like Obesity Types I/II/III.

---

## ⚖️ Model Comparison

| Metric | KNN (K=2) | Neural Network | Δ |
|--------|-----------|----------------|---|
| **Accuracy** | 86.0% | **93.6%** | **+7.6%** |
| Correct / Total | 364 / 423 | **396 / 423** | +32 samples |
| Perfect Classes | 1 (Obesity I) | **2** (Obesity I, Overweight II) | +1 |
| Weakest Class F1 | 0.65 (Normal) | **0.80** (Normal) | +0.15 |
| Training Speed | Instant (lazy) | Slower (backprop) | — |
| Inference Speed | Slow (distance calc) | **Fast** (forward pass) | — |
| Interpretability | **High** (neighbors) | Low (weights) | — |

---

## 💡 Suggestions & Business Applications

### Healthcare Decision Support

Deploy the neural network as a screening tool that flags patients based on behavioral characteristics rather than just BMI:

**Example:** A 25-year-old with normal BMI but family history of obesity + frequent high-calorie food + no physical activity → model predicts progression toward Overweight Level I → triggers:
- Preventive lifestyle counseling
- Nutrition education enrollment
- Exercise prescription

> **Why this matters:** Early intervention before significant weight gain is more effective and less costly than treating established obesity.

### Personalized Health Interventions

Use feature importance to tailor interventions:

| Risk Profile | Intervention |
|-------------|-------------|
| High-calorie food + low vegetable intake | Intensive dietary counseling |
| Low physical activity + passive transport | Targeted exercise programs + active transport encouragement |
| Family history of overweight | Aggressive preventive strategies + closer monitoring |

### Model Deployment Recommendation

- **Use the Neural Network** for production screening (93.6% accuracy)
- **Use KNN** as an explainability layer — when the NN flags someone, use KNN's nearest neighbors to show *which similar individuals* informed the prediction

---

## ⚠️ Limitations

| Limitation | Impact |
|-----------|--------|
| **77% synthetic data** | SMOTE-generated samples may not fully represent real-world behavioral diversity — ecological validity concern |
| **Young adult bias** | Mean age 24.3 — model may not generalize well to older populations |
| **Geographic scope** | Colombia, Mexico, Peru only — cultural dietary differences limit global applicability |
| **Normal Weight ambiguity** | Still the weakest class at 0.80 F1 — the boundary between healthy and unhealthy is inherently fuzzy in behavioral data |
| **No temporal dimension** | Cross-sectional data captures a snapshot, not behavioral trajectories over time |
| **Feature dominance** | 88% have FAVC=Yes, 98% SMOKE=No — these features provide minimal discriminative signal |

---

## 🏃 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/SapeleD3/Obesity-classification-based-on-behavioral-characteristics.git
cd Obesity-classification-based-on-behavioral-characteristics

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow

# 3. Run the notebook
jupyter notebook classification.ipynb
```

---

## 📚 References

- Palechor, F. M., & De la Hoz Manotas, A. (2019). Dataset for estimation of obesity levels based on eating habits and physical condition. *Data in Brief*, 25, 104344. [https://doi.org/10.1016/j.dib.2019.104344](https://doi.org/10.1016/j.dib.2019.104344)
- Estimation of Obesity Levels Based On Eating Habits and Physical Condition [Dataset]. (2019). [UCI Machine Learning Repository](https://doi.org/10.24432/C5H31Z).
- World Health Organization. (2025). [Obesity and overweight fact sheet](https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight).
