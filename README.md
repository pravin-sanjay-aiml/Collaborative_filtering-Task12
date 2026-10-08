#  Machine Learning Task 12 — Collaborative Filtering & Matrix Factorization

An end-to-end implementation of collaborative filtering and latent factor models on the **MovieLens** dataset. 

This project explores the shift from content-based filtering (item-attribute matching) to leveraging the collective behavior of users. It covers classical memory-based methods (User-based and Item-based CF) and scales to production-grade model-based techniques: Matrix Factorization via Stochastic Gradient Descent (SGD), Weighted Alternating Least Squares (WALS), implicit feedback modeling (Hu–Koren–Volinsky ALS), and Bayesian Personalized Ranking (BPR).

---

##  Dataset Summary & Preprocessing
* **Users:** 600
* **Items:** 1,500 movies
* **Ratings:** 42,444 ratings (0.5–5.0 star scale)
* **Matrix Density:** 4.72%
* **Data Partitioning:** A single global 80/20 train/test split (33,955 train / 8,489 test interactions) across all phases to ensure reproducible comparisons.
* **Global Mean Baseline RMSE:** 0.8367

---

##  Project Map & Phases

* **Phase 0 — Setup & Dataset:** Contiguous ID mapping (`u`, `i`), environment fallbacks, and global train/test partition.
* **Phase 1 — Collaborative Filtering & Embedding Intuition:** 1D and 2D latent taste geometric dot-product affinities, learning representations automatically.
* **Phase 2 — Memory-Based CF (User-Based):** Pearson correlation over co-rated items, mean-centered deviation prediction, and O(m²) scaling limits.
* **Phase 3 — Memory-Based CF (Item-Based):** Adjusted cosine similarity removing user rating scale variance; stability advantages over user-based CF.
* **Phase 4 — Matrix Factorization Fundamentals:** Unconstrained low-rank approximations, failure modes of naive SVD on sparse missing data, and observed-only objectives.
* **Phase 5 — Weighted Matrix Factorization (SGD vs. WALS):** Benchmarking optimization trajectories on the observed-unobserved objective and training a FunkSVD model.
* **Phase 6 — Implicit Feedback & Alternating Least Squares (ALS):** Converting explicit ratings into binary preferences with confidence weighting ($c_{ui} = 1 + \alpha r_{ui}$).
* **Phase 7 — Bayesian Personalized Ranking (BPR):** Pairwise ranking optimization ($i \succ j$) with sigmoid log-loss and negative sampling.
* **Phase 8 — Strengths, Weaknesses & Scaling Breakdown:** Evaluating cold-start limits, side-feature limits, and embedding norm popularity bias.

---

##  Core Algorithms & Formulations

### 1. User-Based Collaborative Filtering (Phase 2)
Predicts rating $r_{u,i}$ by computing Pearson correlations over co-rated subsets and normalizing by individual user mean ratings $\bar{r}$:
$$\text{sim}(u, v) = \frac{\sum_{k \in I_u \cap I_v} (r_{uk} - \bar{r}_u)(r_{vk} - \bar{r}_v)}{\sqrt{\sum_{k} (r_{uk} - \bar{r}_u)^2} \sqrt{\sum_{k} (r_{vk} - \bar{r}_v)^2}}$$
$$\hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in N_i(u)} \text{sim}(u, v) \cdot (r_{vi} - \bar{r}_v)}{\sum_{v \in N_i(u)} \vert{}\text{sim}(u, v)\vert{}}$$

### 2. Item-Based Collaborative Filtering (Phase 3)
Measures similarity between item vectors across common users using **Adjusted Cosine Similarity** to isolate user-specific rating scale differences:
$$\text{sim}(i, j) = \frac{\sum_{u \in U_i \cap U_j} (r_{ui} - \bar{r}_u)(r_{uj} - \bar{r}_u)}{\sqrt{\sum_{u} (r_{ui} - \bar{r}_u)^2} \sqrt{\sum_{u} (r_{uj} - \bar{r}_u)^2}}$$
$$\hat{r}_{ui} = \frac{\sum_{j \in N_u(i)} \text{sim}(i, j) \cdot r_{uj}}{\sum_{j \in N_u(i)} \vert{}\text{sim}(i, j)\vert{}}$$

### 3. Weighted Matrix Factorization & Solvers (Phase 4–5)
Decomposes feedback matrix $A$ into low-rank representations $U \in \mathbb{R}^{m \times d}$ and $V \in \mathbb{R}^{n \times d}$. To avoid the collapse caused by treating all unobserved entries as negative zero feedback, unobserved pairs are weighted by $w_0$:
$$\min_{U, V} \sum_{(u,i) \in \text{obs}} (A_{ui} - \langle U_u, V_i \rangle)^2 + w_0 \sum_{(u,i) \notin \text{obs}} (0 - \langle U_u, V_i \rangle)^2 + \lambda (\Vert{}U\Vert{}_F^2 + \Vert{}V\Vert{}_F^2)$$
* **SGD (FunkSVD):** Flexible stochastic gradient updates modeling explicit ratings via $\hat{r}_{ui} = \mu + b_u + b_i + \langle p_u, q_i \rangle$.
* **WALS:** Exact analytical ridge-regression solves alternating between row updates; utilizes the $V^T V$ trick to account for unobserved pairs without materializing full dense zero-matrices.

### 4. Implicit Feedback via Hu–Koren–Volinsky ALS (Phase 6)
Transforms interactions into binary preferences $p_{ui} \in \{0, 1\}$ modulated by interaction confidence $c_{ui} = 1 + \alpha r_{ui}$:
$$\min_{U, V} \sum_{u, i} c_{ui} (p_{ui} - \langle U_u, V_i \rangle)^2 + \lambda (\Vert{}U\Vert{}_F^2 + \Vert{}V\Vert{}_F^2)$$

### 5. Bayesian Personalized Ranking (Phase 7)
Replaces pointwise regression with pairwise preference optimization over triples $(u, i, j)$ where item $i$ is observed and $j$ is unobserved:
$$\mathcal{L}_{\text{BPR}} = - \sum_{(u, i, j)} \ln \sigma(\hat{x}_{ui} - \hat{x}_{uj}) + \lambda_\Theta \Vert{}\Theta\Vert{}^2$$
Directly optimizes item ranking margins rather than score calibration.

---

##  Empirical Benchmarks

### 1. Rating Prediction Error (Held-out Test Split)
Evaluated on explicit ratings against the global mean baseline:

| Architecture / Estimator | Configuration | Test RMSE | Description |
| :--- | :---: | :---: | :--- |
| **Global Mean Baseline** | — | **0.8367** | Naive global central tendency baseline |
| **User-Based CF** | $k=20$, Pearson | **0.6252** | User mean-centered; evaluated on dense subset |
| **Item-Based CF** | $k=20$, Adj. Cosine | **0.6103** | Evaluated on dense subset; high operational stability |
| **FunkSVD (Biased SGD MF)** | $d=20, \text{lr}=0.01, \lambda=0.05$ | **0.6079** | Full dataset; user/item biases + latent factor dot products |

### 2. Implicit Top-$N$ Ranking Performance
Evaluated on positive holdout interactions ($r_{ui} \ge 4.0$):

| Ranking Strategy | Recall@10 | Key Characteristics |
| :--- | :---: | :--- |
| **Popularity Baseline** | 0.1204 | Non-personalized frequency sorting |
| **Implicit ALS** | **0.2600** | Pointwise confidence weighting; calibrated toward dense evidence |
| **BPR-MF** | **0.2400** | Pairwise margin ranking; drives catalog discovery and niche exposure |

> **Ranking Divergence:** While ALS achieves a slightly higher test Recall@10, ALS and BPR share an average top-10 overlap of only 3.53 items (Jaccard similarity 0.23). ALS favors items with repeated positive evidence, whereas BPR prioritizes relative ranking margins.

---

## Latency & Production Considerations

* **Memory vs. Model-based:**
  * **User-based CF:** Requires $\mathcal{O}(m^2)$ pairwise similarity comparisons. Neighborhoods change dynamically with incoming user ratings.
  * **Item-based CF:** Scales with catalog size $\mathcal{O}(n^2)$. Item similarities drift slowly, so matrices can be precomputed offline.
* **Matrix Factorization:**
  * Compresses sparse interaction structures into dense $d$-dimensional representations ($d \ll \min(m, n)$).
  * Inference simplifies to an inner product $\langle U_u, V_i \rangle$, enabling sub-millisecond retrieval through Approximate Nearest Neighbor (ANN) indexers (FAISS, HNSW, ScaNN).
* **Popularity Bias Warning:**
  * Popular items accumulate larger embedding norms (Spearman correlation $\rho = 0.958$ between popularity and $\Vert{}V_i\Vert{}_2$).
  * Dot-product scoring causes the top 10% most popular items to occupy 62% of recommendation slots, requiring explicit score calibration.

---

## Quickstart

```python
from task12_collaborative_filtering import train_mf, fit_als, fit_bpr

# 1. Train Biased SGD Matrix Factorization (FunkSVD)
mf_model, backend = train_mf(n_factors=20, n_epochs=60, lr=0.01, reg=0.05)
predicted_rating = mf_model.predict(u=5, i=42)

# 2. Train Implicit ALS
als_model, _ = fit_als(factors=20, regularization=0.1, iterations=15)

# 3. Train Bayesian Personalized Ranking (BPR)
bpr_model, _ = fit_bpr(factors=20, iterations=100)
