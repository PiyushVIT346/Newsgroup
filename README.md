# Newsgroup

# 🧠 Semantic Search API with Fuzzy Clustering

A high-performance semantic search engine built on the **20 Newsgroups** dataset. This project goes beyond simple keyword matching by combining transformer-based embeddings, probabilistic fuzzy clustering, and a custom-built, cluster-aware semantic cache.

## ✨ Core Features

This system was designed from first principles to address three specific challenges:

### 1. Vector Search & Noise Reduction (Part 1)
Usenet data is highly noisy. We implemented an aggressive preprocessing pipeline that intentionally strips headers, signatures, and quoted replies. This prevents the model from "cheating" by memorizing metadata (like `Organization: NASA`) and forces it to understand the actual semantic content. Embeddings are generated using `all-MiniLM-L6-v2` (optimized for CPU/API throughput) and persisted in **ChromaDB**.

### 2. Fuzzy Clustering via GMM (Part 2)
Real-world topics overlap. A post about gun legislation belongs to both *Politics* and *Firearms*. Instead of forcing hard labels using K-Means, we use **Gaussian Mixture Models (GMM)** to assign a probability distribution $P(C|D)$ across topics. The optimal number of clusters ($k=15$) was determined analytically using the Bayesian Information Criterion (BIC), revealing the true semantic overlap within the original 20 labels.

### 3. Cluster-Aware Semantic Cache (Part 3)
A traditional exact-match cache fails when users rephrase questions. We built a custom in-memory cache that evaluates semantic similarity using Cosine Distance. 
* **Efficiency:** Lookup operates in $O(N/k)$ time by only comparing queries against cached items within the same dominant GMM cluster.
* **Tuning ($\tau$):** We established a similarity threshold of $\tau = 0.88$. This sweet spot prevents "Semantic Drift" (where slightly related but distinct queries trigger false hits) while accurately catching conversational rephrasings.

---

## 🛠️ Tech Stack
* **Framework:** FastAPI
* **Machine Learning:** SentenceTransformers, Scikit-learn (GMM), NumPy
* **Vector Database:** ChromaDB
* **Deployment:** Docker & Docker Compose

---

## 🚀 Getting Started

### Prerequisites
* [Docker Desktop](https://www.docker.com/products/docker-desktop) installed and running.
* The `20_newsgroups` dataset folder placed in the root directory.

### Directory Setup
Ensure your project looks like this before building:
```text
semantic-search-api/
├── 20_newsgroups/       # Ensure the dataset is extracted here
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── main.py
├── engine.py
└── utils.py