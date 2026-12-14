# Reference Papers Analysis: REFERENCE_NOTES.md

This document contains detailed analytical notes for all research papers present in the `./reference/` directory. Each entry captures the exact title, authors, publication year, venue, problem statement, methodology, datasets used, key results, and limitations as directly documented in the papers.

---

## 1. Menezes & Filho (2025)
- **Title**: Investigating the Robustness of Graph Neural Networks to Data Drift: A Case Study on Financial Transaction Data
- **Authors**: Rener S. Menezes, Raimir H. Filho
- **Year**: 2025 (Published 18 September 2025)
- **Venue**: IEEE Access (Volume 13, pp. 164302–164312, DOI: 10.1109/ACCESS.2025.3611817)
- **Problem**: Investigates the impact of natural temporal data drift on foundational Graph Neural Network (GNN) architectures deployed for financial fraud detection under extreme class imbalance, where fraudsters continuously evolve their behavioral typologies.
- **Methodology**: Constructed homogeneous transaction graphs where nodes represent individual transactions and edges represent shared attributes and relational dependencies. Evaluated Graph Convolutional Networks (GCN), Graph Attention Networks (GAT), and Graph Sample and Aggregate (GraphSAGE) across 50 sequential, non-overlapping monitoring windows using strict chronological train/validation/test temporal splits.
- **Datasets**: Large-scale IEEE-CIS Fraud Detection benchmark dataset (590,540 transactions, 3.5% fraud rate, spanning 182 days).
- **Results**: All three GNN architectures suffered significant performance degradation over time due to natural data drift. GCN and GAT exhibited pronounced declines in AUC-PR and F2-Score, whereas GraphSAGE demonstrated substantially greater robustness and stability across temporal windows.
- **Limitations**: Restricted to homogeneous graphs (transactions only; entities like cards, users, and devices are not modeled as separate heterogeneous node types); conducted purely in a centralized environment without federated learning, Byzantine defense, or privacy-preserving constraints.
- **Relevance to Current Project**: Direct foundation for our graph construction methodology and preprocessing pipeline on the IEEE-CIS fraud benchmark; motivates our use of GAT with adaptive mechanisms and federated updates to mitigate drift.

---

## 2. McMahan et al. (2017) — Paper 1
- **Title**: Communication-Efficient Learning of Deep Networks from Decentralized Data
- **Authors**: H. Brendan McMahan, Eider Moore, Daniel Ramage, Seth Hampson, Blaise Agüera y Arcas
- **Year**: 2017
- **Venue**: Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS 2017), PMLR 54:1273–1282
- **Problem**: Training deep learning models on decentralized data located across private client devices (e.g., mobile phones) without uploading sensitive raw data to a central cloud server.
- **Methodology**: Introduced the Federated Learning paradigm and proposed the **FederatedAveraging (FedAvg)** algorithm. Clients run multiple local epochs of Stochastic Gradient Descent (SGD) on their local data before communicating model parameter updates to a coordinating server, which performs dataset-size-weighted averaging.
- **Datasets**: MNIST digit classification (IID and non-IID partition splits), synthetic character recognition, Shakespeare literary corpus (next-character prediction), and CIFAR-10.
- **Results**: Reduced communication rounds by 10x to 100x compared to synchronized Federated SGD (FedSGD); proved that local model averaging is robust to unbalanced and non-IID client data distributions.
- **Limitations**: Lacks formal theoretical convergence guarantees under extreme statistical heterogeneity; completely vulnerable to malicious client update poisoning (Byzantine attacks); vulnerable to gradient reconstruction/inversion attacks without differential privacy.
- **Relevance to Current Project**: Foundational federated learning baseline across our five simulated bank clients; motivates our replacement of vanilla FedAvg with FedProx (local proximal objective) and FLTrust (robust aggregation).

---

## 3. Veličković et al. (2018) — Paper 2
- **Title**: Graph Attention Networks
- **Authors**: Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, Yoshua Bengio
- **Year**: 2018
- **Venue**: International Conference on Learning Representations (ICLR 2018)
- **Problem**: Spectral graph convolutions rely on the global graph Laplacian matrix, making them computationally prohibitive ($O(N^2)$ or $O(N^3)$), incapable of generalizing to unseen graph structures (transductive only), and assuming equal weighting of neighboring nodes.
- **Methodology**: Introduced **Graph Attention Networks (GAT)**, leveraging masked self-attention over node neighborhoods. Nodes compute dynamic, anisotropic attention coefficients $\alpha_{ij}$ over their 1-hop neighbors using LeakyReLU non-linearities and softmax normalization, enhanced by multi-head attention to stabilize learning.
- **Datasets**: Transductive citation benchmarks (Cora, Citeseer, Pubmed) and inductive Protein-Protein Interaction (PPI) benchmark.
- **Results**: Achieved state-of-the-art accuracy across all benchmarks: Cora (83.0%), Citeseer (72.5%), Pubmed (79.0%), and PPI micro-F1 score (97.3%), operating efficiently in $O(|V| \cdot F \cdot F' + |E| \cdot F')$.
- **Limitations**: Quadratic memory complexity with respect to attention heads; susceptible to over-smoothing in deep architectures; does not address extreme class imbalance or federated distributed optimization.
- **Relevance to Current Project**: Provides the exact local GNN architecture for our banking nodes (three-layer GAT with four attention heads), enabling each bank to attend to suspicious transaction neighborhoods.

---

## 4. Li et al. (2020) — Paper 3
- **Title**: Federated Optimization in Heterogeneous Networks
- **Authors**: Tian Li, Anit Kumar Sahu, Manzil Zaheer, Maziar Sanjabi, Ameet Talwalkar, Virginia Smith
- **Year**: 2020
- **Venue**: Proceedings of the 3rd MLSys Conference (MLSys 2020)
- **Problem**: Severe statistical heterogeneity (non-IID data) and systems heterogeneity (stragglers, varying hardware/bandwidth) cause FedAvg to diverge or suffer severe performance degradation.
- **Methodology**: Proposed **FedProx**, an optimization framework that modifies the local client objective function by adding a proximal regularization term:
  $$h_k(w; w^t) = F_k(w) + \frac{\mu}{2} \|w - w^t\|^2$$
  This constrains local updates to remain close to the global model $w^t$ and allows inexact variable local solution steps ($\gamma$-inexact updates) to accommodate stragglers without dropping them.
- **Datasets**: Synthetic non-IID datasets, MNIST, Federated Extended MNIST (FEMNIST), Shakespeare, and Sent140 sentiment analysis.
- **Results**: Established formal convergence guarantees for non-IID and heterogeneous networks; improved absolute test accuracy by 22% on average over FedAvg in highly heterogeneous settings; prevented divergence when FedAvg failed.
- **Limitations**: Requires tuning of the proximal regularization hyperparameter $\mu$; provides no defense against Byzantine or data poisoning attacks; does not integrate differential privacy directly.
- **Relevance to Current Project**: Direct algorithmic component for Stage 2 of our architecture; stabilizes local GAT training across five non-IID bank subgraphs.

---

## 5. Cao et al. (2021) — Paper 4
- **Title**: FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping
- **Authors**: Xiaoyu Cao, Minghong Fang, Jia Liu, Neil Zhenqiang Gong
- **Year**: 2021
- **Venue**: 28th Network and Distributed Systems Security (NDSS) Symposium 2021
- **Problem**: Classical Byzantine-robust federated learning aggregation rules (e.g., Krum, Trimmed Mean, Coordinate-wise Median) fail under sophisticated local model poisoning attacks because the server lacks a root of trust, making it impossible to distinguish between non-IID benign updates and maliciously crafted updates.
- **Methodology**: Proposed **FLTrust**, introducing trust bootstrapping where the service provider collects a small, clean training dataset (root dataset) on the server. The server computes a reference update $g_0$, evaluates the ReLU-clipped cosine similarity (trust score) of each client update $g_i$ relative to $g_0$:
  $$TS_i = \text{ReLU}\left(\frac{\langle g_i, g_0 \rangle}{\|g_i\| \cdot \|g_0\|}\right)$$
  normalizes client update magnitudes to $\|g_0\|$, and computes a trust-score-weighted average to update the global model.
- **Datasets**: MNIST-0.1, MNIST-0.5, Fashion-MNIST, CIFAR-10, CH-MNIST, and Human Activity Recognition (HAR).
- **Results**: With a root dataset of fewer than 100 examples, FLTrust successfully defended against Krum attacks, Trim attacks, label flipping, and scaling/backdoor attacks even when 40%–60% of clients were malicious, achieving 0.04 error on MNIST (comparable to FedAvg with zero attackers).
- **Limitations**: The server must maintain a small, representative, unbiased root dataset; trust scores are based on directional cosine similarity in parameter space and do not inspect internal graph semantics.
- **Relevance to Current Project**: Direct algorithmic component for Stage 3 of our architecture; protects the central fraud detection model from poisoned bank nodes, rogue financial participants, or free-riders.

---

## 6. Abadi et al. (2016) — Paper 5
- **Title**: Deep Learning with Differential Privacy
- **Authors**: Martín Abadi, Andy Chu, Ian Goodfellow, H. Brendan McMahan, Ilya Mironov, Kunal Talwar, Li Zhang
- **Year**: 2016
- **Venue**: Proceedings of the 23rd ACM Conference on Computer and Communications Security (ACM CCS 2016), pp. 308–318
- **Problem**: Deep neural networks can unintentionally memorize unique private details from sensitive training datasets, leaving them vulnerable to model inversion, membership inference, and training data extraction attacks.
- **Methodology**: Developed **Differentially Private Stochastic Gradient Descent (DP-SGD)**. The algorithm bounds each sample's influence by clipping per-example gradients to a maximum $L_2$ norm threshold $C$, injects calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I)$, and introduces the **Moments Accountant** to track tight higher-order bounds of privacy loss over composition.
- **Datasets**: MNIST and CIFAR-10 image benchmarks.
- **Results**: Achieved 97% test accuracy on MNIST with $(\epsilon = 1.25, \delta = 10^{-5})$ and 73% accuracy on CIFAR-10 with $(\epsilon = 8, \delta = 10^{-5})$, establishing modern practical DP for deep neural networks.
- **Limitations**: Gradient clipping and noise addition lead to an inherent utility-privacy trade-off (accuracy degradation); per-example gradient clipping adds computation and memory overhead.
- **Relevance to Current Project**: Theoretical and operational foundation for our client-side differential privacy layer (implemented via Opacus in Stage 2), guaranteeing $(\epsilon, \delta)$-DP before model updates leave the bank.

---

## 7. Zhu, Liu, & Han (2019) — Paper 6
- **Title**: Deep Leakage from Gradients
- **Authors**: Ligeng Zhu, Zhijian Liu, Song Han
- **Year**: 2019
- **Venue**: 33rd Conference on Neural Information Processing Systems (NeurIPS 2019)
- **Problem**: Challenges the widely held assumption that sharing gradients in distributed and federated learning is privacy-safe and prevents data leakage.
- **Methodology**: Introduced **Deep Leakage from Gradients (DLG)**, an optimization-based attack. An adversary starts with dummy inputs and dummy labels, performs forward and backward passes to compute dummy gradients, and minimizes the Euclidean distance between dummy gradients and shared real gradients via gradient descent, reconstructing the private inputs and labels without training a generative model.
- **Datasets**: Vision tasks (ImageNet, CIFAR-100, LFW) and NLP tasks (Penn Treebank masked language modeling).
- **Results**: Successfully reconstructed training images pixel-by-pixel and matched text tokens 100% within a few dozen iterations; demonstrated that unperturbed gradient sharing exposes raw private records.
- **Limitations**: Attack effectiveness decreases significantly as batch size increases or when noise perturbations (such as DP Gaussian noise) or gradient pruning are applied.
- **Relevance to Current Project**: Crucial security justification for why federated gradient/model parameter sharing alone is insufficient for banking privacy; directly justifies the inclusion of DP-SGD (Opacus) on client updates in Stage 2.

---

## 8. Abdul Salam et al. (2024) — Paper 7
- **Title**: Federated Learning Model for Credit Card Fraud Detection with Data Balancing Techniques
- **Authors**: Mustafa Abdul Salam, Khaled M. Fouad, Doaa L. Elbably, Salah M. Elsayed
- **Year**: 2024 (Accepted December 2023, Published January 2024)
- **Venue**: Neural Computing and Applications (Springer, Vol. 36, pp. 6231–6256, DOI: 10.1007/s00521-023-09410-2)
- **Problem**: Developing cross-bank fraud detection models while complying with data protection laws that forbid sharing transaction data, combined with extreme transaction class imbalance (legitimate transactions $> 98\%$, fraudulent transactions $< 2\%$).
- **Methodology**: Built a federated learning fraud detection pipeline comparing PyTorch and TensorFlow Federated across banks; systematically evaluated individual and hybrid resampling techniques (SMOTE, AdaSyn, Random Oversampling, Random Undersampling) paired with machine learning and deep learning classifiers (Random Forest, Decision Tree, KNN, Logistic Regression, CNN).
- **Datasets**: European credit card transaction dataset (284,807 transactions, 492 fraud cases, 0.172% fraud rate).
- **Results**: Hybrid resampling techniques (combining SMOTE with undersampling) significantly boosted minority fraud detection; Random Forest achieved $> 99.9\%$ accuracy, high recall, and low loss; demonstrated that federated training allows banks to collaboratively train models without exposing client transaction logs.
- **Limitations**: Evaluated only standard tabular transactions; did not model transaction relations using Graph Neural Networks (missing fraud rings and multi-hop collusions); did not evaluate Byzantine robustness against poisoned client nodes.
- **Relevance to Current Project**: Validates the cross-bank federated fraud architecture and class-imbalance handling strategies; our project extends this by shifting from tabular classifiers to Federated Graph Attention Networks with Byzantine robustness.

---

## 9. Dou et al. (2020) — Paper 8
- **Title**: Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters
- **Authors**: Yingtong Dou, Zhiwei Liu, Li Sun, Yutong Deng, Hao Peng, Philip S. Yu
- **Year**: 2020
- **Venue**: Proceedings of the 29th ACM International Conference on Information and Knowledge Management (CIKM 2020), pp. 315–324
- **Problem**: Fraudsters actively camouflage their activities on graph networks via **feature camouflage** (adding benign words/features to mimic normal users) and **relation camouflage** (connecting to many benign entities), which causes standard GNN neighbor aggregation to smooth out suspicious signals.
- **Methodology**: Developed **CARE-GNN** (Camouflage-Resistant GNN) with three modules: 1) a label-aware similarity measure to score neighbor suspiciousness, 2) a reinforcement learning (RL) guided neighbor selector that adaptively sets relation-specific filtering thresholds $p^{(l)}_r$, and 3) a relation-aware neighbor aggregator that weights different relation subgraphs.
- **Datasets**: Real-world fraud detection graph benchmarks YelpChi (hotel/restaurant reviews) and Amazon (musical instrument reviews).
- **Results**: Consistently outperformed GCN, GAT, and GraphSAGE baselines in fraud detection AUC and Recall under camouflaged scenarios; released algorithms in open-source toolbox DGFraud.
- **Limitations**: Designed strictly for centralized multi-relation graphs; computationally heavy RL training per layer/relation; does not address decentralized federated learning or client differential privacy.
- **Relevance to Current Project**: Provides critical insights into relational fraud graph design; informs our edge creation rules (shared device, shared card, shared address) and why attention weighting in GAT is essential to filter out camouflaged legitimate connections.

---

## 10. Cheng et al. (2020) — TKDE.2020.3025588
- **Title**: Graph Neural Network for Fraud Detection via Spatial-Temporal Attention
- **Authors**: Dawei Cheng, Xiaoyang Wang, Ying Zhang, Liqing Zhang
- **Year**: 2020 (IEEE Transactions on Knowledge and Data Engineering, Vol. 34, No. 8, pp. 3900–3913, 2022)
- **Problem**: Credit card fraud patterns exhibit two distinct adversary behavioral constraints: **temporal aggregation** (fraudsters exploit stolen credentials rapidly before victims freeze accounts) and **spatial aggregation** (fraudsters repeatedly strike few vulnerable merchants or POS terminals due to logistical constraints). Conventional classifiers fail to capture these combined dynamics.
- **Methodology**: Proposed **STAGN** (Spatial-Temporal Attention Graph Network): 1) transforms transaction logs into dynamic location-based transaction graphs, 2) uses a GNN to extract spatial graph representations, 3) applies spatial-temporal attention to weigh temporal transaction slices adaptively, and 4) feeds the resulting tensor into a 3D convolutional neural network for end-to-end classification.
- **Datasets**: Real-world commercial credit card transaction dataset from a major commercial partner bank covering 12 continuous months of transactions (processing ~10,000 transactions/second).
- **Results**: Significantly outperformed GCN, CNN, and LSTM baselines in AUC-ROC and Precision-Recall metrics; demonstrated real-time commercial bank inference scalability.
- **Limitations**: Evaluated solely within a centralized single-bank infrastructure; cannot aggregate relational patterns across competing financial institutions without breaching confidentiality; does not incorporate Byzantine defense or formal differential privacy.
- **Relevance to Current Project**: Directly inspires our spatial-temporal graph construction logic (linking transactions across time windows and shared entities) and our Stage 4 Fraud Inference Agent architecture for real-time alert/block decisioning.

---

## Summary of Reference Papers Mapped to System Architecture

| Stage / Component | Key Cited Literature | Contribution to FedAgent-Bank Design |
|---|---|---|
| **Graph Construction & Drift** | Menezes & Filho (2025), Dou et al. (2020), Cheng et al. (2020) | Transaction subgraph creation, temporal windowing, data drift mitigation, edge definition |
| **Client GAT Architecture** | Veličković et al. (2018), Dou et al. (2020) | 3-layer, 4-head Graph Attention Network with neighbor attention weighting |
| **Heterogeneous FL Objective** | Li et al. (2020), McMahan et al. (2017) | FedProx proximal term $\frac{\mu}{2} \|w - w^t\|^2$ to prevent client drift across 5 non-IID bank nodes |
| **Client Differential Privacy** | Abadi et al. (2016), Zhu et al. (2019) | Opacus DP-SGD ($L_2$ clipping + Gaussian noise) to prevent Deep Leakage from Gradients |
| **Byzantine Robust Server** | Cao et al. (2021) | FLTrust root-bootstrapping, ReLU-clipped cosine trust scoring, and magnitude normalization |
| **Class Imbalance & Multi-Bank FL** | Abdul Salam et al. (2024), Menezes & Filho (2025) | SMOTE/resampling strategies, Flower simulation setup across 5 bank silos |
| **Inference Agent & Deployment** | Cheng et al. (2020) | Real-time thresholding, transaction audit archive, alert/block action policy |
