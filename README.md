# 🧠 Ensemble Learning for Classification & Clustering

<p align="center">
  <b>A comparative machine learning study of heterogeneous models and ensemble strategies</b><br>
  <i>Experiments on RCV1 and Forest CoverType datasets</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Tasks-Classification%20%7C%20Clustering-6C63FF" alt="Tasks">
  <img src="https://img.shields.io/badge/Ensemble-Voting%20%7C%20Consensus-2E8B57" alt="Ensemble">
</p>

---

## 📌 Overview

This project explores **ensemble learning** in two complementary machine learning settings:

- **Supervised classification:** combine predictions from multiple heterogeneous classifiers using a voting-based ensemble.
- **Unsupervised clustering:** combine independent clustering partitions through a consensus clustering strategy.

The experiments compare individual algorithms and ensemble approaches across two datasets with very different characteristics: **Reuters Corpus Volume 1 (RCV1)**, a high-dimensional sparse multi-label text dataset, and **Forest CoverType**, a structured dataset with seven classes.

The goal is to study not only which methods perform well, but also when combining models can help, how dataset properties influence performance, and what trade-offs arise between quality and computational cost.

## 🎯 Project Goals

- Implement and compare multiple classification algorithms.
- Evaluate a voting-based classification ensemble against its base learners.
- Compare three clustering approaches under a common evaluation protocol.
- Build a consensus clustering solution from multiple cluster partitions.
- Study the impact of data representation, preprocessing, and hyperparameters.
- Evaluate performance using task-appropriate metrics.
- Maintain a reproducible, organized Jupyter Notebook workflow.

## 🧪 Datasets

| Dataset | Characteristics | Task |
|---|---|---|
| **RCV1** | Sparse, high-dimensional text; 47,236 features; 103 topics; multi-label targets | Multi-label classification and clustering |
| **Forest CoverType** | 581,012 samples; 54 numerical features; 7 classes | Multiclass classification and clustering |

> **Note:** Experiments use controlled subsets and reduced feature representations where needed to keep local execution practical. Dataset-wide statistics are not the same as the sample counts used in individual experiments.

## 🤖 Algorithms

### Classification

| Algorithm | Brief Description |
|---|---|
| **MLP** | Feedforward neural network for nonlinear prediction |
| **RBF Network** | Radial basis function model based on distances to representative centers |
| **k-Nearest Neighbors (k-NN)** | Instance-based classification using neighboring samples |
| **Genetic Programming (GP)** | Evolutionary search over candidate predictive programs |
| **Naïve Bayes** | Probabilistic classifier using conditional-independence assumptions |
| **Voting Ensemble** | Combines predictions from the five base learners |

For Forest CoverType, the ensemble uses plurality voting with a deterministic tie-breaking rule. For RCV1, predictions are combined topic by topic using a multi-label voting rule.

### Clustering

| Algorithm | Brief Description |
|---|---|
| **k-Means** | Centroid-based partitioning |
| **k-Medoids** | Representative-point clustering using a CLARA-inspired approximation |
| **AGNES** | Agglomerative hierarchical clustering with multiple linkage strategies |
| **Consensus Clustering** | Combines partitions through a co-association matrix |

The k-Medoids implementation is a practical medoid-based approximation rather than exhaustive PAM optimization; this is noted when interpreting results.

## 📏 Evaluation Metrics

| Task | Dataset | Metrics |
|---|---|---|
| Classification | RCV1 | Exact-match subset Accuracy, Micro Precision |
| Classification | Forest CoverType | Accuracy, Macro Precision |
| Clustering | Both datasets | Rand Index, Pairwise F-measure |

Because RCV1 is multi-label, clustering evaluation uses an explicit pairwise convention: two documents are treated as related if they share at least one topic label. This adapts the evaluation to the dataset's label structure and should be considered when interpreting its clustering scores.

## 🧰 Tools & Technologies

- Python
- Jupyter Notebook
- NumPy and SciPy
- pandas
- scikit-learn
- Matplotlib / Seaborn
- Additional clustering and model utilities as used in the notebook

## 📂 Repository Structure

A suggested repository layout:

```text
.
├── ML_Final_Project.ipynb       # Main experimental notebook
├── report/
│   └── ML_Final_Project_Report_With_Results.docx
├── results/                     # Exported tables and experiment outputs
├── figures/                     # Saved plots and visualizations
├── data/                        # Dataset files (not necessarily tracked by Git)
├── README.md
└── requirements.txt             # Python dependencies
```

File names may differ depending on the final notebook and report versions included in the repository.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create an environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

If a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

Otherwise, install the packages required by the notebook, for example:

```bash
pip install numpy scipy pandas scikit-learn matplotlib seaborn jupyter
```

Some sections may require additional packages depending on the selected implementation.

### 4. Prepare the datasets

Place the downloaded dataset files in the directory expected by the notebook configuration. Check the dataset-loading and path-configuration cells before running the experiments.

**Important:** RCV1 and Forest CoverType are large datasets. Ensure that the data files are available locally and that your machine has sufficient memory and storage. Dataset downloads may require a separate manual setup if network access is restricted.

### 5. Run the notebook

Launch Jupyter:

```bash
jupyter notebook
```

Open the main notebook and execute the cells **in order**, beginning with configuration and data preparation. Later sections depend on variables, preprocessing objects, and results created by earlier sections.

## 📊 Results

The notebook generates experiment tables, comparisons, and diagnostic plots for the individual models and ensemble methods.

Use the accompanying report and exported result files for the measured performance of the final run. Results may vary with the dataset samples, software versions, hardware, and configuration.

| Experiment | Metrics | Results |
|---|---|---|
| Classification: RCV1 | Accuracy, Micro Precision | Generated by notebook |
| Classification: Forest CoverType | Accuracy, Macro Precision | Generated by notebook |
| Clustering: RCV1 | Rand Index, Pairwise F-measure | Generated by notebook |
| Clustering: Forest CoverType | Rand Index, Pairwise F-measure | Generated by notebook |

> Avoid treating example, intermediate, or unexecuted notebook outputs as final experimental results. Use the outputs from a complete, reproducible run.

## 🔬 Methodological Notes

- Preprocessing transformations are fitted on training data or the designated clustering sample to avoid evaluation leakage.
- Classification test data are reserved for final evaluation.
- Clustering algorithms receive feature data only; reference labels are used for external evaluation, not as clustering inputs.
- A fixed random seed is used for reproducibility where supported.
- RCV1's multi-label clustering evaluation is an operational pairwise adaptation, not a conventional single-label partition metric.
- The medoid-based clustering method uses a computationally practical approximation.

## 📄 Project Report

A companion report is provided with the project to document the methodology, experimental protocol, evaluation metrics, results, discussion, and limitations.

Suggested location:

```text
report/ML_Final_Project_Report_With_Results.docx
```

## ⚠️ Limitations

- Controlled sampling and dimensionality reduction reduce computational cost but may influence performance.
- RCV1's multi-label structure requires a special interpretation for clustering evaluation.
- Consensus clustering depends on the quality and diversity of its base partitions.
- The k-Medoids method is an approximation and should not be equated with exhaustive PAM.
- Runtime and memory usage depend on the local execution environment.

## 🔭 Future Work

Possible extensions include:

- Evaluating additional ensemble strategies such as weighted voting and stacking.
- Testing more advanced consensus clustering methods.
- Conducting repeated experiments with confidence intervals.
- Investigating alternative dimensionality-reduction techniques.
- Comparing results on full-scale data where computational resources permit.
- Adding detailed per-class and multi-label metrics such as Recall, F1-score, and Hamming Loss.

## 👤 Author

**Amir Hossein Alijani**  
Machine Learning Course Project

University of Tehran, Machine Learning Course, Fall 1405-1406

## 📚 References

1. Lewis, D. D., Yang, Y., Rose, T. G., & Li, F. (2004). *RCV1: A New Benchmark Collection for Text Categorization Research*. Journal of Machine Learning Research, 5, 361–397.
2. MacQueen, J. (1967). *Some Methods for Classification and Analysis of Multivariate Observations*. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability.
3. Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
4. Strehl, A., & Ghosh, J. (2002). *Cluster Ensembles—A Knowledge Reuse Framework for Combining Multiple Partitions*. Journal of Machine Learning Research, 3, 583–617.
5. Scikit-learn documentation: https://scikit-learn.org/

---

<p align="center">
  <b>Built as a hands-on study of model diversity, evaluation, and ensemble learning.</b>
</p>
