
# Spam Email Filtering Using TF-IDF and Cosine Similarity

A Data Mining course project that explores textual similarity, discovers recurring spam patterns, and classifies emails as spam or ham using classical text mining techniques.

## Project Objectives

- Prepare and analyze a labeled email dataset.
- Compare clean text, Porter stemming, and WordNet lemmatization.
- Represent emails using TF-IDF and measure textual similarity using cosine similarity.
- Discover recurring spam patterns using K-Means clustering.
- Detect spam using cosine-distance K-Nearest Neighbors (KNN).
- Evaluate and compare the three text representations.

---

## Dataset

The project uses the [Enron-Spam Dataset](https://github.com/MWiechmann/enron_spam_data).

The email subject and message are combined into a single text field.

| Dataset Statistic | Count |
|---|---:|
| Original Emails | 33,716 |
| Emails After Preparation | 33,665 |
| Spam Emails | 17,120 |
| Ham Emails | 16,545 |
| Removed Records | 51 |

The dataset is approximately balanced, making it suitable for binary classification without additional class-balancing techniques.

Download the dataset, extract the CSV file, and place it inside `data/raw/`.

---

## Project Pipeline

1. Data Preparation and Exploratory Data Analysis
2. Text Preprocessing
3. TF-IDF Feature Extraction
4. Cosine Similarity Analysis
5. K-Means Clustering
6. Spam Classification Using KNN
7. Performance Evaluation and Comparison

---

## 1. Data Preparation and EDA

The dataset preparation stage includes:

- Handling missing values.
- Removing duplicate rows.
- Combining email subject and message.
- Removing empty emails.
- Validating class labels.
- Analyzing class distribution.
- Analyzing email lengths and word counts.

The prepared dataset contains 33,665 emails.

---

## 2. Text Preprocessing

The project compares three text representations.

### Clean Text

- Lowercasing.
- HTML removal.
- URL and email address removal.
- Special character removal.
- Tokenization.
- Stopword removal.
- Whitespace normalization.

Negation words such as `no`, `not`, and `nor` are preserved.

### Porter Stemming

Porter Stemming reduces words to their morphological stems using rule-based transformations.

Example:

- connecting → connect
- connected → connect
- connection → connect

### WordNet Lemmatization

WordNet Lemmatization uses linguistic information and Part-of-Speech tagging to reduce words to their dictionary forms.

Example:

- running → run
- studies → study
- cars → car

### Vocabulary Comparison

| Representation | Vocabulary Size | Reduction |
|---|---:|---:|
| Clean Text | 157,162 | Baseline |
| Stemming | 132,242 | 15.86% |
| Lemmatization | 148,364 | 5.60% |

Stemming achieves the largest vocabulary reduction.

---

## 3. TF-IDF Feature Extraction

Term Frequency–Inverse Document Frequency (TF-IDF) converts textual documents into numerical feature vectors.

TF-IDF assigns higher weights to informative terms while reducing the influence of terms that appear frequently across documents.

### TF-IDF Configuration

| Parameter | Value |
|---|---|
| max_features | 10000 |
| min_df | 2 |
| max_df | 0.95 |
| ngram_range | (1, 2) |
| sublinear_tf | True |
| normalization | L2 |

Both unigrams and bigrams are included to capture individual words and local word combinations.

### Feature Matrix Statistics

| Representation | Matrix Shape | Non-zero Values | Sparsity |
|---|---|---:|---:|
| Clean | 33,665 × 10,000 | 3,066,012 | 99.09% |
| Stemming | 33,665 × 10,000 | 3,151,686 | 99.06% |
| Lemmatization | 33,665 × 10,000 | 3,088,240 | 99.08% |

CSR sparse matrices are used to reduce memory consumption and improve computational efficiency.

Full-dataset TF-IDF matrices are used for exploratory similarity analysis and clustering.

For classification, separate TF-IDF vectorizers are fitted exclusively on the appropriate training subsets to prevent TF-IDF data leakage.

---

## 4. Cosine Similarity Analysis

Cosine similarity measures the directional similarity between document vectors while reducing sensitivity to vector magnitude.

A balanced sample of 4,000 emails is selected:

- 2,000 spam emails.
- 2,000 ham emails.

Three types of similarity are analyzed:

- Spam–Spam similarity.
- Ham–Ham similarity.
- Spam–Ham similarity.

### Similarity Results

| Representation | Spam–Spam | Ham–Ham | Spam–Ham |
|---|---:|---:|---:|
| Clean | 0.0223 | 0.0314 | 0.0128 |
| Stemming | 0.0252 | 0.0351 | 0.0157 |
| Lemmatization | 0.0249 | 0.0340 | 0.0151 |

### Findings

- Within-class similarity is higher than cross-class similarity on average.
- Ham emails demonstrate the highest average similarity.
- Stemming produces the highest average similarity across the three comparison categories.
- The relatively low absolute similarity values indicate considerable diversity in email content.

---

## 5. Spam Pattern Discovery Using K-Means

K-Means clustering is applied to 17,120 known spam emails to discover recurring spam patterns.

### Number of Clusters Selection

The following values of K are evaluated:

`K = 3, 5, 8, 10, 12, 15, 20, 25, 30`

The selection process uses:

- Elbow Method.
- Silhouette Score.
- Average silhouette score across the three representations.

### K-Means Configuration

| Parameter | Value |
|---|---|
| Selected Number of Clusters | 30 |
| Number of Initializations | 10 |
| Random State | 42 |
| Distance Measure | Squared Euclidean Distance |

K = 30 achieves the highest average silhouette score among the eligible tested values.

The selected value is the best within the tested search range, not necessarily the global optimum.

Standard K-Means minimizes squared Euclidean distances to cluster centroids. Although TF-IDF vectors are L2-normalized, standard K-Means is not equivalent to spherical K-Means because cluster centroids are not necessarily normalized.

True cosine similarity is calculated separately when measuring similarity to spam cluster centroids.

### Clustering Evaluation Results

| Metric | Clean | Stemming | Lemmatization |
|---|---:|---:|---:|
| Silhouette Score | 0.0649 | 0.0663 | **0.0665** |
| Davies-Bouldin Index | 1.8565 | **1.6210** | 1.8349 |
| Calinski-Harabasz Score | 454.9 | **478.0** | 469.4 |
| Cluster Balance | 0.790 | 0.729 | **0.812** |
| Cohesion Ratio | 3.36 | **3.85** | 3.22 |

Higher Silhouette, Calinski-Harabasz, Cluster Balance, and Cohesion Ratio values are preferred.

Lower Davies-Bouldin Index values are preferred.

The Davies-Bouldin and Calinski-Harabasz metrics are calculated using a 100-component Truncated SVD representation.

### Discovered Spam Patterns

The discovered clusters include recurring themes such as:

- Online pharmacy advertisements.
- Software promotions.
- Lottery and prize scams.
- Banking and financial scams.
- Stock market promotions.
- Loans and mortgage offers.
- Electronics advertisements.
- Graphic design and branding services.
- Website promotions.
- Multilingual spam.
- Email marketing campaigns.

### Cluster Distribution

| Representation | Largest Cluster Percentage |
|---|---:|
| Clean Text | 32.4% |
| Stemming | 37.6% |
| Lemmatization | 26.1% |

Lemmatization produces the most balanced cluster distribution.

However, the relatively low silhouette scores indicate overlapping spam topics and limited cluster separation.

### Cross-Representation Agreement

Cluster assignments are compared using:

- Adjusted Rand Index (ARI).
- Normalized Mutual Information (NMI).

The observed agreement ranges are:

| Metric | Range |
|---|---|
| ARI | 0.5067–0.5856 |
| NMI | 0.7438–0.7510 |

These results indicate that the three representations discover related, but not identical, clustering structures.

---

## 6. Cluster Thematic Evaluation

### Top-Word Coverage

Top-word coverage measures the proportion of emails containing at least one of the five highest-weighted features of their assigned cluster.

| Representation | Weighted Top-Word Coverage |
|---|---:|
| Clean | 82.4% |
| Stemming | **83.5%** |
| Lemmatization | 82.9% |

Top-word coverage is a descriptive measure of cluster characteristics and should not be interpreted as standard classification precision or independent ground-truth validation.

### Manual Cluster Evaluation

Since the dataset does not contain ground-truth labels for individual spam categories, manual evaluation is used to assess thematic coherence.

The manual evaluation procedure includes:

1. Randomly selecting 10 emails from each cluster.
2. Assigning a consistent theme to each cluster.
3. Reading the complete content of each sampled email.
4. Assigning a score of 1 if the email matches the cluster theme.
5. Assigning a score of 0 otherwise.

| Manual Evaluation Configuration | Value |
|---|---|
| Representation | Lemmatization |
| Number of Clusters | 30 |
| Emails per Cluster | 10 |
| Total Sampled Emails | 300 |

The evaluation calculates:

- Per-cluster thematic agreement.
- Overall sample agreement.
- Cluster-size-weighted agreement.

**Manual Evaluation Status: Pending.**

No final manual agreement score is reported until all sampled emails have been reviewed.

---

## 7. Spam Classification Using Cosine-Based KNN

The K-Nearest Neighbors algorithm is used to classify emails as spam or ham.

The classifier identifies the nearest training emails using cosine distance and predicts the class through majority voting.

### Data Splitting

The dataset is divided using stratified splitting.

| Subset | Percentage | Number of Emails |
|---|---:|---:|
| Inner Training | 64% | 21,545 |
| Validation | 16% | 5,387 |
| Testing | 20% | 6,733 |

The training subset is used to fit TF-IDF and KNN during hyperparameter selection.

The validation subset is used to select the best number of neighbors.

The test subset is reserved for final evaluation.

After selecting the best K, the final classifiers are trained using the combined training and validation sets, containing 26,932 emails.

### Classification Pipeline

Raw Email Text
→ Text Preprocessing
→ TF-IDF Transformation
→ Cosine-Based KNN
→ Spam or Ham Prediction

The TF-IDF vectorizer is fitted exclusively on training data and applied to validation and testing data using the transform operation.

This prevents the test data from influencing the learned vocabulary and IDF weights.

### KNN Hyperparameter Selection

The following values are evaluated using the validation dataset:

`K = 1, 3, 5, 11, 21`

| K | Validation Accuracy | Validation F1-score |
|---:|---:|---:|
| 1 | 97.55% | 97.59% |
| 3 | 97.94% | 97.98% |
| **5** | **98.22%** | **98.25%** |
| 11 | 98.01% | 98.06% |
| 21 | 98.13% | 98.17% |

K = 5 achieves the highest validation F1-score among the tested values.

The same selected K is used across the three text representations to ensure a consistent comparison.

### Final KNN Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors | 5 |
| Distance Metric | Cosine |
| Search Algorithm | Brute Force |
| Voting Weights | Uniform |

---

## 8. Classification Performance

The classifiers are evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.

### Final Test Results

| Representation | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean Text | 98.62% | 98.46% | 98.83% | 98.64% |
| Stemming | **98.71%** | **98.60%** | **98.86%** | **98.73%** |
| Lemmatization | 98.60% | 98.46% | 98.80% | 98.63% |

Precision, recall, and F1-score are calculated for the spam class.

Porter Stemming achieves the highest observed classification performance.

However, the differences between the three representations are small, and statistical significance has not been established.

### Confusion Matrix

The confusion matrix evaluates:

- True Positives: spam emails correctly classified as spam.
- True Negatives: ham emails correctly classified as ham.
- False Positives: ham emails incorrectly classified as spam.
- False Negatives: spam emails incorrectly classified as ham.

![Confusion Matrices](results/figures/eval_confusion_matrices.png)

### Representation Comparison

![Representation Comparison](results/figures/eval_representation_comparison.png)

---

## 9. Overall Performance Comparison

| Metric | Clean | Stemming | Lemmatization |
|---|---:|---:|---:|
| Vocabulary Size | 157,162 | **132,242** | 148,364 |
| Silhouette Score | 0.0649 | 0.0663 | **0.0665** |
| Davies-Bouldin Index | 1.8565 | **1.6210** | 1.8349 |
| Calinski-Harabasz Score | 454.9 | **478.0** | 469.4 |
| Cluster Balance | 0.790 | 0.729 | **0.812** |
| Cohesion Ratio | 3.36 | **3.85** | 3.22 |
| Weighted Top-Word Coverage | 82.4% | **83.5%** | 82.9% |
| Classification Accuracy | 98.62% | **98.71%** | 98.60% |
| Classification F1-score | 98.64% | **98.73%** | 98.63% |

### Best Overall Representation

Porter Stemming achieves the best overall ranking under the equal-weight ranking of selected evaluation metrics, with an average rank of 1.43.

Stemming provides a favorable balance between:

- Vocabulary reduction.
- Classification performance.
- Clustering quality.
- Cluster cohesion.

Lemmatization achieves the highest silhouette score and the most balanced cluster distribution.

---

## Technologies and Libraries

- Python 3.12
- NumPy
- Pandas
- SciPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Visual Studio Code

---

## Repository Structure

```text
spam-email-pattern-discovery-main/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── notebooks/
│   ├── 1_data_eda.ipynb
│   ├── 2_text_preprocessing.ipynb
│   ├── 3_feature_extraction.ipynb
│   ├── similarity_analysis.ipynb
│   ├── clustering (1).ipynb
│   └── evaluation.ipynb
│
├── results/
│   ├── figures/
│   ├── clustering_metrics.csv
│   ├── cluster_top_terms.csv
│   ├── k_selection_results.csv
│   ├── evaluation_summary.csv
│   ├── knn_validation_k_selection.csv
│   └── manual evaluation files
│
├── src/
│   ├── preprocessing.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

---

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/menna744/spam-email-pattern-discovery.git

cd spam-email-pattern-discovery
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the Dataset

Download the Enron-Spam Dataset from:

https://github.com/MWiechmann/enron_spam_data

Place the extracted CSV file inside:

```text
data/raw/
```

Ensure that exactly one CSV file exists in the raw data directory.

### 5. Run the Notebooks

Open the project in Visual Studio Code or Jupyter Notebook.

Select the same Python environment for all notebooks.

Execute the notebooks in the following order:

1. `1_data_eda.ipynb`
2. `2_text_preprocessing.ipynb`
3. `3_feature_extraction.ipynb`
4. `similarity_analysis.ipynb`
5. `clustering (1).ipynb`
6. `evaluation.ipynb`

The text preprocessing notebook automatically downloads the required NLTK resources.

### 6. Complete Manual Evaluation

Open the generated file:

```text
results/manual_cluster_check_lemmatized_*.csv
```

Complete the `cluster_name` and `fits_theme` columns.

Save the CSV file and rerun the manual evaluation scoring cell inside `evaluation.ipynb`.

---

## Limitations

- TF-IDF has limited ability to capture semantic meaning and contextual relationships.
- KNN prediction can become computationally expensive as the training dataset grows.
- K-Means requires a predefined number of clusters.
- Some spam clusters contain overlapping and heterogeneous topics.
- Low silhouette scores indicate limited cluster separation.
- Identical or near-identical emails may occur across the current random classification partitions, potentially affecting the estimated generalization performance.
- Ground-truth labels for individual spam categories are unavailable.
- Manual cluster evaluation has not yet been completed.
- Performance on contemporary spam emails has not been independently established.

---

## Future Work

- Apply duplicate-aware group splitting.
- Complete manual thematic evaluation.
- Compare KNN with Naive Bayes and Logistic Regression.
- Explore semantic text embeddings.
- Investigate alternative clustering algorithms.
- Evaluate performance on more recent spam datasets.
- Develop an interactive spam detection application.

---

## Conclusion

This project demonstrates the application of classical text mining techniques to spam email filtering and spam pattern discovery.

TF-IDF and cosine similarity provide an effective lexical representation for comparing textual documents, while K-Means identifies recurring spam patterns and cosine-based KNN performs binary email classification.

The classification results demonstrate comparable performance across the three preprocessing techniques, with Porter Stemming achieving the highest observed accuracy of 98.71% and F1-score of 98.73%.

Lemmatization achieves the highest silhouette score of 0.0665 and the most balanced cluster distribution, while stemming achieves the lowest Davies-Bouldin Index of 1.6210.

Although meaningful spam patterns were discovered, the relatively low silhouette scores indicate that further improvements are required to achieve stronger thematic separation.

Overall, Porter Stemming provides a favorable balance between vocabulary reduction, clustering quality, and classification performance in the current experiment.

Duplicate-aware classification evaluation and completed manual cluster validation are recommended to strengthen the reliability of the findings.

---

## References

- Enron-Spam Dataset:
  https://github.com/MWiechmann/enron_spam_data

- Scikit-learn Documentation:
  https://scikit-learn.org/

- NLTK Documentation:
  https://www.nltk.org/

---

## Academic Project

Data Mining Course Project

Spam Email Filtering and Pattern Discovery Using TF-IDF, Cosine Similarity, K-Means, and K-Nearest Neighbors.
