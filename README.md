# 🇮🇳 Patent Novelty Checker
### India-Specific ML-Based Prior-Art & Novelty-Risk Analysis

An academic demonstration and research prototype showcasing an end-to-end Machine Learning pipeline for semantic prior-art retrieval and novelty-risk assessment on an Indian patent corpus.

---

## 📌 Executive Summary

```
SBERT understands semantic similarity.
FAISS retrieves relevant prior art.
Feature engineering converts the relationship into ML inputs.
XGBoost learns from labelled examples and predicts prior-art relevance.
SHAP explains the model prediction.
```

The user enters **ONLY** an invention claim. All embeddings, prior-art candidate retrievals, relational features, supervised predictions, feature-level overlap indicators, and SHAP explainability plots are derived **automatically**.

---

## 🎯 1. Project Objective

The objective of this project is to develop an explainable, machine-learning-assisted patent novelty assessment system specifically positioned for the Indian intellectual property framework. Given an inventor's natural language claim, the system identifies relevant prior-art disclosures, models the multi-dimensional relationship between the claim and the retrieved citations, and predicts the overall novelty risk with mathematical interpretability.

---

## ⚠️ 2. Problem Statement

Traditional keyword and boolean patent search tools often yield incomplete or overwhelming results:
1. **Semantic Divergence**: Patent drafting deliberately relies on diverse technical jargon and broad euphemisms (e.g., "head protection apparatus" vs. "smart motorcycle helmet"), obscuring direct textual matches.
2. **Information Overload**: Keyword searches return hundreds of documents, placing immense cognitive burden on inventors and patent attorneys to identify truly anticipatory disclosures.
3. **Lack of Automated Feature Synthesis**: Existing search engines do not automatically compute relational relevance metrics between a query claim and candidate documents, nor do they provide machine-learning-driven anticipatory risk assessments.

---

## 🔄 3. End-to-End Workflow Architecture

```
USER ENTERS INVENTION CLAIM (Single Text Input)
                    │
                    ▼
   [SBERT: all-MiniLM-L6-v2]  (Dense Vector Embedding, 384-dim)
                    │
                    ▼
     [Indian Patent Corpus]   (400 Synthetic Records across 8 Domains)
                    │
                    ▼
 [FAISS Dense Semantic Index] (Top 5 Prior-Art Candidates, Sub-ms Search)
                    │
                    ▼
 [Automatic Feature Engine]   (11 Relational Features Derived Automatically)
                    │
                    ▼
[Supervised ML: XGBoost/RF]   (Relevance Probability Prediction)
                    │
                    ▼
   [Novelty-Risk Classification] (LOW / MEDIUM / HIGH RISK)
         ┌──────────┴──────────┬────────────────────────┐
         ▼                     ▼                        ▼
[Ranked Prior Art]     [Concept Overlap]       [SHAP Explainability]
(Publication IDs,      (HIGH/MED/LOW Overlap   (Feature Contribution
 Snippets, Citations)   per Claim Element)      Bar Chart)
```

---

## 📊 4. Demonstration Dataset (`indian_patents_demo.csv`)

> **Label**: `DEMO DATASET — synthetic patent-like data for academic ML demonstration`

- **Record Count**: 400 realistic demonstration records.
- **Fields**: `publication_number`, `title`, `abstract`, `claims`, `ipc_code`, `cpc_code`, `filing_date`, `publication_date`, `number_of_claims`, `number_of_citations`, `number_of_inventors`, `domain`.
- **Geographic Jurisdictions**: Formatted according to the Indian Patent Office (IPO) specification (`IN20...` codes for Delhi `11`, Mumbai `21`, Kolkata `31`, and Chennai `41`).
- **8 Technical Domains** (50 records each):
  1. Healthcare & Bio-Medical
  2. Agriculture & Agri-Tech
  3. IoT & Smart Cities
  4. Electronics & Semiconductor
  5. Transportation & Electric Vehicles
  6. Energy & Clean Tech
  7. Manufacturing & Robotics
  8. Software & Artificial Intelligence

---

## ⚙️ 5. Automatic Feature Extraction (Zero Manual Input)

For every `(User Claim, Retrieved Patent)` pair, the system extracts 11 relational features without requiring user intervention:
1. `semantic_similarity`: Cosine similarity between dense SBERT embeddings.
2. `keyword_overlap`: Jaccard similarity across filtered content words.
3. `technical_term_overlap`: Proportion of claim technical n-grams found in the document.
4. `max_chunk_similarity`: Peak cosine similarity across individual sentences of the prior art.
5. `ipc_match`: Classification concordance score based on domain keyword alignment.
6. `cpc_match`: Subclass alignment score.
7. `claim_length_difference`: Normalized length difference between claim and prior-art claims.
8. `patent_age`: Years elapsed since publication.
9. `number_of_citations`: Prior citation count.
10. `number_of_claims`: Breadth of claims in the prior art document.
11. `number_of_inventors`: Team size associated with the disclosure.

---

## 🧠 6. Machine Learning Tech Stack

### SBERT (`sentence-transformers/all-MiniLM-L6-v2`)
Converts unstructured textual disclosures into 384-dimensional dense semantic vectors. Pre-caches corpus embeddings to `models/patent_embeddings.npy` for sub-second app startup.

### FAISS (`faiss-cpu`)
Employs an `IndexFlatIP` (Inner Product on L2-normalized embeddings) to retrieve the top candidate prior art records with mathematical exactness and sub-millisecond query execution.

### Supervised Classification (XGBoost 3.4)
Trained on 400 synthetic claim–prior art pairs to classify whether a retrieved document anticipates the claim (`1 = relevant prior art`, `0 = not relevant`).

### SHAP (SHapley Additive exPlanations)
Calculates local feature contribution values for each candidate, visualizing exactly which factors (e.g., high semantic similarity, keyword overlap, or IPC concordance) pushed the prediction towards high relevance.

---

## 📈 7. Empirical Model Evaluation (Held-Out Test Set: 20%)

All models were evaluated on the held-out test split (`random_state=42`) without hard-coded numbers:

| Algorithm | Test Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9750 | 1.0000 | 0.9444 | 0.9714 | 0.9893 |
| **Random Forest** | 0.9750 | 1.0000 | 0.9444 | 0.9714 | 0.9665 |
| **XGBoost (Best Model)** | 0.9625 | 0.9714 | 0.9444 | 0.9577 | 0.9678 |

---

## 🇮🇳 8. India-Specific Positioning & Future Roadmap

- **Current Prototype**: Employs Indian publication numbering conventions (`IN20...`), IPO office code structures, and IPC/CPC classifications common to Indian patent filings.
- **Future System**: Will integrate larger real-world Indian patent corpora and, where legally and technically accessible, incorporate examination records such as **First Examination Reports (FER)** and citations under Section 13 of the Indian Patents Act, 1970.

---

## ⚠️ 9. Academic Limitations & Disclaimer

1. **Non-Legal Determination**: This software is a machine learning prototype for academic research and technology transfer demonstration. It does **not** provide legal advice or definitive determinations of patentability under Section 2(1)(j) or Section 3 of the Indian Patents Act, 1970.
2. **Synthetic Data**: The demo corpus is synthetically generated for controlled ML experimentation and must not be cited as official Indian Patent Office data.

---

## 🚀 10. How to Run Locally

### Prerequisites
- Python 3.10 to 3.13
- pip

### Installation
```bash
# 1. Clone or navigate to the project directory
cd /d/Patent_Novelty_Checker

# 2. Install dependencies
pip install -r requirements.txt
```

### Launch Application
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 💡 11. Demo Invention Claim Ideas to Test

1. **Smart Helmet Fatigue Detection (Transportation)**:
   > *"A smart protective helmet detects rider fatigue using eye movement tracking and automatically sends an emergency alert upon collision."*
   > - Expected Result: **HIGH Novelty Risk** (Direct anticipatory prior art in corpus).

2. **Autonomous Agricultural Drone Spraying (Agriculture)**:
   > *"An autonomous agricultural drone equipped with multispectral cameras for vegetative stress detection and targeted electrostatic pesticide micro-spraying."*
   > - Expected Result: **HIGH Novelty Risk** (Direct agriculture drone prior art in corpus).

3. **Solar Panel Dry-Cleaning Robot (Clean Tech)**:
   > *"An autonomous robotic waterless dry cleaning apparatus for solar photovoltaic panels with optical soiling sensors and microfiber roller brushes."*
   > - Expected Result: **HIGH Novelty Risk** (Direct clean-tech prior art in corpus).

4. **Deep Space Quantum Gravitometer (Novel Invention)**:
   > *"A cryogenic space-based quantum optical gravitometer utilizing laser-cooled rubidium interferometry to detect micro-gravitational field fluctuations."*
   > - Expected Result: **LOW Novelty Risk** (Novel concept outside the demo corpus; zero high-relevance prior art).
