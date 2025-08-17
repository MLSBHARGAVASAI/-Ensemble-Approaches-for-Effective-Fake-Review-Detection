# Ensemble Approaches for Effective Fake Review Detection

## Overview
This project demonstrates the use of **ensemble methods combining Machine Learning (ML) and Deep Learning (DL)** techniques to detect fake reviews effectively. By leveraging the strengths of both traditional ML models and modern DL architectures, we aim to achieve higher accuracy, precision, recall, and F1 scores in detecting fraudulent reviews.

The project uses:
- **Machine Learning Models:** Random Forest (RF), Support Vector Machine (SVM)  
- **Deep Learning Models:** Long Short-Term Memory (LSTM), Gated Recurrent Unit (GRU)  
- **Ensemble Strategies:** Weighted combination of ML and DL predictions to enhance performance.

---

## Dataset
The dataset contains **2,501 UK-based reviews** from supermarkets and Amazon, with **32 columns** including review text, ratings, verified purchase labels, and other metadata. It supports both ML and DL models.  

You can access the dataset here: [Kaggle - Amazon Review Dataset](https://www.kaggle.com/datasets/bhargavasaimacharla/amazon-review-dataset)

Preprocessing includes:
- Cleaning and tokenization  
- Padding sequences for DL models  
- Vectorization (TF-IDF) for ML models  

> The dataset can be replaced with any text review dataset for experimentation.

---

## Methodology

1. **Preprocessing**
   - Text cleaning and normalization  
   - Tokenization and sequence padding for LSTM/GRU  
   - TF-IDF vectorization for RF and SVM  

2. **Model Training**
   - **Random Forest:** `n_estimators=100`, trained on TF-IDF features  
   - **SVM:** Linear kernel, probability estimates enabled  
   - **LSTM:** Bidirectional layers with 128 and 64 units  
   - **GRU:** Bidirectional layers with 100 and 50 units  
   - Early stopping used for DL models to prevent overfitting  

3. **Ensemble Approach**
   - Weighted averaging of ML and DL predicted probabilities  
   - Example: 50% ML + 50% DL  
   - Final prediction threshold: 0.5  

---

## Performance Metrics

| Model           | Accuracy | Precision | Recall | F1 Score |
|-----------------|---------|----------|-------|----------|
| Random Forest   | 0.9142  | 0.8899   | 0.9765| 0.9312   |
| SVM             | 0.9082  | 0.9038   | 0.9463| 0.9246   |
| LSTM            | 0.9122  | 0.9045   | 0.9530| 0.9281   |
| GRU             | 0.8942  | 0.8990   | 0.9262| 0.9124   |
| RF + LSTM       | 0.9122  | 0.9045   | 0.9530| 0.9281   |
| SVM + LSTM      | 0.9102  | 0.9016   | 0.9530| 0.9266   |
| RF + GRU        | 0.9242  | 0.9114   | 0.9664| 0.9381   |
| SVM + GRU       | 0.9082  | 0.9091   | 0.9396| 0.9241   |

> Ensemble methods, especially **RF + GRU**, showed the best performance across all metrics.

---

## Visualization
- Line plots to compare Accuracy, Precision, Recall, and F1 Score among models  
- Pie charts to illustrate metric distributions across models  

---

## Installation
1. Clone the repository:
```bash
git clone https://github.com/<your-username>/<your-repo>.git
