# Customer Insights and Segmentation Using Machine Learning

## Project Overview

This project explores how machine learning can support **customer insights, marketing targeting, customer segmentation, and retail decision-making**.

The analysis was developed as a data science case study related to the type of customer and human-insights work performed in market intelligence and retail analytics.

Two different machine learning approaches are used:

* **Random Forest Classification** to predict customer response to a marketing campaign.
* **K-Means Clustering** to identify customer segments based on purchasing behaviour.

The project demonstrates both **supervised learning** and **unsupervised learning** and focuses on translating model results into practical business insights.

---

## Business Problem

Businesses collect large amounts of customer and transaction data but still need to understand:

* Which customers are more likely to respond to marketing campaigns?
* Which customer characteristics are most useful for predicting response?
* Can customers be grouped according to purchasing behaviour?
* How can these insights support targeting, retention, and retail decisions?

This project addresses these questions using two publicly available customer datasets.

---

## Datasets

### 1. Customer Personality Analysis

**Source:** Kaggle
https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis

The dataset contains:

* **2,240 customers**
* **29 attributes**
* Customer demographics
* Income
* Household information
* Product spending
* Purchase channels
* Previous campaign responses
* Marketing response (`Response`)

This dataset is used for the **Random Forest classification** analysis.

### 2. Online Retail II

**Source:** UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii

The dataset contains:

* **1,067,371 transactions**
* **8 original attributes**
* Invoice information
* Product information
* Quantity
* Transaction date
* Price
* Customer ID
* Country

This dataset is used for **customer segmentation with K-Means clustering**.

---

## Technologies Used

* Python
* Jupyter Notebook
* pandas
* NumPy
* Matplotlib
* scikit-learn


---

## Analysis 1: Random Forest Classification

### Objective

The first analysis predicts whether a customer will respond to a marketing campaign.

The target variable is:

`Response`

where:

* `0` = customer did not respond
* `1` = customer responded

### Preprocessing

The modelling pipeline:

* Handles missing numerical values using median imputation.
* Handles categorical variables using one-hot encoding.
* Uses an 80/20 stratified train-test split.
* Uses class weighting because campaign responses are imbalanced.

The final Random Forest model uses **300 decision trees**.

### Model Results

| Metric                 | Result |
| ---------------------- | -----: |
| Accuracy               |   0.89 |
| Balanced Accuracy      |  0.660 |
| ROC-AUC                |  0.886 |
| Precision – Responders |   0.88 |
| Recall – Responders    |   0.33 |
| F1-score – Responders  |   0.48 |

### Confusion Matrix

The model produced:

* **378** true negatives
* **22** true positives
* **3** false positives
* **45** false negatives

The model was therefore highly reliable when predicting that a customer would respond, but it missed a substantial number of actual responders.

### Most Important Features

The strongest predictors included:

1. Recency
2. Spending on meat products
3. Income
4. Wine spending
5. Gold-product spending

The results suggest that **recent customer activity, spending behaviour, and income contain useful information for marketing-response prediction**.

---

## Analysis 2: K-Means Customer Segmentation

### Objective

Online Retail II does not contain a predefined customer target variable.

Instead of predicting an existing label, K-Means clustering is used to discover groups of customers with similar purchasing behaviour.

Customer transactions are converted into **RFM features**:

* **Recency** – how recently the customer purchased
* **Frequency** – how often the customer purchased
* **Monetary** – how much the customer spent

After cleaning, the transaction dataset contained approximately **779,425 valid transactions**.

These transactions were aggregated into **5,878 unique customers**.

### Preprocessing

RFM variables were:

* Log-transformed to reduce the effect of highly skewed values.
* Standardised so Recency, Frequency, and Monetary could contribute fairly to distance calculations.

K-Means solutions from **2 to 8 clusters** were evaluated.

### Selecting the Number of Clusters

The final model selected:

**k = 2**

because it achieved the strongest evaluation results among the tested solutions:

| Metric               | Result |
| -------------------- | -----: |
| Silhouette Score     |  0.439 |
| Davies-Bouldin Index |  0.873 |

The results indicate a moderate but meaningful separation between customer groups.

---

## Customer Segments

| Measure               |  Cluster 0 | Cluster 1 |
| --------------------- | ---------: | --------: |
| Customers             |      3,558 |     2,320 |
| Median Recency        | 289.5 days |   24 days |
| Median Frequency      |          2 |         8 |
| Median Monetary Value |     415.80 |  2,861.49 |

### Cluster 0 – Less Active / Lower Value

Customers in this group:

* Purchased less recently
* Purchased less frequently
* Spent considerably less

These customers may be suitable for **re-engagement or reactivation campaigns**.

### Cluster 1 – Active / Higher Value

Customers in this group:

* Purchased much more recently
* Purchased more frequently
* Spent substantially more

These customers may be strong candidates for **loyalty, retention, and personalised marketing strategies**.

---

## Key Business Insights

The two models provide **complementary insights**.

**Random Forest answers:**

> Which customers appear more likely to respond to marketing?

**K-Means answers:**

> What different customer groups exist based on purchasing behaviour?

Together, the analyses could help organisations:

* Improve customer segmentation
* Prioritise likely campaign responders
* Identify high-value customers
* Re-engage inactive customers
* Personalise marketing campaigns
* Support customer retention
* Make more informed retail and marketing decisions

The models should support business decision-making rather than replace human judgement.

---

## Project Workflow

```text
Customer Data
     |
     +---------------------------+
     |                           |
Customer Personality       Online Retail II
     |                           |
Data Preprocessing         Transaction Cleaning
     |                           |
Random Forest              RFM Creation
Classification                  |
     |                      Log Transformation
Campaign Response           + Standardisation
Prediction                       |
     |                       K-Means Clustering
     |                           |
Feature Importance          Customer Segments
     |                           |
     +-------------+-------------+
                   |
             Business Insights
```

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install the required packages

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
```

### 3. Download the datasets

Download:

* `marketing_campaign.csv`
* `online_retail_II.xlsx`

Place both files in the same directory as the notebook.

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Individual task part 1 code.ipynb
```

Then select:

**Kernel → Restart & Run All**

---

## Repository Structure

```text
customer-insights-segmentation/
│
├── Individual task part 1 code.ipynb
├── README.md
│
└── data/
    └── Dataset files or download instructions
```

> The large Online Retail II dataset may be excluded from the repository and downloaded directly from the UCI Machine Learning Repository instead.

---

## Limitations

* The datasets originate from specific customer and retail contexts and may not generalise directly to other markets.
* The marketing response dataset is imbalanced, which reduces the model's ability to identify all responders.
* K-Means requires the number of clusters to be selected and simplifies customer behaviour into discrete groups.
* Feature importance indicates predictive usefulness but does not demonstrate causation.
* The results should therefore be interpreted as decision-support insights rather than guaranteed business outcomes.

---

## Conclusion

This project demonstrates how machine learning can convert customer and transaction data into useful business insights.

Random Forest provides predictive insights into **marketing campaign response**, while K-Means identifies **distinct purchasing-behaviour segments**.

Combining prediction and segmentation provides a broader understanding of customers and can support improved **targeting, retention, customer engagement, and data-driven retail decision-making**.

---

## Author

Mahish Gayathri Raajdevananth

Data science case studies
RMIT University
