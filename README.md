# Customer Segmentation using Machine Learning 🎯

An end-to-end Machine Learning and Data Visualization project that segments mall customers based on demographic data and purchasing behaviors. This project helps businesses identify target customer groups, optimize marketing campaigns, and design tailored customer retention programs.

## 📖 Project Overview
Customer segmentation is the process of partitioning a customer base into distinct, cohesive groups that share similar characteristics. By analyzing purchasing patterns, ages, and incomes, businesses can move away from "one-size-fits-all" marketing and instead focus on target strategies.

This repository features:
- A modular code architecture in Python for data preparation, modeling, and plotting.
- K-Means, DBSCAN, and Agglomerative Clustering implementation.
- Automated determination of optimal cluster size ($K$) using Silhouette Analysis and the Elbow Curve.
- Principal Component Analysis (PCA) for high-dimensional feature visualization.
- An interactive **Streamlit dashboard** for dynamic segmentation exploration.
- A fully documented **Jupyter Notebook** tutorial.

---

## 📁 Repository Structure
```
Customer-Segmentation/
│
├── data/
│   ├── Mall_Customers.csv             # Raw Customer Dataset
│   ├── Mall_Customers_Clustered.csv   # Processed Dataset with Cluster Labels
│   ├── kmeans_model.pkl               # Saved K-Means Scikit-Learn Model
│   ├── scaler.pkl                     # Saved StandardScaler Object
│   └── business_insights_report.txt   # Generated Business Strategy Report
│
├── notebooks/
│   └── CustomerSegmentation.ipynb     # Interactive Jupyter Notebook Tutorial
│
├── images/
│   ├── feature_distributions.png      # Numerical feature density plots
│   ├── gender_distribution.png        # Donut chart of customer genders
│   ├── correlation_heatmap.png        # Feature correlation matrix
│   ├── pairplot_matrix.png            # Pairwise relations colored by gender
│   ├── feature_boxplots.png           # Feature range comparison grouped by gender
│   ├── income_vs_spending_raw.png     # Scatter plot of raw data
│   ├── clustering_evaluation_curves.png # Elbow Curve & Silhouette Scores
│   ├── kmeans_segments.png            # 2D Scatter plot of final K-Means clusters
│   ├── cluster_customer_counts.png    # Bar chart of customer sizes per cluster
│   ├── age_vs_spending_segments.png   # Scatter plot of age vs spending segments
│   └── interactive_3d_segments.html   # Plotly Interactive 3D Scatter Plot
│
├── src/
│   ├── preprocessing.py               # Ingestion, cleaning, capping, and scaling
│   ├── clustering.py                  # Model training, PCA, and metrics
│   └── visualization.py               # Seaborn, Matplotlib, and Plotly charts
│
├── requirements.txt                   # List of Python dependencies
├── README.md                          # Repository Documentation (This file)
├── customer_segmentation.py           # Main orchestration pipeline script
└── app.py                             # Streamlit interactive dashboard web app
```

---

## 📊 Dataset Detail
The project uses the classic **Mall Customer Segmentation Dataset** containing demographic profiles of 200 customers:

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| **CustomerID** | Integer | Unique identifier for each customer |
| **Gender** | Categorical | Gender of the customer (`Male`/`Female`) |
| **Age** | Integer | Age of the customer in years (Range: 18 - 70) |
| **Annual Income (k$)** | Integer | Annual income of the customer in thousands of dollars (Range: 15 - 137) |
| **Spending Score (1-100)** | Integer | Score (1-100) assigned by the mall based on spending behavior |

---

## 🛠️ Technologies Used
- **Language**: Python 3.9+
- **Data Wrangling**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`
- **Model Serialization**: `joblib`
- **Visualization**: `matplotlib`, `seaborn`, `plotly`
- **Web Application**: `streamlit`
- **Notebook Environment**: `jupyter`

---

## 🚀 Installation & Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Customer-Segmentation.git
cd Customer-Segmentation
```

### 2. Set Up Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline
Run the full data science workflow from downloading data to training models and saving report charts:
```bash
python customer_segmentation.py
```
This automatically runs data preprocessing, trains K-Means (automatically choosing K=5), exports files into `data/`, and outputs visual files in `images/`.

### 5. Launch the Streamlit App
Launch the interactive web application dashboard to upload datasets, tune hyperparameters, and explore segments:
```bash
streamlit run app.py
```

---

## 🔬 Machine Learning Workflow

1. **Ingestion & Data Cleaning**: Fetches the dataset from raw URLs and validates schema. Checks for duplicate rows and missing cells.
2. **Outlier Mitigation**: Applies Interquartile Range (IQR) capping to limit the impact of extreme earnings (e.g. values exceeding $130k).
3. **Encoding & Feature Scaling**: Maps gender to binary (`0` or `1`) and applies `StandardScaler` to features.
4. **Hyperparameter Optimization**: Evaluates cluster sizes ($K \in [2, 10]$) using **Within-Cluster Sum of Squares (Inertia)** and **Silhouette Coefficient**.
5. **Model Fitting**: Fits K-Means on the standardized income and spending features.
6. **Dimensionality Reduction**: Evaluates high-dimensional boundaries using 2D PCA.

---

## 💡 Segmentation Analysis & Results

Based on K-Means ($K=5$), the customers are segmented into 5 distinct groups:

| Segment ID | Name | Count | Averages (Age / Income / Spend) | Target Strategy |
| :---: | :--- | :---: | :--- | :--- |
| **0** | **Standard/Average** | 81 (40.5%) | 42.7 yrs / \$55.3k / 49.5 score | General newsletters, product bundles, standard vouchers. |
| **1** | **Luxury/Spendthrifts** | 39 (19.5%) | 32.7 yrs / \$86.4k / 82.1 score | **High Value Target**: VIP clubs, personal shopper concierge, limited edition pre-releases. |
| **2** | **Careless/Impulsive** | 22 (11.0%) | 25.3 yrs / \$25.7k / 79.4 score | Flash sales, social influencer marketing, student promotions, BNPL credit options. |
| **3** | **Miser/Conservative** | 35 (17.5%) | 41.1 yrs / \$88.1k / 17.1 score | Extended warranties, emphasis on durability, value-back credit multipliers. |
| **4** | **Sensible/Careful** | 23 (11.5%) | 45.2 yrs / \$26.3k / 20.9 score | Discount sales, BOGO (Buy One Get One) promotions, essential utility targeting. |

### Model Metrics:
- **K-Means Silhouette Score**: **0.5555** (High cluster separation and cohesion)
- **Davies-Bouldin Index**: **0.5716** (Lower value represents better grouping)
- **Alternative Algorithms tested**:
  - **Hierarchical (Agglomerative)**: Silhouette score of **0.5546**
  - **DBSCAN**: Silhouette score of **0.4261**

---

## 🔮 Future Improvements
- **RFM Integration**: Incorporate Recency, Frequency, and Monetary value calculations from transaction logs.
- **Deep Learning Embeddings**: Train customer embeddings using Autoencoders for high-dimensional databases.
- **Dynamic Segment Tracking**: Implement tracking to monitor how customers transition between segments over time.
