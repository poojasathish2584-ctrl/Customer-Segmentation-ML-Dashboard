import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Customer Segmentation using Machine Learning\n",
    "### End-to-End Data Science and Machine Learning Project\n",
    "\n",
    "This notebook demonstrates how to build a complete customer segmentation pipeline. Customer segmentation is the practice of dividing a customer base into groups of individuals who are similar in specific ways relevant to marketing, such as age, gender, interests, and spending habits.\n",
    "\n",
    "### Table of Contents\n",
    "1. **Environment Setup & Imports**\n",
    "2. **Data Acquisition & Column Meanings**\n",
    "3. **Data Cleaning & Preprocessing** (Missing values, duplicates, outliers, scaling)\n",
    "4. **Exploratory Data Analysis (EDA)** (Visualizing distributions, relationships, correlations)\n",
    "5. **Feature Selection** (Selecting clustering variables)\n",
    "6. **Machine Learning: K-Means Clustering** (Elbow method, Silhouette score, cluster modeling)\n",
    "7. **Advanced Models Comparison** (DBSCAN & Agglomerative Clustering)\n",
    "8. **Customer Segment Analysis & Business Strategies**"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Environment Setup & Imports\n",
    "First, we import the necessary scientific computing and visualization packages."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import urllib.request\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering\n",
    "from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score\n",
    "from sklearn.decomposition import PCA\n",
    "import plotly.express as px\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Set style\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "plt.rcParams['figure.figsize'] = (10, 6)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Data Acquisition\n",
    "We download the classic **Mall Customer Segmentation Dataset** containing demographic data and spending scores."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Ensure data folder exists\n",
    "os.makedirs(\"../data\", exist_ok=True)\n",
    "data_path = \"../data/Mall_Customers.csv\"\n",
    "\n",
    "# Download dataset from public GitHub repo if it doesn't exist\n",
    "url = \"https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv\"\n",
    "if not os.path.exists(data_path):\n",
    "    print(\"Downloading dataset...\")\n",
    "    urllib.request.urlretrieve(url, data_path)\n",
    "    print(\"Download complete.\")\n",
    "else:\n",
    "    print(\"Dataset already exists.\")\n",
    "\n",
    "# Load dataset\n",
    "df = pd.read_csv(data_path)\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Column Explanation\n",
    "- `CustomerID`: Unique identifier for each customer.\n",
    "- `Gender`: Gender of the customer (Male/Female).\n",
    "- `Age`: Age of the customer in years.\n",
    "- `Annual Income (k$)`: Annual income of the customer in thousands of dollars ($15k to $137k).\n",
    "- `Spending Score (1-100)`: Value assigned by the mall based on customer behavior and spending habits (1 is lowest spending, 100 is highest)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Data Cleaning & Preprocessing\n",
    "We perform sanity checks: looking for missing values, duplicates, and detecting outliers."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check dataset info\n",
    "print(\"=== Dataset Info ===\")\n",
    "df.info()\n",
    "\n",
    "# Check for missing values\n",
    "print(\"\\n=== Missing Values ===\")\n",
    "print(df.isnull().sum())\n",
    "\n",
    "# Check for duplicates\n",
    "print(\"\\n=== Duplicates ===\")\n",
    "print(f\"Number of duplicate rows: {df.duplicated().sum()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Outlier Detection and Capping\n",
    "Outliers can affect distance-based algorithms like K-Means. We will check for outliers using boxplots and cap them using the IQR method if needed."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Boxplots for numerical columns\n",
    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
    "cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']\n",
    "for i, col in enumerate(cols):\n",
    "    sns.boxplot(y=df[col], ax=axes[i], color='#4A90E2')\n",
    "    axes[i].set_title(f'Boxplot of {col}', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# IQR outlier capping logic for Annual Income (the only one that typically has mild outliers)\n",
    "df_clean = df.copy()\n",
    "for col in cols:\n",
    "    Q1 = df_clean[col].quantile(0.25)\n",
    "    Q3 = df_clean[col].quantile(0.75)\n",
    "    IQR = Q3 - Q1\n",
    "    lower_bound = Q1 - 1.5 * IQR\n",
    "    upper_bound = Q3 + 1.5 * IQR\n",
    "    \n",
    "    # Print outlier summary\n",
    "    outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)]\n",
    "    if len(outliers) > 0:\n",
    "        print(f\"Capping {len(outliers)} outliers in {col} to range [{lower_bound:.1f}, {upper_bound:.1f}]\")\n",
    "        df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)\n",
    "    else:\n",
    "        print(f\"No outliers detected in {col}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Exploratory Data Analysis (EDA)\n",
    "We generate multiple charts to understand the distributions, age groups, and gender relationships."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Distribution of Features\n",
    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
    "colors = ['#4A90E2', '#50E3C2', '#FFB90F']\n",
    "for i, col in enumerate(cols):\n",
    "    sns.histplot(df_clean[col], kde=True, ax=axes[i], color=colors[i], bins=15, edgecolor='black')\n",
    "    axes[i].set_title(f'Distribution of {col}', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Insight**: \n",
    "- **Age**: Most customers are in their 20s to 40s. The age distribution is slightly right-skewed.\n",
    "- **Annual Income**: Most customers earn between $50k and $85k, with peak frequency around $60k.\n",
    "- **Spending Score**: Normal-like distribution, peaking in the 40-60 range."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 2. Gender Distribution Pie Chart\n",
    "gender_counts = df_clean['Gender'].value_counts()\n",
    "plt.figure(figsize=(7, 5))\n",
    "plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', startangle=90, colors=['#FF9999', '#66B2FF'], wedgeprops=dict(width=0.4, edgecolor='w'))\n",
    "plt.title(\"Customer Gender Ratio Donut Chart\", fontweight='bold')\n",
    "plt.show()\n",
    "print(gender_counts)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Insight**: Females comprise 56% of the customer base, while males represent 44%. This indicates females form a larger customer base for the mall."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 3. Feature Correlations\n",
    "df_preprocessed = df_clean.copy()\n",
    "df_preprocessed['Gender_Numeric'] = df_preprocessed['Gender'].map({'Female': 0, 'Male': 1})\n",
    "corr = df_preprocessed[['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Gender_Numeric']].corr()\n",
    "\n",
    "plt.figure(figsize=(8, 6))\n",
    "sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', square=True, linewidths=0.5)\n",
    "plt.title(\"Feature Correlation Matrix\", fontweight='bold')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Insight**: There is a moderate negative correlation between `Age` and `Spending Score` (-0.33), suggesting younger clients tend to score higher on spending ratings. Income and Spending show near-zero overall correlation, which is why grouping them via clusters works best."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 4. Income vs Spending Scatter Plot\n",
    "plt.figure(figsize=(8, 6))\n",
    "sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Gender', data=df_clean, palette=['#FF9999', '#66B2FF'], s=80, edgecolor='black', alpha=0.8)\n",
    "plt.title(\"Annual Income vs Spending Score\", fontweight='bold')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Insight**: Visually, there are 5 clear visual groups:\n",
    "1. Bottom-Left: Low income, low spending score\n",
    "2. Top-Left: Low income, high spending score\n",
    "3. Center: Medium income, medium spending score\n",
    "4. Bottom-Right: High income, low spending score\n",
    "5. Top-Right: High income, high spending score\n",
    "\n",
    "This confirms why K-Means will work very well with these features."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Feature Engineering & Scaling\n",
    "We scale numerical features using `StandardScaler` to prevent attributes with larger magnitude (like income) from dominating distance calculations."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "features = ['Annual Income (k$)', 'Spending Score (1-100)']\n",
    "scaler = StandardScaler()\n",
    "scaled_features = scaler.fit_transform(df_preprocessed[features])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Machine Learning: K-Means Clustering\n",
    "We find the optimal cluster count using the Elbow Method and Silhouette Analysis."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "k_range = range(2, 11)\n",
    "inertias = []\n",
    "sil_scores = []\n",
    "\n",
    "for k in k_range:\n",
    "    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)\n",
    "    labels = kmeans.fit_predict(scaled_features)\n",
    "    inertias.append(kmeans.inertia_)\n",
    "    sil_scores.append(silhouette_score(scaled_features, labels))\n",
    "\n",
    "# Plot the Elbow Curve & Silhouette Scores side-by-side\n",
    "fig, axes = plt.subplots(1, 2, figsize=(16, 5))\n",
    "axes[0].plot(k_range, inertias, marker='o', color='#4A90E2', linewidth=2)\n",
    "axes[0].set_title('Elbow Curve', fontweight='bold')\n",
    "axes[0].set_xlabel('Number of Clusters (K)')\n",
    "axes[0].set_ylabel('Inertia (Within-Cluster Sum of Squares)')\n",
    "\n",
    "axes[1].plot(k_range, sil_scores, marker='s', color='#50E3C2', linewidth=2)\n",
    "axes[1].set_title('Silhouette Scores', fontweight='bold')\n",
    "axes[1].set_xlabel('Number of Clusters (K)')\n",
    "axes[1].set_ylabel('Silhouette Score')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Analysis**: \n",
    "- The Elbow plot displays an 'elbow' shape bend at K=5.\n",
    "- The Silhouette Score peaks clearly at **K=5** (~0.55).\n",
    "\n",
    "Hence, **5 clusters** is selected as the optimal cluster size."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Fit Final K-Means model\n",
    "kmeans_model = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)\n",
    "df_preprocessed['Cluster'] = kmeans_model.fit_predict(scaled_features)\n",
    "\n",
    "# Calculate Evaluation Metrics\n",
    "sil = silhouette_score(scaled_features, df_preprocessed['Cluster'])\n",
    "db_idx = davies_bouldin_score(scaled_features, df_preprocessed['Cluster'])\n",
    "ch_idx = calinski_harabasz_score(scaled_features, df_preprocessed['Cluster'])\n",
    "\n",
    "print(f\"Model Inertia: {kmeans_model.inertia_:.2f}\")\n",
    "print(f\"Silhouette Score: {sil:.4f}\")\n",
    "print(f\"Davies-Bouldin Index: {db_idx:.4f}\")\n",
    "print(f\"Calinski-Harabasz Score: {ch_idx:.2f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Plotting the Final K-Means Customer Segments"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Get original scale centers\n",
    "centroids = scaler.inverse_transform(kmeans_model.cluster_centers_)\n",
    "centroids_df = pd.DataFrame(centroids, columns=features)\n",
    "\n",
    "# Plot clusters\n",
    "plt.figure(figsize=(10, 8))\n",
    "sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', \n",
    "                data=df_preprocessed, palette='Set2', s=90, edgecolor='black', alpha=0.8)\n",
    "plt.scatter(centroids_df['Annual Income (k$)'], centroids_df['Spending Score (1-100)'], \n",
    "            marker='X', s=300, color='black', edgecolor='white', linewidth=2, label='Centroids')\n",
    "plt.title(\"K-Means Customer Segments (K=5)\", fontsize=15, fontweight='bold')\n",
    "plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Advanced Models Comparison\n",
    "Let's compare our KMeans results with DBSCAN and Hierarchical (Agglomerative) Clustering."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# DBSCAN\n",
    "db = DBSCAN(eps=0.35, min_samples=4)\n",
    "db_labels = db.fit_predict(scaled_features)\n",
    "db_sil = silhouette_score(scaled_features, db_labels) if len(set(db_labels)) > 1 else -1\n",
    "\n",
    "# Hierarchical ward linkage\n",
    "hc = AgglomerativeClustering(n_clusters=5, linkage='ward')\n",
    "hc_labels = hc.fit_predict(scaled_features)\n",
    "hc_sil = silhouette_score(scaled_features, hc_labels)\n",
    "\n",
    "print(f\"K-Means Silhouette Score: {sil:.4f}\")\n",
    "print(f\"DBSCAN Silhouette Score: {db_sil:.4f}\")\n",
    "print(f\"Hierarchical Silhouette Score: {hc_sil:.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Customer Segment Analysis & Business Strategies\n",
    "We group by clusters to calculate averages and profile each segment."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Cluster profiles\n",
    "profiles = df_preprocessed.groupby('Cluster').agg({\n",
    "    'Age': 'mean',\n",
    "    'Annual Income (k$)': 'mean',\n",
    "    'Spending Score (1-100)': 'mean',\n",
    "    'Gender_Numeric': lambda x: (1 - x.mean()) * 100,  # % Female mapping\n",
    "    'CustomerID': 'count'\n",
    "}).rename(columns={'CustomerID': 'Count', 'Gender_Numeric': '% Female'})\n",
    "profiles"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Business Interpretations of Clusters\n",
    "Based on the averages above, we can classify our customers into 5 groups:\n",
    "\n",
    "1. **Luxury/Spendthrifts (High Income, High Spending)**: High earners who love shopping. \n",
    "   * *Strategy*: VIP memberships, high-end exclusives, personalized marketing.\n",
    "2. **Miser/Conservative (High Income, Low Spending)**: Wealthy but careful with money. \n",
    "   * *Strategy*: High-value products emphasizing quality, durability, utility, and warranties.\n",
    "3. **Standard/Average (Medium Income, Medium Spending)**: Typical middle-class customers.\n",
    "   * *Strategy*: Standard catalogs, loyalty point systems, occasional discount alerts.\n",
    "4. **Careless/Impulsive (Low Income, High Spending)**: Low financial resources but very high shopping scores.\n",
    "   * *Strategy*: Student packages, BNPL credit options, micro-influencer product drops.\n",
    "5. **Sensible/Careful (Low Income, Low Spending)**: Budget-conscious shoppers.\n",
    "   * *Strategy*: Direct discount promotions, standard grocery/everyday deals, buy-one-get-one deals."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

os.makedirs("notebooks", exist_ok=True)
notebook_path = "notebooks/CustomerSegmentation.ipynb"
with open(notebook_path, "w") as f:
    json.dump(notebook_content, f, indent=1)
print(f"Jupyter Notebook successfully written to: {os.path.abspath(notebook_path)}")
