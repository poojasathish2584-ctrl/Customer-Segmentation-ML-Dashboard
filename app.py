import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import io

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for glassmorphism aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #F8F9FA
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1 {
        font-family: 'Inter', sans-serif;
        color: #1E3A8A;
        font-weight: 800;
    }
    h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #2C3E50;
    }
    .stButton>button {
        background-color: #4A90E2;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #357ABD;
        box-shadow: 0 4px 12px rgba(74, 144, 226, 0.3);
    }
    .metric-card {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid #E5E7EB;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #4A90E2;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6B7280;
        font-weight: 600;
        text-transform: uppercase;
    }
    .insight-card {
        background-color: #FFFFFF;
        border-left: 5px solid #4A90E2;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
</style>
""", unsafe_allow_html=True)

# Helper function for generating synthetic data if needed
def load_default_data():
    # Attempt to load raw CSV if exists, else create synthetic
    csv_path = "data/Mall_Customers.csv"
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception:
        # Generate inline synthetic data so Streamlit works out-of-the-box
        np.random.seed(42)
        n_samples = 200
        clusters = [
            [25, 5, 78, 7, 25, 4, 0.11],   # Low Income, High Spend
            [26, 5, 20, 6, 45, 10, 0.12],  # Low Income, Low Spend
            [55, 6, 49, 6, 42, 12, 0.40],  # Medium Income, Medium Spend
            [86, 10, 82, 7, 32, 5, 0.19],  # High Income, High Spend
            [88, 12, 17, 8, 41, 10, 0.18]   # High Income, Low Spend
        ]
        data = []
        customer_id = 1
        for income_mean, income_std, spend_mean, spend_std, age_mean, age_std, weight in clusters:
            size = int(n_samples * weight)
            if customer_id + size > n_samples + 1:
                size = (n_samples + 1) - customer_id
            income = np.clip(np.random.normal(income_mean, income_std, size), 15, 140)
            spend = np.clip(np.random.normal(spend_mean, spend_std, size), 1, 100)
            age = np.clip(np.random.normal(age_mean, age_std, size), 18, 70)
            gender = np.random.choice(["Male", "Female"], size, p=[0.44, 0.56])
            for i in range(size):
                data.append({
                    "CustomerID": customer_id,
                    "Gender": gender[i],
                    "Age": int(round(age[i])),
                    "Annual Income (k$)": int(round(income[i])),
                    "Spending Score (1-100)": int(round(spend[i]))
                })
                customer_id += 1
        while len(data) < n_samples:
            data.append({
                "CustomerID": customer_id,
                "Gender": np.random.choice(["Male", "Female"], p=[0.44, 0.56]),
                "Age": int(round(np.random.normal(40, 10))),
                "Annual Income (k$)": int(round(np.random.normal(60, 15))),
                "Spending Score (1-100)": int(round(np.random.normal(50, 15)))
            })
            customer_id += 1
        return pd.DataFrame(data)

# App Title & Header
st.title("🎯 Customer Segmentation ML Dashboard")
st.markdown("Analyze customer demographics, purchasing behavior, and train advanced Machine Learning clustering models interactively.")

# ----------------- SIDEBAR -----------------
st.sidebar.header("📁 Data Source & Options")

# Data selection
data_option = st.sidebar.selectbox(
    "Choose Dataset Source",
    ["Demo Dataset (Mall Customers)", "Upload Custom CSV"]
)

uploaded_file = None
if data_option == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

# Load Dataset
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Custom dataset loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
        df = load_default_data()
else:
    df = load_default_data()

# Data Preprocessing internally
# Handle missing & duplicates
df_clean = df.copy()
df_clean.dropna(inplace=True)
df_clean.drop_duplicates(inplace=True)

# Side-bar configuration
st.sidebar.header("🛠️ Feature Engineering & Scaling")
all_cols = df_clean.columns.tolist()

# Identify numeric columns for scaling
num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
if 'CustomerID' in num_cols:
    num_cols.remove('CustomerID')

features_selected = st.sidebar.multiselect(
    "Select Clustering Features",
    options=num_cols,
    default=['Annual Income (k$)', 'Spending Score (1-100)'] if all(c in num_cols for c in ['Annual Income (k$)', 'Spending Score (1-100)']) else num_cols[:2]
)

st.sidebar.header("🤖 Machine Learning Model Config")
k_val = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=10, value=5)

# Scaler
if len(features_selected) >= 2:
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_clean[features_selected])
else:
    st.error("Please select at least 2 numerical features for clustering in the sidebar.")
    st.stop()

# ----------------- MAIN PAGES / TABS -----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset Overview & EDA", 
    "🎯 K-Means Segmentation", 
    "📈 Advanced Model Comparison",
    "💡 Business Segment Insights"
])

# ----------------- TAB 1: OVERVIEW & EDA -----------------
with tab1:
    st.header("📊 Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df_clean.shape[0]}</div>
            <div class="metric-label">Total Customers</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df_clean.shape[1]}</div>
            <div class="metric-label">Features</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        null_count = df.isnull().sum().sum()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{null_count}</div>
            <div class="metric-label">Missing Values (Cleaned)</div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Data Sample")
    st.dataframe(df_clean.head(10), use_container_width=True)

    st.subheader("Statistical Description")
    st.dataframe(df_clean.describe(), use_container_width=True)

    st.subheader("Exploratory Visualizations")
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        # Interactive Distribution Plot
        dist_feature = st.selectbox("Select feature to view distribution:", num_cols)
        fig_dist = px.histogram(
            df_clean,
            x=dist_feature,
            title=f"Distribution of {dist_feature}",
            color_discrete_sequence=['#4A90E2'],
            template="plotly_white"
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
    with viz_col2:
        # Gender Distribution pie chart (if Gender column exists)
        if 'Gender' in df_clean.columns:
            fig_gender = px.pie(df_clean, names='Gender', hole=0.4,
                                title="Donut Chart of Gender Ratio",
                                color_discrete_sequence=["#FF9999", "#66B2FF"],
                                template="plotly_white")
            st.plotly_chart(fig_gender, use_container_width=True)
        else:
            st.warning("No 'Gender' column available in the dataset.")

    st.subheader("Feature Relationships & Correlation")
    rel_col1, rel_col2 = st.columns(2)
    
    with rel_col1:
        if len(num_cols) >= 2:
            x_ax = st.selectbox("Select X-Axis Feature:", num_cols, index=0)
            y_ax = st.selectbox("Select Y-Axis Feature:", num_cols, index=1 if len(num_cols)>1 else 0)
            hue_col = 'Gender' if 'Gender' in df_clean.columns else None
            
            fig_scatter = px.scatter(df_clean, x=x_ax, y=y_ax, color=hue_col, 
                                     title=f"{x_ax} vs {y_ax}", 
                                     color_discrete_sequence=["#FF9999", "#66B2FF"],
                                     opacity=0.7, size_max=15,
                                     template="plotly_white")
            st.plotly_chart(fig_scatter, use_container_width=True)
            
    with rel_col2:
        corr_matrix = df_clean[num_cols].corr()
        fig_heatmap = px.imshow(corr_matrix, text_auto=".2f", aspect="auto",
                                title="Correlation Heatmap",
                                color_continuous_scale=px.colors.diverging.RdBu_r,
                                template="plotly_white")
        st.plotly_chart(fig_heatmap, use_container_width=True)

# ----------------- TAB 2: K-MEANS SEGMENTATION -----------------
with tab2:
    st.header("🎯 K-Means Clustering")
    
    # Train model
    kmeans = KMeans(n_clusters=k_val, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_data)
    df_clean['Cluster'] = labels
    
    # Metrics
    sil = silhouette_score(scaled_data, labels)
    db_idx = davies_bouldin_score(scaled_data, labels)
    
    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{kmeans.inertia_:.2f}</div>
            <div class="metric-label">Inertia (WSS)</div>
        </div>
        """, unsafe_allow_html=True)
    with col_m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{sil:.4f}</div>
            <div class="metric-label">Silhouette Score</div>
        </div>
        """, unsafe_allow_html=True)
    with col_m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{db_idx:.4f}</div>
            <div class="metric-label">Davies-Bouldin Index</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.subheader("Clusters Visualization")
    
    km_col1, km_col2 = st.columns(2)
    
    with km_col1:
        # Plot 2D Cluster Scatter Plot
        # Map centroids back to original scale
        centroids = scaler.inverse_transform(kmeans.cluster_centers_)
        centroids_df = pd.DataFrame(centroids, columns=features_selected)
        centroids_df['Cluster'] = [f"Centroid {i}" for i in range(k_val)]
        
        # Format cluster labels
        df_clean['Cluster_Label'] = df_clean['Cluster'].apply(lambda x: f"Cluster {x}")
        
        fig_km = px.scatter(df_clean, x=features_selected[0], y=features_selected[1],
                            color='Cluster_Label', hover_data=all_cols,
                            title="2D Customer Segments Scatter Map",
                            color_discrete_sequence=px.colors.qualitative.Bold,
                            template="plotly_white")
        st.plotly_chart(fig_km, use_container_width=True)
        
    with km_col2:
        # Customer distribution per cluster
        cluster_counts = df_clean['Cluster_Label'].value_counts().rename_axis('Cluster').reset_index(name='Count')
        fig_counts = px.bar(cluster_counts, x='Cluster', y='Count', color='Cluster',
                            title="Number of Customers per Cluster Segment",
                            color_discrete_sequence=px.colors.qualitative.Bold,
                            template="plotly_white")
        st.plotly_chart(fig_counts, use_container_width=True)
        
    st.subheader("Interactive 3D Customer Segmentation Space")
    st.markdown("Use this 3D representation to rotate and inspect cluster cohesion across three dimensions.")
    
    # 3D Plotly Visualization (Age, Income, Spending score if they exist)
    dims_3d = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    available_3d = [c for c in dims_3d if c in df_clean.columns]
    
    if len(available_3d) >= 3:
        fig_3d = px.scatter_3d(df_clean, x='Age', y='Annual Income (k$)', z='Spending Score (1-100)',
                               color='Cluster_Label', symbol='Gender' if 'Gender' in df_clean.columns else None,
                               opacity=0.8, size_max=10,
                               title="3D Interactive Scatter Plot",
                               color_discrete_sequence=px.colors.qualitative.Bold)
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        st.plotly_chart(fig_3d, use_container_width=True)
    else:
        st.info("Additional numerical columns (Age, Annual Income, Spending Score) are required to build the 3D plot.")

# ----------------- TAB 3: ADVANCED MODEL COMPARISON -----------------
with tab3:
    st.header("📈 Advanced Model Comparison")
    st.markdown("Compare the performance of different clustering models on your scaled dataset.")
    
    comp_col1, comp_col2 = st.columns(2)
    
    with comp_col1:
        st.subheader("DBSCAN (Density-Based Spatial Clustering)")
        eps_val = st.slider("Epsilon (Eps)", min_value=0.1, max_value=2.0, value=0.4, step=0.05)
        min_samples_val = st.slider("Min Samples (MinPts)", min_value=2, max_value=15, value=5)
        
        dbscan = DBSCAN(eps=eps_val, min_samples=min_samples_val)
        db_labels = dbscan.fit_predict(scaled_data)
        df_clean['DBSCAN_Cluster'] = db_labels
        
        n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
        n_db_noise = list(db_labels).count(-1)
        
        st.write(f"**Detected Clusters**: {n_db_clusters} | **Noise Points (Outliers)**: {n_db_noise}")
        
        fig_db = px.scatter(df_clean, x=features_selected[0], y=features_selected[1],
                            color=df_clean['DBSCAN_Cluster'].astype(str),
                            title="DBSCAN Segmentation Map (Noise as '-1')",
                            color_discrete_sequence=px.colors.qualitative.Safe,
                            template="plotly_white")
        st.plotly_chart(fig_db, use_container_width=True)
        
    with comp_col2:
        st.subheader("Hierarchical Agglomerative Clustering")
        linkage_val = st.selectbox("Linkage Method", ["ward", "complete", "average", "single"])
        
        agg = AgglomerativeClustering(n_clusters=k_val, linkage=linkage_val)
        hc_labels = agg.fit_predict(scaled_data)
        df_clean['Hierarchical_Cluster'] = hc_labels
        
        fig_hc = px.scatter(df_clean, x=features_selected[0], y=features_selected[1],
                            color=df_clean['Hierarchical_Cluster'].astype(str),
                            title=f"Hierarchical Segments (Linkage: {linkage_val})",
                            color_discrete_sequence=px.colors.qualitative.Safe,
                            template="plotly_white")
        st.plotly_chart(fig_hc, use_container_width=True)

    st.subheader("Dimensionality Reduction: PCA (Principal Component Analysis)")
    st.markdown("Projecting scaled features onto two main PCA components to explain multidimensional separation.")
    
    pca_comps = min(scaled_data.shape[1], 3)
    pca = PCA(n_components=2, random_state=42)
    pca_transformed = pca.fit_transform(scaled_data)
    df_clean['PCA1'] = pca_transformed[:, 0]
    df_clean['PCA2'] = pca_transformed[:, 1]
    
    fig_pca = px.scatter(df_clean, x='PCA1', y='PCA2', color='Cluster_Label',
                         title="2D PCA Projection of Customer Clusters",
                         color_discrete_sequence=px.colors.qualitative.Bold,
                         template="plotly_white")
    st.plotly_chart(fig_pca, use_container_width=True)

# ----------------- TAB 4: BUSINESS INSIGHTS -----------------
with tab4:
    st.header("💡 Business Segment Analysis & Strategy")
    st.markdown("Interpret customer groups and review custom marketing recommendations.")
    
    # Calculate segment profiles dynamically
    cluster_profiles = df_clean.groupby('Cluster').agg({
        'Age': 'mean' if 'Age' in df_clean.columns else lambda x: 0,
        features_selected[0]: 'mean',
        features_selected[1]: 'mean',
        'Gender': (lambda x: (x == 'Female').mean() * 100) if 'Gender' in df_clean.columns else lambda x: 0,
        'CustomerID': 'count'
    }).rename(columns={'CustomerID': 'Count'})
    
    for c_id in sorted(df_clean['Cluster'].unique()):
        # Retrieve centroids
        profile = cluster_profiles.loc[c_id]
        n_cust = int(profile['Count'])
        income = profile[features_selected[0]]
        spend = profile[features_selected[1]]
        avg_age = profile['Age']
        female_pct = profile['Gender']
        
        # Segment label determinations
        if len(features_selected) >= 2 and 'Annual Income (k$)' in features_selected and 'Spending Score (1-100)' in features_selected:
            if income < 40 and spend < 40:
                name = "Sensible/Careful (Low Income, Low Spend)"
                char = "Budget-conscious, shopping only for absolute necessities. Low shopping impulse."
                strat = "Promote low-tier items, value bundles, and direct cash-savings incentives. Avoid marketing high-value items."
            elif income < 40 and spend > 60:
                name = "Careless/Impulsive (Low Income, High Spend)"
                char = "Younger buyers who spend freely on trends. High shopping frequency despite low budget."
                strat = "Leverage Instagram/TikTok micro-influencers, deploy flash sales, and promote buy-now-pay-later (BNPL) checkout options."
            elif income > 70 and spend < 40:
                name = "Miser/Conservative (High Income, Low Spend)"
                char = "Wealthy individuals with very low spending behaviors. Conservative, quality-centric, and risk-averse."
                strat = "Offer extensive product warranties, highlighting utility, quality craftsmanship, and investment value. Loyalty reward multipliers are useful."
            elif income > 70 and spend > 60:
                name = "Luxury/Spendthrifts (High Income, High Spend)"
                char = "High-income, high-spending elite customers. Brand loyalty is high if treated as VIPs."
                strat = "Deploy premium tier programs, early access to limited editions, personal shoppers, free expedited shipping, and premium gift boxes."
            else:
                name = "Standard/Average (Medium Income, Medium Spend)"
                char = "Middle-class consumers representing typical purchasing power. Moderate risk profile."
                strat = "Regular catalog newsletters, standard discount vouchers, bundle deals, and broad social campaigns."
        else:
            # Fallback segment name
            name = f"Cluster {c_id} (Generic)"
            char = f"Average stats: {features_selected[0]} = {income:.1f}, {features_selected[1]} = {spend:.1f}."
            strat = "Standard target campaign. Analyze feature values to refine."
            
        pct_base = (n_cust / len(df_clean)) * 100
        
        st.markdown(f"""
        <div class="insight-card">
            <h3>🔹 {name}</h3>
            <p><strong>Customer Size</strong>: {n_cust} customers ({pct_base:.1f}% of total base)</p>
            <p><strong>Averages</strong>: 
                Age: {f"{avg_age:.1f} years" if 'Age' in df_clean.columns else "N/A"} | 
                {features_selected[0]}: {f"${income:.1f}k" if 'Income' in features_selected[0] else f"{income:.1f}"} | 
                {features_selected[1]}: {f"{spend:.1f}/100" if 'Spending' in features_selected[1] else f"{spend:.1f}"} | 
                Gender: {f"{female_pct:.1f}% Female" if 'Gender' in df_clean.columns else "N/A"}
            </p>
            <p><strong>Behavioral Profile</strong>: {char}</p>
            <p><strong>🎯 Marketing Strategy Recommended</strong>: <em>{strat}</em></p>
        </div>
        """, unsafe_allow_html=True)

    # Allow downloading the clustered dataset
    st.subheader("📥 Export Clustered Dataset")
    towrite = io.BytesIO()
    df_clean.to_csv(towrite, index=False)
    towrite.seek(0)
    st.download_button(
        label="Download Clustered CSV",
        data=towrite,
        file_name="clustered_customers.csv",
        mime="text/csv"
    )
