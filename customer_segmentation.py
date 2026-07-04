import os
import joblib
import pandas as pd
import numpy as np

# Import our custom modular src modules
from src.preprocessing import get_dataset, clean_data, handle_outliers, encode_categorical, scale_features
from src.clustering import find_optimal_k, fit_kmeans, fit_dbscan, fit_hierarchical, apply_pca, evaluate_clustering_metrics
from src.visualization import (
    plot_distributions, plot_gender_distribution, plot_correlation_heatmap,
    plot_pairplot, plot_boxplots, plot_income_vs_spending_scatter,
    plot_elbow_and_silhouette, plot_kmeans_clusters, plot_cluster_distribution,
    plot_age_vs_spending_clusters, plot_interactive_3d
)

def run_segmentation_pipeline():
    print("=" * 60)
    print("CUSTOMER SEGMENTATION MACHINE LEARNING PIPELINE START")
    print("=" * 60)
    
    # 1. Dataset Ingestion
    print("\n--- Step 1: Loading Dataset ---")
    df_raw = get_dataset()
    print(f"Dataset shape: {df_raw.shape}")
    print("\nDataset columns explanation:")
    column_explanations = {
        "CustomerID": "Unique identifier assigned to each customer.",
        "Gender": "Gender of the customer (Male/Female). Affects preferences and purchasing behavior.",
        "Age": "Age of the customer in years. Helps identify life stage and purchasing capacity.",
        "Annual Income (k$)": "Annual income of the customer in thousands of dollars. Measures purchasing power.",
        "Spending Score (1-100)": "Score assigned by the mall based on customer behavior and spending patterns. Measures customer value."
    }
    for col, explanation in column_explanations.items():
        print(f" - {col}: {explanation}")
        
    print("\nFirst 5 rows of raw dataset:")
    print(df_raw.head())
    
    # 2. Data Preprocessing
    print("\n--- Step 2: Data Preprocessing ---")
    # Clean duplicates & check null values
    df_cleaned = clean_data(df_raw)
    
    # Outlier handling (on Age, Income, Spending Score)
    numerical_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    df_cleaned = handle_outliers(df_cleaned, numerical_cols)
    
    # Encode categorical variable 'Gender'
    df_preprocessed = encode_categorical(df_cleaned)
    
    # 3. Exploratory Data Analysis (EDA)
    print("\n--- Step 3: Exploratory Data Analysis (EDA) ---")
    print("Generating and saving professional visualizations...")
    
    # Generate images directory
    images_dir = "images"
    os.makedirs(images_dir, exist_ok=True)
    
    plot_distributions(df_preprocessed, save_dir=images_dir)
    plot_gender_distribution(df_preprocessed, save_dir=images_dir)
    plot_correlation_heatmap(df_preprocessed, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Gender_Numeric'], save_dir=images_dir)
    plot_pairplot(df_preprocessed, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)'], hue='Gender', save_dir=images_dir)
    plot_boxplots(df_preprocessed, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)'], save_dir=images_dir)
    plot_income_vs_spending_scatter(df_preprocessed, save_dir=images_dir)
    
    # 4. Feature Selection & Feature Scaling
    print("\n--- Step 4: Feature Selection & Scaling ---")
    # For customer segmentation, the two most critical dimensions of purchasing behavior are:
    # 1. Annual Income (representing purchasing power)
    # 2. Spending Score (representing spending frequency/magnitude)
    # Selecting these features allows for actionable customer segmentation maps.
    features_to_scale = ['Annual Income (k$)', 'Spending Score (1-100)']
    print(f"Selected features for clustering: {features_to_scale}")
    print("Reason: Annual Income represents the customer's financial capacity, and Spending Score represents their shopping engagement. Together, they create a two-dimensional grid of buying behavior that is highly actionable for target marketing.")
    
    scaled_data, scaler = scale_features(df_preprocessed, features_to_scale)
    
    # Save the scaler
    scaler_path = "data/scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    # 5. Machine Learning - K-Means Clustering
    print("\n--- Step 5: Machine Learning - K-Means Clustering ---")
    k_values, inertias, sil_scores, optimal_k = find_optimal_k(scaled_data, max_k=10)
    
    # Plot Elbow Curve and Silhouette Scores
    plot_elbow_and_silhouette(k_values, inertias, sil_scores, optimal_k, save_dir=images_dir)
    
    # Fit KMeans with the optimal number of clusters
    kmeans_model, labels = fit_kmeans(scaled_data, optimal_k)
    
    # Add labels back to the dataframe
    df_preprocessed['Cluster'] = labels
    
    # Save the trained model
    model_path = "data/kmeans_model.pkl"
    joblib.dump(kmeans_model, model_path)
    print(f"Trained KMeans model saved to {model_path}")
    
    # 6. Evaluation metrics
    print("\n--- Step 6: Model Evaluation ---")
    metrics = evaluate_clustering_metrics(scaled_data, labels)
    print(f"Inertia (Within-Cluster Sum of Squares): {kmeans_model.inertia_:.2f}")
    print(f"Silhouette Score (Cohesion & Separation): {metrics['silhouette']:.4f}")
    print(f"Davies-Bouldin Index (Cluster Similarity): {metrics['davies_bouldin']:.4f}")
    print(f"Calinski-Harabasz Index (Variance Ratio): {metrics['calinski_harabasz']:.2f}")
    
    # 7. Cluster Centers and Segment Profiling
    print("\n--- Step 7: Cluster Profiling & Business Analysis ---")
    # Get cluster centroids in the original feature space
    centroids_scaled = kmeans_model.cluster_centers_
    centroids_original = scaler.inverse_transform(centroids_scaled)
    
    centers_df = pd.DataFrame(centroids_original, columns=features_to_scale)
    centers_df['Cluster'] = range(optimal_k)
    print("Cluster Centers (Centroids in raw values):")
    print(centers_df)
    
    # Draw K-Means Segment Visualizations
    plot_kmeans_clusters(df_preprocessed, 'Cluster', centers_df, save_dir=images_dir)
    plot_cluster_distribution(df_preprocessed, 'Cluster', save_dir=images_dir)
    plot_age_vs_spending_clusters(df_preprocessed, 'Cluster', save_dir=images_dir)
    
    # Create 3D interactive Plotly visualization using Age, Income, Spending
    # For the 3D plot, we can include Age, which was not used in the 2D cluster model but is valuable context
    plot_interactive_3d(df_preprocessed, 'Cluster', save_dir=images_dir)
    
    # Profile each cluster dynamically and write business report
    insights = []
    print("\nProfiling Customer Segments:")
    
    # Calculate group averages for all features
    cluster_profiles = df_preprocessed.groupby('Cluster').agg({
        'Age': 'mean',
        'Annual Income (k$)': 'mean',
        'Spending Score (1-100)': 'mean',
        'Gender': lambda x: (x == 'Female').mean() * 100,  # % Female
        'CustomerID': 'count'
    }).rename(columns={'CustomerID': 'Count', 'Gender': '% Female'})
    
    # Define Segment characteristics & strategy dynamically based on centroids
    for idx, row in centers_df.iterrows():
        c_id = int(row['Cluster'])
        income = row['Annual Income (k$)']
        spend = row['Spending Score (1-100)']
        
        # Profile statistics
        profile = cluster_profiles.loc[c_id]
        n_cust = int(profile['Count'])
        avg_age = profile['Age']
        female_pct = profile['% Female']
        
        # Determine labels based on thresholds
        if income < 40 and spend < 40:
            segment_name = "Sensible/Careful (Low Income, Low Spend)"
            characteristics = "Cautious buyers who are budget-conscious and have low spending propensity."
            strategy = "Focus on essential value products, budget packages, and high-utility items. Avoid premium offers."
        elif income < 40 and spend > 60:
            segment_name = "Careless/Impulsive (Low Income, High Spend)"
            characteristics = "Typically younger customers who shop impulsively despite lower income. Highly responsive to fashion trends."
            strategy = "Target with flash sales, student discounts, social media marketing, and buy-now-pay-later (BNPL) schemes."
        elif income > 70 and spend < 40:
            segment_name = "Miser/Conservative (High Income, Low Spend)"
            characteristics = "High-income earners who are extremely conservative spenders. Quality-driven but highly price-alert."
            strategy = "Promote long-term value, warranties, customer loyalty points, and cash-back rewards. Pitch investments rather than luxury."
        elif income > 70 and spend > 60:
            segment_name = "Luxury/Spendthrifts (High Income, High Spend)"
            characteristics = "Top-tier customers with strong purchasing power and active shopping habits. Key revenue drivers."
            strategy = "Invite to VIP lists, premium memberships, sneak peeks of new collections, personalized concierges, and high-end services."
        else:
            segment_name = "Standard/Average (Medium Income, Medium Spend)"
            characteristics = "Balanced customers representing the largest population density. Reliable and moderate shopping frequency."
            strategy = "Deploy general marketing campaigns, standard discount coupons, newsletter updates, and product bundles."
            
        segment_info = {
            "Cluster ID": c_id,
            "Name": segment_name,
            "Size": n_cust,
            "Percentage": (n_cust / len(df_preprocessed)) * 100,
            "Avg Age": avg_age,
            "Avg Income": income,
            "Avg Spend": spend,
            "Female %": female_pct,
            "Characteristics": characteristics,
            "Strategy": strategy
        }
        insights.append(segment_info)
        
        # Print to console
        print("-" * 50)
        print(f"Segment {c_id}: {segment_name}")
        print(f"  Count: {n_cust} customers ({segment_info['Percentage']:.1f}%)")
        print(f"  Averages - Age: {avg_age:.1f} years | Income: ${income:.1f}k | Spending Score: {spend:.1f}/100")
        print(f"  Gender Ratio: {female_pct:.1f}% Female")
        print(f"  Characteristics: {characteristics}")
        print(f"  Marketing Strategy: {strategy}")
        
    print("-" * 50)
    
    # 8. Bonus Features: Comparison with DBSCAN and Hierarchical
    print("\n--- Step 8: Bonus - Alternative Clustering Algorithms Comparison ---")
    
    # DBSCAN
    db_labels = fit_dbscan(scaled_data, eps=0.35, min_samples=4)[1]
    db_metrics = evaluate_clustering_metrics(scaled_data, db_labels)
    print(f"  DBSCAN Silhouette Score: {db_metrics['silhouette']:.4f}")
    
    # Hierarchical
    hc_labels = fit_hierarchical(scaled_data, n_clusters=optimal_k)[1]
    hc_metrics = evaluate_clustering_metrics(scaled_data, hc_labels)
    print(f"  Hierarchical Silhouette Score: {hc_metrics['silhouette']:.4f}")
    
    # Dimensionality Reduction with PCA
    pca_data, pca = apply_pca(scaled_data, n_components=2)
    df_preprocessed['PCA1'] = pca_data[:, 0]
    df_preprocessed['PCA2'] = pca_data[:, 1]
    
    # 9. Save Results
    print("\n--- Step 9: Exporting Project Deliverables ---")
    # Save clustered CSV
    output_csv = "data/Mall_Customers_Clustered.csv"
    df_preprocessed.to_csv(output_csv, index=False)
    print(f"Clustered customer dataset saved to {output_csv}")
    
    # Save Business Insights Report
    report_path = "data/business_insights_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("BUSINESS INSIGHTS & CUSTOMER SEGMENTATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total Customers Analyzed: {len(df_preprocessed)}\n")
        f.write(f"Optimal Clusters Identified: {optimal_k}\n\n")
        f.write("Clustering Model Evaluation:\n")
        f.write(f" - K-Means Inertia: {kmeans_model.inertia_:.2f}\n")
        f.write(f" - Silhouette Score: {metrics['silhouette']:.4f}\n")
        f.write(f" - Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}\n")
        f.write(f" - Calinski-Harabasz Index: {metrics['calinski_harabasz']:.2f}\n\n")
        
        f.write("=" * 60 + "\n")
        f.write("CUSTOMER SEGMENT PROFILES\n")
        f.write("=" * 60 + "\n")
        
        for ins in insights:
            f.write(f"\nCluster ID {ins['Cluster ID']}: {ins['Name']}\n")
            f.write(f"--------------------------------------------------\n")
            f.write(f"Customer Count: {ins['Size']} ({ins['Percentage']:.1f}% of base)\n")
            f.write(f"Averages:\n")
            f.write(f" - Age: {ins['Avg Age']:.1f} years\n")
            f.write(f" - Annual Income: ${ins['Avg Income']:.1f}k\n")
            f.write(f" - Spending Score: {ins['Avg Spend']:.1f}/100\n")
            f.write(f" - Gender: {ins['Female %']:.1f}% Female, {100 - ins['Female %']:.1f}% Male\n")
            f.write(f"Key Characteristics:\n {ins['Characteristics']}\n")
            f.write(f"Marketing Strategy Recommendation:\n {ins['Strategy']}\n")
            f.write("-" * 50 + "\n")
            
    print(f"Business insights report written to {report_path}")
    print("=" * 60)
    print("CUSTOMER SEGMENTATION PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    run_segmentation_pipeline()
