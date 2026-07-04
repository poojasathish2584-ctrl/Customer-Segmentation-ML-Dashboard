import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio

# Set styling properties for professional look
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.edgecolor'] = '#dddddd'
plt.rcParams['axes.linewidth'] = 0.8

# Color Palette Definitions
PRIMARY_COLOR = "#4A90E2"  # Soft Blue
SECONDARY_COLOR = "#50E3C2"  # Teal
ACCENT_COLOR = "#D0021B"  # Muted Red
DARK_COLOR = "#2C3E50"  # Charcoal
PALETTE = sns.color_palette("Set2")

def create_dir_if_not_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

def plot_distributions(df, save_dir="images"):
    """
    Plots the distributions of Age, Annual Income, and Spending Score.
    """
    create_dir_if_not_exists(save_dir)
    cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    colors = [PRIMARY_COLOR, SECONDARY_COLOR, "#FFB90F"]
    
    for i, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color=colors[i], bins=15, edgecolor='black', alpha=0.7)
        axes[i].set_title(f'Distribution of {col}', fontsize=14, fontweight='bold', pad=15)
        axes[i].set_xlabel(col, fontsize=12)
        axes[i].set_ylabel('Density', fontsize=12)
        
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "feature_distributions.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Distribution plots saved to {fig_path}")

def plot_gender_distribution(df, save_dir="images"):
    """
    Plots the count and percentage of customers by Gender.
    """
    create_dir_if_not_exists(save_dir)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    gender_counts = df['Gender'].value_counts()
    colors = ["#FF9999", "#66B2FF"]  # Pink/Female, Blue/Male
    
    # Custom pie chart
    ax.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', startangle=90, 
           colors=colors, wedgeprops={'edgecolor': 'white', 'linewidth': 2, 'antialiased': True},
           textprops={'fontsize': 12, 'fontweight': 'bold'})
    
    # Draw a circle to make it a donut chart
    centre_circle = plt.Circle((0,0),0.70,fc='white')
    fig.gca().add_artist(centre_circle)
    
    ax.set_title("Customer Gender Distribution", fontsize=15, fontweight='bold', pad=20)
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "gender_distribution.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Gender distribution donut chart saved to {fig_path}")

def plot_correlation_heatmap(df, columns, save_dir="images"):
    """
    Generates a correlation heatmap of numerical features.
    """
    create_dir_if_not_exists(save_dir)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    corr_matrix = df[columns].corr()
    
    # Custom sleek colormap
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    
    sns.heatmap(corr_matrix, annot=True, cmap=cmap, fmt=".2f", linewidths=0.5, ax=ax,
                square=True, cbar_kws={"shrink": .8}, annot_kws={'size': 11, 'weight': 'bold'})
    
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight='bold', pad=20)
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "correlation_heatmap.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Correlation heatmap saved to {fig_path}")

def plot_pairplot(df, columns, hue='Gender', save_dir="images"):
    """
    Generates a pairwise scatter plot matrix colored by Gender.
    """
    create_dir_if_not_exists(save_dir)
    # Seaborn pairplot
    g = sns.pairplot(df[columns + [hue]], hue=hue, palette=["#FF9999", "#66B2FF"], 
                     diag_kind="kde", markers=["o", "s"], plot_kws={'alpha':0.6, 's':60, 'edgecolor':'k'})
    
    g.fig.suptitle("Pairwise Feature Scatter Plot Matrix", fontsize=16, fontweight='bold', y=1.02)
    fig_path = os.path.join(save_dir, "pairplot_matrix.png")
    g.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Pairplot matrix saved to {fig_path}")

def plot_boxplots(df, columns, save_dir="images"):
    """
    Generates boxplots of numerical columns grouped by Gender.
    """
    create_dir_if_not_exists(save_dir)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    colors = ["#FF9999", "#66B2FF"]
    for i, col in enumerate(columns):
        sns.boxplot(x='Gender', y=col, data=df, ax=axes[i], palette=colors, width=0.5)
        axes[i].set_title(f'{col} by Gender', fontsize=14, fontweight='bold', pad=15)
        axes[i].set_xlabel('Gender', fontsize=12)
        axes[i].set_ylabel(col, fontsize=12)
        
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "feature_boxplots.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Feature boxplots saved to {fig_path}")

def plot_income_vs_spending_scatter(df, save_dir="images"):
    """
    Plots a simple scatter plot of Income vs Spending Score before clustering.
    """
    create_dir_if_not_exists(save_dir)
    fig, ax = plt.subplots(figsize=(9, 7))
    
    sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=df,
                    hue='Gender', palette=["#FF9999", "#66B2FF"], s=80, alpha=0.8, edgecolor='k', ax=ax)
    
    ax.set_title("Customer Annual Income vs Spending Score", fontsize=15, fontweight='bold', pad=20)
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", fontsize=12)
    
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "income_vs_spending_raw.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Raw Income vs Spending scatter plot saved to {fig_path}")

def plot_elbow_and_silhouette(k_values, inertias, sil_scores, optimal_k, save_dir="images"):
    """
    Plots the Elbow Curve and Silhouette Scores side-by-side to visually inspect optimal K.
    """
    create_dir_if_not_exists(save_dir)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Elbow Curve (Inertia)
    axes[0].plot(k_values, inertias, marker='o', linestyle='-', color=PRIMARY_COLOR, linewidth=2, markersize=8)
    axes[0].axvline(x=optimal_k, color=ACCENT_COLOR, linestyle='--', label=f'Optimal K ({optimal_k})')
    axes[0].set_title("Elbow Method (Inertia vs. Clusters)", fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel("Number of Clusters (K)", fontsize=12)
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    axes[0].set_xticks(k_values)
    axes[0].legend()
    
    # 2. Silhouette Score
    axes[1].plot(k_values, sil_scores, marker='s', linestyle='-', color=SECONDARY_COLOR, linewidth=2, markersize=8)
    axes[1].axvline(x=optimal_k, color=ACCENT_COLOR, linestyle='--', label=f'Optimal K ({optimal_k})')
    axes[1].set_title("Silhouette Score vs. Clusters", fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel("Number of Clusters (K)", fontsize=12)
    axes[1].set_ylabel("Average Silhouette Score", fontsize=12)
    axes[1].set_xticks(k_values)
    axes[1].legend()
    
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "clustering_evaluation_curves.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Evaluation curves saved to {fig_path}")

def plot_kmeans_clusters(df, cluster_col, centers_df, save_dir="images"):
    """
    Plots Annual Income vs Spending Score colored by KMeans cluster.
    Draws the cluster centroids on the graph.
    """
    create_dir_if_not_exists(save_dir)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Get number of unique clusters
    n_clusters = df[cluster_col].nunique()
    palette = sns.color_palette("bright", n_clusters)
    
    # Scatter plot
    sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue=cluster_col, data=df,
                    palette=palette, s=90, alpha=0.8, edgecolor='black', ax=ax)
    
    # Center markers
    sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=centers_df,
                    marker='X', s=300, color='black', label='Centroids', ax=ax, edgecolor='white', linewidth=2)
    
    ax.set_title(f"Customer Segments (K-Means Clustering, K={n_clusters})", fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", fontsize=12)
    ax.legend(title="Segments", bbox_to_anchor=(1.02, 1), loc='upper left')
    
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "kmeans_segments.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"KMeans segments plot saved to {fig_path}")

def plot_cluster_distribution(df, cluster_col, save_dir="images"):
    """
    Plots a bar chart showing the count of customers in each cluster.
    """
    create_dir_if_not_exists(save_dir)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    counts = df[cluster_col].value_counts().sort_index()
    n_clusters = len(counts)
    palette = sns.color_palette("bright", n_clusters)
    
    bars = sns.barplot(x=counts.index, y=counts.values, palette=palette, ax=ax, edgecolor='black', alpha=0.8)
    
    # Add values on top of bars
    for bar in bars.patches:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),  # 5 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
                    
    ax.set_title("Customer Count per Segment", fontsize=15, fontweight='bold', pad=20)
    ax.set_xlabel("Cluster Segment", fontsize=12)
    ax.set_ylabel("Number of Customers", fontsize=12)
    ax.set_ylim(0, max(counts.values) * 1.15)
    
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "cluster_customer_counts.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Cluster counts plot saved to {fig_path}")

def plot_age_vs_spending_clusters(df, cluster_col, save_dir="images"):
    """
    Scatter plot comparing Age vs Spending Score colored by cluster.
    """
    create_dir_if_not_exists(save_dir)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    n_clusters = df[cluster_col].nunique()
    palette = sns.color_palette("bright", n_clusters)
    
    sns.scatterplot(x='Age', y='Spending Score (1-100)', hue=cluster_col, data=df,
                    palette=palette, s=90, alpha=0.8, edgecolor='black', ax=ax)
    
    ax.set_title(f"Customer Age vs. Spending Score by Segment", fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("Age", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", fontsize=12)
    ax.legend(title="Segments", bbox_to_anchor=(1.02, 1), loc='upper left')
    
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "age_vs_spending_segments.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Age vs Spending segments plot saved to {fig_path}")

def plot_interactive_3d(df, cluster_col, save_dir="images"):
    """
    Creates an interactive 3D scatter plot of Age, Annual Income, and Spending Score 
    colored by cluster using Plotly. Saves as HTML file.
    """
    create_dir_if_not_exists(save_dir)
    df_plot = df.copy()
    # Sort cluster labels for clean ordering in legend
    df_plot[cluster_col] = df_plot[cluster_col].astype(str)
    df_plot = df_plot.sort_values(by=cluster_col)
    
    fig = px.scatter_3d(
        df_plot, 
        x='Age', 
        y='Annual Income (k$)', 
        z='Spending Score (1-100)',
        color=cluster_col,
        symbol='Gender',
        opacity=0.85,
        title="Interactive 3D Customer Segments Visualization",
        labels={
            'Age': 'Age (Years)',
            'Annual Income (k$)': 'Annual Income (k$)',
            'Spending Score (1-100)': 'Spending Score (1-100)',
            cluster_col: 'Segment'
        },
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    
    # Update layout details for a premium dark-ish glassmorphic grid look
    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=50),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.9,
            xanchor="left",
            x=1.05
        ),
        scene=dict(
            xaxis=dict(backgroundcolor="rgb(230, 235, 250)", gridcolor="white", showbackground=True, zerolinecolor="white"),
            yaxis=dict(backgroundcolor="rgb(220, 240, 240)", gridcolor="white", showbackground=True, zerolinecolor="white"),
            zaxis=dict(backgroundcolor="rgb(250, 240, 230)", gridcolor="white", showbackground=True, zerolinecolor="white")
        ),
        title_font=dict(size=18, family="Arial", color="#2C3E50")
    )
    
    html_path = os.path.join(save_dir, "interactive_3d_segments.html")
    pio.write_html(fig, file=html_path, auto_open=False)
    print(f"Interactive 3D plot saved to {html_path}")
    return fig
