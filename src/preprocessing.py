import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def get_dataset(data_dir="data", filename="Mall_Customers.csv"):
    """
    Downloads the Mall Customers dataset from a public raw URL.
    If downloading fails, generates a synthetic dataset that mimics
    the real dataset's statistical properties (5 distinct clusters).
    """
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, filename)
    
    if os.path.exists(file_path):
        print(f"Dataset already exists at: {file_path}")
        return pd.read_csv(file_path)
    
    # Try downloading from public URLs
    urls = [
        "https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv",
        "https://raw.githubusercontent.com/steven-s-wang/Market-Segmentation-Mall-Customers/master/Mall_Customers.csv",
        "https://raw.githubusercontent.com/vjchoudhary7/Customer-Segmentation-Tutorial-in-Python/master/Mall_Customers.csv"
    ]
    
    for url in urls:
        try:
            print(f"Attempting to download dataset from: {url}")
            urllib.request.urlretrieve(url, file_path)
            print("Download successful!")
            return pd.read_csv(file_path)
        except Exception as e:
            print(f"Download failed from {url}: {e}")
            
    # Fallback to generating highly realistic synthetic data
    print("Generating synthetic Mall Customers dataset matching real stats...")
    df_synthetic = generate_synthetic_data()
    df_synthetic.to_csv(file_path, index=False)
    print(f"Synthetic dataset saved to: {file_path}")
    return df_synthetic

def generate_synthetic_data(seed=42):
    """
    Generates synthetic Mall Customers data with 5 clear customer segments:
    1. Low Income, High Spending (Sensible/Careless)
    2. Low Income, Low Spending (Sensible/Careful)
    3. Medium Income, Medium Spending (Average)
    4. High Income, High Spending (Target/Spendthrifts)
    5. High Income, Low Spending (Miser/Careful)
    """
    np.random.seed(seed)
    n_samples = 200
    
    # Define cluster distribution properties: [Income_mean, Income_std, Spend_mean, Spend_std, Age_mean, Age_std, Weight]
    # Total samples = 200
    clusters = [
        [25, 5, 78, 7, 25, 4, 0.11],   # Low Income, High Spending
        [26, 5, 20, 6, 45, 10, 0.12],  # Low Income, Low Spending
        [55, 6, 49, 6, 42, 12, 0.40],  # Medium Income, Medium Spending
        [86, 10, 82, 7, 32, 5, 0.19],  # High Income, High Spending
        [88, 12, 17, 8, 41, 10, 0.18]   # High Income, Low Spending
    ]
    
    data = []
    customer_id = 1
    
    for income_mean, income_std, spend_mean, spend_std, age_mean, age_std, weight in clusters:
        size = int(n_samples * weight)
        if customer_id + size > n_samples + 1:
            size = (n_samples + 1) - customer_id
            
        income = np.random.normal(income_mean, income_std, size)
        spend = np.random.normal(spend_mean, spend_std, size)
        age = np.random.normal(age_mean, age_std, size)
        
        # Clip values to match logical boundaries
        income = np.clip(income, 15, 140)
        spend = np.clip(spend, 1, 100)
        age = np.clip(age, 18, 70)
        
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
            
    # If list is slightly short due to rounding, pad it
    while len(data) < n_samples:
        # Standard average customer
        data.append({
            "CustomerID": customer_id,
            "Gender": np.random.choice(["Male", "Female"], p=[0.44, 0.56]),
            "Age": int(round(np.random.normal(40, 10))),
            "Annual Income (k$)": int(round(np.random.normal(60, 15))),
            "Spending Score (1-100)": int(round(np.random.normal(50, 15)))
        })
        customer_id += 1
        
    df = pd.DataFrame(data)
    # Clip any bounds
    df["Age"] = df["Age"].clip(18, 70)
    df["Annual Income (k$)"] = df["Annual Income (k$)"].clip(15, 137)
    df["Spending Score (1-100)"] = df["Spending Score (1-100)"].clip(1, 100)
    
    return df

def clean_data(df):
    """
    Cleans dataset by checking for null values and duplicate rows.
    Removes duplicates and handles missing values if present.
    """
    df_clean = df.copy()
    
    # Check for missing values
    missing_counts = df_clean.isnull().sum()
    if missing_counts.sum() > 0:
        print("Missing values found and handled by dropping rows:")
        print(missing_counts[missing_counts > 0])
        df_clean.dropna(inplace=True)
    else:
        print("No missing values found.")
        
    # Check for duplicates
    duplicate_count = df_clean.duplicated().sum()
    if duplicate_count > 0:
        print(f"Found {duplicate_count} duplicate records. Removing them.")
        df_clean.drop_duplicates(inplace=True)
    else:
        print("No duplicate records found.")
        
    return df_clean

def handle_outliers(df, columns, method='iqr'):
    """
    Detects and handles outliers using Interquartile Range (IQR) method.
    Capping is used instead of trimming to preserve data size.
    """
    df_out = df.copy()
    for col in columns:
        if pd.api.types.is_numeric_dtype(df_out[col]):
            Q1 = df_out[col].quantile(0.25)
            Q3 = df_out[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Detect outliers
            outliers = df_out[(df_out[col] < lower_bound) | (df_out[col] > upper_bound)]
            if len(outliers) > 0:
                print(f"Outliers detected in '{col}': {len(outliers)} records.")
                # Cap the outliers
                df_out[col] = np.clip(df_out[col], lower_bound, upper_bound)
                print(f"Capped outliers in '{col}' to bounds [{lower_bound:.2f}, {upper_bound:.2f}].")
            else:
                print(f"No outliers detected in '{col}'.")
    return df_out

def encode_categorical(df):
    """
    Converts categorical columns like 'Gender' into numerical.
    Gender: Female -> 0, Male -> 1
    """
    df_encoded = df.copy()
    if 'Gender' in df_encoded.columns:
        df_encoded['Gender_Numeric'] = df_encoded['Gender'].map({'Female': 0, 'Male': 1})
        print("Encoded 'Gender' to 'Gender_Numeric' (Female: 0, Male: 1)")
    return df_encoded

def scale_features(df, features_to_scale):
    """
    Scales numerical features using StandardScaler.
    Returns:
        scaled_features (np.ndarray): Scaled feature matrix.
        scaler (StandardScaler): The fitted scaler object.
    """
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[features_to_scale])
    print(f"Scaled features: {features_to_scale}")
    return scaled_data, scaler
