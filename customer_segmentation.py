import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def generate_synthetic_data(n_customers=1000, n_transactions=10000):
    customers = np.arange(1, n_customers + 1)
    today = datetime(2025, 1, 1)
    
    data = []
    for _ in range(n_transactions):
        cust = np.random.choice(customers)
        days_ago = np.random.randint(0, 365)
        purchase_date = today - timedelta(days=int(days_ago))
        amount = np.round(np.random.exponential(scale=50) + 5, 2)
        category = np.random.choice(["Electronics", "Clothing", "Grocery", "Home", "Sports"])
        data.append([cust, purchase_date, amount, category])
    
    df = pd.DataFrame(data, columns=["customer_id", "purchase_date", "amount", "category"])
    return df


def build_customer_features(transactions_df):
    df = transactions_df.copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    ref_date = df["purchase_date"].max() + pd.Timedelta(days=1)
    
    grouped = df.groupby("customer_id")
    
    features = pd.DataFrame(index=grouped.size().index)
    features["total_spend"] = grouped["amount"].sum()
    features["avg_order_value"] = grouped["amount"].mean()
    features["num_transactions"] = grouped.size()
    features["max_purchase"] = grouped["amount"].max()
    
    recency = (ref_date - grouped["purchase_date"].max()).dt.days
    features["recency_days"] = recency
    
    features["distinct_categories"] = grouped["category"].nunique()
    
    return features.reset_index()


def create_clusters(features_df, n_clusters=4):
    feature_cols = [
        "total_spend",
        "avg_order_value",
        "num_transactions",
        "max_purchase",
        "recency_days",
        "distinct_categories",
    ]
    X = features_df[feature_cols].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = model.fit_predict(X_scaled)
    
    updated_df = features_df.copy()
    updated_df["cluster"] = cluster_labels
    
    return updated_df, model, scaler, feature_cols


def label_high_value_customers(df, top_percent=0.2):
    threshold = np.percentile(df["total_spend"], 100 * (1 - top_percent))
    df["is_high_value"] = (df["total_spend"] >= threshold).astype(int)
    return df, threshold


def train_predictive_model(df):
    feature_cols = [
        "total_spend",
        "avg_order_value",
        "num_transactions",
        "max_purchase",
        "recency_days",
        "distinct_categories",
        "cluster",
    ]
    X = df[feature_cols].values
    y = df["is_high_value"].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )
    
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]
    
    report = classification_report(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    return clf, report, auc


def export_for_tableau(df, output_path="customer_segments_for_tableau.csv"):
    df.to_csv(output_path, index=False)
    return output_path


def main():
    print("Generating synthetic transaction data...")
    transactions = generate_synthetic_data()
    print(f"Transactions: {len(transactions)}")

    print("\nBuilding customer features...")
    features = build_customer_features(transactions)
    print(f"Customers: {len(features)}")

    print("\nRunning K-Means segmentation...")
    segmented_df, model, scaler, feature_cols = create_clusters(features)
    print(segmented_df["cluster"].value_counts())

    print("\nLabeling high-value customers...")
    labeled_df, threshold = label_high_value_customers(segmented_df)
    print(f"High-value threshold = {threshold:.2f}")

    print("\nTraining predictive model...")
    clf, report, auc = train_predictive_model(labeled_df)
    print("Classification Report:")
    print(report)
    print(f"ROC-AUC: {auc:.3f}")

    print("\nExporting dataset for Tableau...")
    output = export_for_tableau(labeled_df)
    print(f"Saved file: {output}")

    print("\nPipeline complete.")

if __name__ == "__main__":
    main()
