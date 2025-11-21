Customer Segmentation & High-Value Customer Prediction

Python (scikit-learn) + Tableau

This project builds an end-to-end machine learning pipeline to segment customers, analyze purchasing behavior, and predict high-value customers using:

Python

scikit-learn

pandas & numpy

Tableau Public

Project Overview
1. Synthetic Transaction Data

Simulates 10,000+ transaction records with:

Customer ID

Purchase date

Purchase amount

Product category

2. Feature Engineering

Customer-level behavioral metrics include:

Total Spend

Average Order Value

Number of Transactions

Max Purchase

Recency (days since last purchase)

Distinct Categories Purchased

3. Customer Segmentation (K-Means Clustering)

Customers are grouped into 4 behavioral segments using K-Means.

This reveals patterns such as:

Frequent low spenders

Infrequent bulk purchasers

Consistent high spenders

Multi-category shoppers

4. High-Value Customer Identification

High-value customers = top 20% by total spend.

Binary label:

1 → High-value

0 → Regular customer

5. Predictive Modeling (Random Forest)

A Random Forest Classifier predicts whether a customer is high-value.

Features used:

Behavioral metrics

Cluster assignment

Results (on synthetic data):

Accuracy: 100%

ROC-AUC: 1.000

6. Tableau Dashboard

Dashboard includes:

Cluster Profiles (avg metrics per segment)

Behavior Map (Spend vs Transactions)

High-Value Customers by Segment

Tableau Public link: https://public.tableau.com/views/CustomerSegmentationDashboard_17636871342760/CustomerSegmentationDashboard?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link



Project Structure
customer-segmentation-project/
│
├── customer_segmentation.py
├── customer_segments_for_tableau.csv
├── tableau_dashboard.png
└── README.md
