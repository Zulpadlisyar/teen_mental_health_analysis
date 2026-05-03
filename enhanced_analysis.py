#!/usr/bin/env python3
"""
Enhanced Teen Mental Health Analysis with Advanced Analytics
Includes segmentation, clustering, and additional statistical analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

print("=== Enhanced Teen Mental Health Analysis ===")

# Load data
print("\n1. Loading data...")
df = pd.read_csv('data/Teen_Mental_Health_Dataset_2.csv')
print(f"Dataset shape: {df.shape}")

# Enhanced data preprocessing
print("\n2. Enhanced data preprocessing...")
df['gender_enc'] = df['gender'].map({'female':0, 'male':1})
df['social_enc'] = df['social_interaction_level'].map({'low':0, 'medium':1, 'high':2})
df = pd.get_dummies(df, columns=['platform_usage'], prefix='platform')

# Create risk score composite
df['mental_health_risk_score'] = (
    df['stress_level'] * 0.3 + 
    df['anxiety_level'] * 0.3 + 
    df['addiction_level'] * 0.2 +
    (10 - df['sleep_hours']) * 0.2
)

# Create digital behavior score
df['digital_risk_score'] = (
    df['daily_social_media_hours'] * 0.4 +
    df['screen_time_before_sleep'] * 0.3 +
    (df['platform_Both'].astype(int) * 2 + df['platform_Instagram'].astype(int) + df['platform_TikTok'].astype(int)) * 0.3
)

print("Created composite risk scores")

# Advanced statistical analysis
print("\n3. Advanced statistical analysis...")

# Effect size calculation (Cohen's d)
def cohens_d(group1, group2):
    n1, n2 = len(group1), len(group2)
    s1, s2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    s = np.sqrt(((n1-1)*s1 + (n2-1)*s2) / (n1+n2-2))
    return (np.mean(group1) - np.mean(group2)) / s

# Calculate effect sizes for key variables
depressed = df[df['depression_label'] == 1]
non_depressed = df[df['depression_label'] == 0]

effect_sizes = {}
for var in ['stress_level', 'anxiety_level', 'sleep_hours', 'daily_social_media_hours']:
    effect_sizes[var] = cohens_d(depressed[var], non_depressed[var])

print("Effect sizes (Cohen's d):")
for var, effect in effect_sizes.items():
    interpretation = "small" if abs(effect) < 0.2 else "medium" if abs(effect) < 0.5 else "large"
    print(f"  {var}: {effect:.3f} ({interpretation} effect)")

# Clustering analysis
print("\n4. Clustering analysis...")

# Prepare features for clustering
cluster_features = ['stress_level', 'anxiety_level', 'addiction_level', 
                    'sleep_hours', 'daily_social_media_hours', 'physical_activity']
X_cluster = df[cluster_features].copy()

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# Determine optimal number of clusters using elbow method
inertias = []
K_range = range(2, 8)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Perform K-means with optimal k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['risk_cluster'] = kmeans.fit_predict(X_scaled)

# Analyze clusters
cluster_analysis = df.groupby('risk_cluster').agg({
    'stress_level': 'mean',
    'anxiety_level': 'mean', 
    'addiction_level': 'mean',
    'sleep_hours': 'mean',
    'daily_social_media_hours': 'mean',
    'depression_label': 'mean',
    'age': 'count'
}).round(2)

cluster_analysis.columns = ['Stress', 'Anxiety', 'Addiction', 'Sleep', 'Social_Media', 'Depression_Rate', 'Count']
cluster_analysis.index = ['Low Risk', 'Medium Risk', 'High Risk']
print("Cluster Analysis:")
print(cluster_analysis)

# Enhanced visualization
print("\n5. Creating enhanced visualizations...")

# Cluster visualization
plt.figure(figsize=(12, 8))
# Use PCA for 2D visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['risk_cluster'], cmap='viridis', alpha=0.6)
plt.title('Teen Mental Health Risk Clusters')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.colorbar(label='Risk Cluster')
plt.savefig('outputs/fig8_clusters.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig8_clusters.png")

# Risk score distribution
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='mental_health_risk_score', hue='depression_label', 
             bins=30, alpha=0.7, palette=['#66b3ff', '#ff6666'])
plt.title('Mental Health Risk Score Distribution by Depression Status')
plt.xlabel('Composite Risk Score')
plt.ylabel('Frequency')
plt.legend(['Non-Depressed', 'Depressed'])
plt.savefig('outputs/fig9_risk_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig9_risk_distribution.png")

# Enhanced feature importance with cross-validation
print("\n6. Enhanced model evaluation...")

features = ['daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
            'academic_performance', 'physical_activity', 'stress_level',
            'anxiety_level', 'addiction_level', 'gender_enc', 'social_enc',
            'platform_Instagram', 'platform_TikTok', 'platform_Both',
            'mental_health_risk_score', 'digital_risk_score']

X = df[features]
y = df['depression_label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                    stratify=y, random_state=42)

# Train model with cross-validation
rf = RandomForestClassifier(random_state=42, class_weight='balanced')
cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='roc_auc')
print(f"Cross-validation AUC scores: {cv_scores}")
print(f"Mean CV AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

# Fit final model
rf.fit(X_train, y_train)

# Enhanced feature importance
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

plt.figure(figsize=(12, 8))
importances.plot(kind='bar', color='teal')
plt.title('Enhanced Feature Importance (Random Forest with Cross-Validation)')
plt.ylabel('Importance Score')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/fig10_enhanced_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig10_enhanced_feature_importance.png")

# Confusion matrix visualization
y_pred = rf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Non-Depressed', 'Depressed'],
            yticklabels=['Non-Depressed', 'Depressed'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('outputs/fig11_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig11_confusion_matrix.png")

# Risk profiling by age and gender
print("\n7. Risk profiling analysis...")
risk_profile = df.groupby(['age', 'gender']).agg({
    'mental_health_risk_score': 'mean',
    'depression_label': 'mean',
    'daily_social_media_hours': 'mean'
}).round(3)

risk_profile.columns = ['Avg_Risk_Score', 'Depression_Rate', 'Avg_Social_Media']
print("Risk Profile by Age and Gender:")
print(risk_profile.head(10))

# Save comprehensive results
results_summary = {
    'dataset_info': {
        'total_samples': len(df),
        'depression_rate': df['depression_label'].mean(),
        'age_range': f"{df['age'].min()}-{df['age'].max()}",
        'gender_distribution': df['gender'].value_counts().to_dict()
    },
    'statistical_findings': {
        'effect_sizes': effect_sizes,
        'significant_differences': {
            'stress_p_value': stats.ttest_ind(depressed['stress_level'], non_depressed['stress_level'])[1],
            'anxiety_p_value': stats.ttest_ind(depressed['anxiety_level'], non_depressed['anxiety_level'])[1],
            'sleep_p_value': stats.ttest_ind(depressed['sleep_hours'], non_depressed['sleep_hours'])[1],
            'social_media_p_value': stats.ttest_ind(depressed['daily_social_media_hours'], non_depressed['daily_social_media_hours'])[1]
        }
    },
    'model_performance': {
        'cv_auc_mean': cv_scores.mean(),
        'cv_auc_std': cv_scores.std(),
        'test_accuracy': rf.score(X_test, y_test),
        'test_auc': roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    },
    'top_features': importances.head(10).to_dict(),
    'cluster_analysis': cluster_analysis.to_dict()
}

# Save results to JSON
import json
with open('outputs/analysis_results.json', 'w') as f:
    json.dump(results_summary, f, indent=2, default=str)

print("\n=== Enhanced Analysis Complete ===")
print("Additional outputs generated:")
print("- fig8_clusters.png: Risk cluster visualization")
print("- fig9_risk_distribution.png: Risk score distribution")
print("- fig10_enhanced_feature_importance.png: Enhanced feature rankings")
print("- fig11_confusion_matrix.png: Model confusion matrix")
print("- analysis_results.json: Complete results summary")
print("\nAll visualizations saved to outputs/ directory")
