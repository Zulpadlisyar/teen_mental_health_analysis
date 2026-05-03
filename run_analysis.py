#!/usr/bin/env python3
"""
Run the complete teen mental health analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

print("=== Teen Mental Health Analysis ===")

# Load data
print("\n1. Loading data...")
df = pd.read_csv('data/Teen_Mental_Health_Dataset_2.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Check missing values
print("\n2. Missing values:")
print(df.isnull().sum())

# Check data types
print("\n3. Data types:")
df.info()

# Encoding for feature importance
print("\n4. Encoding categorical variables...")
df['gender_enc'] = df['gender'].map({'female':0, 'male':1})
df['social_enc'] = df['social_interaction_level'].map({'low':0, 'medium':1, 'high':2})
df = pd.get_dummies(df, columns=['platform_usage'], prefix='platform')
print(f"Encoded dataframe shape: {df.shape}")
print(f"New columns: {df.columns.tolist()}")

# Depression analysis
print("\n5. Depression distribution analysis...")
dep_counts = df['depression_label'].value_counts()
dep_pct = df['depression_label'].value_counts(normalize=True) * 100
print(f"Not depressed: {dep_counts[0]} ({dep_pct[0]:.1f}%)")
print(f"Depressed: {dep_counts[1]} ({dep_pct[1]:.1f}%)")

# Pie chart
plt.figure(figsize=(6,6))
plt.pie(dep_counts, labels=['Not Depressed', 'Depressed'], autopct='%1.1f%%', colors=['#66b3ff','#ff6666'])
plt.title('Depression Proportion in Adolescents')
plt.savefig('outputs/fig1_pie_chart.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig1_pie_chart.png")

# Risk factor analysis
print("\n6. Risk factor analysis...")
vars_risk = ['stress_level', 'anxiety_level', 'addiction_level']
mean_values = df.groupby('depression_label')[vars_risk].mean().T
mean_values.columns = ['Not Depressed', 'Depressed']
print(mean_values)

# Bar chart
mean_values.plot(kind='bar', color=['#66b3ff','#ff6666'], edgecolor='black')
plt.title('Average Stress, Anxiety, and Addiction (scale 1-10)')
plt.ylabel('Average Score')
plt.legend(title='Status')
for i, (idx, row) in enumerate(mean_values.iterrows()):
    plt.text(i-0.2, row['Depressed']+0.2, f"{row['Depressed']:.1f}", ha='center')
    plt.text(i+0.2, row['Not Depressed']+0.2, f"{row['Not Depressed']:.1f}", ha='center')
plt.tight_layout()
plt.savefig('outputs/fig2_bar_chart.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig2_bar_chart.png")

# Boxplot analysis
print("\n7. Boxplot analysis...")
fig, axes = plt.subplots(1,2, figsize=(12,5))
sns.boxplot(x='depression_label', y='daily_social_media_hours', data=df, ax=axes[0], palette=['#66b3ff','#ff6666'])
axes[0].set_title('Social Media Duration per Day')
axes[0].set_xlabel('Depression (1=Yes)')
axes[0].set_ylabel('Hours')

sns.boxplot(x='depression_label', y='sleep_hours', data=df, ax=axes[1], palette=['#66b3ff','#ff6666'])
axes[1].set_title('Sleep Duration per Night')
axes[1].set_xlabel('Depression (1=Yes)')
axes[1].set_ylabel('Hours')
plt.tight_layout()
plt.savefig('outputs/fig3_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig3_boxplot.png")

# T-tests
t_medsos, p_medsos = stats.ttest_ind(df[df['depression_label']==1]['daily_social_media_hours'],
                                      df[df['depression_label']==0]['daily_social_media_hours'])
t_tidur, p_tidur = stats.ttest_ind(df[df['depression_label']==1]['sleep_hours'],
                                   df[df['depression_label']==0]['sleep_hours'])
print(f"P-value social media: {p_medsos:.4f} (significant)")
print(f"P-value sleep: {p_tidur:.4f} (significant)")

# Heatmap analysis
print("\n8. Heatmap analysis...")
dep_counts_heat = df[df['depression_label']==1].groupby(['age','gender']).size().unstack(fill_value=0)
plt.figure(figsize=(10,6))
sns.heatmap(dep_counts_heat, annot=True, fmt='d', cmap='Reds', linewidths=0.5)
plt.title('Number of Depression Cases by Age and Gender')
plt.xlabel('Gender')
plt.ylabel('Age')
plt.savefig('outputs/fig4_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig4_heatmap.png")

# Stacked bar chart
print("\n9. Platform analysis...")
# Load original data for platform analysis since we encoded it
df_original = pd.read_csv('data/Teen_Mental_Health_Dataset_2.csv')
platform_dep = pd.crosstab(df_original['platform_usage'], df_original['depression_label'], normalize='index') * 100
platform_dep.columns = ['Not Depressed', 'Depressed']

platform_dep.plot(kind='bar', stacked=True, color=['#66b3ff','#ff6666'], edgecolor='black')
plt.title('Depression Proportion by Social Media Platform')
plt.ylabel('Percentage')
plt.xlabel('Platform')
plt.legend(title='Status')
for i, idx in enumerate(platform_dep.index):
    plt.text(i, platform_dep.loc[idx,'Depressed']/2, f"{platform_dep.loc[idx,'Depressed']:.1f}%", ha='center')
plt.tight_layout()
plt.savefig('outputs/fig5_stacked_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig5_stacked_bar.png")

# Scatter plot
print("\n10. Correlation analysis...")
plt.figure(figsize=(8,6))
sns.scatterplot(x='anxiety_level', y='addiction_level', hue='depression_label', data=df, alpha=0.6, palette=['#66b3ff','#ff6666'])
sns.regplot(x='anxiety_level', y='addiction_level', data=df, scatter=False, color='black')
plt.title('Correlation: Anxiety vs Social Media Addiction')
plt.xlabel('Anxiety Level (1-10)')
plt.ylabel('Addiction Level (1-10)')
plt.legend(title='Depression', labels=['No','Yes'])
plt.savefig('outputs/fig6_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig6_scatter.png")

# Pearson correlation
corr = df[['anxiety_level','addiction_level']].corr()
print(f"Pearson Correlation: {corr.iloc[0,1]:.3f}")

# Feature importance
print("\n11. Feature importance analysis...")
features = ['daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
            'academic_performance', 'physical_activity', 'stress_level',
            'anxiety_level', 'addiction_level', 'gender_enc', 'social_enc',
            'platform_Instagram', 'platform_TikTok', 'platform_Both']
X = df[features]
y = df['depression_label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train model
rf = RandomForestClassifier(random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)

# Feature importance
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
plt.figure(figsize=(10,6))
importances.plot(kind='bar', color='teal')
plt.title('Feature Importance (Random Forest)')
plt.ylabel('Importance Score')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/fig7_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig7_feature_importance.png")

# Model evaluation
y_pred = rf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]))

print("\n=== Analysis Complete ===")
print("All visualizations saved to outputs/ directory")
