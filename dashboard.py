#!/usr/bin/env python3
"""
Teen Mental Health Analysis Dashboard
Interactive Streamlit dashboard for exploring the analysis results
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

# Set page config
st.set_page_config(
    page_title="Teen Mental Health Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('data/Teen_Mental_Health_Dataset_2.csv')
    # Add encoded features
    df['gender_enc'] = df['gender'].map({'female':0, 'male':1})
    df['social_enc'] = df['social_interaction_level'].map({'low':0, 'medium':1, 'high':2})
    df = pd.get_dummies(df, columns=['platform_usage'], prefix='platform')
    
    # Add risk scores
    df['mental_health_risk_score'] = (
        df['stress_level'] * 0.3 + 
        df['anxiety_level'] * 0.3 + 
        df['addiction_level'] * 0.2 +
        (10 - df['sleep_hours']) * 0.2
    )
    
    return df

@st.cache_data
def load_results():
    with open('outputs/analysis_results.json', 'r') as f:
        return json.load(f)

# Main app
def main():
    df = load_data()
    results = load_results()
    
    # Header
    st.title("🧠 Teen Mental Health Analysis Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("Analysis Controls")
    
    # Dataset overview
    st.sidebar.subheader("Dataset Overview")
    st.sidebar.write(f"**Total Respondents:** {len(df):,}")
    st.sidebar.write(f"**Depression Rate:** {df['depression_label'].mean():.1%}")
    st.sidebar.write(f"**Age Range:** {df['age'].min()}-{df['age'].max()} years")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Depression Rate", f"{df['depression_label'].mean():.1%}")
        st.caption("Overall prevalence")
    
    with col2:
        avg_stress = df['stress_level'].mean()
        st.metric("Avg Stress Level", f"{avg_stress:.1f}/10")
        st.caption("1-10 scale")
    
    with col3:
        avg_sleep = df['sleep_hours'].mean()
        st.metric("Avg Sleep", f"{avg_sleep:.1f} hrs")
        st.caption("Per night")
    
    with col4:
        avg_social = df['daily_social_media_hours'].mean()
        st.metric("Avg Social Media", f"{avg_social:.1f} hrs")
        st.caption("Per day")
    
    st.markdown("---")
    
    # Tabs for different analyses
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "🎯 Risk Factors", 
        "👥 Demographics", 
        "🤖 Model Insights", 
        "📈 Advanced Analytics"
    ])
    
    with tab1:
        st.header("Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Depression distribution
            fig_pie = px.pie(
                values=df['depression_label'].value_counts(),
                names=['Non-Depressed', 'Depressed'],
                title='Depression Distribution'
            )
            fig_pie.update_layout(height=400)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Age distribution
            fig_age = px.histogram(
                df, x='age', color='depression_label',
                title='Age Distribution by Depression Status',
                barmode='overlay'
            )
            fig_age.update_layout(height=400)
            st.plotly_chart(fig_age, use_container_width=True)
        
        # Risk score distribution
        st.subheader("Mental Health Risk Score Distribution")
        fig_risk = px.histogram(
            df, x='mental_health_risk_score', 
            color='depression_label',
            title='Risk Score Distribution',
            nbins=30
        )
        fig_risk.update_layout(height=400)
        st.plotly_chart(fig_risk, use_container_width=True)
    
    with tab2:
        st.header("Risk Factor Analysis")
        
        # Correlation heatmap
        st.subheader("Feature Correlations")
        corr_features = ['stress_level', 'anxiety_level', 'addiction_level', 
                        'sleep_hours', 'daily_social_media_hours', 'physical_activity']
        corr_matrix = df[corr_features].corr()
        
        fig_corr = px.imshow(
            corr_matrix, 
            title="Feature Correlation Matrix",
            color_continuous_scale='RdBu',
            aspect="auto"
        )
        fig_corr.update_layout(height=500)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Risk factor comparison
        st.subheader("Risk Factors by Depression Status")
        
        comparison_vars = ['stress_level', 'anxiety_level', 'addiction_level', 
                         'sleep_hours', 'daily_social_media_hours']
        
        comparison_data = []
        for var in comparison_vars:
            for status in [0, 1]:
                subset = df[df['depression_label'] == status]
                comparison_data.append({
                    'Variable': var.replace('_', ' ').title(),
                    'Status': 'Depressed' if status == 1 else 'Non-Depressed',
                    'Mean': subset[var].mean(),
                    'Std': subset[var].std()
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        fig_comparison = px.bar(
            comparison_df, x='Variable', y='Mean', 
            color='Status', barmode='group',
            title='Risk Factor Comparison',
            error_y='Std'
        )
        fig_comparison.update_layout(height=500)
        st.plotly_chart(fig_comparison, use_container_width=True)
    
    with tab3:
        st.header("Demographic Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gender analysis
            st.subheader("Depression by Gender")
            gender_dep = pd.crosstab(df['gender'], df['depression_label'], normalize='index') * 100
            gender_dep.columns = ['Non-Depressed', 'Depressed']
            
            fig_gender = px.bar(
                gender_dep, 
                title='Depression Rate by Gender',
                labels={'value': 'Percentage', 'index': 'Gender'}
            )
            fig_gender.update_layout(height=400)
            st.plotly_chart(fig_gender, use_container_width=True)
        
        with col2:
            # Platform usage
            st.subheader("Social Media Platform Usage")
            platform_dep = pd.crosstab(df['platform_usage'], df['depression_label'], normalize='index') * 100
            platform_dep.columns = ['Non-Depressed', 'Depressed']
            
            fig_platform = px.bar(
                platform_dep, 
                title='Depression Rate by Platform',
                labels={'value': 'Percentage', 'index': 'Platform'}
            )
            fig_platform.update_layout(height=400)
            st.plotly_chart(fig_platform, use_container_width=True)
        
        # Age and gender heatmap
        st.subheader("Depression Cases by Age and Gender")
        age_gender_dep = df[df['depression_label'] == 1].groupby(['age', 'gender']).size().unstack(fill_value=0)
        
        fig_heatmap = px.imshow(
            age_gender_dep,
            title='Depression Cases by Age and Gender',
            labels={'x': 'Gender', 'y': 'Age', 'color': 'Count'},
            color_continuous_scale='Reds'
        )
        fig_heatmap.update_layout(height=400)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab4:
        st.header("Model Insights")
        
        # Feature importance
        st.subheader("Feature Importance Rankings")
        
        # Load feature importance from results
        feature_importance = pd.DataFrame(
            list(results['top_features'].items()),
            columns=['Feature', 'Importance']
        ).sort_values('Importance', ascending=True)
        
        fig_importance = px.bar(
            feature_importance.tail(10), 
            x='Importance', y='Feature',
            orientation='h',
            title='Top 10 Feature Importance'
        )
        fig_importance.update_layout(height=500)
        st.plotly_chart(fig_importance, use_container_width=True)
        
        # Model performance
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Performance")
            st.write(f"**Cross-Validation AUC:** {results['model_performance']['cv_auc_mean']:.3f}")
            st.write(f"**Test Accuracy:** {results['model_performance']['test_accuracy']:.3f}")
            st.write(f"**Test AUC:** {results['model_performance']['test_auc']:.3f}")
        
        with col2:
            st.subheader("Effect Sizes")
            for var, effect in results['statistical_findings']['effect_sizes'].items():
                st.write(f"**{var.replace('_', ' ').title()}:** {effect:.3f}")
    
    with tab5:
        st.header("Advanced Analytics")
        
        # Clustering results
        st.subheader("Risk Clusters")
        
        cluster_data = pd.DataFrame(results['cluster_analysis']).T
        cluster_data.index = ['Low Risk', 'Medium Risk', 'High Risk']
        
        fig_clusters = px.bar(
            cluster_data.reset_index(),
            x='index', y=['Stress', 'Anxiety', 'Addiction'],
            title='Risk Cluster Profiles',
            labels={'index': 'Risk Cluster', 'value': 'Average Score'},
            barmode='group'
        )
        fig_clusters.update_layout(height=500)
        st.plotly_chart(fig_clusters, use_container_width=True)
        
        # Statistical significance
        st.subheader("Statistical Significance Tests")
        
        significance_data = []
        for test, p_value in results['statistical_findings']['significant_differences'].items():
            significance_data.append({
                'Test': test.replace('_', ' ').title(),
                'P-Value': p_value,
                'Significant': 'Yes' if p_value < 0.05 else 'No'
            })
        
        sig_df = pd.DataFrame(significance_data)
        st.dataframe(sig_df, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("### Key Insights")
    st.info("""
    **Main Findings:**
    - Stress, anxiety, and sleep patterns are the strongest predictors of depression
    - Social media usage shows significant correlation with depression status
    - Early intervention targeting these risk factors could improve outcomes
    - The model achieves high accuracy but may benefit from more balanced data
    """)
    
    st.markdown("### Recommendations")
    st.success("""
    **For Schools:**
    - Implement regular mental health screenings
    - Create digital wellness programs
    - Provide sleep hygiene education
    
    **For Parents:**
    - Monitor social media usage patterns
    - Encourage healthy sleep habits
    - Watch for signs of stress and anxiety
    """)

if __name__ == "__main__":
    main()
