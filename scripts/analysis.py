#!/usr/bin/env python3
"""
Teen Mental Health Analysis Script

This script contains functions for analyzing teen mental health data
and generating visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set up paths
DATA_PATH = Path("../data/Teen_Mental_Health_Dataset_2.csv")
OUTPUTS_PATH = Path("../outputs")

def load_data():
    """Load the teen mental health dataset."""
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: Data file not found at {DATA_PATH}")
        return None

def basic_info(df):
    """Display basic information about the dataset."""
    print("\n=== Dataset Information ===")
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nBasic statistics:\n{df.describe()}")

def create_visualizations(df):
    """Create various visualizations and save them to outputs directory."""
    OUTPUTS_PATH.mkdir(exist_ok=True)
    
    # Example visualization - pie chart
    if df.select_dtypes(include=['object']).columns.any():
        categorical_col = df.select_dtypes(include=['object']).columns[0]
        plt.figure(figsize=(8, 6))
        df[categorical_col].value_counts().plot.pie(autopct='%1.1f%%')
        plt.title(f'Distribution of {categorical_col}')
        plt.savefig(OUTPUTS_PATH / 'fig1_pie_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("Visualizations saved to outputs directory")

def main():
    """Main function to run the analysis."""
    print("Starting Teen Mental Health Analysis...")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Display basic info
    basic_info(df)
    
    # Create visualizations
    create_visualizations(df)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
