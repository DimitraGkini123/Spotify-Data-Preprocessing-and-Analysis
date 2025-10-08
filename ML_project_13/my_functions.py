import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


def plot_multi_histogram(df: pd.DataFrame, filename: str):
    df.hist(bins=10, figsize=(8, 12), layout=(5, 3), xlabelsize=8, ylabelsize=8)
    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.savefig(f'plots/{filename}.jpg')
    plt.show()

def plot_corr_matrix(df: pd.DataFrame, filename: str):
    # Select numerical features for correlation analysis and calculate the correlation matrix
    numerical_features = df.select_dtypes(include=['float64', 'int64'])
    correlation_matrix = numerical_features.corr()

    # Plotting the correlation matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Correlation Matrix')
    plt.savefig(f'plots/{filename}.jpg')
    plt.show()

def plot_boxplot(df: pd.DataFrame, filename: str):
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=df)
    plt.title('Boxplot of Numerical Columns')
    plt.xlabel('Columns')
    plt.ylabel('Values')
    plt.xticks(rotation=45)  # Rotate x-axis labels for better visibility
    plt.tight_layout()
    plt.savefig(f'plots/{filename}.jpg')
    plt.show()

def apply_init_binning(df: pd.DataFrame, bin_column_names: list[str], q=20):
    bins = {}
    for column in bin_column_names:
        df[column], bins[column] = pd.qcut(df[column], retbins=True, q=q, labels=False)
    return df, bins

def apply_binning_by_example(df: pd.DataFrame, bin_column_names: list[str], bins):
    for column in bin_column_names:
        df[column] = pd.cut(df[column], bins=bins[column], labels=False, include_lowest=True)
    return df

def apply_scaling(data, scaler: StandardScaler, training: bool):
    numerical_features = data.select_dtypes(include=['float64', 'int64']).columns
    if training: 
        data[numerical_features] = scaler.fit_transform(data[numerical_features])
    else:
        data[numerical_features] = scaler.transform(data[numerical_features])
    return data, scaler



