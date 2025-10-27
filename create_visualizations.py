import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Load data
print("Loading Iris dataset...")
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]

# Save as CSV for backup
df.to_csv('iris_data.csv', index=False)
print("Dataset saved as iris_data.csv")

numerical_cols = df.select_dtypes(include=[np.number]).columns

print(f"Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
print(f"Species: {df['species'].unique()}")
print(f"Columns: {list(df.columns)}")

# Set style for better-looking plots
plt.style.use('default')
sns.set_palette('husl')

print("\n" + "="*60)
print("CREATING ALL VISUALIZATIONS")
print("="*60)

# 1. LINE CHART - Trends Over Time
print("\n1. LINE CHART - Trends Across Samples")
plt.figure(figsize=(12, 6))
for col in numerical_cols:
    plt.plot(df.index, df[col], label=col, linewidth=2, alpha=0.7)

plt.title('Trend of Iris Measurements Across Samples', fontsize=16, fontweight='bold')
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Measurement (cm)', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2. BAR CHART - Comparison Across Categories
print("\n2.  BAR CHART - Average Measurements by Species")
species_grouped = df.groupby('species')[numerical_cols].mean()
species_means = species_grouped.T

plt.figure(figsize=(12, 8))
x = np.arange(len(species_means.columns))
width = 0.2

for i, feature in enumerate(species_means.index):
    plt.bar(x + i*width, species_means.loc[feature], width, 
            label=feature, alpha=0.8)

plt.title('Average Measurements by Species', fontsize=16, fontweight='bold')
plt.xlabel('Species', fontsize=12)
plt.ylabel('Average Measurement (cm)', fontsize=12)
plt.xticks(x + width * 1.5, species_means.columns, rotation=45)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# 3. HISTOGRAM - Distribution Analysis
print("\n3.  HISTOGRAMS - Distribution of Measurements")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.ravel()

for i, col in enumerate(numerical_cols):
    axes[i].hist(df[col], bins=20, alpha=0.7, edgecolor='black')
    axes[i].set_title(f'Distribution of {col}', fontsize=14, fontweight='bold')
    axes[i].set_xlabel(col, fontsize=12)
    axes[i].set_ylabel('Frequency', fontsize=12)
    axes[i].grid(True, alpha=0.3)
    
    # Add mean line
    mean_val = df[col].mean()
    axes[i].axvline(mean_val, color='red', linestyle='--', 
                   label=f'Mean: {mean_val:.2f}')
    axes[i].legend()

plt.suptitle('Distribution of Iris Measurements', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# 4. SCATTER PLOT - Relationship Between Variables
print("\n4.  SCATTER PLOTS - Relationships Between Measurements")
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

# Define color mapping for species
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}

# Create scatter plots for different pairs
pairs = [
    ('sepal length (cm)', 'sepal width (cm)'),
    ('sepal length (cm)', 'petal length (cm)'),
    ('petal length (cm)', 'petal width (cm)'),
    ('sepal width (cm)', 'petal width (cm)')]

for i, (x_col, y_col) in enumerate(pairs):
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        axes[i].scatter(species_data[x_col], species_data[y_col], 
                       c=colors[species], label=species, alpha=0.7, s=50)
    
    axes[i].set_title(f'{x_col} vs {y_col}', fontsize=14, fontweight='bold')
    axes[i].set_xlabel(x_col, fontsize=12)
    axes[i].set_ylabel(y_col, fontsize=12)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.suptitle('Relationships Between Iris Measurements', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# 5. CORRELATION HEATMAP - Bonus Visualization
print("\n5. CORRELATION HEATMAP - Feature Relationships")
plt.figure(figsize=(10, 8))

# Calculate correlation matrix
correlation_matrix = df[numerical_cols].corr()

# Create heatmap
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f', cbar_kws={'shrink': 0.8})

plt.title('Correlation Matrix of Iris Measurements', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print(" ALL VISUALIZATIONS COMPLETED SUCCESSFULLY!")
print("="*60)
print("\n SUMMARY OF VISUALIZATIONS CREATED:")
print("1.  Line Chart - Shows trends of measurements across samples")
print("2.  Bar Chart - Compares average measurements by species")
print("3.  Histograms - Shows distribution of each measurement")
print("4.  Scatter Plots - Shows relationships between measurements")
print("5.  Correlation Heatmap - Shows correlation matrix")
print("\n All plots include:")
print("   • Proper titles and labels")
print("   • Legends where appropriate")
print("   • Grid lines for better readability")
print("   • Professional styling")
print("\n Key Insights:")
print("   • Setosa species has smallest measurements")
print("   • Virginica species has largest measurements")
print("   • Strong correlation between petal length and width")
print("   • Clear species separation in scatter plots")
