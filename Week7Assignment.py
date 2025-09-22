# Task 1: Load and Explore the Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Error handling for dataset loading
try:
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print("Dataset loaded successfully")
except FileNotFoundError:
    print("Error: Dataset file not found")
except Exception as e:
    print(f"Unexpected error: {e}")

# Display
print(df.head())       # First 5 rows
print(df.info())       # Structure and datatypes
print(df.isnull().sum())  # Check missing values

# Task 2: Basic Data Analysis
# Descriptive Statistics
print(df.describe())

# Grouped Analysis
group_means = df.groupby('species').mean()
print(group_means)

# Task 3: Data Visualization
# Line Chart – Sepal vs Petal Length
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length')
plt.plot(df.index, df['petal length (cm)'], label='Petal Length')
plt.title("Line Chart: Sepal vs Petal Length over Index")
plt.xlabel("Index (Observation)")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

# Bar Chart – Average Petal Length per Species

plt.figure(figsize=(6,4))
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# Histogram – Sepal Length Distribution

plt.figure(figsize=(6,4))
plt.hist(df['sepal length (cm)'], bins=15, edgecolor='black')
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot – Sepal Length vs Petal Length

plt.figure(figsize=(6,4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()








