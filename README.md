# 📊 Data Analysis Project: Iris Dataset

---

##  Task 1: Load and Explore the Dataset

### Loading Dataset
We used the **Iris dataset** from `sklearn.datasets`. It contains measurements of iris flowers (sepal length, sepal width, petal length, petal width) for three species: *Setosa*, *Versicolor*, and *Virginica*.

```python
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
```

### First 5 Rows
```python
print(df.head())
```
**Output:**
| sepal length (cm) | sepal width (cm) | petal length (cm) | petal width (cm) | species |
|-------------------|------------------|-------------------|------------------|---------|
| 5.1               | 3.5              | 1.4               | 0.2              | setosa  |
| 4.9               | 3.0              | 1.4               | 0.2              | setosa  |
| 4.7               | 3.2              | 1.3               | 0.2              | setosa  |
| 4.6               | 3.1              | 1.5               | 0.2              | setosa  |
| 5.0               | 3.6              | 1.4               | 0.2              | setosa  |

### Structure & Missing Values
```python
df.info()
df.isnull().sum()
```
**Findings:**
- All columns are numeric except `species` (categorical).
- No missing values → no cleaning required.

---

##  Task 2: Basic Data Analysis

### Descriptive Statistics
```python
print(df.describe())
```
This provides mean, median, std deviation, min, max, etc.

### Grouped Analysis
```python
group_means = df.groupby('species').mean()
print(group_means)
```
**Observations:**
- **Setosa** has the smallest petals.
- **Virginica** has the largest overall measurements.
- **Versicolor** falls between Setosa and Virginica.

---

##  Task 3: Data Visualization
We used **Matplotlib** and **Seaborn** for visualization.

### 1. Line Chart – Sepal vs Petal Length (Index as Time)
```python
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length')
plt.plot(df.index, df['petal length (cm)'], label='Petal Length')
```
 Shows how sepal and petal lengths vary across observations.

---

### 2. Bar Chart – Average Petal Length per Species
```python
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None)
```
 Confirms Setosa has the shortest petals, Virginica the longest.

---

### 3. Histogram – Distribution of Sepal Length
```python
plt.hist(df['sepal length (cm)'], bins=15, edgecolor='black')
```
 Distribution shows most sepal lengths fall between 5–6 cm.

---

### 4. Scatter Plot – Sepal Length vs Petal Length
```python
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
```
 Clear separation of Setosa from the other species; Versicolor and Virginica overlap slightly.

---

##  Error Handling
We included `try/except` blocks when loading data to catch file errors and unexpected issues.

---

##  Final Insights
1. **Setosa** is distinct due to very short petals.
2. **Virginica** tends to have the largest flowers overall.
3. **Versicolor** is intermediate and overlaps with Virginica in some measurements.
4. The dataset is clean and well-structured, making it excellent for machine learning classification tasks.

---

##  Submission Contents
- **Code:** Full Python script for loading, cleaning, analyzing, and visualizing.
- **Report:** Structured explanations, statistics, and plots.
- **Plots:** Customized with titles, labels, and legends.

DONE.
