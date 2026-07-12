# EDA Assignment - Data Analysis and Machine Learning

A comprehensive Python-based data science project covering **Part 1 (EDA)**, **Part 2 (Machine Learning)**, and **Part 3 (Advanced Machine Learning)**. The project demonstrates the complete workflow — from data acquisition and cleaning to statistical analysis, visualization, regression, classification, ensemble methods, hyperparameter tuning, and model deployment — using a realistic synthetic student performance dataset.

---

## Table of Contents

### Part 1 - EDA
1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Dataset Description](#dataset-description)
4. [Missing Value Analysis](#missing-value-analysis)
5. [Duplicate Analysis](#duplicate-analysis)
6. [Data Type Conversion](#data-type-conversion)
7. [Memory Comparison](#memory-comparison)
8. [Skewness Interpretation](#skewness-interpretation)
9. [IQR Outlier Interpretation](#iqr-outlier-interpretation)
10. [Histogram Interpretation](#histogram-interpretation)
11. [Scatter Plot Interpretation](#scatter-plot-interpretation)
12. [Box Plot Interpretation](#box-plot-interpretation)
13. [Heatmap Interpretation](#heatmap-interpretation)
14. [Pearson vs Spearman Interpretation](#pearson-vs-spearman-interpretation)
15. [GroupBy Interpretation](#groupby-interpretation)
16. [Part 1 Conclusion](#part-1-conclusion)

### Part 2 - Machine Learning
17. [Target Definitions](#target-definitions)
18. [Encoding Decisions](#encoding-decisions)
19. [Train/Test Split Explanation](#traintest-split-explanation)
20. [Scaling Explanation & Data Leakage](#scaling-explanation--data-leakage)
21. [Linear Regression Interpretation](#linear-regression-interpretation)
22. [Coefficient Interpretation](#coefficient-interpretation)
23. [Ridge Regression Explanation](#ridge-regression-explanation)
24. [Logistic Regression Explanation](#logistic-regression-explanation)
25. [Confusion Matrix Interpretation](#confusion-matrix-interpretation)
26. [Precision & Recall Formulas](#precision--recall-formulas)
27. [ROC & AUC Explanation](#roc--auc-explanation)
28. [Threshold Comparison Explanation](#threshold-comparison-explanation)
29. [Regularization Explanation (C Parameter)](#regularization-explanation-c-parameter)
30. [Bootstrap & Confidence Interval Interpretation](#bootstrap--confidence-interval-interpretation)
31. [Part 2 Conclusion](#part-2-conclusion)

### Part 3 - Advanced Machine Learning
32. [Decision Tree Explanation](#decision-tree-explanation)
33. [Overfitting Explanation](#overfitting-explanation)
34. [Controlled Tree & Hyperparameters](#controlled-tree--hyperparameters)
35. [Gini & Entropy Formulas](#gini--entropy-formulas)
36. [Random Forest & Bagging Explanation](#random-forest--bagging-explanation)
37. [Feature Importance Explanation](#feature-importance-explanation)
38. [Gradient Boosting Explanation](#gradient-boosting-explanation)
39. [Feature Ablation Interpretation](#feature-ablation-interpretation)
40. [Cross Validation Explanation](#cross-validation-explanation)
41. [GridSearchCV & Pipeline Explanation](#gridsearchcv--pipeline-explanation)
42. [Learning Curve Interpretation](#learning-curve-interpretation)
43. [Bias vs Variance Discussion](#bias-vs-variance-discussion)
44. [Best Parameters & Final Recommendation](#best-parameters--final-recommendation)
45. [Part 3 Conclusion](#part-3-conclusion)

---

## Project Overview

This project is designed as a three-part college Data Analysis assignment.

**Part 1** covers the foundational stages of any data science pipeline:

- **Data Acquisition**: A realistic synthetic dataset of 500 student records is generated with deliberate imperfections (missing values, duplicates, incorrect data types, outliers, and skewed distributions) to simulate real-world data.
- **Data Cleaning**: Missing values are imputed using median strategies, duplicates are detected and removed, and data types are corrected.
- **Exploratory Analysis**: Descriptive statistics, skewness analysis, outlier detection (IQR method), correlation analysis (Pearson & Spearman), and GroupBy aggregations are performed.
- **Visualization**: Six professional-quality visualizations are created (Line Plot, Bar Chart, Histogram, Scatter Plot, Box Plot, and Correlation Heatmap).

**Part 2** builds on the cleaned dataset and implements machine learning:

- **Regression**: Linear Regression and Ridge Regression to predict TotalMarks
- **Classification**: Logistic Regression to classify students as above/below median performance
- **Model Evaluation**: Confusion matrix, ROC/AUC, threshold sensitivity analysis
- **Statistical Testing**: Bootstrap confidence intervals for model comparison

**Part 3** extends Part 2 with advanced machine learning techniques:

- **Decision Trees**: Baseline and controlled trees with pruning strategies
- **Ensemble Methods**: Random Forest (bagging) and Gradient Boosting (boosting)
- **Feature Analysis**: Feature importance extraction and ablation study
- **Model Selection**: Cross-validation comparison and GridSearchCV hyperparameter tuning
- **Diagnostics**: Manual learning curves for bias-variance analysis
- **Deployment**: Model serialization with joblib for production use

### How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic dataset
python generate_dataset.py

# 3. Run Part 1 (EDA)
python part1_eda.py

# 4. Run Part 2 (ML)
python part2_ml.py

# 5. Run Part 3 (Advanced ML)
python part3_advanced_ml.py

# 6. OR open the Jupyter Notebooks
jupyter notebook Part1_EDA.ipynb
jupyter notebook Part2_ML.ipynb
jupyter notebook Part3_Advanced_ML.ipynb
```

---

## Folder Structure

```
ML_Assignment_Q3/
|
|-- dataset/
|   |-- cleaned_data.csv        # Cleaned dataset (500 rows, no missing/duplicates)
|
|-- images/
|   |-- line_plot.png           # Average Total Marks by Department
|   |-- bar_chart.png           # Student count per Department
|   |-- histogram.png           # Distribution of Study Hours
|   |-- scatter_plot.png        # Study Hours vs CGPA
|   |-- box_plot.png            # Box Plot of key numeric columns
|   |-- heatmap.png             # Pearson Correlation Heatmap
|   |-- roc_curve.png           # ROC Curve for Logistic Regression
|   |-- feature_importance.png  # Random Forest Feature Importance
|   |-- learning_curve.png      # Learning Curve (Best Pipeline)
|
|-- Part1_EDA.ipynb             # Part 1 Jupyter Notebook
|-- Part2_ML.ipynb              # Part 2 Jupyter Notebook
|-- Part3_Advanced_ML.ipynb     # Part 3 Jupyter Notebook
|-- part2_ml.py                 # Part 2 Python script
|-- part3_advanced_ml.py        # Part 3 Python script
|-- best_model.pkl              # Serialized best model (from Part 3)
|-- README.md                   # This file
|-- requirements.txt            # Python dependencies
|-- .gitignore                  # Git ignore rules
```

---

## Dataset Description

The dataset (`dataset/student_data.csv`) contains **508 rows** (500 unique + 8 duplicates) and **14 columns** representing student academic records:

| Column          | Type        | Description                           |
|-----------------|-------------|---------------------------------------|
| StudentID       | String      | Unique student identifier (S001-S500) |
| Name            | String      | Student's full name                   |
| Gender          | Categorical | Male / Female                         |
| Department      | Categorical | Academic department (6 departments)   |
| Age             | Numeric     | Student age (18-32, right-skewed)     |
| Attendance      | Numeric     | Attendance percentage (25-100%)       |
| StudyHours      | Numeric     | Daily study hours (right-skewed)      |
| AssignmentMarks | Numeric     | Assignment score (0-50)               |
| ExamMarks       | String*     | Exam score (0-100) *stored as text*   |
| ProjectMarks    | Numeric     | Project score (0-50)                  |
| TotalMarks      | Numeric     | Sum of Assignment + Exam + Project    |
| CGPA            | Numeric     | Cumulative GPA (3.0-10.0)            |
| Result          | Categorical | Pass / Fail                           |
| PlacementStatus | Categorical | Placed / Not Placed                   |

**Key characteristics:**
- Mix of numeric and categorical columns
- `ExamMarks` is intentionally stored as a string (requires type conversion)
- Missing values inserted across 6 columns
- 8 duplicate rows included
- `StudyHours` has a strong right skew (skewness = 2.03)
- Outliers present in `StudyHours`, `Attendance`, and `Age`

---

## Missing Value Analysis

The dataset has missing values distributed across six columns:

| Column          | Missing Count | Missing Percentage |
|-----------------|---------------|-------------------|
| StudyHours      | 128           | **25.20%**        |
| Attendance      | 61            | 12.01%            |
| AssignmentMarks | 42            | 8.27%             |
| CGPA            | 30            | 5.91%             |
| ProjectMarks    | 20            | 3.94%             |
| Age             | 16            | 3.15%             |

**Column with >20% missing**: `StudyHours` (25.20%)

**Imputation Strategy**:
- Numeric columns with **<= 20% missing** (Age, Attendance, AssignmentMarks, ProjectMarks, CGPA) were filled using the **median** — a robust measure unaffected by outliers.
- `StudyHours` (>20% missing) was imputed separately in Step 14 after skewness analysis to ensure the median is the appropriate measure.

**Why Median?** The median is preferred over the mean for imputation when data is skewed or contains outliers, as it provides a more representative central value that won't distort the distribution.

---

## Duplicate Analysis

- **Duplicates detected**: 8 rows
- **Duplicates removed**: 8 rows
- **Shape after removal**: 500 rows x 14 columns

Duplicates were identified using `df.duplicated().sum()` and removed with `df.drop_duplicates()`. These duplicates shared identical values across all columns, indicating they were true duplicates rather than coincidentally similar records.

---

## Data Type Conversion

Two types of conversions were performed:

1. **`ExamMarks` (String -> Numeric)**: This column was stored as text (e.g., `"66.6"`, `"72.7 marks"`). Using `pd.to_numeric(errors='coerce')`, valid numbers were converted and invalid entries (like `"72.7 marks"`) became NaN, which were then filled with the column median (57.6).

2. **Categorical Columns**: Four columns (`Gender`, `Department`, `Result`, `PlacementStatus`) were converted from generic `object`/`str` type to pandas `category` dtype for memory efficiency and semantic correctness.

---

## Memory Comparison

| Metric           | Value         |
|------------------|---------------|
| Memory BEFORE    | ~225 KB       |
| Memory AFTER     | ~92 KB        |
| Memory Saved     | ~133 KB       |
| Reduction        | **~59%**      |

Converting string columns to `category` type dramatically reduced memory usage. This is because categorical columns store each unique value only once internally and use integer codes for references, rather than storing the full string for every row.

---

## Skewness Interpretation

| Column          | Skewness |
|-----------------|----------|
| StudyHours      | **2.03** |
| Age             | **1.39** |
| Attendance      | -1.23    |
| ProjectMarks    | -0.75    |
| ExamMarks       | 0.16     |
| AssignmentMarks | -0.14    |
| TotalMarks      | -0.07    |
| CGPA            | -0.01    |

**Interpretation:**
- **StudyHours (skewness = 2.03)**: Highly right-skewed. Most students study a moderate number of hours, but a few study significantly more. The distribution has a long right tail.
- **Age (skewness = 1.39)**: Moderately right-skewed. Most students are 18-22, with a few older students pulling the tail rightward.
- **Attendance (skewness = -1.23)**: Left-skewed. Most students have high attendance, but a few have very low attendance pulling the tail leftward.

**Rule of thumb:**
- |skewness| < 0.5 = approximately symmetric
- 0.5 < |skewness| < 1.0 = moderately skewed
- |skewness| > 1.0 = highly skewed

---

## IQR Outlier Interpretation

### StudyHours
| Metric       | Value   |
|-------------|---------|
| Q1          | 1.00    |
| Q3          | 4.15    |
| IQR         | 3.15    |
| Lower Bound | -3.73   |
| Upper Bound | 8.88    |
| Outliers    | **31**  |

StudyHours has 31 outliers (values above 8.88 hours). These represent students who study significantly more than their peers. This aligns with the right-skewed distribution — the long tail contains these extreme studiers.

### Attendance
| Metric       | Value   |
|-------------|---------|
| Q1          | 72.70   |
| Q3          | 85.00   |
| IQR         | 12.30   |
| Lower Bound | 54.25   |
| Upper Bound | 103.45  |
| Outliers    | **16**  |

Attendance has 16 outliers, primarily students with very low attendance (below 54.25%). The upper bound exceeds 100%, so all upper outliers are capped by the natural maximum.

**Note**: Outliers were retained in the dataset for analysis, as they represent genuine (though extreme) student behaviors.

---

## Histogram Interpretation

![Distribution of Study Hours](images/histogram.png)

The histogram of `StudyHours` reveals a **strongly right-skewed distribution**:
- The majority of students study between 0.5 and 5 hours per day
- A significant gap exists between the **mean (3.45)** and **median (2.50)**, confirming the skewness
- The long right tail shows a small number of students studying 10-18 hours
- The mean is pulled rightward by the extreme values, making the median a more representative measure of central tendency

This pattern is realistic — most students study a moderate amount, while a few highly dedicated students study much more.

---

## Scatter Plot Interpretation

![Study Hours vs CGPA](images/scatter_plot.png)

The scatter plot of `StudyHours` vs `CGPA` (colored by `TotalMarks`) reveals:
- **No strong linear relationship** between study hours and CGPA — the points are widely dispersed
- The color gradient shows that higher Total Marks (red/warm colors) tend to correspond with higher CGPAs, as expected
- Some students with low study hours still achieve high CGPAs, suggesting that study efficiency, natural ability, or other factors play a role
- The scatter demonstrates that raw study hours alone are not a reliable predictor of academic performance

---

## Box Plot Interpretation

![Box Plot - Key Numeric Columns](images/box_plot.png)

The box plot compares five key numeric columns:
- **Attendance**: Compact IQR (72-85%) with several low outliers — most students attend regularly, but a few have very poor attendance
- **StudyHours**: Compact IQR with many upper outliers — confirms the right skew; the whiskers extend far to the right
- **AssignmentMarks**: Fairly symmetric distribution centered around 34, minimal outliers
- **ExamMarks**: Wider spread (IQR spanning ~48-68), reflecting greater variability in exam performance
- **ProjectMarks**: Slightly left-skewed with the median above the midpoint of the IQR, indicating most students perform well on projects

---

## Heatmap Interpretation

![Pearson Correlation Heatmap](images/heatmap.png)

Key correlations observed:
- **TotalMarks-CGPA (r = 0.89)**: Strongest correlation — CGPA is heavily derived from total marks
- **ExamMarks-TotalMarks (r = 0.80)**: Exam marks are the largest contributor to total marks
- **ExamMarks-CGPA (r = 0.70)**: Strong positive — exam performance strongly influences final GPA
- **AssignmentMarks-TotalMarks (r = 0.40)** and **ProjectMarks-TotalMarks (r = 0.42)**: Moderate positive correlations
- **StudyHours vs. academic metrics**: Surprisingly weak correlations (< 0.07), suggesting study hours alone don't predict performance
- **Attendance**: Nearly zero correlation with all academic metrics

---

## Pearson vs Spearman Interpretation

| Variable 1 | Variable 2    | Pearson | Spearman | Abs. Difference |
|-----------|---------------|---------|----------|-----------------|
| Age       | StudyHours    | 0.029   | -0.063   | **0.092**       |
| Age       | ProjectMarks  | -0.018  | 0.022    | 0.040           |
| StudyHours| ProjectMarks  | -0.003  | 0.032    | 0.035           |

**Interpretation:**
- **Pearson** measures *linear* relationships, while **Spearman** measures *monotonic* (rank-based) relationships.
- The largest difference is between **Age** and **StudyHours** (0.092). Pearson shows a slight positive linear correlation, but Spearman shows a negative monotonic trend. This reversal suggests the relationship is non-linear — perhaps middle-aged students study more while both younger and older students study less.
- Overall, the differences are small (all < 0.10), indicating that the relationships in this dataset are approximately linear. Large differences would suggest non-linear patterns that Pearson misses but Spearman captures.
- For strongly correlated pairs like **TotalMarks-CGPA** (Pearson=0.887, Spearman=0.868), the small difference (0.019) confirms a near-linear relationship.

---

## GroupBy Interpretation

### GroupBy Department - TotalMarks

| Department              | Mean   | Std    | Count |
|-------------------------|--------|--------|-------|
| Civil                   | 128.33 | 18.57  | 50    |
| Computer Science        | 126.95 | 18.09  | 122   |
| Electrical              | 124.52 | 17.88  | 72    |
| Electronics             | 127.53 | 16.42  | 91    |
| Information Technology  | 128.10 | 19.13  | 91    |
| Mechanical              | 130.13 | 18.63  | 74    |

**Key Findings:**
- **Highest Mean**: Mechanical (130.13) — students in this department score slightly higher on average
- **Lowest Mean**: Electrical (124.52)
- **Mean Ratio**: Mechanical / Electrical = **1.045** (only a 4.5% difference, suggesting relatively uniform performance across departments)
- **Highest Std**: Information Technology (19.13) — widest spread in scores, indicating the most variability in student performance
- **Lowest Std**: Electronics (16.42) — most consistent performance
- **Largest Department**: Computer Science (122 students) — over 24% of the student body

The relatively similar means across departments (range of ~5.6 marks) suggest that academic performance is not strongly department-dependent. However, the varying standard deviations indicate different levels of consistency within departments.

---

## Part 1 Conclusion

This EDA project successfully demonstrated the complete data cleaning and exploratory analysis pipeline:

1. **Data Quality Issues Identified**: The dataset contained 6 columns with missing values (up to 25.2%), 8 duplicate rows, incorrect data types, and significant outliers — all common in real-world datasets.

2. **Effective Cleaning**: Median imputation preserved distribution shapes for skewed data, duplicate removal restored the intended dataset size, and type conversions achieved a ~59% memory reduction.

3. **Key Statistical Insights**:
   - `StudyHours` is the most skewed column (2.03), requiring special handling
   - 31 outliers in `StudyHours` and 16 in `Attendance` were identified but retained
   - `TotalMarks` and `CGPA` are the most strongly correlated pair (r = 0.89)
   - Study hours show surprisingly weak correlation with academic performance

4. **Department Analysis**: Academic performance is relatively uniform across departments, with only a 4.5% difference between the highest and lowest mean TotalMarks.

5. **Correlation Methods**: Pearson and Spearman correlations largely agree (differences < 0.10), confirming approximately linear relationships in the dataset.

---
---

# Part 2 - Machine Learning: Regression and Classification

This section builds on the cleaned dataset from Part 1 and applies machine learning techniques for prediction and classification.

---

## Target Definitions

### Regression Target (`y_reg`)
- **Column**: `TotalMarks`
- **Type**: Continuous numeric
- **Goal**: Predict the total marks a student will score based on their features
- **Statistics**: Mean = 127.52, Std = 18.07, Range = [64.0, 179.1]

### Classification Target (`y_clf`)
- **Definition**: `y_clf = (TotalMarks > TotalMarks.median()).astype(int)`
- **Threshold**: TotalMarks > 127.4 (the median)
- **Class 0**: Below or equal to median (251 students)
- **Class 1**: Above median (249 students)
- **Balance**: Nearly balanced (50.2% vs 49.8%) — no severe imbalance

### Feature Selection
Columns **dropped** from the feature matrix:
- `StudentID`, `Name`: Identifiers, not predictive features
- `TotalMarks`: The target variable itself
- `CGPA`, `Result`: Derived from TotalMarks (would cause **data leakage**)
- `PlacementStatus`: A downstream outcome, not a predictor

**Final features used**: Gender, Department, Age, Attendance, StudyHours, AssignmentMarks, ExamMarks, ProjectMarks

---

## Encoding Decisions

| Column | Type | Encoding Method | Rationale |
|--------|------|-----------------|----------|
| Gender | Binary nominal | **Label Encoding** (Female=0, Male=1) | Only 2 categories; label encoding is equivalent to one-hot for binary features |
| Department | Multi-class nominal | **One-Hot Encoding** (`drop_first=True`) | No natural ordering; 6 categories create 5 dummy columns |

**Why `drop_first=True`?** Dropping one dummy column avoids **multicollinearity** (the dummy variable trap). With 6 departments, we create 5 columns — the dropped category becomes the baseline reference.

**Result**: 8 original features expanded to **12 encoded features**.

---

## Train/Test Split Explanation

```python
train_test_split(X, y, test_size=0.20, random_state=42)
```

| Split | Size | Purpose |
|-------|------|--------|
| Training set | 400 samples (80%) | Used to train the model — the model learns patterns from this data |
| Test set | 100 samples (20%) | Used to evaluate the model — simulates unseen, real-world data |

**Why 80/20?** This is a standard split that provides enough training data while retaining sufficient test data for reliable evaluation. With 500 samples, 100 test samples give reasonable confidence in metric estimates.

**`random_state=42`**: Ensures reproducibility — the same split occurs every time the code is run.

---

## Scaling Explanation & Data Leakage

### Why Scale?
StandardScaler transforms each feature to have **mean = 0** and **standard deviation = 1**. This is critical because:
- Linear models treat all features equally in their optimization — a feature with range [0, 100] would dominate one with range [0, 1]
- Regularization penalties (Ridge, Logistic Regression with C) are sensitive to feature magnitudes

### Data Leakage Prevention
```python
scaler.fit_transform(X_train)    # Fit + transform on training data
scaler.transform(X_test)          # Transform only on test data
```

**Critical rule**: The scaler is fitted **only on training data**. If we fit on the entire dataset, the scaler would learn test-set statistics (mean, std) and leak future information into training — this is called **data leakage**.

**Consequence of leakage**: Artificially inflated performance metrics that won't generalize to truly unseen data.

---

## Linear Regression Interpretation

| Metric | Value |
|--------|-------|
| Mean Squared Error (MSE) | 9.2987 |
| R-squared (R2) | **0.9639** |

**R2 = 0.9639** means the model explains **96.4% of the variance** in TotalMarks. This is exceptionally high because TotalMarks is the sum of AssignmentMarks + ExamMarks + ProjectMarks — the component scores are near-perfect predictors of their sum.

**MSE = 9.30** means the average squared prediction error is about 9.3 marks-squared, or approximately +/-3 marks on average (sqrt(9.3) = 3.05).

---

## Coefficient Interpretation

| Feature | Coefficient | Interpretation |
|---------|------------|----------------|
| **ExamMarks** | **14.76** | Strongest predictor — a 1-std increase in ExamMarks increases TotalMarks by ~14.8 |
| **AssignmentMarks** | **7.74** | Second strongest — significant positive impact |
| **ProjectMarks** | **7.49** | Third strongest — nearly equal to AssignmentMarks |
| Department_Mechanical | 0.22 | Negligible effect |
| Gender | 0.13 | Negligible effect |
| StudyHours | -0.03 | Essentially no effect |
| Age | -0.23 | Slight negative (older students score marginally lower) |

**Key insight**: The three component scores (Exam, Assignment, Project) dominate predictions because TotalMarks is their sum. Demographic and behavioral features (Gender, Age, Attendance, StudyHours, Department) have negligible coefficients, confirming they don't significantly predict total marks.

---

## Ridge Regression Explanation

Ridge Regression adds an **L2 regularization penalty** to the linear regression loss function:

$$\text{Loss} = \sum(y_i - \hat{y}_i)^2 + \alpha \sum \beta_j^2$$

| Metric | Linear Regression | Ridge (alpha=1.0) |
|--------|-------------------|---------|
| MSE | 9.2987 | 9.2814 |
| R2 | 0.96387 | 0.96394 |

**Observation**: Ridge performs almost identically to OLS Linear Regression. This is expected because:
1. The model isn't overfitting (R2 is already very stable)
2. Alpha=1.0 applies only mild regularization
3. The relationship is genuinely linear (marks sum = component marks)

**When Ridge helps**: Ridge shines when there are many correlated features or when the model overfits. Here, with clean linear relationships, regularization adds minimal benefit.

---

## Logistic Regression Explanation

Logistic Regression models the **probability** that a student belongs to the "Above Median" class:

$$P(y=1|X) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 x_1 + ... + \beta_n x_n)}}$$

**Parameters used**:
- `C=1.0`: Inverse regularization strength (higher C = less regularization)
- `max_iter=1000`: Maximum optimization iterations to ensure convergence
- `class_weight=None`: Classes are balanced (49% vs 51%), so no reweighting needed

**Class imbalance check**: The minority class is at 49.0%, well above the 35% threshold, so `class_weight='balanced'` was not needed.

---

## Confusion Matrix Interpretation

```
              Predicted: 0    Predicted: 1
Actual: 0        TN=45           FP=2
Actual: 1        FN=4            TP=49
```

| Cell | Count | Meaning |
|------|-------|---------|
| **True Negatives (TN)** | 45 | Correctly identified as below median |
| **False Positives (FP)** | 2 | Below-median students incorrectly classified as above |
| **False Negatives (FN)** | 4 | Above-median students missed (classified as below) |
| **True Positives (TP)** | 49 | Correctly identified as above median |

**Total errors**: Only 6 out of 100 test samples were misclassified (94% accuracy).

---

## Precision & Recall Formulas

### Precision
$$\text{Precision} = \frac{TP}{TP + FP} = \frac{49}{49 + 2} = 0.9608$$

**Interpretation**: Of all students the model predicted as "Above Median", 96.1% actually were above median. High precision means few false alarms.

### Recall (Sensitivity)
$$\text{Recall} = \frac{TP}{TP + FN} = \frac{49}{49 + 4} = 0.9245$$

**Interpretation**: Of all students who actually were above median, the model correctly identified 92.5%. High recall means few missed cases.

### F1 Score
$$F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = 0.9423$$

The harmonic mean of precision and recall, providing a single balanced metric.

### Accuracy
$$\text{Accuracy} = \frac{TP + TN}{Total} = \frac{49 + 45}{100} = 0.9400$$

---

## ROC & AUC Explanation

![ROC Curve](images/roc_curve.png)

**ROC Curve** (Receiver Operating Characteristic) plots **True Positive Rate (Recall)** vs **False Positive Rate** at all classification thresholds.

- **Perfect classifier**: Hugs the top-left corner (TPR=1, FPR=0)
- **Random classifier**: Follows the diagonal line (AUC=0.5)
- **Our model**: AUC = **0.9711** — excellent discrimination ability

**AUC (Area Under the Curve)** summarizes the ROC curve as a single number:
- AUC = 1.0: Perfect classifier
- AUC = 0.9-1.0: Excellent
- AUC = 0.8-0.9: Good
- AUC = 0.5: Random (useless)

Our AUC of **0.971** indicates the model has a 97.1% chance of correctly ranking a randomly chosen above-median student higher than a randomly chosen below-median student.

---

## Threshold Comparison Explanation

| Threshold | Precision | Recall | F1 |
|-----------|-----------|--------|----|
| 0.30 | 0.9107 | 0.9623 | 0.9358 |
| 0.40 | 0.9259 | 0.9434 | 0.9346 |
| **0.50** | **0.9608** | **0.9245** | **0.9423** |
| 0.60 | 0.9565 | 0.8302 | 0.8889 |
| 0.70 | 0.9767 | 0.7925 | 0.8750 |

**Best threshold**: **0.50** (highest F1 = 0.9423)

**Key observations**:
- **Lower thresholds** (0.30, 0.40): Higher recall (catch more positives) but lower precision (more false positives)
- **Higher thresholds** (0.60, 0.70): Higher precision (fewer false positives) but lower recall (miss more true positives)
- **0.50 threshold**: Provides the best balance between precision and recall

This is the classic **precision-recall tradeoff**: lowering the threshold casts a wider net (more positives predicted), while raising it becomes more selective.

---

## Regularization Explanation (C Parameter)

In Logistic Regression, `C` is the **inverse regularization strength**:

$$\text{Loss} = \sum \text{log\_loss}(y_i, \hat{p}_i) + \frac{1}{C} \sum \beta_j^2$$

| Parameter | C=1.0 | C=0.01 |
|-----------|-------|--------|
| Regularization | Moderate | **Strong** (100x more) |
| Precision | 0.9608 | 0.9600 |
| Recall | 0.9245 | 0.9057 |
| AUC | **0.9711** | 0.9631 |

**Meaning of C**:
- **Large C** (e.g., 1.0): Less regularization, model fits training data more closely
- **Small C** (e.g., 0.01): More regularization, coefficients are shrunk toward zero, model is simpler

**Observation**: C=1.0 slightly outperforms C=0.01 across all metrics. The stronger regularization with C=0.01 was unnecessarily restrictive — the model's features are genuinely predictive, and shrinking their coefficients slightly hurt performance.

---

## Bootstrap & Confidence Interval Interpretation

### Bootstrap Method
1. Draw **500 random samples** with replacement from the test set
2. For each sample, compute AUC for both models (C=1.0 and C=0.01)
3. Calculate the AUC difference: `AUC(C=1.0) - AUC(C=0.01)`
4. Build a **95% confidence interval** from the 2.5th and 97.5th percentiles

### Results

| Metric | Value |
|--------|-------|
| Mean AUC Difference | 0.0080 |
| Lower CI (2.5%) | -0.0034 |
| Upper CI (97.5%) | 0.0263 |
| 95% CI | **[-0.0034, 0.0263]** |

### Interpretation

The 95% confidence interval **includes zero** (lower bound = -0.0034 < 0). This means:

- We **cannot** conclude that C=1.0 is statistically significantly better than C=0.01
- The observed AUC difference of 0.008 could plausibly be due to random sampling variation
- Both models perform comparably on this dataset

**Why this matters**: In practice, if two models perform similarly, we might prefer the more regularized model (C=0.01) because it is simpler and less prone to overfitting on new data. However, both are excellent classifiers (AUC > 0.96).

---

## Part 2 Conclusion

1. **Regression Performance**: Both Linear Regression (R2=0.964) and Ridge Regression (R2=0.964) achieved excellent performance. The near-perfect R2 is because TotalMarks is the sum of the three component marks used as features.

2. **Top Predictors**: ExamMarks (coeff=14.76), AssignmentMarks (7.74), and ProjectMarks (7.49) are the dominant predictors. Demographic features have negligible impact.

3. **Classification Performance**: Logistic Regression achieved 94% accuracy, 96.1% precision, 92.5% recall, and AUC=0.971 — an excellent classifier.

4. **Optimal Threshold**: The default threshold of 0.50 yielded the best F1 score (0.942), providing the ideal balance between precision and recall.

5. **Regularization**: Moderate regularization (C=1.0) slightly outperformed strong regularization (C=0.01), but the difference was not statistically significant (bootstrap CI includes zero).

6. **No Data Leakage**: All scaling was performed after the train/test split, with the scaler fitted exclusively on training data.

---

## Requirements

- Python 3.8+
- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- scikit-learn >= 1.3.0
- joblib >= 1.3.0
- imbalanced-learn >= 0.11.0
- jupyter >= 1.0.0

Install with:
```bash
pip install -r requirements.txt
```

---
---

# Part 3 - Advanced Machine Learning

This section builds on the cleaned dataset and Part 2 preprocessing pipeline to implement advanced classification techniques: Decision Trees, Random Forest, Gradient Boosting, cross-validation, hyperparameter tuning, and model serialization.

---

## Decision Tree Explanation

A **Decision Tree** is a non-parametric supervised learning algorithm that makes predictions by learning a hierarchy of **if-else decision rules** from the training data.

**How it works:**
1. Starting from the root node, the algorithm selects the **best feature** and **best threshold** to split the data
2. The "best" split is chosen to maximise the purity of the resulting child nodes (measured by Gini or Entropy)
3. This process repeats recursively for each child node until a stopping criterion is met (e.g., max depth, min samples, or all samples belong to one class)
4. Each **leaf node** contains the final prediction — the majority class in that node

**Advantages:**
- Easy to interpret and visualise
- No feature scaling required
- Handles both numeric and categorical data
- Can model non-linear relationships

**Disadvantages:**
- Prone to **overfitting** (especially with no depth limit)
- Unstable — small data changes can produce very different trees
- Biased toward features with more levels

---

## Overfitting Explanation

**Overfitting** occurs when a model learns the training data **too well**, capturing noise and random fluctuations rather than the true underlying pattern.

### Baseline Decision Tree Results

| Metric | Value |
|--------|-------|
| Training Accuracy | **1.0000** |
| Test Accuracy | **0.8300** |
| Test ROC-AUC | 0.8312 |
| Tree Depth | 10 |
| Number of Leaves | 41 |

**Signs of overfitting:**
- **Perfect training accuracy (1.0)** but significantly lower test accuracy (0.83)
- The tree grew to depth 10 with 41 leaves — essentially memorising each training sample
- Each leaf may contain only a single sample, creating a "lookup table" rather than a generalised model

**Why it happens with default Decision Trees:**
- No `max_depth` limit → tree grows until every leaf is pure
- No `min_samples_split` constraint → even nodes with 2 samples get split
- The tree "memorises" the training data, creating decision boundaries around individual data points

---

## Controlled Tree & Hyperparameters

By adding constraints, we prevent the tree from memorising training data and force it to learn general patterns.

### `max_depth` Explanation
- **What it does**: Limits the maximum depth (number of levels) of the tree
- **`max_depth=5`**: The tree can have at most 5 levels of splits
- **Effect**: Prevents the tree from creating overly specific rules that only apply to individual training samples
- **Trade-off**: Too small → underfitting (can't capture patterns); too large → overfitting

### `min_samples_split` Explanation
- **What it does**: The minimum number of samples required to split an internal node
- **`min_samples_split=20`**: A node must have at least 20 samples to be split further
- **Effect**: Prevents splits on small groups that may represent noise
- **Trade-off**: Too large → underfitting; too small → no effect

### Controlled Tree Results

| Metric | Baseline (default) | Controlled (depth=5, split=20) |
|--------|-------------------|-------------------------------|
| Training Accuracy | 1.0000 | 0.9400 |
| Test Accuracy | 0.8300 | **0.8600** |
| Test ROC-AUC | 0.8312 | **0.8613** |
| Tree Depth | 10 | 5 |
| Leaves | 41 | 19 |

**Key observation**: The controlled tree has **lower training accuracy** (0.94 vs 1.00) but **higher test accuracy** (0.86 vs 0.83). This demonstrates that constraining the model improves generalisation — the gap between train and test accuracy shrinks from 0.17 to 0.08.

---

## Gini & Entropy Formulas

Decision trees use **impurity measures** to evaluate the quality of a split. The two most common are Gini and Entropy.

### Gini Impurity Formula

$$\text{Gini}(t) = 1 - \sum_{i=1}^{C} p_i^2$$

Where $p_i$ is the proportion of class $i$ samples at node $t$, and $C$ is the number of classes.

**Interpretation:**
- Gini = 0: Node is **pure** (all samples belong to one class)
- Gini = 0.5: Maximum impurity for binary classification (50/50 split)
- Measures the probability of **misclassifying** a randomly chosen sample

### Entropy (Information Gain) Formula

$$\text{Entropy}(t) = -\sum_{i=1}^{C} p_i \log_2(p_i)$$

**Interpretation:**
- Entropy = 0: Node is **pure**
- Entropy = 1: Maximum impurity for binary classification (50/50 split)
- Measures the **amount of disorder** or **uncertainty** in the node
- Information Gain = Entropy(parent) - Weighted Entropy(children)

### Gini vs Entropy Comparison Results

| Criterion | Test Accuracy | Test ROC-AUC |
|-----------|--------------|-------------|
| Gini | 0.8600 | 0.8563 |
| Entropy | 0.8700 | 0.9079 |

**Observations:**
- Entropy performed better on this dataset (AUC: 0.908 vs 0.856)
- In practice, Gini and Entropy often produce similar results
- Gini is **computationally faster** (no log calculation), making it the default in scikit-learn
- Entropy tends to produce slightly more balanced trees

---

## Random Forest & Bagging Explanation

### Random Forest

A **Random Forest** is an ensemble of multiple decision trees that combines their predictions through **majority voting** (classification) or **averaging** (regression).

**How it works:**
1. Create `n_estimators` (100) bootstrap samples from the training data
2. Train one decision tree on each bootstrap sample
3. At each split, consider only a **random subset** of features (typically √n_features)
4. Aggregate predictions: majority vote for classification

### Bagging (Bootstrap Aggregating)

**Bagging** is the ensemble strategy that Random Forest uses:
1. **Bootstrap**: Sample with replacement from the training data (each tree sees ~63.2% of unique samples)
2. **Aggregation**: Combine predictions from all trees

**Why bagging reduces overfitting:**
- Individual trees are high-variance (each may overfit differently)
- Averaging many high-variance models **reduces variance** without increasing bias
- Random feature selection at each split further **decorrelates** the trees

### Random Forest Results

| Metric | Value |
|--------|-------|
| Training Accuracy | 1.0000 |
| Test Accuracy | **0.9000** |
| Test ROC-AUC | **0.9554** |

The Random Forest significantly outperforms the single Decision Tree (AUC: 0.955 vs 0.861), demonstrating the power of ensembling.

---

## Feature Importance Explanation

Random Forest provides **feature importance scores** based on how much each feature reduces impurity (Gini) across all trees.

![Feature Importance](images/feature_importance.png)

### Top 5 Features

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | **ExamMarks** | 0.4424 |
| 2 | **ProjectMarks** | 0.1781 |
| 3 | **AssignmentMarks** | 0.1421 |
| 4 | Attendance | 0.0673 |
| 5 | StudyHours | 0.0610 |

**Interpretation:**
- The three component scores (ExamMarks, ProjectMarks, AssignmentMarks) dominate with a combined importance of **0.7626** (76.3%)
- This makes sense because TotalMarks = AssignmentMarks + ExamMarks + ProjectMarks
- ExamMarks alone accounts for 44.2% of the model's predictive power, consistent with its highest coefficient in Part 2's Linear Regression
- Demographic and behavioural features (Age, Gender, Department) have low importance (<6% each)
- Department dummies have the **lowest importance** (~1-3% each), suggesting academic performance is department-independent

---

## Gradient Boosting Explanation

**Gradient Boosting** is an ensemble method that builds trees **sequentially**, where each new tree corrects the errors of the previous trees.

**How it differs from Random Forest:**
| Aspect | Random Forest (Bagging) | Gradient Boosting (Boosting) |
|--------|------------------------|------------------------------|
| Tree building | **Parallel** (independent) | **Sequential** (each depends on previous) |
| Learning strategy | Each tree sees full problem | Each tree focuses on **residual errors** |
| Tree depth | Typically deep | Typically **shallow** (depth=3) |
| Overfitting risk | Lower (averaging reduces variance) | Higher (must control with learning rate) |

**Key hyperparameters:**
- `n_estimators=100`: Number of sequential trees (boosting rounds)
- `learning_rate=0.1`: Shrinkage factor — scales each tree's contribution. Lower values need more trees but generalise better
- `max_depth=3`: Shallow trees ("weak learners") — each tree captures a simple pattern

### Gradient Boosting Results

| Metric | Value |
|--------|-------|
| Training Accuracy | 0.9975 |
| Test Accuracy | **0.9200** |
| Test ROC-AUC | **0.9619** |

Gradient Boosting achieves the **highest test accuracy** (0.92) and **highest test AUC** (0.962) among all individual models, demonstrating the effectiveness of sequential error correction.

---

## Feature Ablation Interpretation

Feature ablation tests whether **low-importance features** can be removed without harming model performance.

### Process
1. Identified the **5 least important features** from Random Forest: all 5 Department dummy columns
2. Removed them from the feature matrix (12 → 7 features)
3. Retrained Random Forest with **identical hyperparameters**

### Results

| Model | Features | Test ROC-AUC |
|-------|----------|-------------|
| Full Model | 12 | 0.9554 |
| Reduced Model | 7 | 0.9631 |

**Interpretation:**
- Removing 5 low-importance department features had **minimal impact** (AUC difference < 0.01)
- The reduced model actually slightly **improved** AUC, suggesting the department dummies were adding noise
- This confirms that the **top 7 features** (ExamMarks, ProjectMarks, AssignmentMarks, Attendance, StudyHours, Age, Gender) carry essentially all the predictive signal
- **Practical benefit**: Fewer features means a simpler, faster, and more interpretable model

---

## Cross Validation Explanation

**Cross-validation** provides a more robust estimate of model performance than a single train/test split.

### StratifiedKFold (k=5)
- Splits training data into **5 folds** of equal size
- Each fold serves as the validation set exactly once
- **Stratified**: Preserves the class distribution (50/50) in each fold
- `shuffle=True, random_state=42`: Randomises fold assignment reproducibly

### Cross-Validation Results

| Model | Mean AUC | Std Dev |
|-------|----------|---------|
| **Logistic Regression** | **0.9836** | **0.0083** |
| Controlled Decision Tree | 0.8898 | 0.0337 |
| Random Forest | 0.9549 | 0.0204 |
| Gradient Boosting | 0.9577 | 0.0153 |

**Key observations:**
- **Logistic Regression wins** with the highest mean AUC (0.984) and lowest standard deviation (0.008)
- This is because the underlying relationship is nearly linear (TotalMarks = sum of component marks)
- Logistic Regression's simplicity is an advantage here — it doesn't need the complexity of tree-based models
- Standard deviation measures **stability**: lower is better. Logistic Regression is the most consistent
- Gradient Boosting slightly edges Random Forest (0.958 vs 0.955), but both are strong
- The Controlled Decision Tree has the highest variance (0.034), indicating sensitivity to fold composition

---

## GridSearchCV & Pipeline Explanation

### Pipeline Explanation

A **Pipeline** chains multiple preprocessing steps and a model into a single object:

```
SimpleImputer(strategy="median") → StandardScaler() → RandomForestClassifier()
```

**Benefits:**
- **Prevents data leakage**: Each cross-validation fold's scaling is fitted only on that fold's training data
- **Reproducibility**: All preprocessing is tied to the model
- **Deployment**: Save and load the entire pipeline as one object
- **Clean code**: Single `.fit()` and `.predict()` calls

### GridSearchCV Explanation

**GridSearchCV** exhaustively searches all combinations of hyperparameters to find the best configuration.

**Parameter grid:**

| Parameter | Values Tested |
|-----------|--------------|
| `n_estimators` | 50, 100, 200 |
| `max_depth` | 5, 10, None |
| `min_samples_leaf` | 1, 5 |

**Total configurations**: 3 × 3 × 2 = **18 combinations**

Each combination is evaluated using **5-fold cross-validation**, totalling 18 × 5 = **90 model fits**.

### GridSearchCV Results

| Metric | Value |
|--------|-------|
| Best AUC Score | **0.9594** |
| Best `n_estimators` | 200 |
| Best `max_depth` | 10 |
| Best `min_samples_leaf` | 1 |

**Interpretation:**
- The best configuration uses **200 trees** (more trees = better averaging)
- `max_depth=10` provides sufficient complexity without severe overfitting
- `min_samples_leaf=1` allows the finest-grained decisions (since the forest ensemble handles overfitting)

---

## Learning Curve Interpretation

A **learning curve** shows how model performance changes as the amount of training data increases.

![Learning Curve](images/learning_curve.png)

### Learning Curve Data

| Training Fraction | Samples | Training AUC | Test AUC |
|-------------------|---------|-------------|----------|
| 20% | 80 | 1.0000 | 0.8800 |
| 40% | 160 | 1.0000 | 0.9199 |
| 60% | 240 | 1.0000 | 0.9394 |
| 80% | 320 | 1.0000 | 0.9542 |
| 100% | 400 | 1.0000 | 0.9566 |

**Interpretation:**
- **Training AUC is always 1.0**: The Random Forest memorises the training data at every fraction (expected for tree ensembles)
- **Test AUC steadily increases**: From 0.88 (20%) to 0.957 (100%), showing the model benefits from more data
- **The gap narrows**: At 20%, the gap is 0.12; at 100%, it's only 0.04. More data reduces overfitting
- **Diminishing returns**: The biggest jump is from 20% to 40% (+0.04 AUC); later gains are smaller
- **No plateau in test AUC**: Performance is still improving at 100%, suggesting that **more training data could further improve the model**

---

## Bias vs Variance Discussion

The **bias-variance tradeoff** is a fundamental concept in machine learning that explains underfitting and overfitting.

### Bias
- **Definition**: Error from overly simplistic assumptions in the model
- **High bias** → model is too simple → **underfitting** → fails to capture patterns
- **Example**: A linear model trying to fit a highly non-linear relationship

### Variance
- **Definition**: Error from excessive sensitivity to fluctuations in the training data
- **High variance** → model is too complex → **overfitting** → captures noise
- **Example**: An unrestricted Decision Tree that memorises every data point

### How Our Models Demonstrate This

| Model | Bias | Variance | Evidence |
|-------|------|----------|----------|
| DT Baseline (default) | Low | **High** | Train=1.00, Test=0.83 (gap=0.17) |
| DT Controlled (depth=5) | Moderate | Moderate | Train=0.94, Test=0.86 (gap=0.08) |
| Random Forest (100 trees) | Low | **Low** | Train=1.00, Test=0.90 (gap=0.10) |
| Gradient Boosting | Low | Low | Train=0.998, Test=0.92 (gap=0.08) |
| Logistic Regression | Moderate | **Very Low** | CV Std=0.008 (most stable) |

**Key insight**: The ensemble methods (Random Forest, Gradient Boosting) achieve the ideal balance — low bias AND low variance. Logistic Regression has the lowest variance but slightly higher bias (still excellent due to the linear nature of this particular problem).

**Learning curve evidence**: The persistent gap between training AUC (1.0) and test AUC (0.96) at 100% data indicates some remaining variance. The gap could be further reduced with more data or stronger regularisation.

---

## Best Parameters & Final Recommendation

### GridSearchCV Best Parameters

```python
{
    'randomforestclassifier__n_estimators': 200,
    'randomforestclassifier__max_depth': 10,
    'randomforestclassifier__min_samples_leaf': 1
}
```

### Cross-Validation Comparison Table

| Model | Mean AUC | Std Dev | Rank |
|-------|----------|---------|------|
| **Logistic Regression** | **0.9836** | **0.0083** | **1** |
| Gradient Boosting | 0.9577 | 0.0153 | 2 |
| Random Forest | 0.9549 | 0.0204 | 3 |
| Controlled Decision Tree | 0.8898 | 0.0337 | 4 |

### Final Recommendation

**For this dataset, Logistic Regression (from Part 2) remains the best model.**

**Reasoning:**
1. **Highest AUC** (0.984): Logistic Regression outperforms all tree-based models in cross-validation
2. **Most stable** (Std=0.008): Lowest variance across folds, meaning results are consistent
3. **Simplest**: Fewest hyperparameters, fastest to train, easiest to interpret
4. **Why it wins**: The classification target (TotalMarks > median) is derived from the sum of ExamMarks, AssignmentMarks, and ProjectMarks — a **linear relationship** that Logistic Regression is ideally suited for
5. **Occam's Razor**: When a simple model performs as well as (or better than) complex models, prefer the simple model

**When to prefer tree-based models:**
- Non-linear relationships between features and target
- Complex feature interactions
- When interpretability of individual decisions matters (Decision Tree)
- When feature importance is needed (Random Forest)
- When maximum predictive accuracy is critical and the relationship is non-linear (Gradient Boosting)

### Model Serialization

The best GridSearchCV pipeline has been serialized to `best_model.pkl` using joblib:

```python
# Save
joblib.dump(best_pipeline, 'best_model.pkl')

# Load and predict
loaded_model = joblib.load('best_model.pkl')
predictions = loaded_model.predict(new_data)
```

The pipeline handles imputation, scaling, and prediction in a single call — ready for production deployment.

---

## Part 3 Conclusion

1. **Overfitting Demonstrated**: The baseline Decision Tree achieved perfect training accuracy (1.0) but only 83% test accuracy — a clear example of overfitting. Constraints (max_depth=5, min_samples_split=20) improved test accuracy to 86%.

2. **Ensemble Methods Excel**: Random Forest (AUC=0.955) and Gradient Boosting (AUC=0.962) significantly outperformed single Decision Trees (AUC=0.861), demonstrating the power of ensemble learning.

3. **Feature Importance Confirmed**: ExamMarks (44.2%), ProjectMarks (17.8%), and AssignmentMarks (14.2%) are the top three predictors, consistent with Part 2's coefficient analysis. Removing 5 low-importance department features had negligible impact.

4. **Cross-Validation Winner**: Logistic Regression (AUC=0.984) outperformed all tree-based models in 5-fold cross-validation, confirming that the underlying relationship is fundamentally linear.

5. **GridSearchCV Optimisation**: The best Random Forest configuration (200 trees, max_depth=10, min_samples_leaf=1) achieved AUC=0.959 through exhaustive search of 18 hyperparameter combinations.

6. **Learning Curve Analysis**: The model benefits from more data (AUC improves from 0.88 at 20% to 0.96 at 100%), with no clear plateau — suggesting additional data could further improve performance.

7. **Bias-Variance Tradeoff**: Ensemble methods achieve the best balance of low bias and low variance, while Logistic Regression achieves the lowest variance overall due to the linear nature of the problem.

8. **Model Deployed**: The best pipeline is serialized to `best_model.pkl` using joblib, ready for production use with a single `predict()` call that handles all preprocessing.

---

*Project created for academic purposes — Part 1: Data Acquisition, Cleaning, and Exploratory Analysis | Part 2: Machine Learning: Regression and Classification | Part 3: Advanced Machine Learning: Decision Trees, Ensemble Methods, and Model Deployment*
