
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("nasbench101_flat_dataset.csv")

print("Dataset shape:", df.shape)
print("Unique architectures:",
      df["architecture_hash"].nunique())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# ==========================================
# 2. DATASET OVERVIEW
# ==========================================

print("\nNumerical statistics:")
print(df.describe())

print("\nRecords per architecture:")
print(df.groupby("architecture_hash").size())

print("\nRecords per epoch:")
print(df["epoch"].value_counts().sort_index())

print("\nUnique architectures:")
print(
    df[["architecture_hash", "operations",
        "trainable_parameters"]]
    .drop_duplicates()
    .to_string(index=False)
)

# ==========================================
# 3. ACCURACY DISTRIBUTIONS
# ==========================================

accuracy_columns = [
    "train_accuracy",
    "validation_accuracy",
    "test_accuracy"
]

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for ax, col in zip(axes, accuracy_columns):
    sns.histplot(
        df[col],
        bins=15,
        kde=True,
        ax=ax
    )
    ax.set_title(col.replace("_", " ").title())
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# ==========================================
# 4. ACCURACY DISTRIBUTION BY EPOCH
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for ax, col in zip(axes, accuracy_columns):
    sns.boxplot(
        data=df,
        x="epoch",
        y=col,
        ax=ax
    )
    ax.set_title(f"{col} by Epoch")

plt.tight_layout()
plt.show()

# ==========================================
# 5. ACCURACY PROGRESSION
# ==========================================

epoch_summary = (
    df.groupby("epoch")[accuracy_columns]
    .agg(["mean", "std"])
)

print("\nAccuracy by epoch:")
print(epoch_summary)

fig, ax = plt.subplots(figsize=(9, 5))

for col in accuracy_columns:
    summary = df.groupby("epoch")[col].agg(
        ["mean", "std"]
    )

    ax.errorbar(
        summary.index,
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        capsize=4,
        label=col
    )

ax.set_title("Accuracy Progression Across Epochs")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.legend()
ax.grid(alpha=0.3)

plt.show()

# ==========================================
# 6. ARCHITECTURE PERFORMANCE
# ==========================================

arch_summary = (
    df.groupby("architecture_hash")
    .agg(
        train_accuracy=("train_accuracy", "mean"),
        validation_accuracy=("validation_accuracy", "mean"),
        test_accuracy=("test_accuracy", "mean"),
        training_time=("training_time_seconds", "mean"),
        parameters=("trainable_parameters", "first"),
        records=("trial", "count")
    )
)

print("\nArchitecture summary:")
print(arch_summary)

# ==========================================
# 7. TRAINING TIME ANALYSIS
# ==========================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="epoch",
    y="training_time_seconds"
)

plt.title("Training Time by Epoch")
plt.xlabel("Epoch")
plt.ylabel("Training Time (seconds)")
plt.show()

# ==========================================
# 8. ARCHITECTURE OPERATIONS
# ==========================================

# Extract convolution and pooling operations
def extract_operations(operation_string):
    return re.findall(
        r"conv(?:1x1|3x3)|maxpool3x3",
        operation_string
    )

architectures = (
    df[["architecture_hash", "operations"]]
    .drop_duplicates()
    .copy()
)

architectures["operation_list"] = (
    architectures["operations"]
    .apply(extract_operations)
)

# Count operation frequency
all_operations = [
    op
    for ops in architectures["operation_list"]
    for op in ops
]

operation_counts = pd.Series(
    all_operations
).value_counts()

print("\nOperation frequency:")
print(operation_counts)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=operation_counts.index,
    y=operation_counts.values
)

plt.title("Operation Frequency Across Unique Architectures")
plt.xlabel("Operation")
plt.ylabel("Frequency")
plt.xticks(rotation=20)
plt.show()

# ==========================================
# 9. OPERATION POSITION ANALYSIS
# ==========================================

position_data = []

for _, row in architectures.iterrows():
    for position, operation in enumerate(
        row["operation_list"], start=1
    ):
        position_data.append({
            "architecture_hash": row["architecture_hash"],
            "position": position,
            "operation": operation
        })

position_df = pd.DataFrame(position_data)

position_counts = pd.crosstab(
    position_df["position"],
    position_df["operation"]
)

print("\nOperation frequency by position:")
print(position_counts)

plt.figure(figsize=(10, 6))

sns.heatmap(
    position_counts,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Operation Frequency by Sequential Position")
plt.xlabel("Operation")
plt.ylabel("Operation Position")
plt.show()

# ==========================================
# 10. PARAMETERS VS ACCURACY
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="trainable_parameters",
    y="test_accuracy",
    hue="architecture_hash",
    style="epoch",
    s=100
)

plt.title("Trainable Parameters vs Test Accuracy")
plt.xlabel("Trainable Parameters")
plt.ylabel("Test Accuracy")
plt.show()

# ==========================================
# 11. CORRELATION ANALYSIS
# ==========================================

numeric_columns = [
    "trainable_parameters",
    "epoch",
    "training_time_seconds",
    "train_accuracy",
    "validation_accuracy",
    "test_accuracy"
]

correlation = df[numeric_columns].corr()

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Numerical Feature Correlation")
plt.show()

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n========== FINAL EDA SUMMARY ==========")

print("Total records:", len(df))
print("Unique architectures:",
      df["architecture_hash"].nunique())

print("Epoch checkpoints:",
      sorted(df["epoch"].unique()))

print("\nMean accuracy:")
print(df[accuracy_columns].mean())

print("\nBest test accuracy:")
print(df["test_accuracy"].max())

print("\nLowest test accuracy:")
print(df["test_accuracy"].min())

print("\nMean training time:")
print(df["training_time_seconds"].mean())

print("\nMean trainable parameters:")
print(df["trainable_parameters"].mean())
