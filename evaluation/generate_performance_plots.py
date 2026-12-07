
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# PATHS
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "combined")

METRICS_FILE = os.path.join(
    DATA_DIR,
    "red_chilli_performance_metrics.csv"
)

CLASSWISE_FILE = os.path.join(
    DATA_DIR,
    "red_chilli_classwise_metrics.csv"
)

os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------------
# LOAD CSV FILES
# -----------------------------

df = pd.read_csv(METRICS_FILE)
class_df = pd.read_csv(CLASSWISE_FILE)

sns.set_theme(style="whitegrid", font_scale=1.0)

# -----------------------------
# GRAPH 1: OVERALL PERFORMANCE
# -----------------------------

performance_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1_Score",
    "Balanced_Accuracy",
    "NPV"
]

plot_df = df.melt(
    id_vars="Model",
    value_vars=performance_metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(14, 7))

ax = sns.barplot(
    data=plot_df,
    x="Metric",
    y="Score",
    hue="Model"
)

ax.set_title(
    "Red Chilli - Overall Model Performance Comparison",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Performance Metrics", fontsize=12)
ax.set_ylabel("Score", fontsize=12)
ax.set_ylim(0, 1.15)

plt.xticks(rotation=20, ha="right")
plt.legend(title="Model")
plt.tight_layout()

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        fontsize=8,
        padding=2
    )

plt.savefig(
    os.path.join(DATA_DIR, "overall_performance_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# -----------------------------
# GRAPH 2: CLASS-WISE PERFORMANCE
# -----------------------------

class_metrics = [
    "Precision",
    "Recall",
    "F1_Score"
]

class_plot_df = class_df.melt(
    id_vars=["Model", "Class"],
    value_vars=class_metrics,
    var_name="Metric",
    value_name="Score"
)

g = sns.catplot(
    data=class_plot_df,
    x="Metric",
    y="Score",
    hue="Model",
    col="Class",
    kind="bar",
    height=5,
    aspect=1.15,
    sharey=True
)

g.set_axis_labels("Performance Metrics", "Score")
g.set(ylim=(0, 1.15))

g.fig.suptitle(
    "Red Chilli - Class-wise Performance Comparison",
    fontsize=16,
    fontweight="bold",
    y=1.08
)

for ax in g.axes.flat:
    ax.tick_params(axis="x", rotation=15)

g.savefig(
    os.path.join(DATA_DIR, "classwise_performance_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close(g.fig)

# -----------------------------
# GRAPH 3: ERROR AND AGREEMENT
# -----------------------------

secondary_metrics = [
    "FPR",
    "FNR",
    "FDR",
    "MCC",
    "Cohen_Kappa"
]

secondary_df = df.melt(
    id_vars="Model",
    value_vars=secondary_metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=secondary_df,
    x="Metric",
    y="Score",
    hue="Model"
)

ax.set_title(
    "Red Chilli - Error and Agreement Metrics",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Metrics")
ax.set_ylabel("Score")
ax.axhline(0, linewidth=0.8)

plt.legend(title="Model")
plt.tight_layout()

plt.savefig(
    os.path.join(DATA_DIR, "error_agreement_metrics.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# -----------------------------
# COMPLETED
# -----------------------------

print("\nAll performance graphs generated successfully!")

print("\nGenerated files:")

print("1. overall_performance_comparison.png")
print("2. classwise_performance_comparison.png")
print("3. error_agreement_metrics.png")

print("\nOutput directory:", DATA_DIR)
