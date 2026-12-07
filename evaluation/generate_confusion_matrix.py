
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(
    BASE_DIR, "data", "combined", "fusion_predictions.csv"
)
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "combined")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Only Red Chilli binary classes
CLASSES = [
    "Red_Chilli_Authentic",
    "Red_Chilli_Adulterated"
]

# Load dataset
df = pd.read_csv(INPUT_FILE)

# Keep valid Red Chilli rows only
df = df[
    df["ground_truth"].isin(CLASSES)
    & df["processing_status"].eq("ok")
].copy()

if df.empty:
    raise ValueError("No valid Red Chilli samples found.")

y_true = df["ground_truth"]

models = {
    "Image-only": "image_prediction",
    "Sensor-only": "sensor_prediction",
    "Fused": "fused_prediction"
}

# Store metrics
summary = []

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (model_name, prediction_column) in zip(axes, models.items()):

    y_pred = df[prediction_column]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )

    tn, fp, fn, tp = cm.ravel()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Authentic", "Adulterated"],
        yticklabels=["Authentic", "Adulterated"],
        ax=ax
    )

    ax.set_title(model_name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    summary.append({
        "model": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": (tn + tp) / cm.sum()
    })

    print(f"\n===== {model_name} =====")
    print("Confusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            target_names=["Authentic", "Adulterated"],
            zero_division=0
        )
    )

# Save combined figure
plt.tight_layout()

figure_path = os.path.join(
    OUTPUT_DIR,
    "red_chilli_confusion_matrices.png"
)

plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close()

# Save numerical results
summary_df = pd.DataFrame(summary)

csv_path = os.path.join(
    OUTPUT_DIR,
    "red_chilli_confusion_matrix_results.csv"
)

summary_df.to_csv(csv_path, index=False)

print("\nEvaluation completed!")
print("Total physical samples:", len(df))
print("\nSummary:")
print(summary_df.to_string(index=False))

print("\nSaved files:")
print(figure_path)
print(csv_path)
