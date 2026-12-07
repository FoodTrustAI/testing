
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "combined", "fusion_predictions.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "combined")
OUTPUT_IMAGE = os.path.join(OUTPUT_DIR, "image_model_roc_curve.png")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "image_model_roc_data.csv")

POSITIVE_CLASS = "Red_Chilli_Adulterated"

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "ground_truth",
    "image_adulterated_probability"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required_columns).copy()

df["y_true"] = (
    df["ground_truth"] == POSITIVE_CLASS
).astype(int)

df["y_score"] = pd.to_numeric(
    df["image_adulterated_probability"],
    errors="coerce"
)

df = df.dropna(subset=["y_score"])

if df["y_true"].nunique() != 2:
    raise ValueError("ROC requires both Authentic and Adulterated samples.")

if not df["y_score"].between(0, 1).all():
    raise ValueError("Invalid image probability values.")

fpr, tpr, thresholds = roc_curve(
    df["y_true"],
    df["y_score"],
    pos_label=1
)

roc_data = pd.DataFrame({
    "false_positive_rate": fpr,
    "true_positive_rate": tpr,
    "threshold": thresholds
})

os.makedirs(OUTPUT_DIR, exist_ok=True)

roc_data.to_csv(OUTPUT_CSV, index=False)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, marker="o", label="Image Model ROC")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(
    "Red Chilli - Image Model ROC Curve\n"
    "Exploratory: 11 physical samples, 1 authentic sample"
)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_IMAGE, dpi=300)
plt.close()

print("Image Model ROC generated successfully.")
print("Samples:", len(df))
print("Authentic:", (df["y_true"] == 0).sum())
print("Adulterated:", (df["y_true"] == 1).sum())
print("ROC image:", OUTPUT_IMAGE)
print("ROC data:", OUTPUT_CSV)
