
import os
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    classification_report
)

# -----------------------------
# PATH CONFIGURATION
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "combined",
    "fusion_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "combined"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# CLASS CONFIGURATION
# -----------------------------

CLASSES = [
    "Red_Chilli_Authentic",
    "Red_Chilli_Adulterated"
]

POSITIVE_CLASS = "Red_Chilli_Adulterated"

MODELS = {
    "Image-only": "image_prediction",
    "Sensor-only": "sensor_prediction",
    "Fused": "fused_prediction"
}

# -----------------------------
# LOAD DATA
# -----------------------------

df = pd.read_csv(INPUT_FILE)

df = df[
    df["ground_truth"].isin(CLASSES)
    & df["processing_status"].eq("ok")
].copy()

if df.empty:
    raise ValueError("No valid Red Chilli samples found.")

y_true = df["ground_truth"]

all_results = []
class_results = []

# -----------------------------
# PERFORMANCE EVALUATION
# -----------------------------

for model_name, prediction_column in MODELS.items():

    y_pred = df[prediction_column]

    if not y_pred.isin(CLASSES).all():
        raise ValueError(
            f"Invalid prediction labels in {prediction_column}"
        )

    # Confusion Matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )

    tn, fp, fn, tp = cm.ravel()

    # Basic Metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    # Additional Metrics
    specificity = tn / (tn + fp) if (tn + fp) else 0
    sensitivity = recall

    npv = tn / (tn + fn) if (tn + fn) else 0

    fpr = fp / (fp + tn) if (fp + tn) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0
    fdr = fp / (fp + tp) if (fp + tp) else 0

    balanced_acc = balanced_accuracy_score(
        y_true,
        y_pred
    )

    mcc = matthews_corrcoef(y_true, y_pred)

    kappa = cohen_kappa_score(y_true, y_pred)

    # Store model-level results
    all_results.append({
        "Model": model_name,
        "Samples": len(df),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1_Score": f1,
        "NPV": npv,
        "Balanced_Accuracy": balanced_acc,
        "MCC": mcc,
        "Cohen_Kappa": kappa,
        "FPR": fpr,
        "FNR": fnr,
        "FDR": fdr
    })

    # Per-class metrics
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        target_names=["Authentic", "Adulterated"],
        output_dict=True,
        zero_division=0
    )

    for class_name in ["Authentic", "Adulterated"]:
        class_results.append({
            "Model": model_name,
            "Class": class_name,
            "Precision": report[class_name]["precision"],
            "Recall": report[class_name]["recall"],
            "F1_Score": report[class_name]["f1-score"],
            "Support": report[class_name]["support"]
        })

    # Print results
    print("\n" + "=" * 50)
    print(f"MODEL: {model_name}")
    print("=" * 50)

    print("Confusion Matrix:")
    print(cm)

    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Precision:          {precision:.4f}")
    print(f"Recall:             {recall:.4f}")
    print(f"Sensitivity:        {sensitivity:.4f}")
    print(f"Specificity:        {specificity:.4f}")
    print(f"F1 Score:           {f1:.4f}")
    print(f"NPV:                {npv:.4f}")
    print(f"Balanced Accuracy:  {balanced_acc:.4f}")
    print(f"MCC:                {mcc:.4f}")
    print(f"Cohen's Kappa:      {kappa:.4f}")
    print(f"FPR:                {fpr:.4f}")
    print(f"FNR:                {fnr:.4f}")
    print(f"FDR:                {fdr:.4f}")

# -----------------------------
# SAVE RESULTS
# -----------------------------

results_df = pd.DataFrame(all_results)
class_df = pd.DataFrame(class_results)

metrics_file = os.path.join(
    OUTPUT_DIR,
    "red_chilli_performance_metrics.csv"
)

class_file = os.path.join(
    OUTPUT_DIR,
    "red_chilli_classwise_metrics.csv"
)

results_df.to_csv(metrics_file, index=False)
class_df.to_csv(class_file, index=False)

print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nSaved files:")
print(metrics_file)
print(class_file)

print("\nEvaluation completed successfully!")
