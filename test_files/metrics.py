import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


TASK_INFO = {
    1: {
        "label_column": "image quality level",
        "categories": ["poor quality", "good quality"],
        "task_name": "image_quality",
    },
    2: {
        "label_column": "referable diabetic retinopathy",
        "categories": ["no referable DR", "referable DR"],
        "task_name": "referable_dr",
    },
    3: {
        "label_column": "diabetic macular edema",
        "categories": ["no DME", "DME"],
        "task_name": "dme",
    },
}


def compute_binary_metrics(y_true, y_prob, threshold: float = 0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
        "auprc": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
    }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out["sensitivity"] = tp / (tp + fn + 1e-8)
    out["specificity"] = tn / (tn + fp + 1e-8)
    out["combined_score_2"] = out["auroc"] + out["auprc"]
    out["combined_score_3"] = out["auroc"] + out["auprc"] + out["sensitivity"]
    out["combined_score_4"] = out["auroc"] + out["auprc"] + out["sensitivity"] + out["specificity"]
    return out


def compute_multiclass_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def get_classification_report(y_true, y_pred, target_names):
    return classification_report(y_true=y_true, y_pred=y_pred, target_names=target_names, zero_division=0)
