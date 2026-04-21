import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, average_precision_score, precision_recall_curve, roc_auc_score


def draw_conMatrix(trues, y_pred, n_test, save_path, n_classes, categories):
    conf_matrix = metrics.confusion_matrix(trues, y_pred)
    _ = pd.DataFrame(conf_matrix, index=range(1, n_classes + 1), columns=categories)

    cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=categories)
    cm_display.plot(cmap="OrRd", xticks_rotation=45)
    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(f"{save_path}/conf_mtrx_simple_{n_test}.png")
    plt.close()


def draw_results(results, save_path=None):
    assert save_path is not None
    epochs_loss, epochs_acc, epochs_loss_val, epochs_acc_val = results

    plt.figure(figsize=(8, 6))
    plt.plot(epochs_loss)
    plt.plot(epochs_loss_val)
    plt.title("model loss")
    plt.ylabel("loss")
    plt.xlabel("epoch")
    plt.legend(["train", "val"], loc="upper left")
    plt.savefig(os.path.join(save_path, "loss.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(epochs_acc)
    plt.plot(epochs_acc_val)
    plt.title("model acc")
    plt.ylabel("acc")
    plt.xlabel("epoch")
    plt.legend(["train", "val"], loc="upper left")
    plt.savefig(os.path.join(save_path, "acc.png"))
    plt.close()


def draw_roc(y_true, y_prob, save_path):
    os.makedirs(save_path, exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=1)
    ap = average_precision_score(y_true, y_prob, average="macro")

    display = PrecisionRecallDisplay(recall=recall, precision=precision, average_precision=ap)
    display.plot()
    _ = display.ax_.set_title("Precision Recall curve")
    plt.savefig(f"{save_path}/PrecisionRecall_curve.png")
    plt.close()

    RocCurveDisplay.from_predictions(y_true=y_true, y_pred=y_prob, name="ROC Curve", color="darkorange")
    plt.plot([0, 1], [0, 1], "k--", label="chance level (AUC = 0.5)")
    plt.axis("square")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves")
    plt.legend()
    plt.savefig(f"{save_path}/ROC.png")
    plt.close()

    auc = roc_auc_score(y_true, y_prob)
    print(f"[INFO] AUC score: {auc}")
    return auc
