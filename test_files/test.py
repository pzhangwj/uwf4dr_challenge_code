import torch

from sklearn.metrics import balanced_accuracy_score
from test_files.metrics import compute_binary_metrics, get_classification_report
from test_files.visualization import draw_conMatrix, draw_results, draw_roc


def test(loader, model, loss_fn, phase, device="cuda"):
    model.eval()
    running_corrects = 0
    running_loss = 0.0
    trues = []
    y_prob = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)

            probs = torch.softmax(logits, dim=1)
            prob, preds = torch.max(probs.data, dim=1)

            trues.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(prob.cpu().tolist())
            running_corrects += preds.eq(labels.view_as(preds)).sum().item()

            loss = loss_fn(logits, labels)
            running_loss += loss.item() * images.size(0)

    accuracy = running_corrects / len(loader.dataset)
    loss = running_loss / len(loader.dataset)
    balanced_acc = balanced_accuracy_score(y_true=trues, y_pred=y_pred)

    if len(loader.dataset.categories) == 2:
        binary = compute_binary_metrics(trues, y_prob)
        auc = binary["auroc"]
        combined_score_2 = binary["combined_score_2"]
        combined_score_3 = binary["combined_score_3"]
        combined_score_4 = binary["combined_score_4"]
    else:
        auc = 0.0
        combined_score_2 = 0.0
        combined_score_3 = 0.0
        combined_score_4 = 0.0

    print(
        "[INFO] {} acc, loss, balanced accuracy and auc, combined_score_2, combined_score_3, combined_score_4: {}, {}, {}, {}, {}, {}, {}".format(
            phase, accuracy, loss, balanced_acc, auc, combined_score_2, combined_score_3, combined_score_4
        )
    )
    return accuracy, loss, balanced_acc, auc, combined_score_2, combined_score_3, combined_score_4


def test_complete(loader, model, loss_fn, phase, save_path, device="cuda", n_test=0):
    model.eval()
    auc = 0.0
    running_corrects = 0
    running_loss = 0.0
    trues = []
    y_prob = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)

            probs = torch.softmax(logits, dim=1)
            prob, preds = torch.max(probs.data, dim=1)

            trues.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(prob.cpu().tolist())
            running_corrects += preds.eq(labels.view_as(preds)).sum().item()

            loss = loss_fn(logits, labels)
            running_loss += loss.item() * images.size(0)

    accuracy = running_corrects / len(loader.dataset)
    balanced_acc = balanced_accuracy_score(y_true=trues, y_pred=y_pred)
    loss = running_loss / len(loader.dataset)

    print(
        "[INFO] running corrects:{}, {} acc, balanced accuracy, and loss, n_test: {}, {}, {}, {}".format(
            running_corrects, phase, accuracy, balanced_acc, loss, n_test
        )
    )
    print("[INFO] classification report\n")
    print(get_classification_report(trues, y_pred, loader.dataset.categories))

    n_classes = len(loader.dataset.categories)
    categories = loader.dataset.categories
    draw_conMatrix(trues, y_pred, n_test, save_path, n_classes, categories)

    if len(loader.dataset.categories) == 2:
        auc = draw_roc(trues, y_prob, save_path)

    return balanced_acc, loss, auc
