import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

def compute_metrics(logits, labels):
    """
    Calcule les métriques de classification:
    - Accuracy
    - F1 Score (macro)
    - Precision (macro)
    - Recall (macro)
    - AUC (OVR)
    """
    if isinstance(logits, torch.Tensor):
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
        preds = torch.argmax(logits, dim=-1).detach().cpu().numpy()
    else:
        probs = logits
        preds = np.argmax(logits, axis=-1)
        
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # AUC nécessite les probabilités
    # multi_class='ovr' car SNLI a 3 classes (entailment, neutral, contradiction)
    try:
        auc = roc_auc_score(labels, probs, multi_class='ovr')
    except ValueError:
        # Dans le cas où un batch ne contient pas toutes les classes
        auc = 0.0

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    precision = precision_score(labels, preds, average='macro', zero_division=0)
    recall = recall_score(labels, preds, average='macro', zero_division=0)

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "auc": auc
    }
