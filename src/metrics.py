"""Métriques et tracés communs à toute l'équipe (P1).

CONVENTION (à respecter par tous les modèles) :
  - y_true : 0 = normal, 1 = attaque
  - scores : plus le score est GRAND, plus la connexion est anormale
      * autoencodeur  -> erreur de reconstruction (MSE par ligne)
      * Isolation Forest -> -model.score_samples(X)  (le signe moins est obligatoire)
  - une connexion est déclarée attaque si score > seuil
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _to_labels(scores, threshold):
    """Score > seuil  ->  1 (attaque), sinon 0 (normal)."""
    return (np.asarray(scores) > threshold).astype(int)


def evaluate(y_true, scores, threshold):
    """Calcule toutes les métriques pour un seuil donné.

    Retourne un dictionnaire : threshold, precision, recall, f1, fpr,
    auc_roc, auc_pr, tn, fp, fn, tp, confusion_matrix.
    Les AUC ne dépendent pas du seuil ; les autres métriques, si.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = _to_labels(scores, threshold)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,   # taux de fausses alertes
        "auc_roc": roc_auc_score(y_true, scores),
        "auc_pr": average_precision_score(y_true, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
    }


def plot_roc(y_true, scores, label=None, ax=None):
    """Trace une courbe ROC. Appeler plusieurs fois avec le même `ax`
    pour superposer plusieurs modèles sur un seul graphe."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    ax.plot(fpr, tpr, lw=2, label=f"{label or 'modèle'} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs (rappel)")
    ax.set_title("Courbe ROC")
    ax.legend(loc="lower right")
    return ax


def plot_confusion(y_true, y_pred, ax=None, title="Matrice de confusion"):
    """Matrice de confusion (lignes = réel, colonnes = prédit)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    names = ["Normal", "Attaque"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    return ax