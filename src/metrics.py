"""Métriques et tracés communs à toute l'équipe (P1)."""


def evaluate(y_true, scores, threshold):
    """Précision, rappel, F1, AUC-ROC, matrice de confusion."""
    raise NotImplementedError


def plot_roc(y_true, scores, label=None, ax=None):
    raise NotImplementedError


def plot_confusion(y_true, y_pred, ax=None):
    raise NotImplementedError
