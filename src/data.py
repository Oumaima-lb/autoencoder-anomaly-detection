"""Chargement et prétraitement de NSL-KDD (P1)."""

SEED = 42


def preprocess(df_train, df_test):
    """Supprime les constantes, one-hot, log1p, MinMaxScaler (fit sur train normal)."""
    raise NotImplementedError


def load_data():
    """Retourne X_train, X_val, y_val, X_test, y_test (+ familles d'attaques)."""
    raise NotImplementedError
