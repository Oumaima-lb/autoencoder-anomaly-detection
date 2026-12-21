from tensorflow import keras
from tensorflow.keras import layers

SEED = 42


def build_autoencoder(n_features, bottleneck=16, dropout=0.0):
    """Autoencodeur : n_features -> 64 -> 32 -> bottleneck -> 32 -> 64 -> n_features."""
    keras.utils.set_random_seed(SEED)

    # 1. Entrée
    inputs = keras.Input(shape=(n_features,), name="entree")

    # 2. Encodeur : compression progressive
    x = layers.Dense(64, activation="relu")(inputs)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation="relu")(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    z = layers.Dense(bottleneck, activation="relu", name="goulot")(x)

    # 3. Décodeur : reconstruction symétrique
    x = layers.Dense(32, activation="relu")(z)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(n_features, activation="sigmoid", name="sortie")(x)

    # 4. Assemblage du modèle
    return keras.Model(inputs, outputs, name="autoencodeur")