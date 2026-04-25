
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = 64
LATENT_DIM = 16


def build_autoencoder():
    # ================= Encoder =================
    encoder = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, 3, strides=2, padding="same", activation="relu"),
        layers.Conv2D(64, 3, strides=2, padding="same", activation="relu"),
        layers.Conv2D(128, 3, strides=2, padding="same", activation="relu"),

        layers.Flatten(),
        layers.Dense(LATENT_DIM, name="latent_vector")
    ], name="ae_encoder")

    # ================= Decoder =================
    decoder = keras.Sequential([
        layers.Input(shape=(LATENT_DIM,)),

        layers.Dense(8 * 8 * 128, activation="relu"),
        layers.Reshape((8, 8, 128)),

        layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu"),
        layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu"),
        layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu"),

        layers.Conv2DTranspose(3, 3, padding="same", activation="sigmoid")
    ], name="ae_decoder")

    # ================= Full AE =================
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    z = encoder(inputs)
    outputs = decoder(z)

    ae = keras.Model(inputs, outputs, name="autoencoder")

    ae.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse"
    )

    return ae, encoder, decoder
