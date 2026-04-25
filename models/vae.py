
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = 64
LATENT_DIM = 16


class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def build_vae_parts():
    # ================= Encoder =================
    encoder_inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(encoder_inputs)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)

    x = layers.Flatten()(x)

    z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)

    z_log_var_raw = layers.Dense(LATENT_DIM, name="z_log_var_raw")(x)
    z_log_var = layers.Lambda(
        lambda t: tf.clip_by_value(t, -4.0, 4.0),
        name="z_log_var"
    )(z_log_var_raw)

    z = Sampling(name="z")([z_mean, z_log_var])

    encoder = keras.Model(
        encoder_inputs,
        [z_mean, z_log_var, z],
        name="vae_encoder"
    )

    # ================= Decoder =================
    latent_inputs = layers.Input(shape=(LATENT_DIM,))

    x = layers.Dense(8 * 8 * 128, activation="relu")(latent_inputs)
    x = layers.Reshape((8, 8, 128))(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)

    decoder_outputs = layers.Conv2DTranspose(
        3, 3, padding="same", activation="sigmoid"
    )(x)

    decoder = keras.Model(latent_inputs, decoder_outputs, name="vae_decoder")

    return encoder, decoder


class VAE(keras.Model):
    def __init__(self, encoder, decoder, kl_warmup_epochs=10):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.kl_warmup_epochs = kl_warmup_epochs

        self.beta = tf.Variable(0.0, trainable=False, dtype=tf.float32)

        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
        self.beta_tracker = keras.metrics.Mean(name="beta")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
            self.beta_tracker,
        ]

    def call(self, inputs, training=False):
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def train_step(self, data):
        x, _ = data

        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x, training=True)
            reconstruction = self.decoder(z, training=True)

            recon_loss = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.mse(x, reconstruction),
                    axis=(1, 2)
                )
            )

            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                    axis=1
                )
            )

            total_loss = recon_loss + self.beta * kl_loss

        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.beta_tracker.update_state(self.beta)

        return {
            "loss": self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
            "beta": self.beta_tracker.result(),
        }

    def test_step(self, data):
        x, _ = data

        z_mean, z_log_var, z = self.encoder(x, training=False)
        reconstruction = self.decoder(z, training=False)

        recon_loss = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.mse(x, reconstruction),
                axis=(1, 2)
            )
        )

        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                axis=1
            )
        )

        total_loss = recon_loss + self.beta * kl_loss

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.beta_tracker.update_state(self.beta)

        return {
            "loss": self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
            "beta": self.beta_tracker.result(),
        }


class KLAnnealingCallback(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        new_beta = min(epoch / self.model.kl_warmup_epochs, 1.0)
        self.model.beta.assign(new_beta)
        print(f"[KL Annealing] Epoch {epoch + 1}: beta = {new_beta:.3f}")
