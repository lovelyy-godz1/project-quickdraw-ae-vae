
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def make_encoder(latent_dim, variational=False):
    inputs = keras.Input(shape=(28, 28, 1), name='input_image')
    x = layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)  # 14x14
    x = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x)  # 7x7
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    if variational:
        mean = layers.Dense(latent_dim, name='z_mean')(x)
        log_var = layers.Dense(latent_dim, name='z_log_var')(x)
        return keras.Model(inputs, [mean, log_var], name=f'vae_encoder_{latent_dim}')
    z = layers.Dense(latent_dim, name='latent_vector')(x)
    return keras.Model(inputs, z, name=f'ae_encoder_{latent_dim}')


def make_decoder(latent_dim):
    inputs = keras.Input(shape=(latent_dim,), name='latent_input')
    x = layers.Dense(7 * 7 * 64, activation='relu')(inputs)
    x = layers.Reshape((7, 7, 64))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)  # 14x14
    x = layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(x)  # 28x28
    outputs = layers.Conv2D(1, 3, padding='same', activation='sigmoid', name='reconstructed_image')(x)
    return keras.Model(inputs, outputs, name=f'decoder_{latent_dim}')


def summed_pixel_mse(y_true, y_pred):
    """Sum of 784 squared pixel errors, then average across examples.

    NOT the per-pixel MSE reported in the evaluation table. The sum's scale
    makes its weighting against thFe VAE KL term explicit and consistent.
    """
    return tf.reduce_mean(tf.reduce_sum(tf.square(y_true - y_pred), axis=(1, 2, 3)))


def build_ae(latent_dim):
    encoder = make_encoder(latent_dim, variational=False)
    decoder = make_decoder(latent_dim)
    inputs = keras.Input(shape=(28, 28, 1))
    model = keras.Model(inputs, decoder(encoder(inputs)), name=f'AE_latent_{latent_dim}')
    model.encoder = encoder
    model.decoder = decoder
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=summed_pixel_mse)
    return model


class VAE(keras.Model):
    def __init__(self, latent_dim, beta=1.0):
        super().__init__(name=f'VAE_latent_{latent_dim}')
        self.encoder = make_encoder(latent_dim, variational=True)
        self.decoder = make_decoder(latent_dim)
        self.latent_dim = latent_dim
        self.beta = float(beta)
        self.loss_tracker = keras.metrics.Mean(name='loss')
        self.rec_tracker = keras.metrics.Mean(name='reconstruction_loss')
        self.kl_tracker = keras.metrics.Mean(name='kl_loss')

    @property
    def metrics(self):
        return [self.loss_tracker, self.rec_tracker, self.kl_tracker]

    def sample_z(self, mean, log_var):
        eps = tf.random.normal(tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def call(self, inputs, training=False):
        mean, log_var = self.encoder(inputs, training=training)
        z = self.sample_z(mean, log_var)
        return self.decoder(z, training=training)

    def compute_losses(self, images, training):
        mean, log_var = self.encoder(images, training=training)
        z = self.sample_z(mean, log_var)
        recon = self.decoder(z, training=training)
        reconstruction_loss = summed_pixel_mse(images, recon)
        kl_per_image = -0.5 * tf.reduce_sum(
            1.0 + log_var - tf.square(mean) - tf.exp(log_var), axis=1
        )
        kl_loss = tf.reduce_mean(kl_per_image)
        return reconstruction_loss + self.beta * kl_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        images = data[0] if isinstance(data, (tuple, list)) else data
        with tf.GradientTape() as tape:
            loss, rec, kl = self.compute_losses(images, training=True)
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.loss_tracker.update_state(loss)
        self.rec_tracker.update_state(rec)
        self.kl_tracker.update_state(kl)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        images = data[0] if isinstance(data, (tuple, list)) else data
        loss, rec, kl = self.compute_losses(images, training=False)
        self.loss_tracker.update_state(loss)
        self.rec_tracker.update_state(rec)
        self.kl_tracker.update_state(kl)
        return {metric.name: metric.result() for metric in self.metrics}

    def reconstruct(self, images, batch_size=256):
        # Deterministic reconstruction using z=mean (not random sampling).
        mean, _ = self.encoder.predict(images, batch_size=batch_size, verbose=0)
        return self.decoder.predict(mean, batch_size=batch_size, verbose=0)


def build_vae(latent_dim, beta=1.0):
    model = VAE(latent_dim, beta=beta)
    model.compile(optimizer=keras.optimizers.Adam(1e-3))
    return model
