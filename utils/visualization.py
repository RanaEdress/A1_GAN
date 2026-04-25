
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_loss_curves(ae_history, vae_history):
    plt.figure(figsize=(8, 5))
    plt.plot(ae_history.history["loss"], label="AE Train Loss")
    plt.plot(ae_history.history["val_loss"], label="AE Val Loss")
    plt.title("AE Reconstruction Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(vae_history.history["loss"], label="VAE Total Loss")
    plt.plot(vae_history.history["recon_loss"], label="VAE Recon Loss")
    plt.plot(vae_history.history["kl_loss"], label="VAE KL Loss")
    plt.title("VAE Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


def show_reconstruction(model, images, title):
    recon = model.predict(images, verbose=0)

    n = len(images)
    plt.figure(figsize=(2 * n, 4))
    plt.suptitle(title)

    for i in range(n):
        plt.subplot(2, n, i + 1)
        plt.imshow(images[i])
        plt.axis("off")

        plt.subplot(2, n, i + 1 + n)
        plt.imshow(np.clip(recon[i], 0, 1))
        plt.axis("off")

    plt.show()


def generate_samples(decoder, latent_dim, n=10):
    z = np.random.normal(size=(n, latent_dim))
    generated = decoder.predict(z, verbose=0)

    plt.figure(figsize=(2 * n, 2))
    plt.suptitle("Generated Samples")

    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(np.clip(generated[i], 0, 1))
        plt.axis("off")

    plt.show()


def add_noise(images, std=0.15):
    noise = np.random.normal(0, std, images.shape)
    return np.clip(images + noise, 0, 1)


def show_denoising(ae, vae, images):
    noisy = add_noise(images)

    ae_denoised = ae.predict(noisy, verbose=0)

    z_mean, _, _ = vae.encoder.predict(noisy, verbose=0)
    vae_denoised = vae.decoder.predict(z_mean, verbose=0)

    rows = [images, noisy, ae_denoised, vae_denoised]
    titles = ["Original", "Noisy", "AE", "VAE"]

    n = len(images)
    plt.figure(figsize=(2 * n, 8))

    for r in range(4):
        for i in range(n):
            plt.subplot(4, n, r * n + i + 1)
            plt.imshow(np.clip(rows[r][i], 0, 1))
            plt.axis("off")

            if i == 0:
                plt.ylabel(titles[r])

    plt.show()


def plot_latent_space(ae_encoder, vae_encoder, dataset, max_samples=2000):
    all_images = []
    all_labels = []

    for images, labels in dataset:
        all_images.append(images.numpy())
        all_labels.append(labels.numpy())

        if sum(len(x) for x in all_images) >= max_samples:
            break

    images = np.concatenate(all_images, axis=0)[:max_samples]
    labels = np.concatenate(all_labels, axis=0)[:max_samples]

    ae_z = ae_encoder.predict(images, verbose=0)
    vae_z, _, _ = vae_encoder.predict(images, verbose=0)

    ae_2d = PCA(n_components=2).fit_transform(ae_z)
    vae_2d = PCA(n_components=2).fit_transform(vae_z)

    plt.figure(figsize=(6, 5))
    plt.scatter(ae_2d[:, 0], ae_2d[:, 1], c=labels, s=5, cmap="tab10")
    plt.title("AE Latent Space")
    plt.colorbar()
    plt.show()

    plt.figure(figsize=(6, 5))
    plt.scatter(vae_2d[:, 0], vae_2d[:, 1], c=labels, s=5, cmap="tab10")
    plt.title("VAE Latent Space")
    plt.colorbar()
    plt.show()
