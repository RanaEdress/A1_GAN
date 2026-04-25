
import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

PROJECT_DIR = "/content/drive/MyDrive/DSAI490_AE_VAE"
DATA_DIR = "/content/medical-mnist"

if PROJECT_DIR not in sys.path:
    sys.path.append(PROJECT_DIR)

from utils.data_loader import get_image_paths_and_labels, split_by_class, build_datasets
from models.autoencoder import build_autoencoder
from models.vae import build_vae_parts, VAE, KLAnnealingCallback
from utils.metrics import compute_metrics
from utils.visualization import (
    plot_loss_curves,
    show_reconstruction,
    generate_samples,
    show_denoising,
    plot_latent_space,
)

CLASS_NAMES = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]

BATCH_SIZE = 64
EPOCHS = 10
LATENT_DIM = 16
KL_WARMUP_EPOCHS = 5
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def get_sample_images(dataset, n=8):
    images_list = []

    for images, _ in dataset:
        images_list.append(images.numpy())

        if sum(len(x) for x in images_list) >= n:
            break

    images = np.concatenate(images_list, axis=0)[:n]
    return images


def train_region(class_id, class_name, image_paths, labels):
    print("=" * 70)
    print(f"Training AE and VAE for anatomical region: {class_name}")
    print("=" * 70)

    train_paths, val_paths = split_by_class(image_paths, labels, class_id)

    print(f"Train images: {len(train_paths)}")
    print(f"Validation images: {len(val_paths)}")

    train_ds, val_ds, vis_ds = build_datasets(
        train_paths=train_paths,
        val_paths=val_paths,
        batch_size=BATCH_SIZE
    )

    # ================= AE =================
    print("\nBuilding Autoencoder...")
    ae, ae_encoder, ae_decoder = build_autoencoder()

    print("\nTraining Autoencoder...")
    ae_history = ae.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    # ================= VAE =================
    print("\nBuilding Variational Autoencoder...")
    vae_encoder, vae_decoder = build_vae_parts()
    vae = VAE(
        vae_encoder,
        vae_decoder,
        kl_warmup_epochs=KL_WARMUP_EPOCHS
    )

    vae.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3)
    )

    print("\nTraining Variational Autoencoder...")
    vae_history = vae.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[KLAnnealingCallback()]
    )

    # ================= Visualizations =================
    sample_images = get_sample_images(vis_ds, n=8)

    plot_loss_curves(ae_history, vae_history)

    show_reconstruction(
        ae,
        sample_images,
        f"AE Reconstruction - {class_name}"
    )

    show_reconstruction(
        vae,
        sample_images,
        f"VAE Reconstruction - {class_name}"
    )

    generate_samples(
        vae_decoder,
        latent_dim=LATENT_DIM,
        n=8
    )

    show_denoising(
        ae,
        vae,
        sample_images
    )

    plot_latent_space(
        ae_encoder,
        vae_encoder,
        vis_ds,
        max_samples=2000
    )

    # ================= Metrics =================
    ae_mse, ae_ssim = compute_metrics(ae, val_ds, max_samples=1000)
    vae_mse, vae_ssim = compute_metrics(vae, val_ds, max_samples=1000)

    print(f"\nResults for {class_name}")
    print(f"AE  MSE  : {ae_mse}")
    print(f"AE  SSIM : {ae_ssim}")
    print(f"VAE MSE  : {vae_mse}")
    print(f"VAE SSIM : {vae_ssim}")

    # ================= Save models =================
    ae.save(os.path.join(MODELS_DIR, f"{class_name}_ae.keras"))
    vae.encoder.save(os.path.join(MODELS_DIR, f"{class_name}_vae_encoder.keras"))
    vae.decoder.save(os.path.join(MODELS_DIR, f"{class_name}_vae_decoder.keras"))

    return {
        "region": class_name,
        "ae_mse": ae_mse,
        "ae_ssim": ae_ssim,
        "vae_mse": vae_mse,
        "vae_ssim": vae_ssim,
    }


def main():
    image_paths, labels = get_image_paths_and_labels(DATA_DIR, CLASS_NAMES)

    print("Total images:", len(image_paths))

    all_results = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        result = train_region(
            class_id=class_id,
            class_name=class_name,
            image_paths=image_paths,
            labels=labels
        )

        all_results.append(result)

        results_df = pd.DataFrame(all_results)
        results_df.to_csv(
            os.path.join(RESULTS_DIR, "region_results.csv"),
            index=False
        )

    print("\nFinal Results:")
    print(pd.DataFrame(all_results))


if __name__ == "__main__":
    main()
