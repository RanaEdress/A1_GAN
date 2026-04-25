
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn


def compute_metrics(model, dataset, max_samples=1000):
    all_originals = []
    all_recons = []

    count = 0

    for x, _ in dataset:
        recon = model.predict(x, verbose=0)

        all_originals.append(x.numpy())
        all_recons.append(recon)

        count += len(x)

        if count >= max_samples:
            break

    originals = np.concatenate(all_originals, axis=0)[:max_samples]
    recons = np.concatenate(all_recons, axis=0)[:max_samples]
    recons = np.clip(recons, 0, 1)

    mse = np.mean((originals - recons) ** 2)

    ssim_scores = [
        ssim_fn(
            originals[i],
            recons[i],
            data_range=1.0,
            channel_axis=-1
        )
        for i in range(len(originals))
    ]

    mean_ssim = np.mean(ssim_scores)

    return mse, mean_ssim
