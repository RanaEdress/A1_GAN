
import os
import numpy as np
import tensorflow as tf

IMG_SIZE = 64
SEED = 42

def get_image_paths_and_labels(data_path, class_names):
    image_paths = []
    labels = []

    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(data_path, class_name)

        for file in os.listdir(class_dir):
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                image_paths.append(os.path.join(class_dir, file))
                labels.append(label)

    image_paths = np.array(image_paths)
    labels = np.array(labels)

    return image_paths, labels


def split_by_class(image_paths, labels, class_id):
    class_paths = image_paths[labels == class_id]
    class_labels = labels[labels == class_id]

    indices = np.arange(len(class_paths))
    np.random.shuffle(indices)

    class_paths = class_paths[indices]
    class_labels = class_labels[indices]

    split = int(0.8 * len(class_paths))

    train_paths = class_paths[:split]
    val_paths = class_paths[split:]

    return train_paths, val_paths


def load_image(path):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0

    return image, image


def load_image_with_label(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def build_datasets(train_paths, val_paths, batch_size):
    train_ds = tf.data.Dataset.from_tensor_slices(train_paths)
    train_ds = train_ds.shuffle(1000, seed=SEED)
    train_ds = train_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(val_paths)
    val_ds = val_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    vis_ds = tf.data.Dataset.from_tensor_slices(val_paths)
    vis_ds = vis_ds.map(
        lambda x: load_image_with_label(x, 0),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    vis_ds = vis_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, vis_ds
