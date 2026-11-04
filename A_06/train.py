from pathlib import Path
import argparse
import gzip
import pickle
import struct
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from two_layer_net import TwoLayerNet


# CHANGE THIS TO YOUR ACTUAL LAST NAME.
LAST_NAME = "manupati"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def check_last_name():
    if LAST_NAME == "your_last_name" or not LAST_NAME.strip():
        raise ValueError(
            "Enter your actual last name in train.py."
        )


def load_iris():
    frame = pd.read_csv(DATA_DIR / "iris.csv")

    features = [
        "sepal.length",
        "sepal.width",
        "petal.length",
        "petal.width"
    ]

    class_names = sorted(frame["variety"].unique().tolist())
    class_mapping = {
        name: index
        for index, name in enumerate(class_names)
    }

    x = frame[features].to_numpy(dtype=np.float64)
    y = (
        frame["variety"]
        .map(class_mapping)
        .to_numpy(dtype=np.int64)
    )

    return x, y, features, class_names


def load_mnist_images(path):
    with gzip.open(path, "rb") as file:
        magic, count, rows, columns = struct.unpack(
            ">IIII", file.read(16)
        )

        if magic != 2051:
            raise ValueError("Invalid MNIST image file.")

        data = np.frombuffer(file.read(), dtype=np.uint8)

    if data.size != count * rows * columns:
        raise ValueError("Unexpected MNIST image file size.")

    return data.reshape(count, rows, columns)


def load_mnist_labels(path):
    with gzip.open(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))

        if magic != 2049:
            raise ValueError("Invalid MNIST label file.")

        labels = np.frombuffer(
            file.read(), dtype=np.uint8
        ).astype(np.int64)

    if len(labels) != count:
        raise ValueError("Unexpected MNIST label file size.")

    return labels


def preprocess_mnist(images):
    # Preserve all 784 original pixels.
    return images.reshape(len(images), -1).astype(
        np.float64
    ) / 255.0


def save_model(network, path, metadata):
    payload = {
        "architecture": {
            "input_size": network.input_size,
            "hidden_size": network.hidden_size,
            "output_size": network.output_size
        },
        "params": {
            name: value.copy()
            for name, value in network.params.items()
        },
        "metadata": metadata
    }

    with open(path, "wb") as file:
        pickle.dump(
            payload, file, protocol=pickle.HIGHEST_PROTOCOL
        )


def load_model(path):
    # Only load trusted pickle files, such as your own models.
    with open(path, "rb") as file:
        payload = pickle.load(file)

    network = TwoLayerNet(**payload["architecture"])

    network.params = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in payload["params"].items()
    }

    return network, payload["metadata"]


def plot_history(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(
        history["epoch"], history["loss"], marker="o"
    )
    axes[0].set_title(f"{title}: Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].grid(True)

    axes[1].plot(
        history["epoch"], history["accuracy"], marker="o"
    )
    axes[1].set_title(f"{title}: Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def fit(
    network,
    x,
    y,
    epochs,
    batch_size,
    learning_rate,
    model_path,
    metadata
):
    rng = np.random.default_rng(42)

    history = {
        "epoch": [],
        "loss": [],
        "accuracy": []
    }

    batches_per_epoch = (
        len(x) + batch_size - 1
    ) // batch_size

    for epoch in range(1, epochs + 1):
        start_time = time.perf_counter()
        shuffled_indices = rng.permutation(len(x))

        for batch_number, start in enumerate(
            range(0, len(x), batch_size), start=1
        ):
            indices = shuffled_indices[start:start + batch_size]

            gradients = network.numerical_gradient(
                x[indices], y[indices]
            )

            for name in network.params:
                network.params[name] -= (
                    learning_rate * gradients[name]
                )

            if batch_number % 100 == 0:
                print(
                    f"Epoch {epoch}/{epochs}: "
                    f"batch {batch_number}/{batches_per_epoch}",
                    flush=True
                )

        loss = network.loss(x, y)
        accuracy = network.accuracy(x, y)

        history["epoch"].append(epoch)
        history["loss"].append(loss)
        history["accuracy"].append(accuracy)

        # Save after every completed epoch.
        metadata["history"] = history
        metadata["completed_epochs"] = epoch
        save_model(network, model_path, metadata)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Loss: {loss:.4f} | "
            f"Training accuracy: {accuracy:.2%} | "
            f"Time: {time.perf_counter() - start_time:.1f}s",
            flush=True
        )

    return history


def train_iris(epochs):
    x, y, features, class_names = load_iris()

    train_indices, test_indices = train_test_split(
        np.arange(len(y)),
        test_size=15,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[train_indices])
    y_train = y[train_indices]

    network = TwoLayerNet(
        input_size=4,
        hidden_size=10,
        output_size=3
    )

    model_path = BASE_DIR / f"{LAST_NAME}_iris_nn_model.pkl"

    metadata = {
        "dataset": "Iris",
        "feature_names": features,
        "class_names": class_names,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "batch_size": 15,
        "learning_rate": 0.1
    }

    print("Iris training samples:", len(train_indices))
    print("Iris test samples:", len(test_indices))

    history = fit(
        network,
        x_train,
        y_train,
        epochs=epochs,
        batch_size=15,
        learning_rate=0.1,
        model_path=model_path,
        metadata=metadata
    )

    print("Saved:", model_path.name)
    plot_history(history, "Iris")


def train_mnist(epochs, benchmark_only=False):
    images = load_mnist_images(
        DATA_DIR / "train-images-idx3-ubyte.gz"
    )
    y_train = load_mnist_labels(
        DATA_DIR / "train-labels-idx1-ubyte.gz"
    )

    assert len(images) == len(y_train)
    x_train = preprocess_mnist(images)

    # A small hidden layer limits numerical-gradient cost.
    network = TwoLayerNet(
        input_size=784,
        hidden_size=10,
        output_size=10
    )

    batch_size = 100

    print("MNIST training inputs:", x_train.shape)
    print(
        "Trainable parameters:",
        sum(value.size for value in network.params.values())
    )

    # Benchmark without updating any weights.
    print("Timing one numerical-gradient calculation...", flush=True)
    start = time.perf_counter()

    network.numerical_gradient(
        x_train[:batch_size],
        y_train[:batch_size]
    )

    seconds = time.perf_counter() - start

    estimated_hours = (
        seconds
        * int(np.ceil(len(x_train) / batch_size))
        * epochs
        / 3600
    )

    print(f"One batch gradient: {seconds:.2f} seconds")
    print(
        f"Estimated time for {epochs} epochs: "
        f"{estimated_hours:.2f} hours"
    )
    print("This estimate excludes some overhead.")

    if benchmark_only:
        print("Benchmark complete. No model was trained.")
        return

    model_path = BASE_DIR / f"{LAST_NAME}_mnist_nn_model.pkl"

    metadata = {
        "dataset": "MNIST",
        "normalization_divisor": 255.0,
        "image_shape": (28, 28),
        "training_samples": len(y_train),
        "batch_size": batch_size,
        "learning_rate": 0.3
    }

    history = fit(
        network,
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=0.3,
        model_path=model_path,
        metadata=metadata
    )

    print("Saved:", model_path.name)
    plot_history(history, "MNIST")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["iris", "mnist"],
        required=True
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--benchmark-only", action="store_true")

    args = parser.parse_args()

    check_last_name()

    epochs = args.epochs
    if epochs is None:
        epochs = 100 if args.dataset == "iris" else 3

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if args.dataset == "iris":
        train_iris(epochs)
    else:
        train_mnist(epochs, args.benchmark_only)


if __name__ == "__main__":
    main()