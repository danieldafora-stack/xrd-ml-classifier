import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "dataset_test"
PREFIX = "biox_test"


def load_dataset(data_dir=DATA_DIR, prefix=PREFIX):
    patterns = np.load(f"{data_dir}/{prefix}_patterns.npy")
    theta = np.load(f"{data_dir}/{prefix}_theta.npy")
    metadata = pd.read_csv(f"{data_dir}/{prefix}_metadata.csv")
    return patterns, theta, metadata


def plot_random_samples(patterns, theta, metadata, n=5, seed=42):
    rng = np.random.default_rng(seed)
    n = min(n, len(patterns))
    idxs = rng.choice(len(patterns), size=n, replace=False)

    plt.figure(figsize=(10, 5))
    for idx in idxs:
        label = f"{metadata.iloc[idx]['sample_id']} | {metadata.iloc[idx]['class_label']}"
        plt.plot(theta, patterns[idx], label=label)

    plt.xlabel("2θ (degrees)")
    plt.ylabel("Intensity")
    plt.title("Random simulated patterns")
    plt.xlim(5, 70)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.2)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.show()


def inspect_samples(patterns, theta, metadata, n=3, seed=123):
    rng = np.random.default_rng(seed)
    n = min(n, len(patterns))
    idxs = rng.choice(len(patterns), size=n, replace=False)

    for idx in idxs:
        print("\n" + "-" * 80)
        print(metadata.iloc[idx].to_string())

        plt.figure(figsize=(8, 4))
        plt.plot(theta, patterns[idx])
        plt.xlabel("2θ (degrees)")
        plt.ylabel("Intensity")
        plt.title(f"{metadata.iloc[idx]['sample_id']} | {metadata.iloc[idx]['class_label']}")
        plt.xlim(5, 70)
        plt.ylim(0, 1.05)
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.show()


def print_class_distribution(metadata):
    print("\nClass distribution:")
    print(metadata["class_label"].value_counts())


def plot_class_distribution(metadata):
    counts = metadata["class_label"].value_counts()
    plt.figure(figsize=(10, 4))
    counts.plot(kind="bar")
    plt.ylabel("Count")
    plt.title("Class distribution")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


def plot_subset_by_keyword(patterns, theta, metadata, keyword="ternary", n=5, seed=7):
    subset = metadata[metadata["class_label"].str.contains(keyword, case=False, na=False)]
    if subset.empty:
        print(f"No samples found with keyword: {keyword}")
        return

    rng = np.random.default_rng(seed)
    n = min(n, len(subset))
    idxs = rng.choice(subset.index.to_numpy(), size=n, replace=False)

    plt.figure(figsize=(10, 5))
    for idx in idxs:
        label = f"{metadata.iloc[idx]['sample_id']} | {metadata.iloc[idx]['class_label']}"
        plt.plot(theta, patterns[idx], label=label)

    plt.xlabel("2θ (degrees)")
    plt.ylabel("Intensity")
    plt.title(f"Samples matching keyword: {keyword}")
    plt.xlim(5, 70)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.2)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.show()


def interactive_viewer(patterns, theta, metadata, start_idx=0):
    idx = start_idx
    fig, ax = plt.subplots(figsize=(8, 4))

    def update_plot():
        ax.clear()
        ax.plot(theta, patterns[idx])
        ax.set_xlim(5, 70)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("2θ (degrees)")
        ax.set_ylabel("Intensity")
        ax.set_title(
            f"{idx} | {metadata.iloc[idx]['sample_id']} | {metadata.iloc[idx]['class_label']}"
        )
        ax.grid(alpha=0.2)
        fig.canvas.draw()

    def on_key(event):
        nonlocal idx

        if event.key == "right":
            idx = (idx + 1) % len(patterns)
        elif event.key == "left":
            idx = (idx - 1) % len(patterns)
        elif event.key == "r":
            idx = np.random.randint(len(patterns))
        elif event.key == "q":
            plt.close(fig)
            return

        update_plot()

    fig.canvas.mpl_connect("key_press_event", on_key)
    update_plot()
    plt.show()


if __name__ == "__main__":
    patterns, theta, metadata = load_dataset()

    print(f"Loaded {len(patterns)} patterns")
    print(f"Pattern shape: {patterns.shape}")
    print(f"Theta points: {len(theta)}")
    print(f"Metadata rows: {len(metadata)}")

    plot_random_samples(patterns, theta, metadata, n=5)
    inspect_samples(patterns, theta, metadata, n=5)
    print_class_distribution(metadata)
    plot_class_distribution(metadata)
    plot_subset_by_keyword(patterns, theta, metadata, keyword="ternary", n=5)

    # Interactive viewer
    interactive_viewer(patterns, theta, metadata, start_idx=0)