"""Generate one example BVP GIF for each gesture in pre_parsed_data/.

Run from any working directory:
    python graphics/generation_scripts/generate_bvp_gifs.py

GIFs are written to graphics/bvp_gifs/ by default. The script uses the
pre-parsed arrays so the feature tensor can be memory-mapped instead of fully
loaded into memory.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
PRE_PARSED_DATA = ROOT / "pre_parsed_data"
DEFAULT_OUTPUT = ROOT / "graphics" / "bvp_gifs"


def load_data():
    features_path = PRE_PARSED_DATA / "X.npy"
    labels_path = PRE_PARSED_DATA / "y.npy"
    classes_path = PRE_PARSED_DATA / "classes.txt"
    metadata_path = PRE_PARSED_DATA / "meta.csv"

    features = np.load(features_path, mmap_mode="r")
    labels = np.load(labels_path)
    classes = classes_path.read_text(encoding="utf-8").splitlines()
    with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
        metadata = list(csv.DictReader(metadata_file))

    if features.ndim != 4:
        raise ValueError(f"Expected X.npy to have shape (N, T, H, W), got {features.shape}")
    if features.shape[0] != len(labels) or len(labels) != len(metadata):
        raise ValueError(
            "X.npy, y.npy, and meta.csv must contain the same number of samples "
            f"(got {features.shape[0]}, {len(labels)}, and {len(metadata)})"
        )
    if not classes or np.any(labels < 0) or np.any(labels >= len(classes)):
        raise ValueError("y.npy contains labels that do not match classes.txt")

    return features, labels, classes, metadata


def render_gif(sample, gesture, sample_metadata, output_path, fps):
    nonzero_frames = np.flatnonzero(np.any(sample != 0, axis=(1, 2)))
    if nonzero_frames.size == 0:
        raise ValueError(f"Selected sample for {gesture!r} contains only zero-valued frames")

    frames = np.asarray(sample[nonzero_frames[0] : nonzero_frames[-1] + 1])
    vmax = max(float(np.percentile(frames, 99.5)), float(np.finfo(np.float32).eps))

    fig, axis = plt.subplots(figsize=(6, 5.6), dpi=100)
    image = axis.imshow(
        frames[0],
        origin="lower",
        interpolation="nearest",
        cmap="magma",
        vmin=0.0,
        vmax=vmax,
    )
    axis.set_title(gesture, fontsize=14, fontweight="bold")
    axis.set_xlabel("BVP bin")
    axis.set_ylabel("BVP bin")
    axis.set_xticks((0, 4, 8, 12, 16, 19))
    axis.set_yticks((0, 4, 8, 12, 16, 19))
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Magnitude")

    source = (
        f"Date {sample_metadata['date']}  |  User {sample_metadata['user']}  |  "
        f"Location {sample_metadata['location']}  |  Orientation {sample_metadata['orientation']}  |  "
        f"Rep {sample_metadata['rep']}"
    )
    fig.text(0.5, 0.045, source, ha="center", fontsize=8)
    frame_label = fig.text(0.5, 0.018, "", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.075, 1, 0.96))

    rendered_frames = []
    for frame_index, frame in enumerate(frames):
        image.set_data(frame)
        frame_label.set_text(
            f"Frame {frame_index + 1}/{len(frames)}  |  "
            f"{frame_index / fps:.1f} s"
        )
        fig.canvas.draw()
        rendered_frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        )

    duration_ms = round(1000 / fps)
    rendered_frames[0].save(
        output_path,
        save_all=True,
        append_images=rendered_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )
    plt.close(fig)


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"directory for generated GIFs (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--fps",
        type=positive_int,
        default=5,
        help="animation frame rate (default: 5, half the dataset frame rate)",
    )
    args = parser.parse_args()

    features, labels, classes, metadata = load_data()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    for class_index, gesture in enumerate(classes):
        sample_indices = np.flatnonzero(labels == class_index)
        if sample_indices.size == 0:
            raise ValueError(f"No samples found for gesture {gesture!r}")

        sample_index = int(sample_indices[0])
        if metadata[sample_index]["gesture"] != gesture:
            raise ValueError(
                f"Metadata and labels disagree for sample {sample_index}: "
                f"{metadata[sample_index]['gesture']!r} != {gesture!r}"
            )

        output_path = args.output_dir / f"{gesture}.gif"
        render_gif(
            features[sample_index],
            gesture,
            metadata[sample_index],
            output_path,
            args.fps,
        )
        generated.append(output_path)
        print(f"Generated {output_path}")

    print(f"Created {len(generated)} GIFs in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
