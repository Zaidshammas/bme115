"""
BME115 - Practice 1
Read and display medical images: a DICOM file and MRI images.

Requirements:
    pip install pydicom matplotlib numpy pillow
Run from the repository folder:
    python practice1.py
"""

import numpy as np
import matplotlib.pyplot as plt
import pydicom
from PIL import Image, ImageSequence


def show_dicom(path):
    """Load a DICOM file, print its main metadata and display the image."""
    ds = pydicom.dcmread(path)

    print("=== DICOM metadata ===")
    for tag in ["Modality", "StudyDescription", "Rows", "Columns",
                "PixelSpacing", "SliceThickness", "BitsStored"]:
        print(f"{tag}: {getattr(ds, tag, 'N/A')}")

    img = ds.pixel_array.astype(float)
    # If the file holds several frames, show the middle one
    if img.ndim == 3:
        img = img[img.shape[0] // 2]

    print(f"Pixel values: min={img.min():.0f}, max={img.max():.0f}, "
          f"mean={img.mean():.1f}")

    plt.figure("DICOM image")
    plt.imshow(img, cmap="gray")
    plt.title(f"DICOM - {getattr(ds, 'Modality', '')}")
    plt.colorbar(label="Intensity")
    plt.axis("off")
    return img


def show_gif_frames(path, n_frames=6):
    """Display a few evenly spaced frames of an animated MRI GIF."""
    gif = Image.open(path)
    frames = [np.array(f.convert("L")) for f in ImageSequence.Iterator(gif)]
    print(f"{path}: {len(frames)} frames of size {frames[0].shape}")

    idx = np.linspace(0, len(frames) - 1, min(n_frames, len(frames)), dtype=int)
    fig, axes = plt.subplots(1, len(idx), figsize=(3 * len(idx), 3), num="MRI GIF")
    for ax, i in zip(np.atleast_1d(axes), idx):
        ax.imshow(frames[i], cmap="gray")
        ax.set_title(f"Frame {i}")
        ax.axis("off")
    return frames


def show_image_with_histogram(path):
    """Display an image next to its grey-level histogram."""
    img = np.array(Image.open(path).convert("L"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), num="MRI scanner")
    ax1.imshow(img, cmap="gray")
    ax1.set_title(path)
    ax1.axis("off")
    ax2.hist(img.ravel(), bins=256, color="gray")
    ax2.set_title("Grey-level histogram")
    ax2.set_xlabel("Intensity")
    ax2.set_ylabel("Pixel count")
    return img


if __name__ == "__main__":
    show_dicom("dcmimage.dcm")
    show_gif_frames("MRI.gif")
    show_image_with_histogram("mri-scanner.jpg")
    plt.tight_layout()
    plt.show()
