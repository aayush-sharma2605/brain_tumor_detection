"""
Phase 2: Dataset Exploration
Run this before training to understand your data.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import pandas as pd

DATASET_ROOT = os.path.join(os.path.dirname(__file__), "tumor_dataset")
TRAINING_DIR = os.path.join(DATASET_ROOT, "Training")
TESTING_DIR  = os.path.join(DATASET_ROOT, "Testing")
CLASSES      = ["glioma", "meningioma", "notumor", "pituitary"]
STATIC_DIR   = os.path.join(os.path.dirname(__file__), "static")

os.makedirs(STATIC_DIR, exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def count_images(base_dir):
    counts = {}
    for cls in CLASSES:
        cls_path = os.path.join(base_dir, cls)
        if os.path.isdir(cls_path):
            imgs = [f for f in os.listdir(cls_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
            counts[cls] = len(imgs)
        else:
            counts[cls] = 0
    return counts

def check_corrupt_images(base_dir):
    corrupt = []
    sizes   = []
    for cls in CLASSES:
        cls_path = os.path.join(base_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for fname in os.listdir(cls_path):
            fpath = os.path.join(cls_path, fname)
            try:
                with Image.open(fpath) as img:
                    sizes.append(img.size)
            except Exception as e:
                corrupt.append((fpath, str(e)))
    return corrupt, sizes

def get_sample_images(base_dir, n_per_class=4):
    samples = {}
    for cls in CLASSES:
        cls_path = os.path.join(base_dir, cls)
        files = [f for f in os.listdir(cls_path)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        chosen = files[:n_per_class]
        samples[cls] = [os.path.join(cls_path, f) for f in chosen]
    return samples

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("       BRAIN TUMOR DATASET EXPLORATION REPORT")
    print("=" * 60)

    # 1. Image counts
    train_counts = count_images(TRAINING_DIR)
    test_counts  = count_images(TESTING_DIR)
    total_train  = sum(train_counts.values())
    total_test   = sum(test_counts.values())

    print(f"\n{'Class':<15} {'Training':>10} {'Testing':>10} {'Total':>10}")
    print("-" * 48)
    for cls in CLASSES:
        t = train_counts[cls]
        e = test_counts[cls]
        print(f"{cls:<15} {t:>10} {e:>10} {t+e:>10}")
    print("-" * 48)
    print(f"{'TOTAL':<15} {total_train:>10} {total_test:>10} {total_train+total_test:>10}")

    # 2. Class balance check
    print("\n📊 Class Balance (Training):")
    max_count = max(train_counts.values())
    for cls, cnt in train_counts.items():
        ratio = cnt / max_count
        bar   = "█" * int(ratio * 30)
        print(f"  {cls:<15} {bar:<30} {cnt}")

    # 3. Corrupt image check
    print("\n🔍 Checking for corrupt images...")
    train_corrupt, train_sizes = check_corrupt_images(TRAINING_DIR)
    test_corrupt,  test_sizes  = check_corrupt_images(TESTING_DIR)
    all_corrupt = train_corrupt + test_corrupt
    if all_corrupt:
        print(f"  ⚠️  {len(all_corrupt)} corrupt image(s) found:")
        for p, e in all_corrupt:
            print(f"     {p}: {e}")
    else:
        print("  ✅ No corrupt images found!")

    # 4. Image size stats
    all_sizes = train_sizes + test_sizes
    if all_sizes:
        widths  = [s[0] for s in all_sizes]
        heights = [s[1] for s in all_sizes]
        print(f"\n📐 Image Size Statistics (across all images):")
        print(f"  Width  — min: {min(widths)}, max: {max(widths)}, mean: {np.mean(widths):.0f}")
        print(f"  Height — min: {min(heights)}, max: {max(heights)}, mean: {np.mean(heights):.0f}")
        unique_sizes = set(all_sizes)
        print(f"  Unique sizes found: {len(unique_sizes)}")
        if len(unique_sizes) <= 10:
            for s in sorted(unique_sizes, key=lambda x: x[0]*x[1], reverse=True)[:5]:
                print(f"    {s[0]}×{s[1]}")

    # ─── Visualizations ───────────────────────────────────────────────────────

    fig = plt.figure(figsize=(20, 16), facecolor="#0d1117")
    fig.suptitle("Brain Tumor Dataset — Exploration Report",
                 fontsize=22, color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.3)

    # ── Plot 1: Training count bar chart ────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    colors = ["#e63946", "#f4a261", "#2a9d8f", "#a8dadc"]
    bars   = ax1.bar(CLASSES, [train_counts[c] for c in CLASSES], color=colors, edgecolor="none", width=0.6)
    ax1.set_title("Training Image Counts per Class", color="white", fontsize=13)
    ax1.set_facecolor("#161b22")
    ax1.tick_params(colors="white")
    ax1.spines[:].set_visible(False)
    for bar, cls in zip(bars, CLASSES):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                 str(train_counts[cls]), ha="center", color="white", fontsize=11)

    # ── Plot 2: Train vs Test comparison ────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2:])
    x    = np.arange(len(CLASSES))
    w    = 0.35
    ax2.bar(x - w/2, [train_counts[c] for c in CLASSES], w, label="Train", color="#4361ee", edgecolor="none")
    ax2.bar(x + w/2, [test_counts[c]  for c in CLASSES], w, label="Test",  color="#f72585", edgecolor="none")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASSES, color="white")
    ax2.set_title("Train vs Test Distribution", color="white", fontsize=13)
    ax2.set_facecolor("#161b22")
    ax2.tick_params(colors="white")
    ax2.spines[:].set_visible(False)
    ax2.legend(facecolor="#21262d", labelcolor="white")

    # ── Sample images grid ──────────────────────────────────────────────────
    samples = get_sample_images(TRAINING_DIR, n_per_class=4)
    class_colors = {"glioma": "#e63946", "meningioma": "#f4a261",
                    "notumor": "#2a9d8f",  "pituitary":  "#a8dadc"}

    for row, cls in enumerate(CLASSES):
        for col, img_path in enumerate(samples[cls]):
            ax = fig.add_subplot(gs[1 + row // 2, (row % 2) * 2 + col // 2])
            # only show first sample per class in this layout, rest shown differently
            break

    # Full 4×4 grid for samples (overwrite bottom two rows)
    sample_axes = []
    for row_i, cls in enumerate(CLASSES):
        for col_i, img_path in enumerate(samples[cls]):
            ax = fig.add_subplot(gs[1 + row_i // 2, col_i + (row_i % 2) * 0])
            sample_axes.append((ax, cls, img_path))

    # Clear and redo bottom half as a dedicated 4-class × 4-sample grid
    for sub in fig.axes[2:]:
        sub.remove()

    sample_gs = gridspec.GridSpecFromSubplotSpec(4, 4, subplot_spec=gs[1:, :], hspace=0.05, wspace=0.05)
    for row_i, cls in enumerate(CLASSES):
        for col_i, img_path in enumerate(samples[cls]):
            ax = fig.add_subplot(sample_gs[row_i, col_i])
            try:
                img = Image.open(img_path).convert("RGB")
                ax.imshow(img, cmap="gray")
            except Exception:
                ax.text(0.5, 0.5, "Error", transform=ax.transAxes,
                        ha="center", color="red")
            ax.axis("off")
            if col_i == 0:
                ax.set_ylabel(cls, color=class_colors[cls], fontsize=10,
                              rotation=0, labelpad=60, va="center", fontweight="bold")

    out_path = os.path.join(STATIC_DIR, "exploration_report.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="#0d1117")
    print(f"\n✅ Exploration report saved → {out_path}")
    plt.show()
    print("\nDone! Ready for Phase 3 (training).")

if __name__ == "__main__":
    main()
