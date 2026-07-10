"""
Phase 4 & 5: Training Script
Trains both a baseline CNN and EfficientNetB0 transfer learning model.

Usage:
    python train.py --model cnn
    python train.py --model efficientnet
    python train.py --model efficientnet --finetune
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from sklearn.metrics import classification_report, confusion_matrix

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_ROOT = os.path.join(os.path.dirname(__file__), "tumor_dataset")
TRAINING_DIR = os.path.join(DATASET_ROOT, "Training")
TESTING_DIR  = os.path.join(DATASET_ROOT, "Testing")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "models")
STATIC_DIR   = os.path.join(os.path.dirname(__file__), "static")

IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
CLASSES      = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
NUM_CLASSES  = len(CLASSES)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)


# ─── GPU Check ────────────────────────────────────────────────────────────────
def print_gpu_info():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"✅ GPU detected: {[g.name for g in gpus]}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("⚠️  No GPU detected — running on CPU (training may be slow).")


# ─── Data Generators ──────────────────────────────────────────────────────────
def make_generators(batch_size=BATCH_SIZE):
    # Use EfficientNet's native preprocess_input (scales to [-1, 1] as expected
    # by the ImageNet-pretrained backbone) instead of a simple /255 rescale.
    train_datagen = ImageDataGenerator(
        preprocessing_function=efficientnet_preprocess,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        # horizontal_flip disabled: left/right brain anatomy is diagnostically
        # meaningful for MRI scans — flipping can confuse the model.
        horizontal_flip=False,
        fill_mode="nearest",
    )
    test_datagen = ImageDataGenerator(preprocessing_function=efficientnet_preprocess)

    train_gen = train_datagen.flow_from_directory(
        TRAINING_DIR,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=True,
    )
    test_gen = test_datagen.flow_from_directory(
        TESTING_DIR,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=False,
    )

    # ── Verify label mapping ──────────────────────────────────────────────────
    print("\n[Label Check] train_gen.class_indices:", train_gen.class_indices)
    print("[Label Check] test_gen.class_indices: ", test_gen.class_indices)
    assert train_gen.class_indices == test_gen.class_indices, \
        "MISMATCH: train and test class indices differ!"

    return train_gen, test_gen


# ─── Model Definitions ────────────────────────────────────────────────────────
def build_cnn():
    """Baseline CNN — simple architecture for comparison."""
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="baseline_cnn")
    return model


def build_efficientnet(freeze_base=True):
    """EfficientNetB0 transfer learning model."""
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
    )
    base_model.trainable = not freeze_base

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x      = base_model(inputs, training=False)
    x      = layers.GlobalAveragePooling2D()(x)
    x      = layers.BatchNormalization()(x)
    x      = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="efficientnetb0_transfer")
    return model, base_model


# ─── Plot helpers ─────────────────────────────────────────────────────────────
def plot_history(history, model_name, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0d1117")
    fig.suptitle(f"{model_name} — Training History", color="white", fontsize=16)

    for ax, metric, color_train, color_val in [
        (axes[0], "accuracy",    "#4361ee", "#f72585"),
        (axes[1], "loss",        "#4361ee", "#f72585"),
    ]:
        ax.set_facecolor("#161b22")
        ax.plot(history.history[metric],          label="Train",      color=color_train, lw=2)
        ax.plot(history.history[f"val_{metric}"], label="Validation", color=color_val,   lw=2, linestyle="--")
        ax.set_title(metric.capitalize(), color="white")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#30363d")
        ax.legend(facecolor="#21262d", labelcolor="white")

    out_path = os.path.join(save_dir, f"{model_name}_history.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"  [OK] History plot saved -> {out_path}")
    return out_path


def plot_confusion_matrix(y_true, y_pred, model_name, save_dir):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7), facecolor="#0d1117")
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
        ax=ax, cbar=True,
        linewidths=0.5, linecolor="#30363d",
    )
    ax.set_facecolor("#161b22")
    ax.set_xlabel("Predicted", color="white", fontsize=12)
    ax.set_ylabel("True",      color="white", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", color="white", fontsize=14)
    ax.tick_params(colors="white")
    fig.patch.set_facecolor("#0d1117")

    out_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"  [OK] Confusion matrix saved -> {out_path}")
    return out_path


# ─── Evaluation ───────────────────────────────────────────────────────────────
def evaluate_model(model, test_gen, model_name):
    print(f"\n{'='*50}")
    print(f"  Evaluating: {model_name}")
    print(f"{'='*50}")

    test_gen.reset()
    preds   = model.predict(test_gen, verbose=1)
    y_pred  = np.argmax(preds, axis=1)
    y_true  = test_gen.classes

    report = classification_report(
        y_true, y_pred, target_names=CLASS_LABELS, digits=4
    )
    print("\n[*] Classification Report:\n")
    print(report)

    # Save report
    report_path = os.path.join(STATIC_DIR, f"{model_name}_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    # Loss / Accuracy on test set
    test_gen.reset()
    loss, accuracy = model.evaluate(test_gen, verbose=0)
    print(f"\n[OK] Test Loss:     {loss:.4f}")
    print(f"[OK] Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    return y_true, y_pred, loss, accuracy


# ─── Training Routines ────────────────────────────────────────────────────────
def train_cnn(epochs=30):
    print("\n" + "="*60)
    print("  Phase 4: Training Baseline CNN")
    print("="*60)

    train_gen, test_gen = make_generators()
    model = build_cnn()
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    cbs = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=7,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=4, verbose=1),
        callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, "cnn_model.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=test_gen,
        callbacks=cbs,
    )

    plot_history(history, "CNN", STATIC_DIR)
    y_true, y_pred, loss, acc = evaluate_model(model, test_gen, "CNN")
    plot_confusion_matrix(y_true, y_pred, "CNN", STATIC_DIR)

    print(f"\n[OK] CNN model saved -> {os.path.join(MODELS_DIR, 'cnn_model.keras')}")
    return model, history


def train_efficientnet(epochs_head=20, epochs_finetune=10, do_finetune=True):
    print("\n" + "="*60)
    print("  Phase 5: Training EfficientNetB0 (Transfer Learning)")
    print("="*60)

    train_gen, test_gen = make_generators()
    model, base_model = build_efficientnet(freeze_base=True)
    model.summary()

    # Stage 1 — Train classification head only
    print("\n--- Stage 1: Training classification head (base frozen) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    cbs_stage1 = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=6,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=3, verbose=1),
        # Save the best Stage-1 checkpoint so fine-tuning starts from the
        # strongest head weights even if EarlyStopping fires early.
        callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, "efficientnet_stage1_best.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    history1 = model.fit(
        train_gen,
        epochs=epochs_head,
        validation_data=test_gen,
        callbacks=cbs_stage1,
    )

    if do_finetune:
        # Stage 2 — Unfreeze top 50 layers for deeper feature adaptation.
        # Top-20 is too shallow for medical imagery that differs significantly
        # from ImageNet; 50 layers exposes the higher-level semantic filters.
        FINETUNE_AT = 50
        print(f"\n--- Stage 2: Fine-tuning top {FINETUNE_AT} layers ---")
        base_model.trainable = True
        for layer in base_model.layers[:-FINETUNE_AT]:
            layer.trainable = False
        trainable_count = sum(1 for l in base_model.layers if l.trainable)
        print(f"    Trainable layers in backbone: {trainable_count} / {len(base_model.layers)}")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        cbs_stage2 = [
            callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                    restore_best_weights=True, verbose=1),
            callbacks.ModelCheckpoint(
                os.path.join(MODELS_DIR, "efficientnet_model.keras"),
                monitor="val_accuracy", save_best_only=True, verbose=1
            ),
        ]

        history2 = model.fit(
            train_gen,
            epochs=epochs_finetune,
            validation_data=test_gen,
            callbacks=cbs_stage2,
        )

        # Merge histories for plotting
        merged = {
            "accuracy":     history1.history["accuracy"]     + history2.history["accuracy"],
            "val_accuracy": history1.history["val_accuracy"] + history2.history["val_accuracy"],
            "loss":         history1.history["loss"]         + history2.history["loss"],
            "val_loss":     history1.history["val_loss"]     + history2.history["val_loss"],
        }

        class MergedHistory:
            history = merged

        plot_history(MergedHistory(), "EfficientNetB0", STATIC_DIR)

    else:
        # Save after head training only
        model.save(os.path.join(MODELS_DIR, "efficientnet_model.keras"))
        plot_history(history1, "EfficientNetB0", STATIC_DIR)

    y_true, y_pred, loss, acc = evaluate_model(model, test_gen, "EfficientNetB0")
    plot_confusion_matrix(y_true, y_pred, "EfficientNetB0", STATIC_DIR)

    print(f"\n[OK] EfficientNetB0 model saved -> {os.path.join(MODELS_DIR, 'efficientnet_model.keras')}")
    return model


# ─── Entry Point ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Brain Tumor Classification — Training Script")
    parser.add_argument("--model",    type=str, default="efficientnet",
                        choices=["cnn", "efficientnet"],
                        help="Which model to train (default: efficientnet)")
    parser.add_argument("--finetune", action="store_true", default=True,
                        help="Fine-tune top EfficientNet layers after head training")
    parser.add_argument("--no-finetune", dest="finetune", action="store_false",
                        help="Skip fine-tuning stage")
    parser.add_argument("--epochs",   type=int, default=None,
                        help="Override number of epochs (default: auto per model)")
    args = parser.parse_args()

    print_gpu_info()

    if args.model == "cnn":
        epochs = args.epochs or 30
        train_cnn(epochs=epochs)
    else:
        epochs_head     = args.epochs or 20
        epochs_finetune = 10
        train_efficientnet(
            epochs_head=epochs_head,
            epochs_finetune=epochs_finetune,
            do_finetune=args.finetune,
        )


if __name__ == "__main__":
    main()
