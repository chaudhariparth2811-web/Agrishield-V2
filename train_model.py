"""MobileNetV2 transfer learning pipeline for AgriShield."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from config import (
    CANONICAL_CLASSES,
    CLASS_LABELS_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DATASET_DIR,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    SAMPLES_DIR,
    TEST_DIR,
    TRAIN_DIR,
    TRAINING_HISTORY_PLOT_PATH,
    VAL_DIR,
)
from dataset_utils import (
    download_plantvillage_subset,
    export_demo_samples,
    get_split_counts,
    has_prepared_splits,
    split_dataset,
)


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for NumPy and TensorFlow."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_datasets(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR,
    batch_size: int = 32,
    seed: int = RANDOM_SEED,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict[int, float]]:
    """Build preprocessed tf.data pipelines for train, validation, and independent test splits."""
    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CANONICAL_CLASSES,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CANONICAL_CLASSES,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CANONICAL_CLASSES,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    # Compute balanced class weights from training labels to handle class imbalance.
    y_train_indices = np.concatenate(
        [np.argmax(labels.numpy(), axis=1) for _, labels in train_raw], axis=0
    )
    unique_classes = np.unique(y_train_indices)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_train_indices,
    )
    class_weight_map = {int(cls_idx): float(w) for cls_idx, w in zip(unique_classes, weights)}

    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.12, seed=seed),
            layers.RandomZoom(0.10, seed=seed),
            layers.RandomContrast(0.10, seed=seed),
        ],
        name="leaf_augmentation",
    )

    autotune = tf.data.AUTOTUNE

    def prep_train(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        augmented = augmentation(images, training=True)
        return preprocess_input(tf.cast(augmented, tf.float32)), labels

    def prep_eval(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return preprocess_input(tf.cast(images, tf.float32)), labels

    train_ds = train_raw.map(prep_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_raw.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_raw.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_weight_map


def build_mobilenetv2_model(
    num_classes: int = len(CANONICAL_CLASSES),
    learning_rate: float = 1e-3,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Construct MobileNetV2 transfer learning classifier with frozen ImageNet backbone."""
    base_model = MobileNetV2(
        input_shape=(*IMAGE_SIZE, IMAGE_CHANNELS),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(*IMAGE_SIZE, IMAGE_CHANNELS), name="leaf_image")
    features = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(features)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.30, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.20, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="AgriShield_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def merge_histories(
    hist1: dict[str, list[float]],
    hist2: dict[str, list[float]] | None,
) -> tuple[dict[str, list[float]], int | None]:
    """Combine Stage 1 and optional Stage 2 Keras training histories."""
    merged: dict[str, list[float]] = {k: list(v) for k, v in hist1.items()}
    fine_tune_start_epoch: int | None = None
    if hist2:
        fine_tune_start_epoch = len(merged.get("accuracy", []))
        for key, values in hist2.items():
            merged.setdefault(key, []).extend(list(values))
    return merged, fine_tune_start_epoch


def plot_training_history(
    history: dict[str, list[float]],
    output_path: Path = TRAINING_HISTORY_PLOT_PATH,
    fine_tune_start_epoch: int | None = None,
) -> None:
    """Save side-by-side training/validation accuracy and loss curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("accuracy", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#FFFFFF")

    # Accuracy subplot
    axes[0].plot(epochs, history.get("accuracy", []), label="Train Accuracy", color="#1B4332", linewidth=2)
    axes[0].plot(epochs, history.get("val_accuracy", []), label="Val Accuracy", color="#40916C", linewidth=2, linestyle="--")
    if fine_tune_start_epoch:
        axes[0].axvline(fine_tune_start_epoch + 0.5, color="#D97706", linestyle=":", label="Fine-Tuning Start")
    axes[0].set_title("Model Accuracy", fontsize=13, fontweight="bold", color="#1B4332")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    # Loss subplot
    axes[1].plot(epochs, history.get("loss", []), label="Train Loss", color="#1B4332", linewidth=2)
    axes[1].plot(epochs, history.get("val_loss", []), label="Val Loss", color="#DC2626", linewidth=2, linestyle="--")
    if fine_tune_start_epoch:
        axes[1].axvline(fine_tune_start_epoch + 0.5, color="#D97706", linestyle=":", label="Fine-Tuning Start")
    axes[1].set_title("Model Loss", fontsize=13, fontweight="bold", color="#1B4332")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path = CONFUSION_MATRIX_PLOT_PATH,
) -> None:
    """Save an annotated confusion matrix heatmap for the independent test split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#FFFFFF")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title("Independent Test Set Confusion Matrix", fontsize=13, fontweight="bold", color="#1B4332", pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_class_labels(
    class_names: list[str],
    output_path: Path = CLASS_LABELS_PATH,
) -> None:
    """Persist ordered class labels and preprocessing metadata alongside the model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": class_names,
        "index_to_class": {str(i): name for i, name in enumerate(class_names)},
        "class_to_index": {name: i for i, name in enumerate(class_names)},
        "image_size": list(IMAGE_SIZE),
        "preprocessing": "mobilenet_v2.preprocess_input ([-1, 1] scaling)",
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_and_evaluate(
    epochs: int = 12,
    fine_tune_epochs: int = 6,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    fine_tune_lr: float = 1e-5,
    unfreeze_layers: int = 30,
    export_samples: bool = True,
) -> dict[str, Any]:
    """Run full transfer learning, evaluation on independent test split, and artifact export."""
    if not has_prepared_splits(DATASET_DIR):
        raise RuntimeError(
            "Dataset train/val/test splits are incomplete or missing in 'dataset/'. "
            "Run `python dataset_utils.py --download --split` or place PlantVillage folders "
            "in 'dataset/raw/' and run `python dataset_utils.py --split`."
        )

    set_reproducibility()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    split_counts = get_split_counts(DATASET_DIR)
    print("Dataset split counts:", json.dumps(split_counts, indent=2))

    train_ds, val_ds, test_ds, class_weights = build_datasets(batch_size=batch_size)
    print("Balanced class weights:", class_weights)

    model, base_model = build_mobilenetv2_model(
        num_classes=len(CANONICAL_CLASSES),
        learning_rate=learning_rate,
    )

    # Save class labels right away so model & labels stay paired.
    save_class_labels(CANONICAL_CLASSES, CLASS_LABELS_PATH)

    stage1_callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print(f"\n--- Stage 1: Training classification head (up to {epochs} epochs) ---")
    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=stage1_callbacks,
        verbose=1,
    )

    history_stage2_dict: dict[str, list[float]] | None = None
    if fine_tune_epochs > 0:
        print(f"\n--- Stage 2: Fine-tuning top {unfreeze_layers} MobileNetV2 layers (up to {fine_tune_epochs} epochs) ---")
        base_model.trainable = True
        for layer in base_model.layers[:-unfreeze_layers]:
            layer.trainable = False
        # Keep BatchNormalization frozen during fine-tuning for training stability.
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        stage2_callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-7,
                verbose=1,
            ),
            ModelCheckpoint(
                filepath=str(MODEL_PATH),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]

        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=stage2_callbacks,
            verbose=1,
        )
        history_stage2_dict = {
            k: [float(x) for x in v] for k, v in history_stage2.history.items()
        }

    # Load best checkpointed model before independent test evaluation.
    best_model = tf.keras.models.load_model(MODEL_PATH)

    print("\n--- Evaluating on independent test split ---")
    test_loss, test_accuracy = best_model.evaluate(test_ds, verbose=1)

    y_true = np.concatenate(
        [np.argmax(labels.numpy(), axis=1) for _, labels in test_ds], axis=0
    )
    y_prob = best_model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CANONICAL_CLASSES))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CANONICAL_CLASSES))),
        target_names=CANONICAL_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    stage1_dict = {k: [float(x) for x in v] for k, v in history_stage1.history.items()}
    merged_history, fine_tune_start = merge_histories(stage1_dict, history_stage2_dict)

    plot_training_history(
        merged_history,
        output_path=TRAINING_HISTORY_PLOT_PATH,
        fine_tune_start_epoch=fine_tune_start,
    )
    plot_confusion_matrix(
        cm,
        class_names=CANONICAL_CLASSES,
        output_path=CONFUSION_MATRIX_PLOT_PATH,
    )

    if export_samples:
        manifest = export_demo_samples(TEST_DIR, SAMPLES_DIR, per_class=2)
        print(f"Exported {len(manifest)} held-out demo samples to {SAMPLES_DIR}")

    metrics_payload: dict[str, Any] = {
        "model_name": "MobileNetV2 Transfer Learning (ImageNet)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "image_size": list(IMAGE_SIZE),
        "batch_size": batch_size,
        "epochs_completed": len(merged_history.get("accuracy", [])),
        "stage1_epochs_completed": len(stage1_dict.get("accuracy", [])),
        "stage2_epochs_completed": len(history_stage2_dict.get("accuracy", [])) if history_stage2_dict else 0,
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "classes": CANONICAL_CLASSES,
        "split_counts": split_counts,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "history": merged_history,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Independent Test Accuracy: {test_accuracy * 100:.2f}% | Test Loss: {test_loss:.4f}")
    return metrics_payload


def main() -> None:
    """CLI entry point for downloading/splitting data (optional) and training MobileNetV2."""
    parser = argparse.ArgumentParser(description="Train AgriShield MobileNetV2 leaf disease classifier.")
    parser.add_argument("--download-dataset", action="store_true", help="Download PlantVillage 4-class dataset first.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap on images per class.")
    parser.add_argument("--epochs", type=int, default=12, help="Max Stage 1 epochs (frozen base).")
    parser.add_argument("--fine-tune-epochs", type=int, default=6, help="Max Stage 2 fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training and evaluation batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Stage 1 Adam learning rate.")
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5, help="Stage 2 fine-tuning Adam learning rate.")
    parser.add_argument("--no-export-samples", action="store_true", help="Skip exporting held-out test samples.")
    args = parser.parse_args()

    if args.download_dataset:
        download_plantvillage_subset(target_raw_dir=RAW_DATASET_DIR, max_per_class=args.max_per_class)
        split_dataset(source_dir=RAW_DATASET_DIR, output_dir=DATASET_DIR)
    elif not has_prepared_splits(DATASET_DIR) and RAW_DATASET_DIR.exists():
        # Auto-prepare splits if raw folders were placed manually in dataset/raw/.
        split_dataset(source_dir=RAW_DATASET_DIR, output_dir=DATASET_DIR)

    train_and_evaluate(
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fine_tune_lr=args.fine_tune_lr,
        export_samples=not args.no_export_samples,
    )


if __name__ == "__main__":
    main()
