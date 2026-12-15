"""Multi-crop transfer learning training pipeline and hardware assessment for AgriShield V2."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, MobileNetV3Large
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from config import (
    DATASET_DIR,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    RANDOM_SEED,
    SAMPLES_DIR,
    TEST_DIR,
    TRAIN_DIR,
    V2_BENCHMARK_RESULTS_PATH,
    V2_CHECKPOINTS_DIR,
    V2_CLASS_LABELS_PATH,
    V2_MODELS_DIR,
    V2_MODEL_PATH,
    V2_TRAINING_HISTORY_PLOT_PATH,
    VAL_DIR,
)
from dataset_utils import export_demo_samples, get_split_counts, has_prepared_splits
from evaluate_model import evaluate_saved_model


SUPPORTED_ARCHITECTURES = ("MobileNetV2", "MobileNetV3Large", "EfficientNetB0")


def detect_hardware_environment(target_dir: Path = V2_MODELS_DIR) -> dict[str, Any]:
    """Inspect CPU, RAM, GPU, disk space, Python, and TensorFlow compatibility."""
    gpus = [gpu.name for gpu in tf.config.list_physical_devices("GPU")]
    ram_gb: float | None = None
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
        except Exception:
            ram_gb = None

    probe = target_dir if target_dir.exists() else target_dir.parent
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    disk_free_gb = round(shutil.disk_usage(probe).free / (1024 ** 3), 2)

    return {
        "cpu_cores_logical": os.cpu_count() or 1,
        "architecture": platform.machine(),
        "os": platform.platform(),
        "ram_gb": ram_gb,
        "gpus": gpus,
        "has_gpu": len(gpus) > 0,
        "disk_free_gb": disk_free_gb,
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "recommended_batch_size": 32 if len(gpus) > 0 else 32,
        "colab_recommended": len(gpus) == 0,
    }


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for NumPy and TensorFlow."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _get_preprocess_fn(architecture: str):
    arch = architecture.lower()
    if "mobilenetv3" in arch or "mobilenet_v3" in arch:
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

        return preprocess_input, "mobilenet_v3.preprocess_input ([0, 255] internal rescale)"
    if "efficientnet" in arch:
        from tensorflow.keras.applications.efficientnet import preprocess_input

        return preprocess_input, "efficientnet.preprocess_input ([0, 255] internal rescale)"

    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    return preprocess_input, "mobilenet_v2.preprocess_input ([-1, 1] scaling)"


def discover_active_classes(train_dir: Path = TRAIN_DIR) -> list[str]:
    """Return sorted list of non-empty class directories present in dataset/train/."""
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir() and any(d.iterdir()))
    if not classes:
        raise ValueError(f"No class subdirectories with images found in {train_dir}")
    return classes


def build_datasets(
    class_names: list[str],
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR,
    image_size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 32,
    architecture: str = "MobileNetV2",
    seed: int = RANDOM_SEED,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict[int, float]]:
    """Build preprocessed tf.data pipelines for train, validation, and test splits."""
    preprocess_fn, _ = _get_preprocess_fn(architecture)

    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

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

    # Gentle training-only augmentations that preserve realistic foliar lesion appearance
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomContrast(0.10, seed=seed),
            layers.RandomBrightness(0.08, value_range=(0.0, 255.0), seed=seed),
        ],
        name="leaf_augmentation",
    )

    autotune = tf.data.AUTOTUNE

    def prep_train(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        augmented = augmentation(tf.cast(images, tf.float32), training=True)
        return preprocess_fn(tf.cast(augmented, tf.float32)), labels

    def prep_eval(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return preprocess_fn(tf.cast(images, tf.float32)), labels

    # Cache uint8-quantized decoded tensors in RAM to eliminate per-epoch JPEG/disk I/O on CPU.
    train_cached = train_raw.map(
        lambda x, y: (tf.cast(tf.clip_by_value(x, 0.0, 255.0), tf.uint8), y),
        num_parallel_calls=autotune,
    ).cache()
    train_ds = train_cached.map(prep_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_raw.map(prep_eval, num_parallel_calls=autotune).cache().prefetch(autotune)
    test_ds = test_raw.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_weight_map


def build_classifier_model(
    num_classes: int,
    architecture: str = "MobileNetV2",
    image_size: tuple[int, int] = IMAGE_SIZE,
    learning_rate: float = 1e-3,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Construct transfer learning classifier with frozen ImageNet backbone."""
    input_shape = (*image_size, IMAGE_CHANNELS)
    arch = architecture.lower()
    if "mobilenetv3" in arch or "mobilenet_v3" in arch:
        base_model = MobileNetV3Large(input_shape=input_shape, include_top=False, weights="imagenet")
        model_name = "AgriShield_V2_MobileNetV3Large"
    elif "efficientnet" in arch:
        base_model = EfficientNetB0(input_shape=input_shape, include_top=False, weights="imagenet")
        model_name = "AgriShield_V2_EfficientNetB0"
    else:
        base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
        model_name = "AgriShield_V2_MobileNetV2"

    base_model.trainable = False
    inputs = layers.Input(shape=input_shape, name="leaf_image")
    features = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(features)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.30, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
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
    """Combine Stage 1 and Stage 2 training histories."""
    merged: dict[str, list[float]] = {k: list(v) for k, v in hist1.items()}
    fine_tune_start_epoch: int | None = None
    if hist2:
        fine_tune_start_epoch = len(merged.get("accuracy", []))
        for key, values in hist2.items():
            merged.setdefault(key, []).extend(list(values))
    return merged, fine_tune_start_epoch


def plot_training_history(
    history: dict[str, list[float]],
    output_path: Path = V2_TRAINING_HISTORY_PLOT_PATH,
    fine_tune_start_epoch: int | None = None,
) -> Path:
    """Save training & validation accuracy and loss plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("accuracy", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].plot(epochs, history.get("accuracy", []), label="Train Accuracy", color="#1B4332", linewidth=2)
    axes[0].plot(epochs, history.get("val_accuracy", []), label="Val Accuracy", color="#40916C", linewidth=2, linestyle="--")
    if fine_tune_start_epoch:
        axes[0].axvline(fine_tune_start_epoch + 0.5, color="#D97706", linestyle=":", label="Fine-Tuning Start")
    axes[0].set_title("AgriShield V2 Model Accuracy", fontsize=13, fontweight="bold", color="#1B4332")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    axes[1].plot(epochs, history.get("loss", []), label="Train Loss", color="#1B4332", linewidth=2)
    axes[1].plot(epochs, history.get("val_loss", []), label="Val Loss", color="#DC2626", linewidth=2, linestyle="--")
    if fine_tune_start_epoch:
        axes[1].axvline(fine_tune_start_epoch + 0.5, color="#D97706", linestyle=":", label="Fine-Tuning Start")
    axes[1].set_title("AgriShield V2 Model Loss", fontsize=13, fontweight="bold", color="#1B4332")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_class_labels(
    class_names: list[str],
    architecture: str = "MobileNetV2",
    image_size: tuple[int, int] = IMAGE_SIZE,
    output_path: Path = V2_CLASS_LABELS_PATH,
) -> Path:
    """Persist ordered class labels and preprocessing specification alongside the model."""
    _, prep_desc = _get_preprocess_fn(architecture)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "2.0",
        "architecture": architecture,
        "num_classes": len(class_names),
        "classes": class_names,
        "index_to_class": {str(i): name for i, name in enumerate(class_names)},
        "class_to_index": {name: i for i, name in enumerate(class_names)},
        "image_size": list(image_size),
        "preprocessing": prep_desc,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def train_and_evaluate(
    architecture: str = "MobileNetV2",
    epochs: int = 8,
    fine_tune_epochs: int = 4,
    batch_size: int = 32,
    image_size: tuple[int, int] = IMAGE_SIZE,
    learning_rate: float = 1e-3,
    fine_tune_lr: float = 1e-5,
    unfreeze_layers: int = 35,
    export_samples: bool = True,
    resume_from_checkpoint: bool = False,
    prior_history_json: Path | None = None,
    model_output_path: Path = V2_MODEL_PATH,
    labels_output_path: Path = V2_CLASS_LABELS_PATH,
    history_plot_path: Path = V2_TRAINING_HISTORY_PLOT_PATH,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Run two-stage transfer learning, validation selection, and unseen test evaluation."""
    class_names = discover_active_classes(TRAIN_DIR)
    if not has_prepared_splits(DATASET_DIR, classes=class_names):
        raise RuntimeError(
            "Dataset train/validation/test splits are incomplete. Run `python dataset_utils.py --clean-and-split` first."
        )

    set_reproducibility()
    V2_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    V2_CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware_environment()
    print("Hardware assessment:", json.dumps(hw, indent=2), flush=True)

    split_counts = get_split_counts(DATASET_DIR, classes=class_names)
    train_ds, val_ds, _, class_weights = build_datasets(
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        architecture=architecture,
    )

    save_class_labels(
        class_names=class_names,
        architecture=architecture,
        image_size=image_size,
        output_path=labels_output_path,
    )

    checkpoint_path = V2_CHECKPOINTS_DIR / f"{architecture.lower()}_resume.keras"
    stage1_hist_path = V2_CHECKPOINTS_DIR / f"{architecture.lower()}_stage1_history.json"
    if resume_from_checkpoint and (model_output_path.exists() or checkpoint_path.exists()):
        load_src = model_output_path if (epochs == 0 and model_output_path.exists()) else checkpoint_path
        print(f"Resuming model weights from checkpoint: {load_src}", flush=True)
        model = tf.keras.models.load_model(load_src)
        base_model = model.layers[1]
    else:
        model, base_model = build_classifier_model(
            num_classes=len(class_names),
            architecture=architecture,
            image_size=image_size,
            learning_rate=learning_rate,
        )

    stage1_dict: dict[str, list[float]] = {}
    if prior_history_json and prior_history_json.exists():
        stage1_dict = json.loads(prior_history_json.read_text(encoding="utf-8"))
    elif epochs == 0 and stage1_hist_path.exists():
        stage1_dict = json.loads(stage1_hist_path.read_text(encoding="utf-8"))

    if epochs > 0:
        stage1_callbacks = [
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
            ModelCheckpoint(filepath=str(model_output_path), monitor="val_accuracy", save_best_only=True, verbose=1),
            ModelCheckpoint(filepath=str(checkpoint_path), monitor="val_loss", save_best_only=False, verbose=0),
        ]

        print(f"\n--- Stage 1 ({architecture}): Training classification head ({epochs} epochs) ---", flush=True)
        history_stage1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=stage1_callbacks,
            verbose=1,
        )
        stage1_dict = {k: [float(x) for x in v] for k, v in history_stage1.history.items()}
        stage1_hist_path.write_text(json.dumps(stage1_dict, indent=2), encoding="utf-8")

    history_stage2_dict: dict[str, list[float]] | None = None
    if fine_tune_epochs > 0:
        print(f"\n--- Stage 2 ({architecture}): Fine-tuning top {unfreeze_layers} layers ({fine_tune_epochs} epochs) ---", flush=True)
        base_model.trainable = True
        for layer in base_model.layers[:-unfreeze_layers]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        stage2_callbacks = [
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
            ModelCheckpoint(filepath=str(model_output_path), monitor="val_accuracy", save_best_only=True, verbose=1),
            ModelCheckpoint(filepath=str(checkpoint_path), monitor="val_loss", save_best_only=False, verbose=0),
        ]

        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=stage2_callbacks,
            verbose=1,
        )
        history_stage2_dict = {k: [float(x) for x in v] for k, v in history_stage2.history.items()}

    merged_history, fine_tune_start = merge_histories(stage1_dict, history_stage2_dict)
    plot_training_history(merged_history, output_path=history_plot_path, fine_tune_start_epoch=fine_tune_start)

    best_val_acc = max(merged_history.get("val_accuracy", [0.0]))
    best_val_loss = min(merged_history.get("val_loss", [0.0]))

    if not evaluate_test:
        return {
            "architecture": architecture,
            "best_val_accuracy": float(best_val_acc),
            "best_val_loss": float(best_val_loss),
            "model_path": str(model_output_path),
            "model_size_mb": round(model_output_path.stat().st_size / (1024 * 1024), 2),
        }

    if export_samples:
        manifest = export_demo_samples(TEST_DIR, SAMPLES_DIR, per_class=1, classes=class_names)
        print(f"Exported {len(manifest)} held-out demo samples to {SAMPLES_DIR}", flush=True)

    training_info = {
        "architecture": architecture,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_size": batch_size,
        "image_size": list(image_size),
        "stage1_epochs_requested": epochs,
        "fine_tune_epochs_requested": fine_tune_epochs,
        "stage1_epochs_completed": len(stage1_dict.get("accuracy", [])),
        "stage2_epochs_completed": len(history_stage2_dict.get("accuracy", [])) if history_stage2_dict else 0,
        "learning_rate": learning_rate,
        "fine_tune_lr": fine_tune_lr,
        "unfreeze_layers": unfreeze_layers,
        "best_val_accuracy": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "hardware": hw,
    }

    metrics_payload = evaluate_saved_model(
        model_path=model_output_path,
        labels_path=labels_output_path,
        extra_history=merged_history,
        split_counts=split_counts,
        training_info=training_info,
    )
    print(
        f"\n[AgriShield V2 Final] {architecture} | Test Acc: {metrics_payload['test_accuracy'] * 100:.2f}% "
        f"| Macro F1: {metrics_payload['macro_f1'] * 100:.2f}% "
        f"| Latency: {metrics_payload['inference_latency_ms']} ms | Size: {metrics_payload['model_size_mb']} MB",
        flush=True,
    )
    return metrics_payload


def compare_architectures_on_validation(
    epochs: int = 3,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare lightweight CNN architectures strictly on validation set (never test set)."""
    candidates: list[dict[str, Any]] = []
    for arch in SUPPORTED_ARCHITECTURES:
        tmp_model = V2_CHECKPOINTS_DIR / f"cmp_{arch.lower()}.keras"
        tmp_labels = V2_CHECKPOINTS_DIR / f"cmp_{arch.lower()}_labels.json"
        tmp_plot = V2_CHECKPOINTS_DIR / f"cmp_{arch.lower()}_hist.png"
        res = train_and_evaluate(
            architecture=arch,
            epochs=epochs,
            fine_tune_epochs=0,
            batch_size=batch_size,
            export_samples=False,
            model_output_path=tmp_model,
            labels_output_path=tmp_labels,
            history_plot_path=tmp_plot,
            evaluate_test=False,
        )
        candidates.append(res)

    payload = {
        "compared_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_criterion": "validation_accuracy (unseen test set untouched)",
        "candidates": sorted(candidates, key=lambda c: c["best_val_accuracy"], reverse=True),
    }
    V2_BENCHMARK_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    V2_BENCHMARK_RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for AgriShield V2 training and hardware checks."""
    parser = argparse.ArgumentParser(description="Train AgriShield V2 multi-crop disease classifier.")
    parser.add_argument("--check-hardware", action="store_true", help="Print hardware & TF environment check and exit.")
    parser.add_argument("--architecture", choices=SUPPORTED_ARCHITECTURES, default="MobileNetV2")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze-layers", type=int, default=35)
    parser.add_argument("--resume", action="store_true", help="Resume from saved checkpoint if available.")
    parser.add_argument("--prior-history-json", type=Path, default=None, help="Optional Stage 1 history JSON when resuming with --epochs 0.")
    parser.add_argument("--compare-architectures", action="store_true", help="Compare MobileNetV2, MobileNetV3Large, and EfficientNetB0 on validation.")
    parser.add_argument("--no-export-samples", action="store_true")
    args = parser.parse_args()

    if args.check_hardware:
        print(json.dumps(detect_hardware_environment(), indent=2))
        return

    if args.compare_architectures:
        cmp_res = compare_architectures_on_validation(epochs=min(args.epochs, 4), batch_size=args.batch_size)
        print("Architecture validation comparison:", json.dumps(cmp_res, indent=2))
        return

    train_and_evaluate(
        architecture=args.architecture,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fine_tune_lr=args.fine_tune_lr,
        unfreeze_layers=args.unfreeze_layers,
        export_samples=not args.no_export_samples,
        resume_from_checkpoint=args.resume,
        prior_history_json=args.prior_history_json,
    )


if __name__ == "__main__":
    main()
