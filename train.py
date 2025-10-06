#!/usr/bin/env python3
"""
Train models with 3-fold cross validation, hyperparameter grid search,
early stopping, checkpointing with resume support, and per-epoch CSV logs.

Usage examples in README (see repository) or run:
  python train.py --data-dir ./data --results-dir ./results --models efficientnetb0,resnet50v2,densenet121

This script expects `data/train_labels.csv` with columns: file,label and image files
under `data/train/` or `data/test/` depending on your setup.
"""

import argparse
import itertools
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import regularizers


AUTOTUNE = tf.data.AUTOTUNE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data", help="Path to data directory containing train_labels.csv and train/ images")
    p.add_argument("--results-dir", default="./results", help="Directory to store results and checkpoints")
    p.add_argument("--models", default="efficientnetv2b0,resnet50v2,vgg16,mobilenetv3small", help="Comma-separated model names to try")
    p.add_argument("--n-splits", type=int, default=3, help="Number of CV folds")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="Run a short dry-run for smoke testing")
    return p.parse_args()


def get_backbone(name, input_shape, pretrained=True):
    """Return a Keras model (feature extractor) for the requested backbone name.
    Falls back gracefully if certain models are unavailable in the environment.
    """
    name = name.lower()
    base = None
    try:
        # if name == "efficientnetb0":
        #     base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet" if pretrained else None, input_shape=input_shape, pooling="avg")
        if name == "resnet50v2":
            base = tf.keras.applications.ResNet50V2(include_top=False, weights="imagenet" if pretrained else None, input_shape=input_shape, pooling="avg")
        # elif name == "densenet121":
        #     base = tf.keras.applications.DenseNet121(include_top=False, weights="imagenet" if pretrained else None, input_shape=input_shape, pooling="avg")
        elif name == "efficientnetv2b0":
            base = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet" if pretrained else None, input_shape=input_shape, pooling="avg")
        elif name == "mobilenetv3small":
            base = tf.keras.applications.MobileNetV3Small(include_top=False, weights="imagenet" if pretrained else None, input_shape=input_shape, pooling="avg")
        elif name == "vgg16":
            base = tf.keras.applications.VGG16(include_top=False, weights="imagenet" if pretrained else None, input_shape=input_shape, pooling="avg")
        else:
            raise ValueError(f"Unknown model: {name}")
    except Exception as e:
        print(f"Warning: failed to construct pretrained {name}: {e}.")
    return base


def build_model(backbone_name, image_size, num_classes, dropout=0.3):
    input_shape = (image_size, image_size, 3)
    backbone = get_backbone(backbone_name, input_shape)
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.applications.imagenet_utils.preprocess_input(inputs, mode="tf")
    x = backbone(x)
    if dropout and dropout > 0:
        x = tf.keras.layers.Dropout(dropout)(x)
    # Add regularization 
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=regularizers.L1(0.01))(x)
    model = tf.keras.Model(inputs, outputs, name=f"{backbone_name}-{image_size}")
    return model


def make_dataset(filepaths, labels, image_size, batch_size, is_training=True):
    def _load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, [image_size, image_size])
        image = tf.cast(image, tf.float32)
        return image, label

    def _augment(image, label):
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        image = tf.image.random_brightness(image, 0.1)
        image = tf.image.random_contrast(image, 0.9, 1.1)
        return image, label

    paths = [str(p) for p in filepaths]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.shuffle(len(paths)) if is_training else ds
    ds = ds.map(lambda p, l: _load_image(p, l), num_parallel_calls=AUTOTUNE)
    if is_training:
        ds = ds.map(lambda x, y: _augment(x, y), num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(AUTOTUNE)
    return ds


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def params_to_id(params: dict):
    s = json.dumps(params, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    ensure_dir(results_dir)

    labels_csv = data_dir / "train_labels.csv"
    if not labels_csv.exists():
        print(f"Expected labels file at {labels_csv}. Exiting.")
        sys.exit(1)

    df = pd.read_csv(labels_csv)
    # Expect columns: file,label
    if 'file' not in df.columns or 'label' not in df.columns:
        raise ValueError("train_labels.csv must contain 'file' and 'label' columns")

    # Build absolute file paths (assume images are in data/train/)
    def resolve_file(f):
        for candidate in [data_dir / 'train' / f, data_dir / f, data_dir / 'test' / f]:
            if candidate.exists():
                return candidate
        return data_dir / 'train' / f  # fallback path even if missing

    df['filepath'] = df['file'].apply(resolve_file)

    X = df['filepath'].values
    y = df['label'].values.astype(int)
    num_classes = int(y.max()) + 1

    classes = np.unique(y)
    class_weights = dict(enumerate(compute_class_weight('balanced', classes=classes, y=y)))
    print('Computed class_weights:', class_weights)

    models_to_try = [m.strip() for m in args.models.split(',') if m.strip()]

    # Define a small grid to search. Expand as needed.
    param_grid = {
        'image_size': [224] if not args.dry_run else [128],
        'batch_size': [32] if not args.dry_run else [16],
        'learning_rate': [1e-4] if not args.dry_run else [1e-3],
        'dropout': [0.25] if not args.dry_run else [0.3],
        'patience': [5] if not args.dry_run else [2],
        'epochs': [20] if not args.dry_run else [3],
    }

    # Build list of parameter combinations and iterate models x grid
    param_combos = list(itertools.product(*param_grid.values()))
    total_runs = len(models_to_try) * len(param_combos)
    total_folds = args.n_splits * total_runs
    run_counter = 0
    fold_idx = 0

    # Iterate models and grid
    for model_name in models_to_try:
        for combo in param_combos:
            run_counter += 1
            params = dict(zip(param_grid.keys(), combo))
            params['model_name'] = model_name
            # print a concise progress indicator for runs
            print(f"Starting run {run_counter}/{total_runs}: model={model_name}, params_id={params_to_id(params)}")

            run_id = f"{model_name}-{params_to_id(params)}"
            run_dir = results_dir / run_id
            ensure_dir(run_dir)

            # Record params
            with open(run_dir / 'params.json', 'w') as fh:
                json.dump(params, fh, indent=2)

            # 5-fold stratified CV
            skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
            run_fold_metrics = []
            for train_idx, val_idx in skf.split(X, y):
                fold_idx += 1
                # per-fold progress indicator
                print(f"Run {run_counter}/{total_runs} — Fold {fold_idx}/{total_folds}")
                fold_dir = run_dir / f"fold_{fold_idx}"
                ensure_dir(fold_dir)

                x_train = X[train_idx]
                y_train = y[train_idx]
                x_val = X[val_idx]
                y_val = y[val_idx]

                print(f"Running {run_id} fold {fold_idx}: {len(train_idx)} train, {len(val_idx)} val")

                image_size = params['image_size']
                batch_size = params['batch_size']
                lr = params['learning_rate']
                dropout = params['dropout']
                patience = params['patience']
                epochs = params['epochs']

                model = build_model(model_name, image_size, num_classes, dropout=dropout)
                optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
                model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

                # callbacks and checkpointing
                ckpt_dir = fold_dir / 'checkpoints'
                ensure_dir(ckpt_dir)
                ckpt_path = str(ckpt_dir / 'ckpt.weights.h5')

                csv_log = fold_dir / 'training_log.csv'
                checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), save_weights_only=True, save_best_only=True, monitor='val_loss', mode='min')
                early_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)
                csv_cb = tf.keras.callbacks.CSVLogger(str(csv_log), append=True)

                # Create datasets
                ds_train = make_dataset(x_train, y_train, image_size, batch_size, is_training=True)
                ds_val = make_dataset(x_val, y_val, image_size, batch_size, is_training=False)

                # resume logic: check for latest checkpoint and existing CSV to set initial_epoch
                initial_epoch = 0
                latest = tf.train.latest_checkpoint(str(ckpt_dir))
                if latest:
                    try:
                        model.load_weights(latest)
                        print(f"Loaded weights from {latest}.")
                        if csv_log.exists():
                            df_hist = pd.read_csv(csv_log)
                            initial_epoch = len(df_hist)
                            print(f"Resuming from epoch {initial_epoch} based on {csv_log}")
                    except Exception as e:
                        print(f"Warning: failed to load weights from {latest}: {e}")

                history = model.fit(
                    ds_train,
                    validation_data=ds_val,
                    epochs=epochs,
                    initial_epoch=initial_epoch,
                    callbacks=[checkpoint_cb, early_cb, csv_cb],
                )

                # Save final model for this fold (last weights)
                model.save(str(fold_dir / 'final_model.keras'))

                # add a small summary file
                hist_df = pd.DataFrame(history.history)
                hist_df.to_csv(fold_dir / 'history_full.csv', index=False)

                # Determine best epoch (by lowest val_loss) and save best model + metrics
                try:
                    if not hist_df.empty and 'val_loss' in hist_df.columns:
                        best_idx = int(hist_df['val_loss'].idxmin())
                        best_epoch = int(initial_epoch + best_idx + 1)
                        best_val_loss = float(hist_df.loc[best_idx, 'val_loss'])
                        # support both 'val_accuracy' and older 'val_acc'
                        val_acc_col = 'val_accuracy' if 'val_accuracy' in hist_df.columns else ('val_acc' if 'val_acc' in hist_df.columns else None)
                        best_val_acc = float(hist_df.loc[best_idx, val_acc_col]) if val_acc_col else None
                        best_metrics = {
                            'best_epoch': best_epoch,
                            'val_loss': best_val_loss,
                            'val_accuracy': best_val_acc,
                        }
                    else:
                        best_metrics = {}

                    # Model should already have the best weights if EarlyStopping.restore_best_weights=True
                    best_model_path = fold_dir / 'best_model.keras'
                    model.save(str(best_model_path))

                    # Write best metrics to JSON for quick inspection
                    if best_metrics:
                        with open(fold_dir / 'best_metrics.json', 'w') as fh:
                            json.dump(best_metrics, fh, indent=2)

                    # Append fold metrics to a run-level CSV so it's easy to compare folds/runs
                    run_metrics_file = run_dir / 'run_metrics.csv'
                    row = {
                        'run_id': run_id,
                        'model': model_name,
                        'fold': fold_idx,
                        'best_epoch': best_metrics.get('best_epoch'),
                        'val_loss': best_metrics.get('val_loss'),
                        'val_accuracy': best_metrics.get('val_accuracy'),
                    }
                    row_df = pd.DataFrame([row])
                    if run_metrics_file.exists():
                        row_df.to_csv(run_metrics_file, mode='a', header=False, index=False)
                    else:
                        row_df.to_csv(run_metrics_file, index=False)
                    # keep in-memory list of fold results for run-level aggregation
                    run_fold_metrics.append({
                        'fold_idx': fold_idx,
                        'fold_dir': str(fold_dir),
                        'val_loss': row['val_loss'],
                        'val_accuracy': row['val_accuracy'],
                        'best_epoch': row['best_epoch'],
                    })
                except Exception as e:
                    print(f"Warning: failed to save best model/metrics for {run_id} fold {fold_idx}: {e}")

            print(f"Completed run {run_id}. Results in {run_dir}")
            # After all folds, choose the single best fold by val_loss and copy/save its best model into run folder
            try:
                if run_fold_metrics:
                    # choose lowest val_loss (ignore None)
                    best_entry = min(run_fold_metrics, key=lambda r: (r['val_loss'] if r['val_loss'] is not None else float('inf')))
                    best_fold_dir = Path(best_entry['fold_dir'])
                    best_model_src = best_fold_dir / 'best_model.keras'
                    if best_model_src.exists():
                        # load and re-save to run folder to ensure consistent format
                        try:
                            best_model = tf.keras.models.load_model(str(best_model_src))
                            best_model.save(str(run_dir / 'best_model.keras'))
                        except Exception:
                            # fallback: copy files/directories
                            import shutil
                            if best_model_src.is_dir():
                                dst = run_dir / 'best_model.keras'
                                if dst.exists():
                                    shutil.rmtree(dst)
                                shutil.copytree(best_model_src, dst)
                            else:
                                shutil.copy2(best_model_src, run_dir / 'best_model.keras')

                        # write a run-level best metrics file
                        run_best = {
                            'run_id': run_id,
                            'model': model_name,
                            'best_fold': int(best_entry['fold_idx']),
                            'best_epoch': best_entry['best_epoch'],
                            'val_loss': best_entry['val_loss'],
                            'val_accuracy': best_entry['val_accuracy'],
                            'best_model_path': str(run_dir / 'best_model.keras'),
                        }
                        with open(run_dir / 'best_of_run_metrics.json', 'w') as fh:
                            json.dump(run_best, fh, indent=2)
                        print(f"Saved best-of-run model from fold {best_entry['fold_idx']} to {run_dir / 'best_model.keras'}")
            except Exception as e:
                print(f"Warning: failed to compute/save best-of-run model for {run_id}: {e}")


if __name__ == '__main__':
    main()
