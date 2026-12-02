import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import matplotlib
matplotlib.use('Agg')
import numpy as np
import tensorflow as tf
from tensorflow import keras

from dataset import CLASSES, prepare_dataset
from models import build_ae, build_vae
from plots import (error_histograms, generated_grid, interpolation_grid,
                   latent_scatter, loss_curves, mse_comparison,
                   reconstruction_gallery, sample_gallery)

SEED = 2026
TRAIN_PER_CLASS = 2000
VAL_PER_CLASS = 400
TEST_PER_CLASS = 400
EPOCHS = 15
BATCH_SIZE = 128
BETA = 1.0
LATENT_DIMS = (2, 16)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'data' / 'raw'
OUTPUT_DIR = ROOT / 'results'


def encoding(model, images, model_type):
    outputs = model.encoder.predict(images, batch_size=256, verbose=0)
    # For VAE: use deterministic z_mean for plotting/test reconstruction.
    return outputs[0] if model_type == 'VAE' else outputs


def decode(model, codes):
    return model.decoder.predict(codes, batch_size=256, verbose=0)


def save_rows_to_csv(rows, path):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='Quick, Draw! AE/VAE experiment')
    parser.add_argument('--quick', action='store_true', help='Small smoke-test: not final results')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = (200, 40, 40) if args.quick else (TRAIN_PER_CLASS, VAL_PER_CLASS, TEST_PER_CLASS)
    epochs = 2 if args.quick else EPOCHS
    print('\n=== PROJECT 4: AE and VAE on Google Quick, Draw! ===')
    print('Mode:', 'QUICK TEST (not final evidence)' if args.quick else 'FULL EXPERIMENT')
    print(f'Fixed seed: {SEED}; classes: {CLASSES}')
    print(f'Chosen subset per class: train={counts[0]}, val={counts[1]}, test={counts[2]}')
    print('Full original Quick, Draw! has 345 categories; we download 5 category files only.')


    x_train, y_train, x_val, y_val, x_test, y_test, manifest = prepare_dataset(
        RAW_DIR, OUTPUT_DIR, seed=SEED,
        train_per_class=counts[0], val_per_class=counts[1], test_per_class=counts[2]
    )
    manifest['run_mode'] = 'quick' if args.quick else 'full'
    manifest['epochs_max'] = epochs
    (OUTPUT_DIR / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    sample_gallery(x_train, y_train, CLASSES, OUTPUT_DIR / '01_dataset_samples.png')

    rows = []
    histories = {}
    models = {}
    reconstructions = {}
    errors = {}
    latent_codes = {}

    for model_type in ('AE', 'VAE'):
        for latent_dim in LATENT_DIMS:
            keras.backend.clear_session()

            keras.utils.set_random_seed(
                SEED + latent_dim
                + (0 if model_type == 'AE' else 1000)
            )

            name = f'{model_type}_z{latent_dim}'
            print(f'\n===== Training {name} =====')
            model = build_ae(latent_dim) if model_type == 'AE' else build_vae(latent_dim, beta=BETA)

            callbacks = [keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=4, restore_best_weights=True, verbose=1
            )]
            start = time.perf_counter()
            history = model.fit(
                x_train, x_train, validation_data=(x_val, x_val),
                epochs=epochs, batch_size=BATCH_SIZE, shuffle=True,
                callbacks=callbacks, verbose=2
            )
            seconds = time.perf_counter() - start
            histories[name] = {k: [float(v) for v in vs] for k, vs in history.history.items()}
            models[name] = model

            z_test = encoding(model, x_test, model_type)
            x_hat = decode(model, z_test)  # VAE uses mean, not random z

            per_image_mse = np.mean(np.square(x_test - x_hat), axis=(1, 2, 3))
            reconstructions[name] = x_hat
            errors[name] = per_image_mse
            latent_codes[name] = z_test
            row = {
                'model': name,
                'type': model_type,
                'latent_dim': latent_dim,
                'test_mse_per_pixel': float(per_image_mse.mean()),
                'test_mae_per_pixel': float(np.abs(x_test - x_hat).mean()),
                'trainable_parameters': int(sum(np.prod(v.shape) for v in model.trainable_weights)),
                'epochs_trained': len(history.history['loss']),
                'training_seconds': round(seconds, 3),
                'vae_beta': BETA if model_type == 'VAE' else 'N/A',
            }
            rows.append(row)
            print(f'{name}: TEST MSE per pixel = {row["test_mse_per_pixel"]:.6f}; '
                  f'{seconds:.1f} seconds; params={row["trainable_parameters"]:,}')
            save_rows_to_csv(rows, OUTPUT_DIR / 'metrics.csv')
            (OUTPUT_DIR / 'training_histories.json').write_text(
                json.dumps(histories, indent=2), encoding='utf-8'
            )

            if latent_dim == 2:
                latent_scatter(z_test, y_test, CLASSES,
                               OUTPUT_DIR / f'04_latent_scatter_{name}.png')

            # Visualize latent interpolation of TEST fish (class 1) -> butterfly (class 4)
            i1 = int(np.flatnonzero(y_test == 1)[0])
            i2 = int(np.flatnonzero(y_test == 4)[0])
            endpoints = encoding(model, x_test[[i1, i2]], model_type)
            interpolation = np.stack([
                (1.0 - t) * endpoints[0] + t * endpoints[1]
                for t in np.linspace(0, 1, 10)
            ], axis=0)
            pictures = decode(model, interpolation)
            interpolation_grid(pictures, OUTPUT_DIR / f'06_interpolation_{name}.png',
                               f'{name}: fish -> butterfly')

            # Random image generation
            rng = np.random.default_rng(SEED + latent_dim)
            random_codes = rng.normal(0, 1, size=(64, latent_dim)).astype(np.float32)
            generated = decode(model, random_codes)

            desc = ('VAE prior samples N(0,I)' if model_type == 'VAE'
                    else 'AE arbitrary random codes: may NOT look meaningful')

            generated_grid(
                generated,
                OUTPUT_DIR / f'05_random_samples_{name}.png',
                f'{name}: {desc}'
            )

        loss_curves(histories, OUTPUT_DIR / '02_training_curves.png')
        mse_comparison(rows, OUTPUT_DIR / '03_test_mse_comparison.png')
        error_histograms(errors, OUTPUT_DIR / '07_reconstruction_error_histograms.png')
        reconstruction_gallery(
            x_test, y_test, CLASSES, reconstructions,
            OUTPUT_DIR / '08_original_vs_reconstructed.png'
        )

        print('\n===== FINISHED =====')
        print('All output files:', OUTPUT_DIR.resolve())
        print('Measured table:', OUTPUT_DIR / 'metrics.csv')

        if args.quick:
            print('WARNING: QUICK MODE is only a smoke test. Run python main.py for final results.')

    if __name__ == '__main__':
        main()
