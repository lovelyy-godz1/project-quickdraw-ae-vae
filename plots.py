
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sample_gallery(x, labels, class_names, output):
    fig, axes = plt.subplots(len(class_names), 8, figsize=(12, 8))
    for c, name in enumerate(class_names):
        ids = np.flatnonzero(labels == c)[:8]
        for ax, i in zip(axes[c], ids):
            ax.imshow(x[i, :, :, 0], cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
        axes[c, 0].set_ylabel(name, rotation=0, labelpad=35, va='center')
    fig.suptitle('Real Quick, Draw! training samples (8 per category)')
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)


def reconstruction_gallery(x, labels, class_names, reconstructed, output):
    """Two test samples per class; each row is an approach, first row is originals."""
    ids = []
    for c in range(len(class_names)):
        ids.extend(np.flatnonzero(labels == c)[:2].tolist())
    names = ['Original'] + list(reconstructed)
    fig, axes = plt.subplots(len(names), len(ids), figsize=(15, 2 * len(names)))
    for j, index in enumerate(ids):
        for i, name in enumerate(names):
            data = x if name == 'Original' else reconstructed[name]
            axes[i, j].imshow(data[index, :, :, 0], cmap='gray', vmin=0, vmax=1)
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(class_names[int(labels[index])], fontsize=8)
        axes[0 if len(names) == 1 else 0, j].set_xlabel('')
    for i, name in enumerate(names):
        axes[i, 0].set_ylabel(name, rotation=0, ha='right', va='center', labelpad=60)
    fig.suptitle('Held-out TEST images and reconstructions (same input for every model)')
    fig.subplots_adjust(left=0.17, top=0.90, hspace=0.16, wspace=0.08)
    fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)


def loss_curves(histories, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (name, h) in zip(axes.flat, histories.items()):
        ax.plot(range(1, len(h['loss']) + 1), h['loss'], label='Train')
        ax.plot(range(1, len(h['val_loss']) + 1), h['val_loss'], label='Validation')
        ax.set_title(name)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('AE: pixel squared error sum; VAE: reconstruction + beta × KL')
        ax.legend()
    fig.suptitle('Optimization objectives (do NOT compare AE and VAE loss magnitudes directly)')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def mse_comparison(rows, output):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [row['model'] for row in rows]
    mses = [row['test_mse_per_pixel'] for row in rows]
    bars = ax.bar(names, mses)
    for b, val in zip(bars, mses):
        ax.text(b.get_x() + b.get_width() / 2, val, f'{val:.5f}', ha='center', va='bottom')
    ax.set_ylabel('Mean Squared Error (per pixel; lower is better)')
    ax.set_title('TEST reconstruction: AE vs VAE, latent size 2 vs 16')
    ax.set_ylim(0, max(mses) * 1.22)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def error_histograms(errors, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (name, per_image_mse) in zip(axes.flat, errors.items()):
        ax.hist(per_image_mse, bins=35)
        ax.set_title(f'{name} · mean={np.mean(per_image_mse):.5f}')
        ax.set_xlabel('MSE per image (average across 784 pixels)')
        ax.set_ylabel('Number of TEST images')
    fig.suptitle('Reconstruction error distribution')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def latent_scatter(codes, labels, class_names, output):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    cmap = plt.get_cmap('tab10')
    for c, name in enumerate(class_names):
        points = codes[labels == c]
        ax.scatter(points[:, 0], points[:, 1], s=5, alpha=0.45,
                   color=cmap(c), label=name, rasterized=True)
    ax.set_title('2D latent space: each dot is a TEST drawing')
    ax.set_xlabel('z[0]')
    ax.set_ylabel('z[1]')
    ax.legend(markerscale=3, loc='best')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def generated_grid(images, output, title):
    n = int(np.sqrt(len(images)))
    fig, axes = plt.subplots(n, n, figsize=(7, 7))
    for ax, item in zip(axes.flat, images):
        ax.imshow(item[:, :, 0], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def interpolation_grid(images, output, title):
    fig, axes = plt.subplots(1, len(images), figsize=(15, 2))
    for j, (ax, item) in enumerate(zip(axes, images)):
        ax.imshow(item[:, :, 0], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{j/(len(images)-1):.1f}')
        ax.axis('off')
    fig.suptitle(title + ' · left to right: t=0 to 1')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
