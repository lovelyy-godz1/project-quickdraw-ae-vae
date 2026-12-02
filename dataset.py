"""Download a reproducible, disjoint-index subset of Google Quick, Draw! bitmaps."""
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

CLASSES = ('cat', 'fish', 'bicycle', 'mushroom', 'butterfly')
BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'
HEIGHT = WIDTH = 28


def download_class(name: str, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / (name + '.npy')
    if filename.is_file() and filename.stat().st_size > 1000:
        print(f'Cached: {filename}')
        return filename
    url = BASE_URL + urllib.parse.quote(name) + '.npy'
    tmp = filename.with_suffix('.npy.part')
    if tmp.exists():
        tmp.unlink()
    print(f'Downloading {name}: {url} (may be tens of MB)')
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, filename)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return filename


def prepare_dataset(raw_dir: Path, output_dir: Path, seed=2026,
                    train_per_class=2000, val_per_class=400, test_per_class=400):
    #Return arrays (X_train, y_train, X_val, y_val, X_test, y_test).


    if min(train_per_class, val_per_class, test_per_class) < 1:
        raise ValueError('All three per-class counts must be positive.')
    groups = {'train': ([], []), 'validation': ([], []), 'test': ([], [])}
    manifest = {
        'dataset': 'Google Quick, Draw! full/numpy_bitmap',
        'source_url': 'https://github.com/googlecreativelab/quickdraw-dataset',
        'download_base': BASE_URL,
        'notes': ('Not the full dataset. Five selected categories. '
                  'The bitmap category .npy files do NOT provide an official train/test split; '
                  'the splits below are created with a fixed random seed and disjoint indices.'),
        'seed': seed, 'image_shape': [28, 28, 1], 'pixel_scaling': 'uint8 0..255 -> float32 0..1',
        'class_names': list(CLASSES), 'per_class': {},
    }
    audit = {}
    for class_id, name in enumerate(CLASSES):
        filepath = download_class(name, raw_dir)
        all_images = np.load(filepath, mmap_mode='r', allow_pickle=False)
        if all_images.ndim != 2 or all_images.shape[1] != 784:
            raise ValueError(f'Unexpected shape for {name}: {all_images.shape}; expected N x 784')
        n = len(all_images)
        required = train_per_class + val_per_class + test_per_class
        if n < required:
            raise ValueError(f'{name}: only {n} available, require {required}')
        rng = np.random.default_rng(seed + class_id)
        selected = rng.choice(n, size=required, replace=False)
        t = selected[:train_per_class]
        v = selected[train_per_class:train_per_class + val_per_class]
        te = selected[train_per_class + val_per_class:]
        assert len(set(t.tolist()) | set(v.tolist()) | set(te.tolist())) == required
        audit[name + '_train'] = t
        audit[name + '_validation'] = v
        audit[name + '_test'] = te
        for split, ids in [('train', t), ('validation', v), ('test', te)]:
            #Normalization
            images = np.asarray(all_images[ids], dtype=np.float32).reshape(-1, 28, 28, 1) / 255.0
            groups[split][0].append(images)
            groups[split][1].append(np.full(len(ids), class_id, dtype=np.int64))
        manifest['per_class'][name] = {
            'total_available_in_original_category_file': int(n),
            'selected_for_train': len(t), 'selected_for_validation': len(v),
            'selected_for_test': len(te),
            'selected_total': required,
            'not_used_from_category_file': int(n - required),
            'source_file': filepath.name,
        }
        print(f'{name:12s} original={n:,}  selected={required:,}  '
              f'train={len(t):,} val={len(v):,} test={len(te):,}')

    prepared = []
    for split in ('train', 'validation', 'test'):
        images = np.concatenate(groups[split][0], axis=0)
        labels = np.concatenate(groups[split][1], axis=0)
        rng = np.random.default_rng(seed + {'train': 101, 'validation': 102, 'test': 103}[split])
        permutation = rng.permutation(len(images))
        images, labels = images[permutation], labels[permutation]
        manifest[split + '_count'] = len(images)
        print(f'{split:12s} X.shape={images.shape} y.shape={labels.shape}')
        assert images.min() >= 0 and images.max() <= 1
        prepared.extend([images, labels])

    manifest['selected_total'] = sum(manifest[s + '_count'] for s in ('train', 'validation', 'test'))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    np.savez_compressed(output_dir / 'selected_indices_audit.npz', **audit)
    return (*prepared, manifest)
