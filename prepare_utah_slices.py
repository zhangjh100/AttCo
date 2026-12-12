"""Prepare normalized, resized UTAH2018 slices for the 2D and 2.5D loaders."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import zoom

from utah_data import (SLICE_CACHE_DTYPE, SLICE_CACHE_VERSION, UTAH2018Dataset,
                       open_slice_cache, slice_cache_index_path, slice_cache_path)


def prepare_slices(dataset, directory, output_size):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cases = {}
    total = len(dataset.volumes)
    for number, (patient, record) in enumerate(dataset.volumes.items(), 1):
        path = slice_cache_path(directory, record, output_size, dataset.normalize, dataset.require_target)
        cases[patient] = {
            key: record[key].tolist() for key in ('volume_shape', 'spacing', 'origin', 'direction')
        }
        cases[patient]['file'] = path.name
        depth = int(record['volume_shape'][0])
        shape = (depth, *output_size)
        if path.exists():
            open_slice_cache(path, shape)
            print(f'[{number}/{total}] {patient}: already prepared', flush=True)
            continue

        image, mask = dataset._load_volume(patient)
        result = np.empty(shape, dtype=SLICE_CACHE_DTYPE)
        if image.shape[1:] == tuple(output_size):
            result['image'] = image
            result['mask'] = mask
        else:
            factors = tuple(new / old for new, old in zip(output_size, image.shape[1:]))
            for z in range(depth):
                result['image'][z] = zoom(image[z], factors, order=1, prefilter=False)
                result['mask'][z] = zoom(mask[z], factors, order=0, prefilter=False)

        temporary = None
        try:
            with NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
                np.save(handle, result, allow_pickle=False)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f'[{number}/{total}] {patient}: prepared', flush=True)


    index = dict(version=SLICE_CACHE_VERSION, image_size=list(output_size),
                 normalize=dataset.normalize, cases=cases)
    index_path = slice_cache_index_path(directory, output_size)
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False, mode='w', encoding='utf-8') as handle:
            temporary = Path(handle.name)
            json.dump(index, handle, indent=2)
        os.replace(temporary, index_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f'Portable cache index: {index_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path_image', required=True, help='Root containing the original UTAH2018 cases')
    parser.add_argument('--output_dir', type=Path, default=Path('utah_slice_cache'))
    parser.add_argument('--csv_path', type=Path, default=Path('UTAH2018_Training_5folds.csv'))
    parser.add_argument('--image_size', type=int, nargs=2, default=(224, 224), metavar=('H', 'W'))
    args = parser.parse_args()
    if min(args.image_size) <= 0:
        parser.error('--image_size must be positive')
    with args.csv_path.open(newline='', encoding='utf-8-sig') as handle:
        patients = [row['ID'] for row in csv.DictReader(handle)]
    if not patients:
        parser.error('--csv_path must contain at least one patient')

    dataset = UTAH2018Dataset(args.path_image, patients, output_size=None, cache_size=0)
    prepare_slices(dataset, args.output_dir, args.image_size)


if __name__ == '__main__':
    main()
