"""Official EMIDEC Case*/Images and Contours NIfTI layout; native labels 0..4."""
from collections import OrderedDict
from pathlib import Path
import csv
import random
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import affine_transform
from torch.utils.data import WeightedRandomSampler
from dataset import ACDCDataset
from emidec_geometry import ROI_SIZE, discover_cases, resample_roi, restore_roi_prediction, roi_reference

CLASS_NAMES = ('Cavity', 'MYO', 'Infarction', 'NoReflow')


class EMIDECAugmentation:
    """Apply one in-plane transform to every image slice and its labels."""

    def __call__(self, sample):
        image = sample['input']
        target = sample.get('target')
        angle = np.deg2rad(np.random.uniform(-30, 30)) if np.random.random() < 0.5 else 0.0
        scale = np.random.uniform(0.85, 1.15) if np.random.random() < 0.5 else 1.0
        flips = np.where(np.random.random(2) < 0.5, -1, 1)
        size = np.asarray(image.shape[-2:])
        shift = np.random.uniform(-0.05, 0.05, size=2) * size if np.random.random() < 0.3 else np.zeros(2)
        if angle or scale != 1 or np.any(flips == -1) or np.any(shift):
            c, s = np.cos(angle), np.sin(angle)
            inverse = np.diag(flips) @ np.array([[c, s], [-s, c]]) / scale
            center = (size - 1) / 2
            offset = center - inverse @ (center + shift)
            matrix = np.eye(3)
            matrix[1:, 1:] = inverse
            volume_offset = (0, *offset)
            image = affine_transform(image, matrix, volume_offset, order=1, prefilter=False)
            if target is not None:
                if target.ndim == 3:
                    target = affine_transform(target, matrix, volume_offset, order=0, prefilter=False)
                else:
                    target = affine_transform(target, inverse, offset, order=0, prefilter=False)
                sample['target'] = target
        if np.random.random() < 0.3:
            gamma = np.random.uniform(0.8, 1.2)
            foreground = image != 0
            values = image[foreground]
            if values.size:
                low = values.min()
                span = values.max() - low
                if span > 0:
                    image = image.copy()
                    image[foreground] = ((values - low) / span) ** gamma * span + low
        sample['input'] = image
        return sample


def ensure_folds(root, path):
    path = Path(path)
    if path.is_file():
        return
    cases = discover_cases(root)
    patients = sorted(p for p, (_, mask) in cases.items() if mask is not None)
    if len(patients) < 5:
        raise ValueError('At least five labelled EMIDEC cases are required for five-fold evaluation')
    assignments = {}
    rng = random.Random(100)
    offset = 0
    for group in ('N', 'P', 'other'):
        ids = [p for p in patients if ('N' if p.startswith('Case_N') or p.endswith('N') else 'P' if p.startswith('Case_P') or p.endswith('P') else 'other') == group]
        rng.shuffle(ids)
        for i, patient in enumerate(ids):
            assignments[patient] = (i + offset) % 5
        offset = (offset + len(ids)) % 5
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['ID'] + [f'Fold_{i}' for i in range(5)])
        writer.writerows([p] + [int(assignments[p] != i) for i in range(5)] for p in patients)

class EMIDECDataset(ACDCDataset):
    num_classes = 5
    def __init__(self, path_root, listPatients, transforms=None, mode='train',
                 output_size=(224,224), normalize=True, cache_size=1, require_target=None, physical_roi=False, roi_cache=None):
        if mode not in ('train','val','test') or cache_size < 0:
            raise ValueError('Invalid mode or cache size')
        self.patients_ID = list(map(str, listPatients))
        if len(set(self.patients_ID)) != len(self.patients_ID):
            raise ValueError('Duplicate patient IDs')
        self.path_root = str(Path(path_root).expanduser().resolve())
        self.transforms, self.mode = transforms, mode
        self.physical_roi = physical_roi and roi_cache is None
        self.output_size = None if physical_roi or roi_cache is not None or output_size is None else tuple(output_size)
        self.normalize, self.cache_size = normalize, cache_size
        self.require_target = mode != 'test' if require_target is None else require_target
        self._cache, self.volumes, self.slice_index = OrderedDict(), {}, []
        cases = discover_cases(path_root)
        cached_cases = discover_cases(roi_cache) if roi_cache is not None else None
        for patient in self.patients_ID:
            if patient not in cases:
                raise FileNotFoundError(f'Missing EMIDEC case {patient}')
            image_path, mask_path = cases[patient]
            if self.require_target and mask_path is None:
                raise FileNotFoundError(f'Missing Contours for {patient}; official test cases have no public labels')
            image = sitk.ImageFileReader()
            image.SetFileName(str(image_path))
            image.ReadImageInformation()
            if image.GetDimension() != 3:
                raise ValueError(f'Expected 3D EMIDEC image: {patient}')
            record = dict(patient_id=patient, phase='LGE', frame_index=0,
                          image_path=str(image_path), mask_path=str(mask_path) if mask_path else '',
                          spacing=np.asarray(image.GetSpacing()), origin=np.asarray(image.GetOrigin()),
                          direction=np.asarray(image.GetDirection()), volume_shape=np.asarray(image.GetSize()[::-1]))
            if cached_cases is not None:
                if patient not in cached_cases:
                    raise FileNotFoundError(f'Missing EMIDEC ROI cache for {patient}')
                cached_image, cached_mask = cached_cases[patient]
                if self.require_target and cached_mask is None:
                    raise FileNotFoundError(f'Missing cached EMIDEC Contours for {patient}')
                reader = sitk.ImageFileReader()
                reader.SetFileName(str(cached_image))
                reader.ReadImageInformation()
                expected = roi_reference(image)
                for getter in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'):
                    actual = getattr(reader, getter)()
                    target = getattr(expected, getter)()
                    if len(actual) != len(target) or not np.allclose(actual, target, rtol=0, atol=1e-4):
                        raise ValueError(f'EMIDEC ROI cache geometry mismatch for {patient}')
                record.update(native_image_path=record['image_path'],
                              native_mask_path=record['mask_path'],
                              image_path=str(cached_image),
                              mask_path=str(cached_mask) if cached_mask else '')
            self.volumes[patient] = record
            self.slice_index.extend((patient,z) for z in range(image.GetSize()[2]))

    def _prepare_volume_images(self, image, mask):
        if not self.physical_roi:
            return image, mask
        return resample_roi(image, mask)

    def lesion_sampler(self):
        """Sample center slices with total group weights 1:2:3 (normal, MI, NR)."""
        groups_by_case = {}
        for patient, record in self.volumes.items():
            mask = sitk.ReadImage(record['mask_path'])
            if self.physical_roi:
                reader = sitk.ImageFileReader()
                reader.SetFileName(record['image_path'])
                reader.ReadImageInformation()
                mask = sitk.Resample(mask, roi_reference(reader), sitk.Transform(3, sitk.sitkIdentity),
                                     sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            labels = sitk.GetArrayViewFromImage(mask)
            mi = (labels == 3).any(axis=(1, 2))
            nr = (labels == 4).any(axis=(1, 2))
            groups_by_case[patient] = np.where(nr, 2, np.where(mi, 1, 0))
        groups = np.array([groups_by_case[patient][z] for patient, z in self.slice_index])
        counts = np.bincount(groups, minlength=3)
        weights = (groups + 1) / counts[groups]
        return WeightedRandomSampler(weights, num_samples=len(self), replacement=True)

    def _region_masks(self, target):
        return {name.lower(): (target == i).unsqueeze(0).float() for i,name in enumerate(CLASS_NAMES,1)}
