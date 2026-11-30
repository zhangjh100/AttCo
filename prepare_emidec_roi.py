"""Write EMIDEC 1 mm in-plane, 112x112 ROI volumes for 2.5D training."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

def prepare_dataset(source, output, *, verbose=False):
    import numpy as np
    import SimpleITK as sitk

    from emidec_geometry import discover_cases, resample_roi

    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output == source or source in output.parents:
        raise ValueError('Choose an output directory outside the source dataset')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    cases = discover_cases(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.emidec-roi-', dir=output.parent) as staging:
        prepared = Path(staging) / 'prepared'
        for patient, (image_path, mask_path) in sorted(cases.items()):
            if verbose:
                print(f'Processing {patient}: {image_path}', file=sys.stderr, flush=True)
            image = sitk.ReadImage(str(image_path))
            if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
                raise ValueError(f'Expected scalar 3D EMIDEC image: {patient}')
            if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
                raise ValueError(f'Non-finite MRI intensities: {patient}')
            mask = None
            if mask_path is not None:
                mask = sitk.ReadImage(str(mask_path))
                if (
                    image.GetSize() != mask.GetSize()
                    or not np.allclose(image.GetSpacing(), mask.GetSpacing(), rtol=1e-6, atol=0)
                    or not np.allclose(image.GetOrigin(), mask.GetOrigin(), rtol=0, atol=1e-6)
                    or not np.allclose(image.GetDirection(), mask.GetDirection(), rtol=0, atol=1e-6)
                ):
                    raise ValueError(f'Image/mask geometry mismatch: {patient}')
                if not np.isin(sitk.GetArrayViewFromImage(mask), range(5)).all():
                    raise ValueError(f'Invalid label outside 0..4: {patient}')
            image, mask = resample_roi(image, mask)
            filename = f'{patient}.nii.gz'
            images = prepared / patient / 'Images'
            images.mkdir(parents=True)
            sitk.WriteImage(image, str(images / filename), True)
            if mask is not None:
                contours = prepared / patient / 'Contours'
                contours.mkdir()
                sitk.WriteImage(mask, str(contours / filename), True)
        prepared.rename(output)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Original EMIDEC directory')
    parser.add_argument('--output', required=True, type=Path, help='New directory for ROI volumes')
    parser.add_argument('--verbose', action='store_true', help='Log each case before reading it')
    args = parser.parse_args()
    try:
        count = prepare_dataset(args.input, args.output, verbose=args.verbose)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Prepared {count} EMIDEC cases in {args.output.resolve()}')


if __name__ == '__main__':
    main()
