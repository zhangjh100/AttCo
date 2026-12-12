"""Package the current training implementation for transfer to a Linux server."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import tarfile

ROOT = Path(__file__).resolve().parents[1]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / 'attco_training_fix.tar.gz')
    args = parser.parse_args()
    names = ['main.py','main_single.py','test.py','dataset.py','comparison_data.py',
             'transforms.py','losses.py','metrics.py','utils.py','requirements.txt',
             'requirements-baselines.txt','ACDC_Training_5folds.csv','BASELINES.md','README.md',
             'utah_data.py','prepare_utah_slices.py','UTAH2018_Training_5folds.csv',
             'mnm_data.py','MnMs_Training_5folds.csv','MnMs_metadata.csv',
             'emidec_data.py','emidec_geometry.py','EMIDEC_Training_5folds.csv','model_complexity.py']
    files = [ROOT / name for name in names]
    for folder in ('models','third_party','tests'):
        files.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts
                     and (p.suffix in ('.py','.json','.yaml','.yml') or p.name.lower()=='license'))
    files.append(ROOT / 'scripts' / 'smoke_baselines.py')
    files = sorted(set(files))
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination,'w:gz') as archive:
        for p in files:
            archive.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
        content = json.dumps(manifest,indent=2).encode()
        info = tarfile.TarInfo('TRAINING_RELEASE_SHA256.json'); info.size=len(content)
        archive.addfile(info,io.BytesIO(content))
    with tarfile.open(destination,'r:gz') as archive:
        for name, expected in manifest.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==expected
    print(f'Archive: {destination}\nFiles: {len(files)}\nSize: {destination.stat().st_size} bytes')
    print('SHA256: '+hashlib.sha256(destination.read_bytes()).hexdigest())
if __name__=='__main__': main()
