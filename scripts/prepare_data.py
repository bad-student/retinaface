"""Unzip WIDER_train.zip and WIDER_val.zip from ../datasets/widerface/raw/.

Usage:
    python3 scripts/prepare_data.py
"""

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / 'datasets' / 'widerface'
RAW_DIR = DATA_ROOT / 'raw'
ORIG_DIR = DATA_ROOT / 'original'


def extract_split(zip_name: str, inner_dir: str, split: str):
    target_images = ORIG_DIR / split / 'images'
    if target_images.is_dir():
        print(f'[Skip] Already exists: {target_images}')
        return
    zip_path = RAW_DIR / zip_name
    if not zip_path.is_file():
        print(f'[Error] Missing {zip_path}')
        sys.exit(1)
    print(f'>>> Unzipping {zip_path} ...')
    (ORIG_DIR / split).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(ORIG_DIR)
    extracted_images = ORIG_DIR / inner_dir / 'images'
    shutil.move(str(extracted_images), str(target_images))
    inner_root = ORIG_DIR / inner_dir
    if inner_root.is_dir():
        shutil.rmtree(inner_root)


def main():
    extract_split('WIDER_train.zip', 'WIDER_train', 'train')
    extract_split('WIDER_val.zip', 'WIDER_val', 'val')

    label_txt = ORIG_DIR / 'train' / 'label.txt'
    if not label_txt.is_file():
        print(f'[WARN] Missing {label_txt}!')
        print('Download RetinaFace 5-landmark label.txt from README link and place it at:')
        print(f'  {label_txt}')
        sys.exit(1)

    print(f'>>> Dataset ready at {ORIG_DIR}')
    print(f'  train images: {ORIG_DIR / "train" / "images"}')
    print(f'  val images  : {ORIG_DIR / "val" / "images"}')
    print(f'  train label : {label_txt}')


if __name__ == '__main__':
    main()
