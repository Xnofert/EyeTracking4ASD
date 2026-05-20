import csv
import os
import numpy as np
from scipy import ndimage
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), '..', 'data', 'Saliency4ASD')
ASD_CSV_DIR = os.path.join(BASE, 'ASD')
TD_CSV_DIR  = os.path.join(BASE, 'TD')
IMG_DIR     = os.path.join(BASE, 'Images')          # {N}.png, N = 1..300
ASD_OUT_DIR = os.path.join(BASE, 'ASD_Heatmap')
TD_OUT_DIR  = os.path.join(BASE, 'TD_Heatmap')

SCREEN_W, SCREEN_H = 1024, 768
SIGMA = 25


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def split_subjects(rows):
    """Split rows into subjects using Idx==0 as the boundary."""
    subjects = []
    cur = []
    for r in rows:
        if int(r['Idx']) == 0 and cur:
            subjects.append(cur)
            cur = []
        cur.append(r)
    if cur:
        subjects.append(cur)
    return subjects


def build_saliency(subject_rows, sigma=SIGMA):
    heatmap = np.zeros((SCREEN_H, SCREEN_W), dtype=np.float64)
    for r in subject_rows:
        x, y = int(r[' x'].strip()), int(r[' y'].strip())
        dur = float(r[' duration'])
        if 0 <= x < SCREEN_W and 0 <= y < SCREEN_H:
            heatmap[y, x] += dur

    sal = ndimage.gaussian_filter(heatmap, sigma=sigma)
    if sal.max() > 0:
        sal /= sal.max()
    return sal


def process_directory(csv_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for fname in sorted(os.listdir(csv_dir)):
        if not fname.endswith('.csv'):
            continue

        # 读取CSV  *_scanpath_<N>.csv
        stem = os.path.splitext(fname)[0]               # ASD_scanpath_4
        num_str = stem.split('_')[-1]                    # 4
        img_num = int(num_str)

        # 基底图片 — named {N}.png
        img_path = os.path.join(IMG_DIR, f'{img_num}.png')
        if not os.path.exists(img_path):
            print(f'  ⚠  image not found: {img_path}, skipping')
            continue
        img_w, img_h = Image.open(img_path).size

        rows = read_csv(os.path.join(csv_dir, fname))
        subjects = split_subjects(rows)
        print(f'{fname}: {len(subjects)} subjects')

        for sub_idx, sub_rows in enumerate(subjects, 1):
            sal = build_saliency(sub_rows)
            # Resize to match stimulus image dimensions
            sal_img = Image.fromarray((sal * 255).astype(np.uint8))
            sal_img = sal_img.resize((img_w, img_h), Image.LANCZOS)

            out_name = f'{num_str}_{sub_idx}_hp.png'
            sal_img.save(os.path.join(out_dir, out_name))

    print(f'Done → {out_dir}')


def main():
    print('Processing ASD data …')
    process_directory(ASD_CSV_DIR, ASD_OUT_DIR)

    print('\nProcessing TD data …')
    process_directory(TD_CSV_DIR, TD_OUT_DIR)


if __name__ == '__main__':
    main()
