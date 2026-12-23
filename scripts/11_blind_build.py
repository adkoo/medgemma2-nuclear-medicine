"""Build coronal/sagittal MIPs + 10 axial slab MIPs for the 5 blind cases (labels are never read here)."""
import os, csv, json
import numpy as np, nibabel as nib
from PIL import Image
W = os.environ.get('WORK', 'work'); B = f'{W}/blind'
ids = open(f'{B}/ids.txt').read().split()
meta = {r['Image ID']: r for r in csv.DictReader(open(f'{W}/petwb/meta_data.csv', encoding='utf-8-sig'))}
def save(a, p, size):
    g = np.clip(a / 8.0, 0, 1); Image.fromarray((255 * (1 - g)).astype(np.uint8)).resize(size, Image.BICUBIC).convert('RGB').save(p)
info = {}
for c in ids:
    img = nib.as_closest_canonical(nib.load(f'{B}/sub-{c}/sub-{c}_ses-01_desc-pet_suv.nii.gz')); v = img.get_fdata(); zz = img.header.get_zooms()
    o = f'{B}/slices_b/{c}'; os.makedirs(o, exist_ok=True)
    cor = v.max(1).T[::-1, ::-1]; h = int(640 * cor.shape[0] * zz[2] / (cor.shape[1] * zz[0]))
    save(cor, f'{o}/a_cor.png', (640, h)); save(v.max(0).T[::-1, ::-1], f'{o}/b_sag.png', (640, h))
    e = np.linspace(v.shape[2] - 1, 0, 11).round().astype(int)
    for k in range(10):
        lo, hi = sorted((e[k + 1], e[k])); save(v[:, :, lo:hi + 1].max(2).T[::-1, ::-1], f'{o}/c_{k + 1:02d}.png', (640, 640))
    info[c] = {'Sex': meta[c]['Sex'], 'Age': meta[c]['Age']}
json.dump(info, open(f'{B}/info.json', 'w'))
print('built', len(ids), 'cases')
