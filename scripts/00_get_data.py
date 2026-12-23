"""Download the public data used in this repo into $WORK (default ./work).

- GE HealthCare Discovery LS whole-body FDG PET (ACRIN 6668 / TCIA, CC BY 3.0), via the Saga IT sample mirror
- GE HealthCare Discovery NM 530c rest perfusion SPECT + expert myocardial mask (PhysioNet, ODbL)
- PETWB-REP reports + metadata, and the PET/CT volumes of the 10 evaluated cases (Zenodo, CC BY 4.0)

Behind a TLS-inspecting proxy, point REQUESTS_CA_BUNDLE at your organization's CA bundle.
"""
import os, io, zipfile, urllib.request
from remotezip import RemoteZip

W = os.environ.get('WORK', 'work')
def get(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path); print('downloaded', path)

# GE PET (whole body, non-attenuation-corrected recon)
z = f'{W}/data/pet/series.zip'
get('https://saga-it.com/dicom/samples/files/pt-whole-body-acrin-nsclc/series.zip', z)
zipfile.ZipFile(z).extractall(f'{W}/data/pet')

# GE SPECT + expert mask
SID = '1.2.840.4267.32.102843376980518437893525476318362476257'
PN = 'https://physionet.org/files/myocardial-perfusion-spect/1.0.0'
get(f'{PN}/DICOM/{SID}.dcm', f'{W}/data/cardiac/mps.dcm')
get(f'{PN}/NIfTI/{SID}_mask.nii.gz', f'{W}/data/cardiac/{SID}_mask.nii.gz')

# PETWB-REP
ZR = 'https://zenodo.org/api/records/18670487/files'
get(f'{ZR}/report_en.csv/content', f'{W}/petwb/report_en.csv')
get(f'{ZR}/meta_data.csv/content', f'{W}/petwb/meta_data.csv')
CHOSEN = ['983827-000087', '983824-000107', '984005-000016', '983827-000076', '983827-000080']
BLIND = ['983824-000072', '983827-000088', '983824-000063', '984005-000019', '983827-000023']
os.makedirs(f'{W}/blind', exist_ok=True); open(f'{W}/blind/ids.txt', 'w').write('\n'.join(BLIND))
with RemoteZip(f'{ZR}/derivatives.zip/content') as rz:
    for c in CHOSEN:
        for kind in ['pet_suv', 'resampled_ct']:
            n = f'sub-{c}/sub-{c}_ses-01_desc-{kind}.nii.gz'
            if not os.path.exists(f'{W}/petwb/{n}'): rz.extract(n, f'{W}/petwb')
    for c in BLIND:
        n = f'sub-{c}/sub-{c}_ses-01_desc-pet_suv.nii.gz'
        if not os.path.exists(f'{W}/blind/{n}'): rz.extract(n, f'{W}/blind')
print('done.')
