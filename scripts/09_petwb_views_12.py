import nibabel as nib, numpy as np, sys, os, json
from PIL import Image
S=sys.argv[1]; D=f'{S}/petwb'
info=json.load(open(f'{D}/slices/info.json'))
W=8.0
def save(a,path,size):
    g=np.clip(a/W,0,1); Image.fromarray((255*(1-g)).astype(np.uint8)).resize(size,Image.BICUBIC).convert('RGB').save(path)
for c in info:
    img=nib.as_closest_canonical(nib.load(f'{D}/sub-{c}/sub-{c}_ses-01_desc-pet_suv.nii.gz')); v=img.get_fdata(); z=img.header.get_zooms()
    out=f'{D}/slices_b/{c}'; os.makedirs(out,exist_ok=True)
    cor=v.max(1).T[::-1, ::-1]; h=int(640*cor.shape[0]*z[2]/(cor.shape[1]*z[0])); save(cor,f'{out}/a_cor.png',(640,h))
    sag=v.max(0).T[::-1, ::-1]; save(sag,f'{out}/b_sag.png',(640,h))   # anterior on image left
    nz=v.shape[2]; e=np.linspace(nz-1,0,11).round().astype(int)
    for k in range(10):
        lo,hi=sorted((e[k+1],e[k])); save(v[:,:,lo:hi+1].max(2).T[::-1, ::-1], f'{out}/c_{k+1:02d}.png',(640,640))
print('done')
