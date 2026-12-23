import nibabel as nib, numpy as np, sys, os, csv, json
from PIL import Image
S=sys.argv[1]; D=f'{S}/petwb'
meta={r['Image ID']:r for r in csv.DictReader(open(f'{D}/meta_data.csv',encoding='utf-8-sig'))}
cases=['983827-000087','983824-000107','984005-000016','983827-000076','983827-000080']
info={}
for c in cases:
    img=nib.as_closest_canonical(nib.load(f'{D}/sub-{c}/sub-{c}_ses-01_desc-pet_suv.nii.gz'))
    v=img.get_fdata(); zooms=img.header.get_zooms()
    # RAS: axes x(R),y(A),z(S). Radiological display: patient right on image left, anterior up.
    def ax_img(a): return np.flipud(np.fliplr(a.T))[:, ::-1] if False else np.flipud(a.T)[:, ::-1]
    out=f'{D}/slices/{c}'; os.makedirs(out,exist_ok=True)
    W=8.0  # SUV window 0-8
    def save(a,path,size):
        g=np.clip(a/W,0,1); Image.fromarray((255*(1-g)).astype(np.uint8)).resize(size,Image.BICUBIC).convert('RGB').save(path)
    # coronal MIP: max over y; rows = z (superior up), cols = x with patient right on image left
    cor=v.max(1).T[::-1, ::-1]
    h=int(512*cor.shape[0]*zooms[2]/(cor.shape[1]*zooms[0])); save(cor,f'{out}/000_mip.png',(512,h))
    nz=v.shape[2]; edges=np.linspace(nz-1,0,41).round().astype(int)  # superior -> inferior
    for k in range(40):
        lo,hi=sorted((edges[k+1],edges[k])); slab=v[:,:,lo:hi+1].max(2)
        save(slab.T[::-1, ::-1], f'{out}/{k+1:03d}.png',(336,336))
    info[c]={'shape':v.shape,'zooms':[float(x) for x in zooms],'suvmax':float(v.max()),'slab_mm':float(zooms[2]*nz/40),**{k:meta[c][k] for k in ['Disease','Sex','Age']}}
    print(c,info[c])
json.dump(info,open(f'{D}/slices/info.json','w'),indent=1)
