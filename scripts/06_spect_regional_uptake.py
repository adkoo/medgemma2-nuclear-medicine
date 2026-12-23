import nibabel as nib, numpy as np, pydicom, sys, itertools
from scipy import ndimage as ndi
S=sys.argv[1]; ID='1.2.840.4267.32.102843376980518437893525476318362476257'
m=nib.load(f'{S}/data/cardiac/{ID}_mask.nii.gz').get_fdata()>0.5
d=pydicom.dcmread(f'{S}/data/cardiac/mps.dcm').pixel_array.astype(float)
print('mask',m.shape,m.sum(),'dicom',d.shape)
best=None
for perm in itertools.permutations(range(3)):
    t=m.transpose(perm)
    if t.shape!=d.shape: continue
    for fl in itertools.product([0,1],repeat=3):
        u=t
        for ax,f in enumerate(fl):
            if f: u=np.flip(u,ax)
        sc=d[u].mean()
        if best is None or sc>best[0]: best=(sc,perm,fl,u)
sc,perm,fl,M=best; print('best alignment',perm,fl,'mean counts in mask',round(sc),'vs whole-volume mean',round(d.mean()))
# LV axis from mask (PCA), split myocardium into apex/mid/base thirds and 4 walls by angle
pts=np.argwhere(M).astype(float); w=d[M]; mu=pts.mean(0); X=pts-mu
ev,vec=np.linalg.eigh(X.T@X); ax=vec[:,-1]
# apex = end with smaller cross-section
t=X@ax
if np.ptp(X[t>np.percentile(t,80)]-np.outer(t[t>np.percentile(t,80)],ax),0).sum() > np.ptp(X[t<np.percentile(t,20)]-np.outer(t[t<np.percentile(t,20)],ax),0).sum(): ax=-ax; t=-t
u=np.cross(ax,[1,0,0]); u/=np.linalg.norm(u); v=np.cross(ax,u)
ang=np.degrees(np.arctan2(X@v,X@u))%360
mx=np.percentile(w,98)
print('voxels',len(w),' myocardial CoV %.1f%%'%(100*w.std()/w.mean()))
levels=np.digitize(t,np.percentile(t,[33,66]))  # 0=base..2=apex (after orientation)
names=['base','mid','apical']
print('Regional uptake as % of myocardial max (98th pct). Sectors are 4 x 90 deg around the LV long axis; anatomical wall names unknown.')
for L in range(3):
    row=[]
    for s in range(4):
        sel=(levels==L)&(ang>=s*90)&(ang<(s+1)*90)
        row.append(100*np.mean(w[sel])/mx if sel.any() else np.nan)
    print(f'  {names[L]:6s}', '  '.join(f'S{s+1}:{r:5.1f}%' for s,r in enumerate(row)))
sel=np.ones(len(w),bool)
# 17-segment-like lowest segment
seg=[]
for L in range(3):
  for s in range(6):
    q=(levels==L)&(ang>=s*60)&(ang<(s+1)*60)
    if q.sum()>3: seg.append(100*np.mean(w[q])/mx)
print('18 sectors (3 levels x 6): min %.0f%%, median %.0f%%, max %.0f%%'%(min(seg),np.median(seg),max(seg)))
print('LV mask volume (myocardium) %.0f mL'%(M.sum()*0.064))
cav=ndi.binary_fill_holes(M)  # crude
d0=pydicom.dcmread(f'{S}/data/cardiac/mps.dcm')
print('PatientPosition',d0.get('PatientPosition'))
for s in range(4):
    sel=(ang>=s*90)&(ang<(s+1)*90)
    c=X[sel].mean(0); print(f'S{s+1} offset from LV centre (slice, row=+posterior, col=+patient-left): {np.round(c,1)}')
print('long axis vector (slice,row,col) base->apex:',np.round(ax,2))
