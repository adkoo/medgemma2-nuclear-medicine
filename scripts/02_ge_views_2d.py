import numpy as np, sys
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=sys.argv[1]
# ---------- PET ----------
v=np.load(f'{S}/data/pet_vol.npy')[::-1]  # head at top (z descending -> superior first)
asp=4.25/3.90625
vmax=np.percentile(v,99.7)
def save(img,name,cmap,vmax,aspect=1,size=(5,8)):
    fig=plt.figure(figsize=size); plt.imshow(img,cmap=cmap,vmin=0,vmax=vmax,aspect=aspect,interpolation='bilinear'); plt.axis('off')
    plt.savefig(f'{S}/views/{name}.png',dpi=110,bbox_inches='tight',facecolor='white'); plt.close()
save(v.max(1),'pet_mip_coronal','gray_r',vmax,asp)
save(v.max(2),'pet_mip_sagittal','gray_r',vmax,asp)
save(v[:,64,:],'pet_coronal_mid','gray_r',vmax,asp)
# axial montage every 8 slices
idx=list(range(20,v.shape[0]-5,10))
fig,ax=plt.subplots(3,6,figsize=(14,7.5))
for a,i in zip(ax.flat,idx): a.imshow(v[i],cmap='gray_r',vmin=0,vmax=vmax); a.set_title(f'axial {i}',fontsize=8)
for a in ax.flat: a.axis('off')
plt.tight_layout(); plt.savefig(f'{S}/views/pet_axial_montage.png',dpi=100,facecolor='white'); plt.close()

# ---------- Cardiac SPECT: crop LV, reorient by PCA ----------
c=np.load(f'{S}/data/card_vol.npy')
c=ndi.gaussian_filter(c,0.8)
sub=c[12:32]  # LV-containing slices
# LV center from strong-uptake blob within central region, ignoring edges/bottom
mask=np.zeros_like(c,bool); mask[12:32,15:55,15:55]=True
thr=np.percentile(c[mask],97)
lab,n=ndi.label((c>thr)&mask); sizes=ndi.sum(1,lab,range(1,n+1)); lv=lab==(np.argmax(sizes)+1)
cz,cy,cx=ndi.center_of_mass(lv); print('LV center',cz,cy,cx)
r=14
box=c[max(0,int(cz)-r):int(cz)+r, int(cy)-r:int(cy)+r, int(cx)-r:int(cx)+r]
box=box/np.percentile(box,99.5)
# myocardium points for PCA
pts=np.argwhere(box>0.55).astype(float); w=box[box>0.55]
mu=(pts*w[:,None]).sum(0)/w.sum(); X=pts-mu
cov=(X*w[:,None]).T@X/w.sum(); ev,evec=np.linalg.eigh(cov); print('eig',ev)
long=evec[:,-1]
# orient long axis base->apex: apex is the end where the horseshoe closes (more counts near the tip region)
proj=X@long
if (w[proj>0]).sum() < (w[proj<0]).sum(): long=-long
u=np.cross(long,[1,0,0]); 
if np.linalg.norm(u)<1e-3: u=np.cross(long,[0,1,0])
u/=np.linalg.norm(u); w2=np.cross(long,u)
# resample: SA stack along long axis
N=28; g=np.arange(N)-N/2
def sample(origin,a,b,cax):
    A,B=np.meshgrid(g,g,indexing='ij')
    out=[]
    for t in g:
        P=origin[:,None,None]+cax[:,None,None]*t+a[:,None,None]*A+b[:,None,None]*B
        out.append(ndi.map_coordinates(box,P,order=1))
    return np.array(out)
sa=sample(mu,u,w2,long)          # slices along long axis
hla=np.transpose(sa,(1,0,2))      # cut perpendicular to u -> long-axis view
vla=np.transpose(sa,(2,0,1))
def montage(stack,name,title,start,stop,step):
    ids=list(range(start,stop,step)); n=len(ids); cols=min(n,6); rows=int(np.ceil(n/cols))
    fig,ax=plt.subplots(rows,cols,figsize=(2.2*cols,2.4*rows))
    for a in np.atleast_1d(ax).flat: a.axis('off')
    for a,i in zip(np.atleast_1d(ax).flat,ids): a.imshow(stack[i],cmap='hot',vmin=0,vmax=1,interpolation='bilinear')
    fig.suptitle(title); plt.tight_layout(); plt.savefig(f'{S}/views/{name}.png',dpi=100,facecolor='black' if False else 'white'); plt.close()
montage(sa,'card_short_axis','Short axis (base to apex, auto-reoriented)',4,24,2)
montage(hla,'card_hla','Long axis view A (auto-reoriented)',8,20,2)
montage(vla,'card_vla','Long axis view B (auto-reoriented)',8,20,2)
# original transaxial for reference
ta=box[:, :, :]
montage(ta,'card_transaxial','Transaxial (as acquired, cropped)',2,ta.shape[0]-2,2)
