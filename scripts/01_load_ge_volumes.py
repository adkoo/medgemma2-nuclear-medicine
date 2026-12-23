import pydicom, glob, numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=sys.argv[1]
fs=sorted(glob.glob(f'{S}/data/pet/*.dcm'))
ds=[pydicom.dcmread(f) for f in fs]
ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
vol=np.stack([d.pixel_array*float(d.RescaleSlope)+float(d.RescaleIntercept) for d in ds])
print('pet', vol.shape, vol.min(), vol.max(), ds[0].ImagePositionPatient[2], ds[-1].ImagePositionPatient[2], ds[0].ImageOrientationPatient)
np.save(f'{S}/data/pet_vol.npy', vol)
c=pydicom.dcmread(f'{S}/data/cardiac/mps.dcm')
cv=c.pixel_array.astype(float)
print('card orient', c.get('DetectorInformationSequence', [{}])[0].get('ImageOrientationPatient') if c.get('DetectorInformationSequence') else None)
np.save(f'{S}/data/card_vol.npy', cv)
fig,ax=plt.subplots(1,3,figsize=(15,6))
ax[0].imshow(vol.max(1)[::-1], cmap='gray_r', aspect=4.25/3.906); ax[0].set_title('PET MIP coronal')
ax[1].imshow(vol.max(2)[::-1], cmap='gray_r', aspect=4.25/3.906); ax[1].set_title('PET MIP sagittal')
ax[2].imshow(cv.max(0), cmap='hot'); ax[2].set_title('cardiac MIP axis0')
plt.savefig(f'{S}/views/peek.png', dpi=80)
fig,ax=plt.subplots(5,10,figsize=(20,10))
for i,a in enumerate(ax.flat): a.imshow(cv[i],cmap='hot',vmax=cv.max()); a.axis('off'); a.set_title(i,fontsize=7)
plt.savefig(f'{S}/views/card_frames.png', dpi=60)
