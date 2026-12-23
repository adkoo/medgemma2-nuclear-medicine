import numpy as np, sys
from PIL import Image
import matplotlib; matplotlib.use('Agg'); from matplotlib import cm
S=sys.argv[1]
v=np.load(f'{S}/data/pet_vol.npy')[::-1]           # superior -> inferior
vmax=np.percentile(v,99.7)
idx=np.linspace(8,v.shape[0]-3,65).round().astype(int)
for n,i in enumerate(idx,1):
    g=np.clip(v[i]/vmax,0,1); img=(255*(1-g)).astype(np.uint8)   # inverted gray, global scale
    Image.fromarray(img).resize((384,384),Image.BICUBIC).convert('RGB').save(f'{S}/slices/pet/{n:03d}.png')
c=np.load(f'{S}/data/card_vol.npy')
lvmax=np.percentile(c[14:30,25:55,15:45],99.5)
for n,i in enumerate(range(8,42),1):
    g=np.clip(c[i]/lvmax,0,1); rgb=(cm.hot(g)[...,:3]*255).astype(np.uint8)
    Image.fromarray(rgb).resize((336,336),Image.BICUBIC).save(f'{S}/slices/card/{n:03d}.png')
print(len(idx),'pet slices; 34 cardiac slices')
