import sys, time, json, glob
from mlx_vlm import load, generate
S=sys.argv[1]; MODEL='nativ-community/medgemma-2-26B-A4B-it-4bit'
model, processor = load(MODEL)
cases={
 'pet3d':(sorted(glob.glob(f'{S}/slices/pet/*.png')),
  "You are a nuclear medicine physician. Below is a contiguous stack of axial slices through a whole-body 18F-FDG PET "
  "(non-attenuation-corrected, 60-year-old man in a non-small-cell lung cancer trial), ordered from head (SLICE 1) to pelvis. "
  "Inverted grayscale, one global intensity scale: darker means higher uptake. Image left is patient right.",
  "\n\nBased on the slices above: describe physiologic uptake, then list any foci of abnormal uptake with the slice numbers "
  "and anatomic location (distinguish clearly from normal myocardium, brain, kidneys and bladder). Give an overall impression and limitations."),
 'card3d':(sorted(glob.glob(f'{S}/slices/card/*.png')),
  "You are a nuclear cardiologist. Below is a contiguous stack of transaxial slices from a resting Tc-99m sestamibi myocardial "
  "perfusion SPECT (GE Discovery NM 530c CZT camera), as reconstructed, not reoriented to cardiac axes. Slices run in order (SLICE 1 to the end) "
  "through the heart. Hot colour scale, one global intensity scale: brighter means higher counts.",
  "\n\nBased on the slices above: identify the left ventricle, comment on its size and shape, and assess tracer uptake in the "
  "septal, anterior, lateral, inferior walls and apex. Describe any perfusion defect (location, extent, severity), any extracardiac "
  "activity or artifacts, and give an overall impression with limitations."),
}
out={}
TOK={'pet3d':70,'card3d':70}
ONLY=sys.argv[2].split(',')
PETN=int(sys.argv[3]) if len(sys.argv)>3 else 65
for name,(imgs,intro,query) in cases.items():
    if name not in ONLY: continue
    if name=='pet3d':
        import numpy as np; imgs=[imgs[int(i)] for i in np.linspace(0,len(imgs)-1,PETN).round()]
    processor.image_processor.max_soft_tokens = TOK[name]
    content=[{"type":"text","text":intro}]
    for k,_ in enumerate(imgs,1):
        content += [{"type":"image"},{"type":"text","text":f"SLICE {k}"}]
    content.append({"type":"text","text":query})
    prompt=processor.apply_chat_template([{"role":"user","content":content}], add_generation_prompt=True, tokenize=False)
    t=time.time()
    r=generate(model, processor, prompt, image=imgs, max_tokens=1000, temperature=1.0, top_p=0.95, top_k=64, verbose=False, prefill_step_size=512, kv_bits=8)
    out[name]={'n_slices':len(imgs),'answer':getattr(r,'text',r),'seconds':round(time.time()-t,1),
               'prompt_tokens':getattr(r,'prompt_tokens',None),'peak_mem_gb':getattr(r,'peak_memory',None)}
    print(f"\n===== {name}: {len(imgs)} slices, {out[name]['seconds']}s, prompt tokens {out[name]['prompt_tokens']}, peak mem {out[name]['peak_mem_gb']} =====\n{out[name]['answer']}",flush=True)
import os
fn=f'{S}/medgemma_3d_results.json'; prev=json.load(open(fn)) if os.path.exists(fn) else {}
prev.update(out); json.dump(prev,open(fn,'w'),indent=2)
