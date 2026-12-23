import sys, time, json, glob, os
from mlx_vlm import load, generate
S=sys.argv[1]; D=f'{S}/petwb/slices'; NS=int(sys.argv[2]) if len(sys.argv)>2 else 40
info=json.load(open(f'{D}/info.json'))
model, processor = load('nativ-community/medgemma-2-26B-A4B-it-4bit')
processor.image_processor.max_soft_tokens = 280
fn=f'{S}/petwb_medgemma_b.json'; out=json.load(open(fn)) if os.path.exists(fn) else {}
for c,m in info.items():
    if c in out: continue
    sl=sorted(glob.glob(f'{D}/../slices_b/{c}/c_*.png'))
    import numpy as np; sl=[sl[int(i)] for i in np.linspace(0,len(sl)-1,NS).round()]
    sex={'M':'man','F':'woman'}[m['Sex']]
    content=[{"type":"text","text":
      f"You are a nuclear medicine physician reading an 18F-FDG whole-body PET (attenuation-corrected, SUV) for oncologic evaluation of a {m['Age']}-year-old {sex}. "
      "Image 0 is a coronal maximum-intensity projection, image 00 a sagittal MIP (anterior on image left). Then follow 10 thick axial slab MIPs ordered from skull to thigh (SLICE 1 = most superior). "
      "Display: inverted grayscale, fixed SUV window 0-8 (black = SUV 8 or more). Radiological convention: patient right is on image left, anterior is up."},
      {"type":"image"},{"type":"text","text":"IMAGE 0 (coronal MIP)"}]
    for k in range(len(sl)): content += [{"type":"image"},{"type":"text","text":f"SLICE {k+1}"}]
    content.append({"type":"text","text":"\n\nWrite a concise report. FINDINGS: list each focus of abnormal FDG uptake with anatomic location (side, organ or nodal station) and slice numbers; "
      "separate them clearly from physiologic uptake (brain, myocardium, kidneys, ureters, bladder, bowel). IMPRESSION: the most likely primary malignancy and the extent of disease (nodes, distant metastases)."})
    prompt=processor.apply_chat_template([{"role":"user","content":content}], add_generation_prompt=True, tokenize=False)
    t=time.time()
    r=generate(model, processor, prompt, image=[f'{D}/../slices_b/{c}/a_cor.png',f'{D}/../slices_b/{c}/b_sag.png']+sl, max_tokens=900, temperature=0.0, verbose=False, prefill_step_size=512, kv_bits=8)
    out[c]={'answer':r.text,'seconds':round(time.time()-t,1),'prompt_tokens':r.prompt_tokens,'peak_mem_gb':round(r.peak_memory,1),'n_slices':len(sl)}
    print(f"\n===== {c} ({m['Disease']}) {out[c]['seconds']}s peak {out[c]['peak_mem_gb']} GB =====\n{r.text}",flush=True)
    json.dump(out,open(fn,'w'),indent=2)
