import sys, time, json
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
S=sys.argv[1]; V=f'{S}/views'
MODEL='nativ-community/medgemma-2-26B-A4B-it-4bit'
t=time.time(); model, processor = load(MODEL); print(f'loaded in {time.time()-t:.0f}s', flush=True)
cases = {
 'pet': ([f'{V}/pet_mip_coronal.png', f'{V}/pet_mip_sagittal.png', f'{V}/pet_axial_montage.png'],
  "You are a nuclear medicine physician. These are images from one whole-body 18F-FDG PET study "
  "(GE Discovery LS, non-attenuation-corrected reconstruction, 60-year-old male, 60 kg, enrolled in a non-small-cell lung cancer trial). "
  "Image 1: coronal maximum-intensity projection. Image 2: sagittal MIP. Image 3: selected axial slices, head to pelvis. "
  "Inverted grayscale: darker means higher uptake. "
  "Describe the physiologic uptake you see, then any foci of abnormal uptake with their likely anatomic location, "
  "and give an overall impression. Mention limitations of these images."),
 'cardiac': ([f'{V}/card_short_axis.png', f'{V}/card_hla.png', f'{V}/card_vla.png'],
  "You are a nuclear cardiologist. These are images from a resting Tc-99m myocardial perfusion SPECT study "
  "acquired on a GE CZT camera. The left ventricle was reoriented automatically from transaxial data, so orientation is approximate. "
  "Image 1: short-axis slices from base to apex. Images 2 and 3: two orthogonal long-axis views. Hot colour scale, brighter is higher counts. "
  "Assess left ventricular size and shape, and the uniformity of tracer uptake in the walls. "
  "Describe any perfusion defects (location, extent, severity) and give an overall impression with limitations."),
}
out={}
for name,(imgs,q) in cases.items():
    prompt = apply_chat_template(processor, model.config, q, num_images=len(imgs))
    t=time.time()
    r = generate(model, processor, prompt, image=imgs, max_tokens=900, temperature=1.0, top_p=0.95, top_k=64, verbose=False)
    text = getattr(r,'text',r)
    out[name]={'images':imgs,'prompt':q,'answer':text,'seconds':round(time.time()-t,1)}
    print(f'\n===== {name} ({out[name]["seconds"]}s) =====\n{text}', flush=True)
json.dump(out, open(f'{S}/medgemma_results.json','w'), indent=2)
