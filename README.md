# MedGemma 2 meets nuclear medicine: PET and SPECT on a MacBook

Can Google's **MedGemma 2** read nuclear medicine images, a modality its medical training doesn't include? This repo runs it **locally** (MLX, MacBook Pro M5 Pro, 24 GB) on public, de-identified whole-body FDG PET and myocardial perfusion SPECT. It compares 2D and 3D inputs and scores the model against radiologist reports, including a blind test against a second AI reader.

**Watch first:** [2-minute walkthrough](media/medgemma_pet_spect_explainer.mp4). The narration (Kokoro-82M) and music (MusicGen-small) were also generated locally.

> **Not for clinical use.** This is a personal research experiment with a small number of cases. MedGemma 2 is a developer model, not a medical device, and is used under Google's [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms). All outputs are unreviewed. Views are my own.

---

## Why this is a zero-shot test

Google's [MedGemma 2 model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) lists chest X-ray, CT, MRI, ultrasound, mammography, histopathology, dermatology, ophthalmology, ECG and endoscopy in its medical training. **PET, SPECT and scintigraphy aren't listed.** Its volume recipe is written for CT and MRI. Everything below measures how far general medical imaging knowledge carries into nuclear medicine.

## Setup

| | |
|---|---|
| Model | [`nativ-community/medgemma-2-26B-A4B-it-4bit`](https://huggingface.co/nativ-community/medgemma-2-26B-A4B-it-4bit) (MLX community conversion of Google's weights) |
| Runtime | `mlx-vlm` 0.8.3, MacBook Pro M5 Pro, 24 GB, macOS |
| Speed | 10 s to load, about 7–25 s per whole-body study, peak about 18 GB |
| Volumes | Google's own recipe: ordered slices labeled "SLICE 1, SLICE 2…" followed by one question |

## Data (all public)

| Data | Scanner | Reference | License |
|---|---|---|---|
| Whole-body FDG PET, ACRIN 6668 patient 222 ([TCIA](https://www.cancerimagingarchive.net/collection/acrin-nsclc-fdg-pet/)) | GE HealthCare Discovery™ LS | none in the public set | CC BY 3.0 |
| Rest Tc-99m sestamibi SPECT ([PhysioNet](https://physionet.org/content/myocardial-perfusion-spect/1.0.0/)) | GE HealthCare Discovery™ NM 530c | expert myocardial mask only | ODbL |
| Whole-body FDG PET/CT, 10 cases ([PETWB-REP](https://zenodo.org/records/18670487)) | Siemens Biograph 64 | full radiologist reports | CC BY 4.0 |

No images or patient data are stored in this repo except a few rendered figures in `media/`. `scripts/00_get_data.py` downloads everything else.

## Results

### 1. Discovery™ LS PET: 2D views vs. a 3D slice stack
- **2D** (coronal and sagittal MIP plus axial montage): it reported "a focus of abnormal FDG uptake in the left chest… suggestive of a primary lung malignancy". That focus is the normal left ventricle.
- **3D** (40 axial slices, 70 tokens each, as Google trained): **no abnormal uptake**. It named the myocardium as physiologic, and its slice numbers for the heart, kidneys and bladder were correct.

### 2. Discovery™ NM 530c SPECT: same study, three runs
34 transaxial slices, sampled at temperature 1.0:

| Run | MedGemma 2 |
|---|---|
| 1 | Severe anterior, inferior and apical defect; dilated LV |
| 2 | Anterior defect, possible LAD-territory infarct |
| 3 | Relatively normal; "ejection fraction appears preserved" (can't be judged on a static rest scan) |

A quantitative check inside the expert myocardial mask found regional uptake of 56–78 percent of maximum. The apex was preserved (75 percent) and there was no large defect.

### 3. PETWB-REP: scored against radiologist reports
The model was given PET only, with age and sex. It got no CT, no history and no cancer type, and used greedy decoding. Scoring: ✅ = 1, 🟡 = 0.5, ❌ = 0. Full details are in [`results/comparison.md`](results/comparison.md).

**Blind test (5 random cases).** Claude (Anthropic) read the same MIPs and wrote its reads ([`results/claude_blind_reads.md`](results/claude_blind_reads.md)) *before* MedGemma ran and before any report was opened.

| Report | MedGemma 2 | Claude (blind) |
|---|---|---|
| Pancreatic cancer, liver, peritoneal and bone metastases | 🟡 liver metastases, unknown primary | 🟡 liver disease, "e.g. GI primary" |
| Cervical cancer | ❌ negative | ❌ negative |
| Right lung cancer; hilar, mediastinal and left supraclavicular nodes | ✅ | ✅ |
| Hepatocellular carcinoma | ❌ negative | ❌ negative |
| Treated lung cancer, widespread bone metastases | 🟡 missed the bones | ✅ |
| **Score** | **2.0 / 5** | **2.5 / 5** |

**Patterns.** It gives confident negatives ("no evidence of malignancy") on cancers it missed. It missed widespread bone metastases in both cases that had them. Some cases are hard for any PET-only read: low-avidity HCC, pelvic disease next to the bladder, and heavy muscle uptake.

**Input matters.** On the first 5 cases, 40 low-detail slabs scored 0 of 4. Twelve higher-detail images (280 tokens each) scored 1 of 5.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export WORK=work
hf download nativ-community/medgemma-2-26B-A4B-it-4bit
python scripts/00_get_data.py
python scripts/01_load_ge_volumes.py $WORK      # GE PET + SPECT volumes
python scripts/02_ge_views_2d.py $WORK          # 2D views
python scripts/03_run_2d.py $WORK               # MedGemma on 2D views
python scripts/04_ge_slice_stacks.py $WORK      # 3D slice stacks
python scripts/05_run_3d.py $WORK pet3d,card3d 40
python scripts/06_spect_regional_uptake.py $WORK
python scripts/07_petwb_slabs_40.py $WORK && python scripts/08_run_petwb_40.py $WORK 40
python scripts/09_petwb_views_12.py $WORK && python scripts/10_run_petwb_12.py $WORK 10
python scripts/11_blind_build.py && python scripts/12_run_blind.py $WORK 10
```
The video pipeline is in `video/`. The scripts were developed interactively on one machine. Paths are set through `WORK`, so expect small adjustments.

## Limitations
- 10 PET cases with reports, from one center and one scanner vendor. A start, not a study.
- Community 4-bit MLX weights, which may behave differently from Google's BF16 weights.
- PET-only input, while the reporting physicians also had the CT, history and prior scans.
- My scoring is a simple manual rubric. The blind second reader is an AI, not a physician.

## Credits
- Google Health AI Developer Foundations for MedGemma 2
- Data: ACRIN 6668 / TCIA, PhysioNet, PETWB-REP (*Scientific Data* 2026, [doi:10.1038/s41597-026-07058-w](https://www.nature.com/articles/s41597-026-07058-w))

Code is licensed under Apache 2.0. Data and model are governed by their own licenses and terms.
