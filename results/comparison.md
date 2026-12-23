# MedGemma 2 vs expert report: 5 PETWB-REP whole-body FDG PET cases

Model: nativ-community/medgemma-2-26B-A4B-it-4bit (MLX, local, MacBook Pro M5 Pro 24 GB), greedy decoding.
Input to MedGemma: PET only (no CT), SUV window 0–8, age and sex only (no history, no cancer type).
- Setup A: coronal MIP + 40 axial slab MIPs, 70 tokens per image
- Setup B: coronal MIP + sagittal MIP + 10 axial slab MIPs, 280 tokens per image
Claude column: Claude's own read of the same coronal/sagittal MIPs (plus PET/CT fusion for case 3).
**Not blind**: Claude had already seen the report summaries when it chose these cases.
Scanner: Siemens Biograph 64 (PETWB-REP is single-center and all Siemens).

| Case | Expert report (key findings) | MedGemma A (40 slabs) | MedGemma B (12 images, more detail) | Claude (not blind) |
|---|---|---|---|---|
| 983827-000087, M53, lung | Right upper lobe central mass; right hilar and mediastinal nodal metastases | ❌ "Left" hilar/mediastinal node (wrong side) | 🟡 Right paratracheal node; suspects lung primary (calls the mass a node) | ✅ Intense right upper/central chest mass at the right hilum |
| 983824-000107, M55, lymphoma | Bilateral orbital lesions; FDG-avid nodes throughout the body | ❌ Negative | ❌ One right posterior mediastinal focus only | ❌ Heavy skeletal muscle uptake hides the nodes; would not call it on MIP |
| 984005-000016, F75, liver | Left-lobe liver mass (HCC), cirrhosis, reactive mediastinal nodes | ❌ Negative | ❌ Negative | ❌ Lesion not visible above liver background; the hot focus is the heart (checked on PET/CT) |
| 983827-000076, F65, cervix | Cervical mass; left iliac nodal metastases | ❌ "Right lower-pole kidney, RCC" | ❌ Negative | 🟡 Small foci on the left pelvic sidewall (iliac nodes); central pelvic uptake next to the bladder |
| 983827-000080, F41, breast | Left breast mass; left axillary, interpectoral and supraclavicular nodes; multiple bone metastases | (ran out of memory) | 🟡 Left axillary and mediastinal disease, breast primary; missed bone metastases | ✅ Left axillary and chest foci plus multiple spine and pelvic bone foci |

Score (✅ = 1, 🟡 = 0.5): MedGemma A 0/4, MedGemma B 1.0/5, Claude 2.5/5 (not blind).

---

# Blind test: 5 new PETWB-REP cases picked at random (seed 20261207)
Claude wrote its reads ([claude_blind_reads.md](claude_blind_reads.md)) **before** MedGemma ran and before any report or diagnosis was opened.
Same input for both: coronal and sagittal PET MIPs (MedGemma also got 10 axial slabs), age and sex only. MedGemma setup B, greedy.

| Case | Expert report (key findings) | MedGemma 2 | Claude (blind) |
|---|---|---|---|
| 983824-000072, M62, **pancreas** | Pancreatic body/tail mass; diffuse liver metastases; omental/mesenteric seeding; bone metastases (L4, sacrum, iliac) | 🟡 Multiple liver lesions, "metastases from unknown primary" | 🟡 Multifocal liver malignancy, primary or metastases "e.g. from a GI primary"; called no bone disease (wrong) |
| 983827-000088, F59, **cervix** | FDG-avid cervical lesion; right adnexal cystic mass | ❌ Negative | ❌ No definite FDG-avid malignancy |
| 983824-000063, F70, **lung** | Right upper lobe cancer; right hilar, mediastinal and **left** supraclavicular nodes; bone, pericardial and subcutaneous metastases | ✅ Right lung focus, right mediastinal nodes, "lung cancer with nodal and distant metastases" (called the neck node right-sided) | ✅ Right lung primary with mediastinal and **left** supraclavicular nodes; missed bone, pericardial and subcutaneous metastases |
| 984005-000019, M43, **liver (HCC)** | Liver mass at the junction of the lobes (HCC), cirrhosis, portal nodal metastasis | ❌ Negative | ❌ No definite FDG-avid malignancy |
| 983827-000023, M69, **lung, after chemoradiation** | Treated right hilar lung cancer; nodes; **multiple bone metastases throughout the body**; abdominal wall and retroperitoneal nodules | 🟡 Right hilar/paratracheal lung cancer; **missed the bone metastases** | ✅ Lung cancer with extensive bone metastases and thoracic nodes |

**Blind score (✅ = 1, 🟡 = 0.5): MedGemma 2.0/5, Claude 2.5/5.**
- Both missed the same two cases (cervix and HCC): low-avidity or pelvic lesions next to the bladder, hard on PET alone without CT.
- MedGemma missed bone metastases in both cases where they were extensive (here and in the earlier breast case).
- Neither had the CT, the clinical history or prior scans, which the reporting physicians had.
