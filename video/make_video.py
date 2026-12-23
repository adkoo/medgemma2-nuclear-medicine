"""Build the MedGemma explainer video: slides (PIL) + Kokoro narration + MusicGen bed + ffmpeg.
Usage: python make_video.py <medgemma_eval dir> <work dir> [voice]
"""
import json, os, subprocess, sys, textwrap
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT, WORK = sys.argv[1], sys.argv[2]
VOICE = sys.argv[3] if len(sys.argv) > 3 else 'af_heart'
os.makedirs(f'{WORK}/frames', exist_ok=True); os.makedirs(f'{WORK}/audio', exist_ok=True); os.makedirs(f'{WORK}/seg', exist_ok=True)
SB = json.load(open(f'{ROOT}/video/storyboard.json'))

W, H = 1920, 1080
PURPLE, TURQ, YELLOW, GREEN, CORAL, GRAY, WHITE, BLACK = '#6022A6', '#45B2C5', '#F8D754', '#19BB7C', '#F37F63', '#E4E4E4', '#FFFFFF', '#000000'
F = '/Library/Fonts/SourceSansPro-'
def font(w, s): return ImageFont.truetype(f'{F}{w}.ttf', s)
M = 120          # left margin
CAP_H = 150      # caption band height

def wrap(d, text, fnt, maxw):
    words, lines, cur = text.split(), [], ''
    for w_ in words:
        t = (cur + ' ' + w_).strip()
        if d.textlength(t, font=fnt) <= maxw: cur = t
        else: lines.append(cur); cur = w_
    if cur: lines.append(cur)
    return lines

def text_block(d, xy, text, fnt, fill, maxw, gap=1.25):
    x, y = xy
    for line in wrap(d, text, fnt, maxw):
        d.text((x, y), line, font=fnt, fill=fill); y += int(fnt.size * gap)
    return y

def fit_image(path, box_w, box_h):
    im = Image.open(path).convert('RGB'); r = min(box_w / im.width, box_h / im.height)
    return im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)

def headline(d, title, color=PURPLE):
    d.rectangle([0, 0, 24, H], fill=PURPLE)
    return text_block(d, (M, 90), title, font('SemiBold', 76), color, W - 2 * M) + 30

def base_slide(s):
    if s['layout'] == 'title':
        im = Image.new('RGB', (W, H), PURPLE); d = ImageDraw.Draw(im)
        y = text_block(d, (M, 300), s['title'], font('SemiBold', 104), WHITE, W - 2 * M, 1.15) + 40
        for para in s['sub'].split('\n'):
            y = text_block(d, (M, y), para, font('Regular', 40 if '\n' not in s['sub'] else 32), WHITE, W - 2 * M) + 8
        return im
    im = Image.new('RGB', (W, H), WHITE); d = ImageDraw.Draw(im)
    y = headline(d, s['title']); bottom = H - CAP_H - 40
    L = s['layout']
    if L == 'bullets':
        for i, b in enumerate(s['bullets']):
            d.rectangle([M, y + 22, M + 18, y + 40], fill=[TURQ, GREEN, YELLOW, CORAL][i % 4])
            y = text_block(d, (M + 50, y), b, font('Regular', 50), BLACK, W - 2 * M - 60) + 28
    elif L == 'two_images':
        bw = (W - 2 * M - 60) // 2
        for i, (p, c) in enumerate(zip(s['images'], s['captions'])):
            pic = fit_image(f'{ROOT}/{p}', bw, bottom - y - 90); x = M + i * (bw + 60)
            im.paste(pic, (x + (bw - pic.width) // 2, y)); d.rectangle([x, y + pic.height + 18, x + bw, y + pic.height + 22], fill=[TURQ, CORAL][i])
            text_block(d, (x, y + pic.height + 32), c, font('Regular', 36), BLACK, bw)
    elif L == 'image_note':
        pic = fit_image(f'{ROOT}/{s["image"]}', 760, bottom - y); im.paste(pic, (M, y))
        x = M + pic.width + 80; yy = y + 20
        for i, n in enumerate(s['note']):
            d.rectangle([x, yy, x + 10, yy + 110], fill=[CORAL, TURQ, GREEN][i % 3])
            yy = text_block(d, (x + 36, yy), n, font('Regular', 46), BLACK, W - x - M - 40) + 46
    elif L == 'three_cards':
        cw = (W - 2 * M - 80) // 3
        for i, (h, t) in enumerate(s['cards']):
            x = M + i * (cw + 40); col = {'CORAL': CORAL, 'YELLOW': YELLOW, 'GREEN': GREEN, 'TURQ': TURQ}[s.get('colors', ['CORAL', 'YELLOW', 'GREEN'])[i]]
            ch = s.get('card_h', 360); d.rectangle([x, y, x + cw, y + ch], fill=col)
            d.text((x + 36, y + 30), h, font=font('SemiBold', 52), fill=BLACK)
            text_block(d, (x + 36, y + 110), t, font('Regular', 44), BLACK, cw - 72)
        text_block(d, (M, y + s.get('card_h', 360) + 60), s['foot'], font('Regular', 42), BLACK, W - 2 * M)
    elif L == 'table':
        cols = [M, M + 980, M + 1380]; rh = 74
        for j, h in enumerate(s['head']): d.text((cols[j], y), h, font=font('SemiBold', 44), fill=PURPLE)
        y += rh; d.line([M, y - 12, W - M, y - 12], fill=BLACK, width=2)
        col = {'Correct': GREEN, 'Partial': YELLOW, 'Missed': CORAL}
        for r in s['rows']:
            d.text((cols[0], y), r[0], font=font('Regular', 40), fill=BLACK)
            for j in (1, 2):
                d.rectangle([cols[j], y + 4, cols[j] + 260, y + 56], fill=col[r[j]])
                d.text((cols[j] + 20, y + 6), r[j], font=font('SemiBold', 38), fill=BLACK)
            y += rh; d.line([M, y - 12, W - M, y - 12], fill=GRAY, width=2)
        d.text((cols[0], y + 6), 'Score (correct = 1, partial = 0.5)', font=font('SemiBold', 42), fill=BLACK)
        for j in (1, 2): d.text((cols[j] + 20, y + 6), s['score'][j - 1], font=font('SemiBold', 42), fill=PURPLE)
    return im

def caption(im, text, on_purple):
    im = im.copy(); d = ImageDraw.Draw(im)
    d.rectangle([0, H - CAP_H, W, H], fill=BLACK)
    lines = wrap(d, text, font('Regular', 44), W - 2 * M)
    y = H - CAP_H + (CAP_H - len(lines) * 54) // 2
    for l in lines:
        d.text(((W - d.textlength(l, font=font('Regular', 44))) / 2, y), l, font=font('Regular', 44), fill=WHITE); y += 54
    return im

# ---- narration ----
from kokoro import KPipeline
tts = KPipeline(lang_code='a'); SR = 24000; GAP = 0.35
plan = []   # (scene_id, frame_png, seconds)
voice_track = []
for s in SB:
    base = base_slide(s); base.save(f'{WORK}/frames/{s["id"]}_base.png')
    lead = 0.6 if s is SB[0] else 0.3
    voice_track.append(np.zeros(int(lead * SR), np.float32))
    for k, sent in enumerate(s['say']):
        a = np.concatenate([np.asarray(x[2], np.float32) for x in tts(sent, voice=VOICE, speed=1.0)])
        seg = np.concatenate([a, np.zeros(int(GAP * SR), np.float32)])
        if k == 0: seg = np.concatenate([np.zeros(int(lead * SR), np.float32), seg]); voice_track.pop()
        voice_track.append(seg)
        fr = f'{WORK}/frames/{s["id"]}_{k}.png'; caption(base, sent, s['layout'] == 'title').save(fr)
        plan.append((s['id'], fr, len(seg) / SR))
    tail = 1.4 if s is SB[-1] else 0.5
    voice_track.append(np.zeros(int(tail * SR), np.float32)); plan[-1] = (plan[-1][0], plan[-1][1], plan[-1][2] + tail)
voice = np.concatenate(voice_track); sf.write(f'{WORK}/audio/voice.wav', voice, SR)
total = len(voice) / SR; print(f'narration {total:.1f}s', flush=True)

# ---- music bed (MusicGen-small, generated locally) ----
mus = f'{WORK}/audio/music.wav'
if not os.path.exists(mus):
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    pr = AutoProcessor.from_pretrained('facebook/musicgen-small'); mg = MusicgenForConditionalGeneration.from_pretrained('facebook/musicgen-small')
    inp = pr(text=['calm minimal ambient electronic background, soft warm synth pads, gentle piano, slow tempo, hopeful, no drums'], padding=True, return_tensors='pt')
    with torch.no_grad(): out = mg.generate(**inp, max_new_tokens=1500, do_sample=True, guidance_scale=3.0)
    sf.write(mus, out[0, 0].cpu().numpy(), mg.config.audio_encoder.sampling_rate); print('music generated', flush=True)

# ---- video: one segment per caption frame, fades at scene boundaries ----
segs = []
for i, (sid, fr, dur) in enumerate(plan):
    first = i == 0 or plan[i - 1][0] != sid; last = i == len(plan) - 1 or plan[i + 1][0] != sid
    vf = ['format=yuv420p']
    if first: vf.insert(0, 'fade=t=in:st=0:d=0.35')
    if last: vf.insert(0, f'fade=t=out:st={max(dur - 0.35, 0):.3f}:d=0.35')
    out = f'{WORK}/seg/{i:03d}.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-i', fr, '-t', f'{dur:.3f}', '-r', '30', '-vf', ','.join(vf), '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', out], check=True)
    segs.append(out)
open(f'{WORK}/seg/list.txt', 'w').write(''.join(f"file '{p}'\n" for p in segs))
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', f'{WORK}/seg/list.txt', '-c', 'copy', f'{WORK}/video_silent.mp4'], check=True)

final = f'{ROOT}/video/medgemma_pet_spect_explainer.mp4'
af = (f'[1:a]aloop=loop=-1:size=2e9,atrim=0:{total:.2f},volume=0.12,afade=t=in:d=2,afade=t=out:st={total - 3:.2f}:d=3[m];'
      f'[2:a]aresample=44100[v];[m]aresample=44100[mm];[v][mm]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-16:TP=-1.5,aresample=48000[a]')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{WORK}/video_silent.mp4', '-i', mus, '-i', f'{WORK}/audio/voice.wav',
                '-filter_complex', af, '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', final], check=True)
print('wrote', final)
