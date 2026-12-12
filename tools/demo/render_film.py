"""Render a captioned 60-second research overview using original ICML artwork."""
from pathlib import Path
import json
import os

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/assets'
WORK = ROOT / '.demo-work'
W, H, FPS = 1280, 720, 24
INK, MUTED, BLUE, GREEN, LINE = '#17243a', '#526176', '#31599a', '#548333', '#dfe5eb'
FONT_DIR = Path(os.environ.get('INFOGEO_FONT_DIR', 'C:/Windows/Fonts'))
REGULAR = os.environ.get('INFOGEO_FONT_REGULAR', str(FONT_DIR / 'arial.ttf'))
BOLD = os.environ.get('INFOGEO_FONT_BOLD', str(FONT_DIR / 'arialbd.ttf'))
FONTS, IMAGES = {}, {}


def font(size, bold=False):
    key = size, bold
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(BOLD if bold else REGULAR, size)
    return FONTS[key]


def text(draw, xy, value, size=20, color=INK, bold=False, anchor=None):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def panel(image, filename, rect):
    if filename not in IMAGES:
        IMAGES[filename] = Image.open(ASSETS / filename).convert('RGB')
    item = ImageOps.contain(IMAGES[filename], (rect[2]-rect[0], rect[3]-rect[1]), Image.Resampling.LANCZOS)
    image.paste(item, (rect[0] + (rect[2]-rect[0]-item.width)//2, rect[1]+(rect[3]-rect[1]-item.height)//2))


def base(chapter, title, subtitle, source):
    image = Image.new('RGB', (W, H), '#ffffff'); draw = ImageDraw.Draw(image)
    text(draw, (48, 26), 'InfoGeo', 24, BLUE, True)
    text(draw, (1230, 31), f'ICML 2026  /  {chapter+1:02d}', 14, MUTED, anchor='ra')
    draw.line((48, 67, 1232, 67), fill=LINE, width=1)
    text(draw, (48, 94), title, 37, INK, True)
    text(draw, (48, 148), subtitle, 18, MUTED)
    text(draw, (48, 664), source, 12, MUTED)
    return image


def main():
    WORK.mkdir(exist_ok=True)
    raw = (ROOT / 'docs/data.js').read_text(encoding='utf-8')
    data = json.loads(raw[raw.index('=')+1:].strip().removesuffix(';'))
    shots = []
    image = base(0, 'The same place. Different visual evidence.',
                 'A UAV image must be matched to its satellite location.',
                 'Original input and ground-truth panels: Figure 13, arXiv:2605.07099v5. No live retrieval.')
    panel(image, 'case-150-1-truth.webp', (85, 234, 435, 584))
    panel(image, 'case-150-1-query.webp', (845, 234, 1195, 584))
    d = ImageDraw.Draw(image)
    text(d, (260, 204), 'SATELLITE VIEW', 15, GREEN, True, 'ma')
    text(d, (1020, 204), 'UAV VIEW', 15, BLUE, True, 'ma')
    text(d, (640, 350), 'Viewpoint', 24, INK, True, 'mm')
    text(d, (640, 397), 'Occlusion', 24, INK, True, 'mm')
    text(d, (640, 444), 'Appearance', 24, INK, True, 'mm')
    text(d, (640, 598), 'Learn the concepts and relations shared across views.', 23, BLUE, True, 'ma')
    shots.append(image)
    image = base(1, 'Objects carry shared structure.',
                 'Slot-based concepts expose relationships that can persist under weather changes.',
                 'Original Figure 4. PCA colors visualize features; the affinity matrices are published image panels.')
    panel(image, 'object-concepts.png', (48, 213, 1232, 626))
    shots.append(image)
    image = base(2, 'Select concepts. Align relations. Augment features.',
                 'CACS + CSRR + OCVA form the cross-view visual concept reasoner.',
                 'Original Figure 2. InfoGeo* adds relational distillation for encoder + aggregation inference.')
    panel(image, 'framework.png', (75, 192, 1205, 638))
    shots.append(image)
    weather_shots = []
    for scene in data['weather']:
        image = base(3, 'Inspect the features under adverse weather.',
                     scene['label'] + ' · University-1652 → SUES-200',
                     'Figure 12 display copies; red outlines locally retouched. PCA colors are not confidence. Originals linked on site.')
        d = ImageDraw.Draw(image)
        for x, label, color in [(320, 'INPUT', MUTED), (660, 'CVCITIES', MUTED), (1000, 'INFOGEO', BLUE)]:
            text(d, (x, 198), label, 14, color, True, 'ma')
        for y, view in [(227, 'satellite'), (433, 'drone')]:
            text(d, (55, y+80), view.title(), 17, MUTED)
            for x, key in [(230, view), (570, 'baseline-'+view), (910, 'infogeo-'+view)]:
                panel(image, Path(scene['panels'][key]).name, (x, y, x+180, y+180))
        weather_shots.append(image)
    shots.append(weather_shots[0])
    retrieval_shots = []
    for altitude in [150, 300]:
        image = base(4, 'More context can recover a match.',
                     f'Published location 1 · {altitude} m UAV altitude · ' + ('incorrect' if altitude == 150 else 'correct') + ' top-1 result',
                     'Selected case from Figure 13. Locations 3 and 4 still fail at 300 m; this is not a dataset accuracy estimate.')
        d = ImageDraw.Draw(image)
        for x, key, label in [(85, 'query', 'UAV QUERY'), (485, 'prediction', 'TOP-1 PREDICTION'), (885, 'truth', 'GROUND TRUTH')]:
            panel(image, f'case-{altitude}-1-{key}.webp', (x, 255, x+310, 565))
            text(d, (x+155, 218), label, 14, BLUE if key=='query' else MUTED, True, 'ma')
        text(d, (640, 600), 'Broader context helps this case. Other failure modes remain.', 22, INK, True, 'ma')
        retrieval_shots.append(image)
    shots.append(retrieval_shots[0])
    image = base(5, 'Generalize beyond the training region.',
                 'Drone → Satellite · Recall@1 (%) · four cross-dataset transfers',
                 'Table 1, arXiv:2605.07099v5. SUES results average four altitudes. Best baseline is selected per transfer.')
    d = ImageDraw.Draw(image)
    for x, color, label in [(370, '#a9b7c9', 'Best baseline'), (625, BLUE, 'InfoGeo (full)'), (895, GREEN, 'InfoGeo* (distilled)')]:
        d.rectangle((x, 202, x+18, 215), fill=color); text(d, (x+28, 198), label, 15, MUTED)
    rows = data['protocols']['transfer']['rows']
    full = next(row for row in rows if row['name']=='InfoGeo')
    distilled = next(row for row in rows if row['name']=='InfoGeo*')
    stats = []
    for index, label in enumerate(data['protocols']['transfer']['domains']):
        baseline = max(row['values'][index][0] for row in rows if not row['name'].startswith('InfoGeo'))
        stats.append((baseline, full['values'][index][0], distilled['values'][index][0]))
        label = label.replace('University-1652', 'U1652').replace('SUES-200', 'SUES')
        text(d, (340, 268+index*88), label, 18, INK, anchor='ra')
    for x, label in [(380, '0'), (585, '25'), (790, '50'), (995, '75'), (1200, '100%')]:
        text(d, (x, 626), label, 12, MUTED, anchor='ma')
    shots.append(image)

    poster = Image.new('RGB', (W,H), '#f6f8fb'); d = ImageDraw.Draw(poster)
    text(d, (52, 30), 'InfoGeo', 27, BLUE, True)
    text(d, (1225, 38), 'ICML 2026', 14, MUTED, anchor='ra')
    text(d, (52, 105), 'Look beyond appearance.', 52, INK, True)
    text(d, (52, 169), 'Learn shared structure.', 52, BLUE, True)
    for x, filename, label in [(65,'case-150-1-truth.webp','SATELLITE VIEW'),(505,'concept-campus-affinity.webp','CONCEPT RELATIONS'),(945,'case-150-1-query.webp','UAV VIEW')]:
        panel(poster, filename, (x, 292, x+270, 562))
        text(d, (x+135, 590), label, 14, MUTED, True, 'ma')
    text(d, (52, 660), '60-second research overview · original paper figures · captions included', 16, MUTED)
    poster.save(ASSETS / 'film-poster.jpg', quality=94)
    writer = imageio_ffmpeg.write_frames(str(ASSETS / 'infogeo-overview.mp4'), (W,H), fps=FPS,
        codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p', quality=8, macro_block_size=16,
        output_params=['-movflags', '+faststart', '-crf', '20', '-preset', 'fast'])
    writer.send(None)
    try:
        for frame in range(60*FPS):
            t = frame/FPS; chapter = min(5, int(t//10)); local = t-chapter*10
            image = (weather_shots[min(2,int(local/3.34))] if chapter==3 else retrieval_shots[int(local>=5)] if chapter==4 else shots[chapter]).copy()
            d = ImageDraw.Draw(image)
            if chapter == 5:
                progress = 1 - (1-min(1,local/1.5))**3
                for index, values in enumerate(stats):
                    for offset, (value, color) in enumerate(zip(values, ['#a9b7c9', BLUE, GREEN])):
                        y = 250+index*88+offset*18
                        d.line((380,y+5,1200,y+5), fill=LINE, width=1)
                        d.rectangle((380,y,380+8.2*value*progress,y+10), fill=color)
                        text(d, (390+8.2*value, y-2), f'{value:.2f}', 12, INK)
            for index in range(6):
                x = 48+index*199
                d.rectangle((x, 699, x+187, 702), fill=LINE)
                amount = 1 if index<chapter else local/10 if index==chapter else 0
                if amount: d.rectangle((x,699,x+187*amount,702), fill=BLUE)
            if frame in [2*FPS,12*FPS,22*FPS,32*FPS,47*FPS,57*FPS]:
                image.save(WORK / f'film-check-{chapter}.jpg', quality=93)
            writer.send(image.tobytes())
            if frame % (10*FPS) == 0: print(f'Rendered {frame//FPS}/60 seconds', flush=True)
    finally:
        writer.close()
    captions = [
        'A UAV image and its satellite location can look very different. Viewpoint, occlusion and appearance complicate cross-view matching.',
        'InfoGeo learns object-centric visual concepts. Published PCA features and affinity matrices illustrate structure across views and weather.',
        'Cross-view adaptive concept selection, structural relational reasoning and object-centric visual augmentation enhance the descriptors. Optional relational distillation produces InfoGeo*.',
        'Compare InfoGeo and CVcities under fog-rain, fog-snow and rain-snow. Red annotation outlines are locally retouched for display. Colors are feature PCA, not confidence.',
        'At location one, the published top-one match is incorrect at 150 meters and correct at 300 meters. Other cases still fail at the higher altitude.',
        'Table one reports four cross-dataset transfers. Both the full and distilled variants are compared with the strongest baseline for each transfer.'
    ]
    def stamp(seconds): return f'00:{seconds//60:02d}:{seconds%60:02d}.000'
    (ASSETS/'overview.vtt').write_text('WEBVTT\n\n' + '\n\n'.join(f'{i+1}\n{stamp(i*10)} --> {stamp((i+1)*10)}\n{caption}' for i,caption in enumerate(captions))+'\n', encoding='utf-8')
    print('Saved 60-second InfoGeo overview, caption track and poster.', flush=True)


if __name__ == '__main__': main()
