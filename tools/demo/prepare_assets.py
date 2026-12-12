"""Build the project demo from pinned paper figures, tables and released logs.

Original ICML figures are preserved. Six weather display crops use a documented
red-outline-only retouch; other crops remain pixel-exact, lossless WebP.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import tarfile

import requests
from bs4 import BeautifulSoup
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / '.demo-work'
OUT = ROOT / 'docs/assets'
PAPER = 'https://arxiv.org/html/2605.07099v5'
SOURCE = 'https://arxiv.org/src/2605.07099v5'
NAMES = ['Sample4Geo', 'EM-CVGL', 'Game4Loc', 'CVcities', 'InfoGeo', 'MFRGN', 'MCCG', 'MMGeo', 'CAMP', 'DAC']


def download(url, path):
    if not path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def method_name(text):
    name = next(n for n in NAMES if n in text)
    return 'InfoGeo*' if name == 'InfoGeo' and ('*' in text or '∗' in text) else name


def tex_rows(tex, label, offset):
    table = next(m.group() for m in re.finditer(r'\\begin\{table\*?\}.*?\\end\{table\*?\}', tex, re.S)
                 if '\\label{' + label + '}' in m.group())
    table = re.sub(r'%[^\n]*', '', table)
    table = table[table.index('\\begin{tabular}'):]
    rows = []
    for line in table.split('\\\\'):
        cells = line.split('&')
        if len(cells) < 3 or not any(n in cells[0] for n in NAMES):
            continue
        clean = [re.sub(r'\\cellcolor\{[^}]*\}', '', c) for c in cells[offset:]]
        numbers = [float(re.search(r'\d+\.\d+', c).group()) for c in clean]
        rows.append({'name': method_name(cells[0]), 'values': list(map(list, zip(numbers[::2], numbers[1::2])))})
    return rows


def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    archive_path = download(SOURCE, WORK / 'paper-source.tar.gz')
    extracted = WORK / 'paper-source'
    if not (extracted / 'example_paper.tex').exists():
        with tarfile.open(archive_path) as archive:
            for member in archive.getmembers():
                target = (extracted / member.name).resolve()
                if not target.is_relative_to(extracted.resolve()) or member.issym() or member.islnk():
                    raise ValueError('Unsafe archive member')
            archive.extractall(extracted)
    originals = extracted / 'imgs'
    provenance = {'paper': PAPER, 'sourceArchive': SOURCE,
                  'archiveSHA256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                  'policy': 'Original ICML figures retained. Six Fog + rain display crops have red annotation strokes retouched; all other crops are pixel-exact.',
                  'figures': [], 'crops': []}
    for source, slug, number in [('test', 'motivation', 1), ('overall', 'framework', 2),
                                  ('cvvr', 'concept-reasoner', 3), ('ocl', 'object-concepts', 4),
                                  ('inference', 'inference', 9), ('dino_weather', 'weather', 12),
                                  ('retrieval', 'retrieval', 13)]:
        src = originals / (source + '.png')
        shutil.copyfile(src, OUT / (slug + '.png'))
        Image.open(src).save(OUT / (slug + '.webp'), lossless=True)
        provenance['figures'].append({'figure': number, 'file': slug + '.png', 'original': 'imgs/' + source + '.png',
                                      'sha256': hashlib.sha256(src.read_bytes()).hexdigest()})

    def crop(source, filename, rect, display_source=None):
        Image.open(OUT / display_source if display_source else originals / source).crop(rect).save(OUT / filename, lossless=True)
        record = {'file': filename, 'source': 'imgs/' + source, 'box': rect}
        if display_source: record['displaySource'] = display_source
        provenance['crops'].append(record)
        return 'assets/' + filename

    weather = []
    columns = [(94, 371), (387, 664), (714, 991), (1009, 1286), (1335, 1612), (1630, 1907)]
    rows = [(54, 330), (357, 633), (663, 939)]
    kinds = ['satellite', 'drone', 'infogeo-satellite', 'infogeo-drone', 'baseline-satellite', 'baseline-drone']
    for index, (slug, label) in enumerate([('fog-rain', 'Fog + rain'), ('fog-snow', 'Fog + snow'), ('rain-snow', 'Rain + snow')]):
        panels = {kind: crop('dino_weather.png', f'{slug}-{kind}.webp', (x0, rows[index][0], x1, rows[index][1]), 'weather-display.png' if index == 0 else None)
                  for kind, (x0, x1) in zip(kinds, columns)}
        weather.append({'id': slug, 'label': label, 'panels': panels})

    concepts = []
    for index, (slug, label, condition, y0, y1) in enumerate([
            ('campus', 'Campus buildings', 'Fog + rain', 47, 230),
            ('bridge', 'River bridges', 'Rain + snow', 237, 420),
            ('plaza', 'Curved plaza', 'Fog + snow', 426, 609)]):
        panels = {}
        for kind, x0, x1 in [('satellite', 34, 224), ('satellite-pca', 245, 435),
                             ('drone', 473, 663), ('drone-pca', 686, 876), ('affinity', 907, 1097),
                             ('weather-drone', 1249, 1439), ('weather-pca', 1460, 1650), ('weather-affinity', 1685, 1875)]:
            panels[kind] = crop('ocl.png', f'concept-{slug}-{kind}.webp', (x0, y0, x1, y1))
        concepts.append({'id': slug, 'label': label, 'condition': condition, 'panels': panels})

    retrieval = []
    xs = [(213, 474), (526, 787), (838, 1099), (1149, 1410),
          (1491, 1752), (1803, 2064), (2115, 2376), (2427, 2688)]
    descriptions = [
        'The paper attributes the recovered match at 300 m to a wider field of view and shared structural cues.',
        'The wider field of view at 300 m exposes useful structures; the published top-1 prediction becomes correct.',
        'This case remains unmatched at both heights. The paper discusses rooftop appearance and seasonal differences.',
        'This case remains unmatched at both heights. Competing regions, including playgrounds, distract the model.'
    ]
    for index, (x0, x1) in enumerate(xs):
        altitude, location = (150 if index < 4 else 300), index % 4 + 1
        panels = {kind: crop('retrieval.png', f'case-{altitude}-{location}-{kind}.webp', (x0, y0, x1, y1))
                  for kind, y0, y1 in [('query', 87, 348), ('prediction', 360, 635), ('truth', 649, 910)]}
        retrieval.append({'altitude': altitude, 'location': location, 'correct': altitude == 300 and location <= 2,
                          'description': descriptions[location-1], 'panels': panels})

    html = download(PAPER, WORK / 'paper.html').read_text(encoding='utf-8')
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup.select('annotation'): tag.decompose()
    table_rows = []
    for row in soup.find(id='S4.T1').select('tr')[2:]:
        cells = [c.get_text(' ', strip=True) for c in row.select('th,td')]
        values = [float(re.search(r'\d+\.\d+', c).group()) for c in cells[1:]]
        table_rows.append({'name': method_name(cells[0]), 'values': list(map(list, zip(values[::2], values[1::2])))})
    protocols = {'transfer': {'label': 'Cross-dataset transfer', 'table': 'Table 1', 'source': PAPER + '#S4.T1',
        'domains': ['University-1652 → SUES-200', 'University-1652 → DenseUAV', 'DenseUAV → SUES-200', 'DenseUAV → University-1652'],
        'note': 'Drone → Satellite. SUES-200 entries average over 150, 200, 250 and 300 m. Published table values are preserved.', 'rows': table_rows}}
    tex = (extracted / 'example_paper.tex').read_text(encoding='utf-8')
    for key, label, table, fragment, tex_label, domains, offset, note in [
        ('university-altitude', 'University-1652 → SUES: altitude', 'Table 9', 'A3.T9', 'tab:univ_sues',
         ['150 m', '200 m', '250 m', '300 m'], 2, 'Train on University-1652; evaluate SUES-200 at each flight altitude. Drone → Satellite.'),
        ('dense-altitude', 'DenseUAV → SUES: altitude', 'Table 10', 'A3.T10', 'tab:denseuav_sues',
         ['150 m', '200 m', '250 m', '300 m'], 2, 'Train on DenseUAV; evaluate SUES-200 at each flight altitude. Drone → Satellite.'),
        ('weather', 'Adverse weather', 'Table 3', 'S5.T3', 'tab:w', ['Fog + rain', 'Rain + snow', 'Fog + snow'], 1,
         'University-1652 → SUES-200 under adverse weather, averaged across four altitudes. See Table 11 for altitude details.')]:
        protocols[key] = {'label': label, 'table': table, 'source': PAPER + '#' + fragment, 'domains': domains,
                          'note': note, 'rows': tex_rows(tex, tex_label, offset)}
    assert [len(p['rows']) for p in protocols.values()] == [11, 11, 11, 5]
    for protocol in protocols.values():
        assert all(len(row['values']) == len(protocol['domains']) for row in protocol['rows'])

    logs = []
    for slug, label in [('dense_to_sues150', 'DenseUAV'), ('university_to_sues150', 'University-1652')]:
        path = ROOT / 'results' / slug / 'eval.log'
        content = path.read_text(encoding='utf-8')
        metric = re.search(r'Recall@1:\s*([\d.]+).*?Recall@5:\s*([\d.]+).*?Recall@10:\s*([\d.]+).*?AP:\s*([\d.]+)', content, re.S)
        if not metric:
            raise ValueError('Unrecognized evaluation log ' + slug)
        logs.append({'label': label, 'metrics': list(map(float, metric.groups())),
                     'source': f'https://github.com/HRT00/Official_InfoGeo/blob/main/results/{slug}/eval.log',
                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    data = {'paper': PAPER, 'weather': weather, 'concepts': concepts, 'retrieval': retrieval, 'protocols': protocols, 'logs': logs}
    (ROOT / 'docs/data.js').write_text('window.INFOGEO_DATA = ' + json.dumps(data, ensure_ascii=False, indent=2) + ';\n', encoding='utf-8')
    provenance['displayEdit'] = {'file': 'weather-display.png', 'original': 'weather.png',
        'sha256': hashlib.sha256((OUT / 'weather-display.png').read_bytes()).hexdigest(),
        'operation': 'Built-in imagegen red rectangle removal, composited only within 5-pixel outline bands. Occluded pixels are reconstructed, not recovered measurements.',
        'rectanglesInclusive': [[231,160,329,247],[477,102,575,190],[840,145,962,262],[1087,88,1208,204],[1460,144,1581,261],[1710,96,1831,213]],
        'outsideExpansion': 1, 'insideExpansion': 3}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    with (OUT / 'results.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['protocol', 'condition', 'method', 'recall_at_1_percent', 'average_precision_percent', 'source'])
        for protocol in protocols.values():
            for row in protocol['rows']:
                for domain, values in zip(protocol['domains'], row['values']):
                    writer.writerow([protocol['label'], domain, row['name'], *values, protocol['source']])
    print('Prepared original ICML figures, 60 exact crops, 6 red-outline-retouched crops, 147 result pairs and 2 released evaluation records.')


if __name__ == '__main__':
    main()
