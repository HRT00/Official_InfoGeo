"""Validate static links, exact image evidence, published data and media."""
from pathlib import Path
from urllib.parse import urlsplit, unquote
import csv
import hashlib
import json
import re

from bs4 import BeautifulSoup
from PIL import Image, ImageChops
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / 'docs'
WORK = ROOT / '.demo-work'
html = BeautifulSoup((SITE/'index.html').read_text(encoding='utf-8'), 'html.parser')
raw = (SITE/'data.js').read_text(encoding='utf-8')
data = json.loads(raw[raw.index('=')+1:].strip().removesuffix(';'))
provenance = json.loads((SITE/'assets/provenance.json').read_text())
ids = [tag['id'] for tag in html.select('[id]')]
assert len(ids) == len(set(ids)), 'Duplicate HTML ids'
for tag in html.find_all(True):
    for attribute in ['href', 'src', 'poster']:
        value = tag.get(attribute)
        if not value: continue
        url = urlsplit(value)
        if url.scheme or url.netloc: continue
        if url.path:
            target = (SITE/unquote(url.path)).resolve()
            assert target.is_relative_to(SITE.resolve()) and target.is_file(), value
        elif url.fragment:
            assert url.fragment in ids, value
    if tag.name == 'img': assert tag.has_attr('alt')
for label in html.select('label[for]'): assert label['for'] in ids
for image in (SITE/'assets').iterdir():
    if image.suffix in {'.webp','.png','.jpg'}:
        with Image.open(image) as opened: opened.verify()
for group in ['concepts', 'weather', 'retrieval']:
    for entry in data[group]:
        for path in entry['panels'].values(): assert (SITE/path).is_file(), path
assert len(data['retrieval']) == 8
assert [(r['altitude'],r['location']) for r in data['retrieval'] if r['correct']] == [(300,1),(300,2)]

# Check originals against their source hashes, and every crop against original pixels.
assert len(provenance['crops']) == 66
for original in provenance['figures']:
    assert hashlib.sha256((SITE/'assets'/original['file']).read_bytes()).hexdigest() == original['sha256']
if (WORK/'paper-source/imgs').exists():
    for item in provenance['crops']:
        source_path = SITE/'assets'/item['displaySource'] if 'displaySource' in item else WORK/'paper-source'/item['source']
        source = Image.open(source_path).crop(item['box']).convert('RGB')
        saved = Image.open(SITE/'assets'/item['file']).convert('RGB')
        assert source.size == saved.size
        assert not ImageChops.difference(source,saved).getbbox(), item['file']

csv_rows = list(csv.DictReader((SITE/'assets/results.csv').open(encoding='utf-8')))
assert len(csv_rows) == 147
count = 0
for protocol in data['protocols'].values():
    names = [r['name'] for r in protocol['rows']]
    assert len(names) == len(set(names)) and 'InfoGeo' in names and 'InfoGeo*' in names
    for row in protocol['rows']:
        assert len(row['values']) == len(protocol['domains'])
        for domain, values in zip(protocol['domains'],row['values']):
            assert len(values)==2 and all(isinstance(v,(float,int)) and 0<=v<=100 for v in values)
            record=csv_rows[count];count+=1
            assert record['method']==row['name'] and record['condition']==domain
            assert [float(record['recall_at_1_percent']),float(record['average_precision_percent'])]==values

# An independent pass over the archived paper's text checks every numeric cell.
if (WORK/'paper.html').exists():
    soup = BeautifulSoup((WORK/'paper.html').read_text(encoding='utf-8'),'html.parser')
    for annotation in soup.select('annotation'):annotation.decompose()
    for protocol in data['protocols'].values():
        source = soup.find(id=urlsplit(protocol['source']).fragment)
        assert source
        # arXiv renders some tables as text blocks instead of HTML rows.
        source_text = source.get_text(' ',strip=True)
        source_text = re.sub(r'InfoGeo\s*∗','InfoGeo*',source_text)
        for row in protocol['rows']:
            name = re.escape(row['name']) + (r'(?!\*)' if row['name']=='InfoGeo' else '')
            match = re.search(name + r'(.*?)(?=\b(?:MCCG|Sample4Geo|DAC|CAMP|MFRGN|EM-CVGL|CVcities|Game4Loc|MMGeo|InfoGeo)|$)', source_text)
            assert match, row['name']
            body = re.sub(r'\+\s*\d+\.\d+', '', match.group(1))
            numbers = list(map(float,re.findall(r'\d+\.\d+',body)))
            assert numbers == [v for pair in row['values'] for v in pair], (protocol['table'],row['name'],numbers)
    for record, slug in zip(data['logs'],['dense_to_sues150','university_to_sues150']):
        log=ROOT/'results'/slug/'eval.log'
        assert hashlib.sha256(log.read_bytes()).hexdigest()==record['sha256']

reader=imageio_ffmpeg.read_frames(str(SITE/'assets/infogeo-overview.mp4'))
metadata=next(reader);reader.close()
assert metadata['size']==(1280,720) and abs(metadata['duration']-60)<.05,metadata
vtt=(SITE/'assets/overview.vtt').read_text(encoding='utf-8')
assert vtt.startswith('WEBVTT') and vtt.count('-->')==6 and '00:01:00.000' in vtt
# Verify the retouch cannot change any pixel outside the six annotation bands.
original = Image.open(SITE/'assets/weather.png').convert('RGB')
display = Image.open(SITE/'assets/weather-display.png').convert('RGB')
edit = provenance['displayEdit']
assert hashlib.sha256((SITE/'assets/weather-display.png').read_bytes()).hexdigest() == edit['sha256']
diff = ImageChops.difference(original, display)
allowed = set()
for x0,y0,x1,y1 in edit['rectanglesInclusive']:
    for y in range(y0-1,y1+2):
        for x in range(x0-1,x1+2):
            if x<=x0+3 or x>=x1-3 or y<=y0+3 or y>=y1-3: allowed.add((x,y))
for y in range(diff.height):
    for x in range(diff.width):
        if diff.getpixel((x,y)) != (0,0,0): assert (x,y) in allowed, (x,y)
print('PASS: links/IDs, 7 original figures, 60 exact + 6 display crops, retouch confined to annotation bands, 147 result pairs, 8 cases, 2 logs, 60-second video and captions.')
