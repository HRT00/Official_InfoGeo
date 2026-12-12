'use strict';
const data = window.INFOGEO_DATA;
const byId = id => document.getElementById(id);
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function showImage(id, source, alt) {
  const image = byId(id);
  image.src = source;
  image.alt = alt;
}

const methodFigures = {
  framework: {file:'framework', number:2, title:'Full object-centric learning framework',
    description:'A frozen visual encoder supplies feature maps. A trainable slot encoder and decoder learn visual concepts through feature reconstruction. Cross-view concept reasoning augments the query and gallery descriptors.'},
  reasoner: {file:'concept-reasoner', number:3, title:'Cross-view visual concept reasoner',
    description:'CACS selects shared concepts with cross-view attention and an adaptive router. CSRR aligns concept relationships through spectral structure. OCVA uses channel-wise FiLM and feature fusion to form object-centric descriptors.'},
  inference: {file:'inference', number:9, title:'Full and distilled inference pipelines',
    description:'Full InfoGeo retains object-centric learning and visual augmentation during inference. With relational distillation, InfoGeo* transfers instance relationships to the vanilla descriptors and uses the visual encoder plus aggregation.'}
};
for (const button of document.querySelectorAll('[data-method]')) {
  button.addEventListener('click', () => {
    const item = methodFigures[button.dataset.method];
    for (const other of document.querySelectorAll('[data-method]')) other.setAttribute('aria-pressed', String(other === button));
    showImage('method-image', 'assets/' + item.file + '.webp', 'Original ICML Figure ' + item.number + ': ' + item.title);
    byId('method-link').href = 'assets/' + item.file + '.png';
    byId('method-caption').textContent = 'Figure ' + item.number + ' · ' + item.title + '. Click the diagram to inspect the original figure.';
    byId('method-description').textContent = item.description;
  });
}
function renderConcepts() {
  const scene = data.concepts[Number(byId('concept-scene').value)];
  const weather = byId('concept-weather').checked;
  for (const [id, key] of Object.entries({satellite:'satellite', 'satellite-pca':'satellite-pca',
    drone:weather ? 'weather-drone' : 'drone', 'drone-pca':weather ? 'weather-pca' : 'drone-pca',
    affinity:weather ? 'weather-affinity' : 'affinity'})) {
    showImage('concept-' + id, scene.panels[key], scene.label + ' · ' + key.replaceAll('-', ' ') + (weather ? ' · ' + scene.condition : ''));
  }
  byId('concept-condition').textContent = weather ? scene.condition + ' · query view' : 'Clear query view';
}
byId('concept-scene').addEventListener('change', renderConcepts);
byId('concept-weather').addEventListener('change', renderConcepts);
function renderWeather() {
  const scene = data.weather[Number(byId('weather-scene').value)];
  for (const key of ['satellite', 'drone']) showImage('weather-' + key, scene.panels[key], scene.label + ' · original ' + key + ' image');
  for (const key of ['baseline-satellite', 'baseline-drone', 'infogeo-satellite', 'infogeo-drone']) {
    showImage(key, scene.panels[key], scene.label + ' · ' + key.replace('baseline', 'CVcities').replace('infogeo', 'InfoGeo').replace('-', ' ') + ' feature PCA');
  }
}
byId('weather-scene').addEventListener('change', renderWeather);
function revealWeather() {
  const value = byId('weather-reveal').value;
  byId('reveal-value').textContent = value + '%';
  for (const panel of document.querySelectorAll('.comparison')) panel.style.setProperty('--split', value + '%');
}
byId('weather-reveal').addEventListener('input', revealWeather);
for (const panel of document.querySelectorAll('.comparison')) {
  panel.style.touchAction = 'pan-y';
  panel.addEventListener('dragstart', event => event.preventDefault());
  const update = event => {
    const rect = panel.getBoundingClientRect();
    byId('weather-reveal').value = Math.round(Math.max(0, Math.min(100, (event.clientX - rect.left) / rect.width * 100)));
    revealWeather();
  };
  panel.addEventListener('pointerdown', event => { if (event.button !== 0) return; panel.setPointerCapture(event.pointerId); update(event); });
  panel.addEventListener('pointermove', event => { if (panel.hasPointerCapture(event.pointerId)) update(event); });
  panel.addEventListener('pointerup', event => { if (panel.hasPointerCapture(event.pointerId)) panel.releasePointerCapture(event.pointerId); });
}

let altitude = 150;
function renderRetrieval() {
  const location = Number(byId('retrieval-location').value);
  const item = data.retrieval.find(row => row.altitude === altitude && row.location === location);
  for (const key of ['query', 'prediction', 'truth']) showImage('retrieval-' + key, item.panels[key],
    'Location ' + location + ' · ' + altitude + ' m · ' + (key === 'prediction' ? (item.correct ? 'correct' : 'incorrect') + ' top-1 prediction' : key === 'truth' ? 'ground-truth satellite' : 'UAV query'));
  const status = byId('retrieval-status');
  status.textContent = item.correct ? 'Correct match' : 'Incorrect match';
  status.className = 'status-badge ' + (item.correct ? 'correct' : 'incorrect');
  byId('retrieval-description').textContent = item.description;
}
byId('retrieval-location').addEventListener('change', renderRetrieval);
for (const button of document.querySelectorAll('[data-altitude]')) button.addEventListener('click', () => {
  altitude = Number(button.dataset.altitude);
  for (const other of document.querySelectorAll('[data-altitude]')) other.setAttribute('aria-pressed', String(other === button));
  renderRetrieval();
});

const rowClass = name => name === 'InfoGeo*' ? 'distilled' : name === 'InfoGeo' ? 'ours' : '';
function renderResults(resetDomains = false) {
  const protocol = data.protocols[byId('result-protocol').value];
  if (resetDomains) {
    byId('result-domain').replaceChildren(...protocol.domains.map((name, index) => new Option(name, String(index))));
  }
  const domain = Number(byId('result-domain').value);
  const metric = Number(byId('result-metric').value);
  const metricName = metric === 0 ? 'Recall@1' : 'Average precision';
  const rows = [...protocol.rows].sort((a,b) => b.values[domain][metric] - a.values[domain][metric]);
  const bestBaseline = rows.find(row => !row.name.startsWith('InfoGeo'));
  const baselineValue = bestBaseline.values[domain][metric];
  const summary = byId('result-summary'); summary.replaceChildren();
  for (const row of [bestBaseline, protocol.rows.find(r=>r.name === 'InfoGeo'), protocol.rows.find(r=>r.name === 'InfoGeo*')]) {
    const value = row.values[domain][metric];
    const card = element('div', 'result-stat ' + rowClass(row.name));
    const ours = row.name.startsWith('InfoGeo');
    card.append(element('span', '', ours ? row.name + (row.name.endsWith('*') ? ' · distilled' : ' · full') : 'Best baseline · ' + row.name), element('strong', '', value.toFixed(2) + '%'));
    const delta = value - baselineValue;
    card.append(element('small', '', ours ? (delta >= 0 ? '+' : '−') + Math.abs(delta).toFixed(2) + ' pp vs. best baseline' : metricName + ' · reported in paper'));
    summary.append(card);
  }
  const chart = byId('result-chart'); chart.replaceChildren();
  for (const row of rows) {
    const item = element('div', 'chart-row ' + rowClass(row.name));
    const track = element('div', 'bar-track');
    const fill = element('div', 'bar-fill'); fill.style.width = row.values[domain][metric] + '%'; track.append(fill);
    item.append(element('span', '', row.name), track, element('strong', '', row.values[domain][metric].toFixed(2)));
    chart.append(item);
  }
  chart.setAttribute('aria-label', protocol.label + ', ' + protocol.domains[domain] + ', ' + metricName + ' percent. ' + rows.map(r=>r.name + ': ' + r.values[domain][metric].toFixed(2)).join('; '));
  byId('chart-title').textContent = protocol.domains[domain];
  byId('chart-unit').textContent = metricName + ' (%) · higher is better';
  byId('result-note').textContent = protocol.note;
  byId('result-source').href = protocol.source;
  byId('result-source').textContent = 'Paper · ' + protocol.table + ' ↗';
  byId('result-table-caption').textContent = protocol.label + ' · ' + protocol.domains[domain] + ' · ' + protocol.table;
  byId('result-table').replaceChildren(...rows.map(row => {
    const tr = element('tr', rowClass(row.name));
    const th = element('th', '', row.name); th.scope = 'row';
    tr.append(th, ...row.values[domain].map(value => element('td', '', value.toFixed(2))));
    return tr;
  }));
}
byId('result-protocol').addEventListener('change', () => renderResults(true));
byId('result-domain').addEventListener('change', () => renderResults());
byId('result-metric').addEventListener('change', () => renderResults());
renderResults();

const video = byId('overview-video');
for (const button of document.querySelectorAll('[data-seek]')) button.addEventListener('click', () => {
  video.currentTime = Number(button.dataset.seek);
  video.play().catch(() => { video.focus(); });
});
video.addEventListener('timeupdate', () => {
  for (const button of document.querySelectorAll('[data-seek]')) {
    const active = Math.min(5, Math.floor(video.currentTime / 10)) === Number(button.dataset.seek) / 10;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'true'); else button.removeAttribute('aria-current');
  }
});

const recipe = document.getElementById('recipe');
const recipes = {
  dense_to_sues150: ['dense', 'DenseUAV-trained checkpoint · SUES-200 Testing/150'],
  university_to_sues150: ['university', 'University-1652-trained checkpoint · SUES-200 Testing/150'],
  gta_cross_area: ['gta', 'GTA-UAV checkpoint · GTA-UAV cross-area test split']
};
recipe.addEventListener('change', () => {
  const [name, note] = recipes[recipe.value];
  document.getElementById('eval-code').textContent = 'export DATA_ROOT=/path/to/datasets\nCUDA_VISIBLE_DEVICES=0 bash scripts/' + recipe.value + '.sh eval \\\n  --checkpoint /path/to/' + name + '_checkpoint.pth';
  document.getElementById('recipe-note').textContent = note;
});
for (const button of document.querySelectorAll('[data-copy]')) {
  button.hidden = false;
  button.addEventListener('click', async () => {
    const code = document.getElementById(button.dataset.copy);
    const status = document.getElementById('copy-status');
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = 'Copied to clipboard.';
      const label = button.textContent;
      button.textContent = 'Copied!';
      button.disabled = true;
      setTimeout(() => { button.textContent = label; button.disabled = false; status.textContent = ''; }, 1600);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges(); selection.addRange(range);
      status.textContent = 'Clipboard unavailable. Text selected; press Ctrl+C or Command+C to copy.';
    }
  });
}
