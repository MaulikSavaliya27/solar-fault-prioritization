// Solar fault prioritization: the page. No framework and no build step.
'use strict';
const $ = id => document.getElementById(id);
const BAND = {urgent: '#d93410', high: '#f08a24', medium: '#f2c230', low: '#1b43ad'};  // a heat scale: cold is calm, hot is urgent
const COLOR = {crack: [244, 114, 48], dark_inactive: [51, 140, 237]};
const NAMES = {normal: 'No fault', shading_vegetation: 'Shade or plants', substring_bypass_diode: 'One cell row or diode',
  multi_substring: 'Several cell rows', dark_inactive: 'Dark, inactive area', module_offline: 'Panel gives no power',
  single_cell_hotspot: 'One hot cell', multi_cell_hotspot: 'Several hot cells', soiling: 'Dirt', cracking: 'Cracked panel', crack: 'Cracks in a cell'};
const words = s => NAMES[s] || (s[0].toUpperCase() + s.slice(1).replaceAll('_', ' '));
const small = s => words(s).toLowerCase();
const pct = v => Math.round(v * 100) + '%';
const many = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const k in props) k === 'style' ? e.style.cssText = props[k] : k in e ? e[k] = props[k] : e.setAttribute(k, props[k]);
  e.append(...kids.filter(k => k != null));
  return e;
}
// A small drawing of the panel for every fault: which of its 60 cells are affected (for EL faults: one cell).
function glyph(fault, width = 34) {
  const few = width < 30, nx = few ? 3 : 6, ny = few ? 5 : 10;  // small drawings get fewer, larger cells
  const hot = {single_cell_hotspot: few ? ['11'] : ['33'], multi_cell_hotspot: few ? ['11', '12', '23'] : ['33', '34', '17']}[fault] || [];
  const rows = ({substring_bypass_diode: 1, multi_substring: 2, module_offline: 3}[fault] || 0) * nx / 3;
  let body = '', h = 105;
  if (fault in COLOR) {
    h = 66;
    body = '<path class="el" d="M12 4H53L61 12V53L53 61H12L4 53V12Z"/><path class="f" d="M22 4h2v57h-2zM41 4h2v57h-2z"/>'
      + (fault === 'crack' ? '<path class="o" d="M10 14L26 27L22 40L44 50M26 27L46 18L55 24"/>' : '<path fill="#15181d" d="M4 30L35 61H12L4 53Z"/><path fill="none" stroke="#338ced" stroke-width="3" d="M4 30L35 61"/>');
  } else {
    const step = 60 / nx, cell = (x, y, c) => `<rect class="c ${c}" x="${3 + x * step}" y="${3 + y * step}" width="${step - (few ? 3 : 1)}" height="${step - (few ? 3 : 1)}"/>`;
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      body += cell(x, y, hot.includes(`${x}${y}`) ? 'hot' : x < rows ? 'warm' : fault === 'shading_vegetation' && x < y - ny / 2 + 1 ? 'shade' : fault === 'soiling' && (x * 7 + y * 5) % 11 < 4 ? 'dust' : '');
    }
    if (fault === 'cracking') body += '<path class="k" d="M31 46L8 12M31 46L55 22M31 46L12 72M31 46L38 98M31 46L58 66M20 30L6 40M44 34L50 8"/>';
  }
  const t = document.createElement('template');
  t.innerHTML = `<svg class="glyph" width="${width}" viewBox="0 0 65 ${h}" aria-hidden="true"><path class="f" d="M0 0H65V${h}H0z"/>${body}</svg>`;  // fixed drawing, no outside text
  return t.content.firstChild;
}
const tag = b => el('span', {className: 'tag', style: `--c:${BAND[b] || '#888'}`}, words(b));
function say(id, text, error) {
  $(id).textContent = text;
  $(id).className = 'status' + (error ? ' error' : '');
}
async function api(path, options) {
  const r = await fetch('api/' + path, options), b = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof b.detail === 'string' ? b.detail : 'Something went wrong. Please try again.');
  return b;
}
const picture = src => new Promise((ok, no) => {
  const i = new Image();
  i.onload = () => ok(i);
  i.onerror = no;
  i.src = src;
});
function form(values) {
  const d = new FormData();
  for (const k in values) d.append(k, values[k]);
  return {method: 'POST', body: d};
}
let HOSTED = false, gpu = null;  // on Hugging Face: the connection to the shared GPU
const base64 = f => new Promise((ok, no) => {
  const r = new FileReader();
  r.onload = () => ok(r.result.slice(r.result.indexOf(',') + 1));
  r.onerror = no;
  r.readAsDataURL(f);
});
async function analyse(file, mode, previous, days) {
  if (gpu) {
    try {
      const job = (await gpu).predict('/analyze', [await base64(file), mode, previous ? await previous.text() : '', +days || 365]);
      const late = new Promise((ok, no) => setTimeout(no, 45000, new Error('the GPU is busy')));
      return JSON.parse((await Promise.race([job, late])).data[0]);
    } catch (e) {
      console.info('No GPU, using the processor:', e?.message || e);  // daily GPU time used up, or a file the server refuses: the next call says why
    }
  }
  return api('analyze', form(previous ? {file, mode, previous, days} : {file, mode}));
}
const guess = async (file, ex) => ex ? ex.mode : (await api('guess', form({file}))).mode;

// ---------------------------------------------------------------- photo picker: upload or example
let EX = [], PLAN = null, RES = {};
const RUN = {};  // section -> function that opens one of our photos there
// Show the photo as large as the window allows, but never taller, so that nobody has to scroll to see all of it.
const fit = (node, w, h, more = 0) => { node.style.maxWidth = `max(280px, calc((100svh - 200px) * ${(w / h).toFixed(3)} + ${more}px))`; };
const toView = id => { if ($(id).getBoundingClientRect().height) $(id).scrollIntoView({behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth'}); };
const preview = async f => URL.createObjectURL(await (await fetch('api/preview', form({file: f}))).blob());  // for TIFF files, which browsers cannot show
function picker(id, modes, label, use) {
  const input = el('input', {type: 'file', accept: '.jpg,.jpeg,.png,.bmp,.tif,.tiff'});
  const drop = el('label', {className: 'drop'}, el('span', {className: 'plate'}, el('b', {}, label), el('span', {}, 'or drop it here, up to 20 MB')), input);
  const row = el('div', {className: 'thumbs'});
  let turn = 0;  // only the newest choice may draw its result
  const run = async (get, ex, button) => {
    const mine = ++turn;
    [...row.children].forEach(x => x.classList.toggle('on', x === button));
    say(id + '-status', 'Looking at the photo...');
    $(id).classList.add('busy');
    try {
      const f = await get(), url = URL.createObjectURL(f), img = await picture(url).catch(async () => picture(await preview(f))).catch(() => null);
      URL.revokeObjectURL(url);
      await use(f, img, ex, () => mine === turn);
      if (mine === turn) { say(id + '-status', ''); toView(id + '-result'); }
    } catch (e) {
      if (mine === turn) say(id + '-status', e.message, true);
    }
    if (mine === turn) $(id).classList.remove('busy');
  };
  input.onchange = () => {
    const f = input.files[0];
    if (f) run(async () => f);
    input.value = '';
  };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => {
    e.preventDefault();
    drop.classList.remove('over');
    const f = e.dataTransfer.files[0];
    if (f) run(async () => f);
  };
  const buttons = {};
  const open = RUN[id] = x => run(async () => {
    const r = await fetch(`api/examples/${x.id}/file`);
    if (!r.ok) throw new Error('The example could not be loaded.');
    return new File([await r.blob()], x.file.split('/').pop());
  }, x, buttons[x.id]);
  for (const [mode, list, text] of modes) {
    const all = EX.filter(x => x.mode === mode);
    for (const x of list ? list.map(n => all[n - 1]).filter(Boolean) : all) {
      const b = el('button', {type: 'button', title: 'Use this example'},
        el('img', {src: `api/examples/${x.id}/file`, alt: text ? '' : 'Example photo', loading: 'lazy'}), text ? el('span', {}, text) : null);
      b.onclick = () => open(x);
      buttons[x.id] = b;
      row.append(b);
    }
  }
  $(id + '-pick').replaceChildren(drop);
  $(id + '-examples').replaceChildren(el('h3', {}, row.children.length ? 'Try one of ours' : HOSTED ? 'Please choose your own photo. Ours may not be shown on a public website.' : 'No example photos are installed'), row);
}
function paint(canvas, img, w, h, least = 900) {
  const k = Math.max(1, least / w), g = canvas.getContext('2d');
  canvas.width = w * k;
  canvas.height = h * k;
  g.imageSmoothingEnabled = w > 150;
  if (img) g.drawImage(img, 0, 0, canvas.width, canvas.height);
  else { g.fillStyle = '#444'; g.fillRect(0, 0, canvas.width, canvas.height); }
  return [g, k];
}
// coloured layer from a mask: our own (transparent where nothing was found) or the experts' (one bit of the grey value)
async function tint(src, rgb, bit) {
  const i = await picture(src), c = el('canvas', {width: i.width, height: i.height}), g = c.getContext('2d');
  g.drawImage(i, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height);
  for (let p = 0; p < d.data.length; p += 4) {
    const on = bit === undefined ? d.data[p + 3] > 127 : d.data[p] >> bit & 1;
    d.data.set(on ? [...rgb, 215] : [0, 0, 0, 0], p);
  }
  g.putImageData(d, 0, 0);
  return c;
}
const frame = (g, k, b) => g.strokeRect(b[0] * k, b[1] * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k);

// ---------------------------------------------------------------- full inspection
let rep = null, photo = null, file = null, layers = [], chosen = null, live = () => true;
async function inspect(f, img, ex, current, sameMode) {
  $('inspect-result').hidden = true;
  if (!sameMode) {
    const mode = await guess(f, ex);
    if (!current()) return;
    $('mode').value = mode;
  }
  const r = await analyse(f, $('mode').value, sameMode && $('earlier').files[0], $('days').value || 365), ly = [];
  for (const k in r.masks) ly.push(await tint(r.masks[k], COLOR[k]));
  if (!current()) return;
  [file, photo, rep, layers, live, chosen] = [f, img, r, ly, current, r.faults.length ? 1 : null];
  $('inspect').classList.add('seen');
  fit($('view').parentNode, r.width, r.height, r.faults.length ? 74 : 0);
  show();
  planList();
}
async function redo() {
  if (!file) return say('inspect-status', 'Choose a photo first.', true);
  say('inspect-status', 'Looking at the photo...');
  try {
    await inspect(file, photo, null, live, true);
    say('inspect-status', '');
  } catch (e) {
    say('inspect-status', e.message, true);
  }
}
$('mode').onchange = () => { if (file) redo(); };
$('again').onclick = () => $('earlier').files.length ? redo() : say('inspect-status', 'Choose the earlier report first.', true);

function headline(r, n, judged, thing) {
  if (r.mode === 'rgb') return [many(r.panels, 'panel') + ' found', 'A normal photo cannot show faults yet. Use a thermal or EL photo to find them.'];
  if (!r.panels) return ['No panels found', 'Try another photo, or change the photo type above.'];
  if (!judged) return ['This photo cannot be judged', 'No whole panel was found. That does not mean the panels are fine: look at the photo yourself, or take it from further away.'];
  if (!n) return [`No fault found in ${many(judged, thing)}`, 'Small or faint faults can be missed.'];
  const field = r.mode === 'thermal_field';
  return [field ? `${n} of ${judged} judged panels ${n === 1 ? 'needs' : 'need'} attention` : many(n, 'problem') + ' found',
    `Do this first${field ? ' (number 1 in the photo)' : ''}: ${r.faults[0].advice.action}`];
}
function show() {
  const r = rep, n = r.faults.length, thing = r.mode === 'el_cell' ? 'cell' : 'panel';
  const judged = r.panel_state.filter(s => s === 'ok' || s === 'fault').length;
  const [a, b] = headline(r, n, judged, thing);
  $('head').textContent = a;
  $('answer-band').classList.toggle('hot', r.faults[0]?.band === 'urgent' || r.faults[0]?.band === 'high');
  $('head2').textContent = b + (r.fixed.length ? ` Gone since the earlier inspection: ${r.fixed.map(f => small(f.fault)).join(', ')}.` : '');
  $('legend').textContent = {thermal_field: 'Coloured boxes: faults. Thin green: fine. Thin grey: not judged. Click a numbered panel.', thermal_module: 'Bright means warm.',
    el_cell: 'Orange: cracks. Blue: dark, inactive areas.', rgb: 'Green: panels that were found.'}[r.mode];
  $('list').hidden = !n;
  $('rows').replaceChildren(...r.faults.map(f => {
    const done = el('input', {type: 'checkbox', 'aria-label': `Fault ${f.rank} is repaired`});
    const row = el('tr', {className: 'go', tabIndex: 0}, el('td', {}, done), el('td', {}, String(f.rank)),
      el('td', {}, el('div', {className: 'with'}, glyph(f.fault, 26), el('div', {}, words(f.fault), f.needs_review ? el('div', {className: 'note'}, 'Not sure, check by eye') : null, change(f)))),
      el('td', {}, tag(f.band)), el('td', {className: 'num'}, f.score.toFixed(0)), el('td', {}, f.advice.action));
    done.onclick = e => { e.stopPropagation(); row.classList.toggle('done', done.checked); };
    row.onclick = () => choose(f.rank);
    row.onkeydown = e => { if (e.key === 'Enter' && e.target === row) choose(f.rank); };
    return row;
  }));
  const marks = new Map();  // the scale beside the photo: every fault at the height of its score
  for (const f of r.faults) marks.set(Math.round(f.score), [...(marks.get(Math.round(f.score)) || []), f.rank]);
  $('scale').hidden = !n;
  $('scale').replaceChildren(el('span', {style: 'top:-4px'}, '100'), el('span', {style: 'bottom:-4px'}, '0'), ...[...marks].map(([s, ranks]) => {
    const b = el('button', {type: 'button', style: `bottom:${s}%`, title: `Score ${s}`}, ranks.length > 1 ? `${ranks[0]}–${ranks.at(-1)}` : String(ranks[0]));
    b.dataset.ranks = ranks.join(' ');
    b.onclick = () => choose(ranks[(ranks.indexOf(chosen) + 1) % ranks.length]);
    return b;
  }));
  const stage = (title, step, on, text, off) => {
    const s = r.steps.find(x => x.name === step);
    return el('div', {className: on ? '' : 'off'}, el('h3', {}, title), el('p', {className: 'note'},
      on ? text + (s ? ` (${s.seconds < .1 ? 'under 0.1' : s.seconds.toFixed(1)} s)` : '') : off));
  };
  const field = r.mode === 'thermal_field';
  $('flow').replaceChildren(
    stage('Find panels', 'Find the panels', field || r.mode === 'rgb', many(r.panels, 'panel') + ' found', `Not needed: the photo shows one ${thing}`),
    stage('Name the fault', field ? 'Check every panel' : 'Name the fault', r.mode.startsWith('thermal'),
      field ? `${many(judged, 'panel')} compared, ${n} with a fault` : n ? words(r.faults[0].fault) : 'No fault',
      r.mode === 'rgb' ? 'Not possible with a normal photo' : 'EL photos go straight to the crack scan'),
    stage('Scan for cracks', 'Scan for damage', r.mode === 'el_cell', n ? r.faults.map(f => `${words(f.fault)}: ${pct(f.area)}`).join(', ') : 'No damage found', 'Only possible with an EL photo'),
    stage('Plan the repair', 'Rank by priority', r.mode !== 'rgb', n ? many(n, 'fault') + ' ranked' : 'Nothing to repair', 'No faults to rank'));
  $('notes').textContent = r.notes.join(' ');
  $('inspect-result').hidden = false;
  choose(chosen);
}
function change(f) {
  if (f.previous === undefined) return null;
  return el('div', {className: 'note'}, f.previous === 'normal' ? 'New since last time' : f.previous !== f.fault ? `Was: ${small(f.previous)}`
    : f.worsening > 0 ? 'Worse than last time' : 'Not worse than last time');
}
function choose(rank) {
  chosen = rank;
  const at = rep.faults.findIndex(f => f.rank === rank), f = rep.faults[at];
  [...$('rows').children].forEach((r, k) => r.classList.toggle('on', k === at));
  for (const b of $('scale').querySelectorAll('button')) b.classList.toggle('on', b.dataset.ranks.split(' ').includes(String(rank)));
  draw();
  $('detail').hidden = !f;
  $('detail').parentNode.style.gridTemplateColumns = f ? '' : 'minmax(0,1fr)';
  if (!f) return;
  const rules = el('button', {type: 'button'}, 'Change the priority rules');
  rules.onclick = () => {
    $('p-fault').value = f.fault;
    $('p-area').value = f.area * 100;
    location.hash = 'plan';
    rescore();
  };
  let zoom = null;
  if (rep.mode === 'thermal_field' && photo) {
    const [x0, y0, x1, y1] = f.box, w = x1 - x0, h = y1 - y0, k = Math.max(1, 119 / h);
    zoom = el('canvas', {width: w * k, height: h * k, style: 'width:auto;height:119px;max-width:110px;object-fit:contain'});
    zoom.getContext('2d').drawImage(photo, x0, y0, w, h, 0, 0, w * k, h * k);
  }
  $('detail').replaceChildren(...[
    el('div', {className: 'with ruled', style: 'margin-bottom:18px'}, el('div', {className: 'line'}, glyph(f.fault, 74), zoom), el('div', {},
      el('h3', {}, `${f.rank}. ${words(f.fault)}`), el('p', {className: 'line'}, tag(f.band), `${f.score.toFixed(0)} of 100`),
      el('p', {className: 'note'}, `The AI is ${pct(f.confidence)} sure of the name.${f.needs_review ? ' Check it by eye.' : ''}`),
      el('p', {className: 'note', style: 'margin-top:6px'}, `Why it matters: ${f.why}.`))),
    advice(f.advice, f.manual_advice), el('p', {className: 'noprint', style: 'margin-top:12px'}, rules)].filter(Boolean));
}
function advice(a, m) {
  const box = el('div', {}, el('h3', {}, 'What to do'));
  if (!m) {
    box.append(el('p', {}, `${a.action} ${a.check}`));
    return box;
  }
  box.append(
    el('ul', {className: 'steps'}, ...m.steps.map(s => el('li', {}, el('label', {className: 'check'}, el('input', {type: 'checkbox'}),
      el('span', {}, s.text + ' ', el('span', {className: 'note'}, `[${s.sources.join(', ')}]`)))))),
    el('details', {style: 'margin-top:10px'}, el('summary', {}, 'Where this comes from'),
      el('ol', {className: 'note', style: 'margin:4px 0;padding-left:20px'}, ...m.sources.map(s => el('li', {}, `${s.title}, PDF page ${s.page}`))),
      el('p', {className: 'note'}, 'Written with AI from these pages, not checked by a technician.')));
  return box;
}
function draw() {
  const [g, k] = paint($('view'), photo, rep.width, rep.height), u = $('view').width / 900;
  for (const l of layers) g.drawImage(l, 0, 0, g.canvas.width, g.canvas.height);
  if (rep.mode !== 'rgb' && rep.mode !== 'thermal_field') return;
  g.lineWidth = 1.3 * u;
  rep.panel_boxes.forEach((b, i) => {
    if (rep.panel_state[i] === 'fault') return;
    g.strokeStyle = rep.panel_state[i] === 'cut_off' ? 'rgba(170,170,170,.8)' : '#3fdc6a';
    frame(g, k, b);
  });
  g.font = `600 ${16 * u}px system-ui,sans-serif`;
  g.textBaseline = 'top';
  for (const f of [...rep.faults].reverse()) {
    g.strokeStyle = BAND[f.band];
    g.lineWidth = (f.rank === chosen ? 7 : 3.5) * u;
    frame(g, k, f.box);
    const t = String(f.rank), w = g.measureText(t).width + 10 * u, x = f.box[0] * k, y = f.box[1] * k;
    g.fillStyle = '#191919';
    g.fillRect(x, y, w, 22 * u);
    g.fillStyle = '#fff';
    g.fillText(t, x + 5 * u, y + 3 * u);
  }
}
$('view').onclick = e => {
  const c = $('view').getBoundingClientRect(), x = (e.clientX - c.left) / c.width * rep.width, y = (e.clientY - c.top) / c.height * rep.height;
  const f = rep.mode === 'thermal_field' && rep.faults.find(f => x >= f.box[0] && x <= f.box[2] && y >= f.box[1] && y <= f.box[3]);
  if (f) choose(f.rank);
};
$('save').onclick = () => {
  const {masks, steps, guesses, ...r} = rep;
  const a = el('a', {href: URL.createObjectURL(new Blob([JSON.stringify(r, null, 2)], {type: 'application/json'})), download: 'solar-fault-report.json'});
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$('print').onclick = () => print();

// ---------------------------------------------------------------- 1 find panels
let P = null;
async function findPanels(f, img, ex, current) {
  const r = await analyse(f, await guess(f, ex) === 'rgb' ? 'rgb' : 'thermal_field');
  if (!current()) return;
  P = {r, img, ex};
  fit($('panels-view'), r.width, r.height);
  $('panels-result').hidden = false;
  drawPanels();
}
function drawPanels() {
  const least = $('sure').value / 100;
  $('sure-n').textContent = pct(least);
  if (!P) return;
  const keep = P.r.panel_boxes.filter((b, i) => P.r.panel_confidence[i] >= least);
  const [g, k] = paint($('panels-view'), P.img, P.r.width, P.r.height);
  g.strokeStyle = '#3fdc6a';
  g.lineWidth = Math.max(1.5, g.canvas.width / 600);
  keep.forEach(b => frame(g, k, b));
  $('panels-n').textContent = keep.length;
  $('panels-text').textContent = (keep.length === 1 ? 'panel found.' : 'panels found.') + (P.ex ? ` People marked ${P.ex.true_panels} in this photo.` : '');
}
$('sure').oninput = drawPanels;

// ---------------------------------------------------------------- 2 name the fault
let F = null;
async function nameFault(f, img, ex, current) {
  const r = await analyse(f, 'thermal_module');
  if (!current()) return;
  F = {r, ex};
  paint($('faults-view'), img, r.width, r.height, 240);
  $('faults-result').hidden = $('quiz').hidden = false;
  $('answer').hidden = true;
}
function verdict(mine, ai, truth) {
  if (!mine) return ai === truth ? 'The AI is right.' : 'The AI is wrong here.';
  if (mine === truth) return ai === truth ? 'You and the AI are both right.' : 'You beat the AI.';
  return ai === truth ? 'The AI is right.' : 'Both of you are wrong. This one is hard.';
}
function answer(mine) {
  const g = F.r.guesses, ai = g[0].fault, truth = F.ex?.true, f = F.r.faults[0];
  const kids = [el('h3', {}, `The AI says: ${small(ai)}`), ...g.map(x => el('div', {className: 'bar'}, glyph(x.fault, 24), el('span', {}, words(x.fault)),
    el('span', {}, el('i', {style: `width:${x.confidence * 100}%`})), el('span', {className: 'num'}, pct(x.confidence))))];
  if (mine) kids.push(el('p', {}, `You said: ${small(mine)}.`));
  kids.push(truth ? el('p', {style: 'font-weight:600;margin:8px 0'}, `Correct answer: ${small(truth)}. ${verdict(mine, ai, truth)}`)
    : el('p', {className: 'note'}, 'This is your own photo, so there is no correct answer to compare with.'));
  if (f && (!truth || ai === truth)) kids.push(advice(f.advice, f.manual_advice));
  $('answer').replaceChildren(...kids);
  $('quiz').hidden = true;
  $('answer').hidden = false;
}
$('reveal').onclick = () => answer(null);

// ---------------------------------------------------------------- 3 scan for cracks
let C = null;
async function scan(f, img, ex, current) {
  const r = await analyse(f, 'el_cell'), c = {r, img, own: {}, truth: {}};
  for (const k in r.masks) c.own[k] = await tint(r.masks[k], COLOR[k]);
  if (ex?.mask) {
    c.truth.crack = await tint(`api/examples/${ex.id}/mask`, COLOR.crack, 0);
    c.truth.dark_inactive = await tint(`api/examples/${ex.id}/mask`, COLOR.dark_inactive, 1);
  }
  if (!current()) return;
  C = c;
  fit($('cracks-view').parentNode, r.width, r.height);
  $('truth-row').hidden = !ex?.mask;
  $('show-truth').checked = false;
  $('cracks-head').textContent = r.faults.length ? 'Damage found' : 'No damage found';
  $('cracks-stats').replaceChildren(...(r.faults.length ? r.faults.map(x => el('p', {}, el('span', {className: 'big'}, pct(x.area)),
    ` of the cell ${x.fault === 'crack' ? 'is crossed by cracks' : 'is dark and gives no power'}`)) : [el('p', {className: 'note'}, 'Very small cracks can be missed.')]));
  $('cracks-result').hidden = false;
  drawCracks();
}
function drawCracks() {
  if (!C) return;
  const [g] = paint($('cracks-view'), C.img, C.r.width, C.r.height), x = $('swipe').value / 100, W = g.canvas.width, H = g.canvas.height;
  const set = $('show-truth').checked ? C.truth : C.own;
  $('swipe-line').style.left = `calc(${x * 100}% - 1px)`;
  g.save();
  g.beginPath();
  g.rect(W * x, 0, W, H);
  g.clip();
  for (const [k, id] of [['dark_inactive', 'show-dark'], ['crack', 'show-crack']]) if (set[k] && $(id).checked) g.drawImage(set[k], 0, 0, W, H);
  g.restore();
}
for (const i of ['swipe', 'show-crack', 'show-dark', 'show-truth']) $(i).oninput = drawCracks;

// ---------------------------------------------------------------- 4 plan the repair
let wait = 0, asked = 0;
const weights = () => Object.fromEntries(['severity', 'area', 'worsening'].map(k => [k, +$('w-' + k).value]));
const post = items => api('score', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({weights: weights(), items, safety: $('p-safety').checked})});
function rescore() {
  if (!PLAN) return;
  const w = weights(), sum = w.severity + w.area + w.worsening;
  for (const k in w) $(`w-${k}-n`).textContent = pct(w[k] / sum);
  $('p-area-n').textContent = Math.round($('p-area').value) + '%';
  $('p-old-n').textContent = $('p-old-area').value + '%';
  $('p-old-row').hidden = !$('p-old').checked;
  clearTimeout(wait);
  wait = setTimeout(sendScore, 60);
}
async function sendScore() {
  const me = ++asked, fault = $('p-fault').value, item = {fault, area: $('p-area').value / 100};
  if ($('p-old').checked) {
    item.previous = {fault: +$('p-old-area').value ? fault : 'normal', area: $('p-old-area').value / 100};
    item.days = +$('p-days').value || 180;
  }
  try {
    const [s] = await post([item]);
    if (me !== asked) return;
    $('p-score').textContent = s.score.toFixed(0);
    $('p-band').replaceChildren(tag(s.band));
    const parts = [['severity', 'How serious it is', 'c1'], ['area', 'How much is damaged', 'c2'], ['worsening', 'How fast it gets worse', 'c3']]
      .filter(([k]) => k !== 'worsening' || item.previous);
    const total = parts.reduce((a, [k]) => a + s.parts[k], 0), raised = s.score - total;
    if (raised > .6) { parts.push(['safety', 'Raised for safety', 'c0']); s.parts.safety = raised; }
    $('p-parts').replaceChildren(...parts.map(([k, , c]) => el('i', {className: c, style: `width:${s.parts[k]}%;background:var(--c)`})));
    $('p-legend').replaceChildren(...parts.map(([k, t, c]) => el('div', {className: 'line apart'},
      el('span', {className: 'tag ' + c, style: 'font-weight:400'}, t), el('span', {className: 'num'}, s.parts[k].toFixed(0)))));
    $('p-floor').textContent = raised > .6 ? `This fault can be a safety risk, so it never scores below ${s.floor}.` : '';
    if ($('p-advice').dataset.f !== fault) {
      $('p-advice').dataset.f = fault;
      $('p-glyph').replaceChildren(glyph(fault, 96));
      $('p-advice').replaceChildren(advice(PLAN.faults[fault].advice, PLAN.faults[fault].manual_advice));
    }
    await Promise.all([rankAll(me), planList(me)]);
  } catch (e) {
    if (me === asked) $('p-floor').textContent = e.message;
  }
}
async function rankAll(me) {  // every kind of fault with its usual area: shows at once what a rule changes
  const all = Object.keys(PLAN.faults), usual = f => PLAN.faults[f].area ?? .2, s = await post(all.map(f => ({fault: f, area: usual(f)})));
  if (me !== asked) return;
  const order = all.map((f, i) => ({f, ...s[i]})).sort((a, b) => b.score - a.score);
  if (!PLAN.first) PLAN.first = order.map(o => o.f);  // the order with our own rules
  $('p-all').replaceChildren(...order.map((o, i) => {
    const moved = PLAN.first.indexOf(o.f) - i;
    return el('div', {className: 'bar', style: `--c:${BAND[o.band]}`}, glyph(o.f, 24), el('span', {}, words(o.f)), el('span', {}, el('i', {style: `width:${o.score}%`})),
      el('span', {className: 'num'}, o.score.toFixed(0)), el('span', {className: 'note'}, moved > 0 ? `up ${moved}` : moved < 0 ? `down ${-moved}` : ''));
  }));
}
async function planList(me = asked) {  // the last inspection, ranked again with the chosen weights
  const L = rep?.faults || [];
  $('p-list').hidden = !L.length;
  if (!L.length || !PLAN) return;
  const s = await post(L.map(f => ({fault: f.fault, area: f.area})));
  if (me !== asked) return;
  const order = L.map((f, i) => ({f, s: s[i]})).sort((a, b) => b.s.score - a.s.score || a.f.rank - b.f.rank);
  $('p-rows').replaceChildren(...order.slice(0, 30).map(({f, s}, i) => el('tr', {}, el('td', {}, String(i + 1)),
    el('td', {}, f.rank + (f.rank > i + 1 ? ' (moved up)' : f.rank < i + 1 ? ' (moved down)' : '')), el('td', {}, el('div', {className: 'with'}, glyph(f.fault, 22), words(f.fault))),
    el('td', {}, tag(s.band)), el('td', {className: 'num'}, s.score.toFixed(0)))));
}
function ourRules() {
  for (const k in PLAN.weights) $('w-' + k).value = PLAN.weights[k] * 100;
  $('p-safety').checked = true;
  rescore();
}
function usualArea() {
  const a = PLAN.faults[$('p-fault').value].area;
  $('p-area').value = a == null ? 20 : a * 100;
  rescore();
}
for (const i of ['p-area', 'p-old', 'p-old-area', 'p-days', 'p-safety', 'w-severity', 'w-area', 'w-worsening']) $(i).oninput = rescore;
$('p-fault').onchange = usualArea;
$('w-reset').onclick = ourRules;

// ---------------------------------------------------------------- fault guide and photo library
// what it looks like, our photo of it (kind:number)
const LOOKS = {module_offline: ['The whole panel is evenly warmer than its neighbours.', 'thermal_module:8'], multi_substring: ['Two or all three long strips of the panel are warmer.', 'thermal_module:14'],
  multi_cell_hotspot: ['More than one bright spot.', 'thermal_module:10'], substring_bypass_diode: ['One long strip, a third of the panel, is warmer than the rest.', 'thermal_module:35'],
  single_cell_hotspot: ['One small bright spot.', 'thermal_module:26'], cracking: ['Uneven bright patches where the panel is cracked.', 'thermal_module:1'],
  shading_vegetation: ['Uneven patches, often from one edge, where a plant or shadow covers the cells.', 'thermal_module:23'], soiling: ['Uneven bright patches where dirt lies on the glass.', 'thermal_module:29'],
  crack: ['Thin dark lines in the glowing cell (EL photo).', 'el_cell:12'], dark_inactive: ['Part of the cell does not glow (EL photo).', 'el_cell:17']};
const pick = key => { const [mode, n] = key.split(':'); return EX.filter(x => x.mode === mode)[n - 1]; };
const shot = (key, alt) => { const x = pick(key); return x ? el('img', {src: `api/examples/${x.id}/file`, alt, loading: 'lazy'}) : el('span'); };
async function faultGuide() {
  const all = Object.keys(PLAN.faults), s = await api('score', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({weights: PLAN.weights, safety: true, items: all.map(f => ({fault: f, area: PLAN.faults[f].area ?? .2}))})});
  const rows = all.map((f, i) => ({f, ...s[i], el: f in COLOR})).sort((a, b) => a.el - b.el || b.score - a.score);
  $('guide-rows').replaceChildren(...rows.map(r => {
    const p = PLAN.faults[r.f], go = el('button', {type: 'button'}, 'See all repair steps');
    go.onclick = () => { $('p-fault').value = r.f; usualArea(); location.hash = 'plan'; };
    return el('div', {}, shot(LOOKS[r.f][1], `Photo of: ${small(r.f)}`), glyph(r.f, 74),
      el('div', {}, el('h3', {}, words(r.f)), el('p', {}, LOOKS[r.f][0]), el('p', {className: 'note'}, `Why it matters: ${p.why}.`), el('p', {}, el('b', {}, 'Do first: '), p.advice.action)),
      el('div', {}, el('div', {className: 'line'}, el('span', {className: 'big'}, r.score.toFixed(0)), tag(r.band)),
        el('p', {className: 'note', style: 'margin:4px 0 10px'}, r.el ? 'Score when a fifth of the cell is damaged' : `Usual score, with ${pct(p.area)} of the panel affected`), go));
  }));
}
const KIND = {thermal_field: ['Thermal, many panels', 'inspect'], thermal_module: ['Thermal, one panel', 'faults'], el_cell: ['EL photo of a cell', 'cracks'], rgb: ['Normal photo', 'panels']};
function library(show) {
  const button = (key, text, n) => {
    const b = el('button', {type: 'button', 'aria-pressed': String(show === key)}, `${text} (${n})`);
    b.onclick = () => library(key);
    return b;
  };
  $('photo-filter').replaceChildren(button(undefined, 'All', EX.length), ...Object.keys(KIND).map(k => button(k, KIND[k][0], EX.filter(x => x.mode === k).length)));
  $('library').replaceChildren(...EX.filter(x => !show || x.mode === show).map(x => {
    const truth = x.true ? `Correct answer: ${small(x.true)}` : x.true_panels ? `People marked ${many(x.true_panels, 'panel')}` : 'Checked by people';
    const b = el('button', {type: 'button', title: 'Test this photo'}, el('img', {src: `api/examples/${x.id}/file`, alt: '', loading: 'lazy'}),
      el('span', {}, el('b', {}, KIND[x.mode][0]), el('br'), truth, el('span', {className: 'note'}, x.file.split('/').pop())));
    b.onclick = () => { location.hash = KIND[x.mode][1]; RUN[KIND[x.mode][1]](x); };
    return b;
  }));
  if (!EX.length) $('library').textContent = 'No example photos are installed.';
}

// ---------------------------------------------------------------- test results
function scores() {
  const R = RES, rows = [], n = v => v.toLocaleString('en');
  const row = (a, b, c, d) => rows.push(el('div', {className: 'ruled'}, el('h3', {}, a), el('div', {className: 'big'}, c.split(' ')[0]), el('p', {className: 'note'}, `${c.split(' ').slice(1).join(' ')}, on ${n(b)} test photos`), el('p', {}, d)));
  const put = (id, t) => { $(id).textContent = t; $(id).hidden = false; };
  if (R.det_rgb) {
    const a = R.det_rgb.all, b = R.det_thermal?.all;
    row('Find panels, normal photos', a.images, `${a.mAP50.toFixed(2)} mAP50`, `Finds ${pct(a.recall)} of the panels; ${pct(a.precision)} of its boxes are right`);
    if (b) row('Find panels, thermal photos', b.images, `${b.mAP50.toFixed(2)} mAP50`, 'Very good, but only a small test');
    put('panels-score', `How good is it? On ${n(a.images)} normal test photos it found ${pct(a.recall)} of the panels, and ${pct(a.precision)} of its boxes were right. Panels seen at a steep angle are harder.`);
  }
  if (R.classifier) {
    const c = R.classifier, s = Object.entries(c.per_class).sort((a, b) => b[1].f1 - a[1].f1), best = small(s[0][0]), worst = small(s.at(-1)[0]);
    row('Name the fault, thermal photos', c.images, `${c.macro_f1.toFixed(2)} F1`, `Right ${pct(c.accuracy)} of the time; weakest at "${worst}"`);
    put('faults-score', `How good is it? Right for ${pct(c.accuracy)} of ${n(c.images)} test photos. It is best at "${best}" and worst at "${worst}". The examples include one mistake per fault on purpose, so it looks weaker here than in the real test.`);
  }
  if (R.segmenter) {
    const g = R.segmenter;
    row('Scan for cracks, EL photos', g.images, `${g.iou.crack.toFixed(2)} IoU for cracks`, `Finds clear cracks; thin ones are hard. Dark areas score ${g.iou.dark_inactive.toFixed(2)}`);
    put('cracks-score', `How good is it? On ${n(g.images)} test photos its crack marks overlap the correct ones by ${pct(g.iou.crack)}, and its dark areas by ${pct(g.iou.dark_inactive)}. Cracks are only a few pixels wide, so being slightly off already costs a lot.`);
  }
  $('scores').replaceChildren(...rows);
}

// ---------------------------------------------------------------- start
function go() {
  const ids = [...document.querySelectorAll('main>section')].map(s => s.id), want = location.hash.slice(1), id = ids.includes(want) ? want : 'inspect';
  ids.forEach(i => { $(i).hidden = i !== id; });
  document.querySelectorAll('nav a').forEach(a => a.hash === '#' + id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  scrollTo(0, 0);
}
addEventListener('hashchange', go);
go();
(async () => {
  try {
    const [h, e, p, r] = await Promise.all([api('health'), api('examples'), api('planner'), api('results')]);
    [EX, PLAN, RES, HOSTED] = [e, p, r, h.hosted];
    document.body.classList.toggle('hosted', HOSTED);
    if (HOSTED) {
      gpu = import('./vendor/gradio-client.js').then(m => m.Client.connect(new URL('.', location.href).href.replace(/\/$/, '')));
      gpu.catch(() => { gpu = null; });
    }
    for (const o of $('mode').options) if (!h.modes[o.value]) { o.disabled = true; o.textContent += ' (not installed)'; }
    picker('inspect', [['thermal_field', [10, 2, 12, 1, 6], 'Thermal'], ['el_cell', [12, 17, 20], 'EL'], ['thermal_module', [1, 21], 'One panel'], ['rgb', [1, 9], 'Normal']], 'Choose a photo', inspect);
    picker('panels', [['rgb'], ['thermal_field']], 'Choose a normal or thermal photo', findPanels);
    picker('faults', [['thermal_module']], 'Choose a thermal photo of one panel', nameFault);
    picker('cracks', [['el_cell']], 'Choose an EL photo', scan);
    const all = Object.keys(p.faults);
    $('p-fault').replaceChildren(...all.map(f => el('option', {value: f}, words(f))));
    $('p-fault').value = 'multi_cell_hotspot';
    $('options').replaceChildren(...['normal', ...all.filter(f => !(f in COLOR))].map(f => {
      const b = el('button', {type: 'button'}, glyph(f, 40), words(f));
      b.onclick = () => answer(f);
      return b;
    }));
    ourRules();
    usualArea();
    drawPanels();
    scores();
    library();
    for (const i of document.querySelectorAll('img[data-ex]')) { const x = pick(i.dataset.ex); if (x) i.src = `api/examples/${x.id}/file`; else i.replaceWith(glyph('crack', 200)); }
    await faultGuide();
  } catch (e) {
    say('inspect-status', 'The server is not responding. Start it again and reload the page.', true);
  }
})();
