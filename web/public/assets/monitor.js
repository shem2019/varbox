// Live monitor for the laptop: every camera page that opens pops up here with a small live feed,
// and Record all / Stop all start and stop the take on every phone, so a phone mounted high up is
// never touched. Feeds travel phone to laptop over the local network (no outside servers); the
// site only passes the WebRTC offers and answers, through the same rig link the phones use.

const POLL_MS = 1000;
const $ = (sel) => document.querySelector(sel);
const session = [...crypto.getRandomValues(new Uint8Array(16))].map((x) => x.toString(16).padStart(2, '0')).join('');
const outbox = [];
const cams = new Map(); // session → { el, pc, status, wanted, name }
const unwatched = new Set(); // sessions the user switched off; they stay off until Watch
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

$('#take').value = localStorage.getItem('varbox.monitor.take') || 'take-' + new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');
$('#take').oninput = () => localStorage.setItem('varbox.monitor.take', $('#take').value.trim());

function send(to, data) {
  outbox.push({ to, data });
}

// ------------------------------------------------------------------ feeds

async function watch(id) {
  const cam = cams.get(id);
  if (!cam) return;
  unwatched.delete(id);
  cam.pc?.close();
  const pc = new RTCPeerConnection({ iceServers: [] });
  cam.pc = pc;
  cam.answered = false;
  cam.askedAt = performance.now();
  pc.addTransceiver('video', { direction: 'recvonly' });
  pc.ontrack = (e) => {
    const v = cam.el.querySelector('video');
    v.srcObject = e.streams[0] || new MediaStream([e.track]);
    v.play().catch(() => {});
  };
  pc.onconnectionstatechange = () => render(id);
  await pc.setLocalDescription(await pc.createOffer());
  await new Promise((resolve) => {
    if (pc.iceGatheringState === 'complete') return resolve();
    pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState === 'complete') resolve(); });
    setTimeout(resolve, 3000);
  });
  if (cam.pc === pc) send(id, { type: 'watch', sdp: pc.localDescription.sdp });
  render(id);
}

function unwatch(id) {
  const cam = cams.get(id);
  unwatched.add(id);
  if (!cam) return;
  cam.pc?.close();
  cam.pc = null;
  cam.el.querySelector('video').srcObject = null;
  send(id, { type: 'unwatch' });
  render(id);
}

// ------------------------------------------------------------------ cards

function addCard(p) {
  const el = document.createElement('div');
  el.className = 'card';
  el.innerHTML = `
    <div class="video"><video playsinline muted autoplay></video><div class="off"></div><span class="rec" hidden></span>
      <div class="tools"><button data-act="rotate" title="Turn the view a quarter turn">⟳ Rotate</button><button data-act="full">⛶ Full screen</button></div></div>
    <div class="info"><h3></h3><div class="clock"></div><div class="line"></div><div class="space"></div><div class="up"></div><div class="take"></div></div>
    <div class="actions">
      <label class="lt">Camera <select data-act="letter">${'ABCDEF'.split('').map((l) => `<option>${l}</option>`).join('')}</select></label>
      <button data-act="watch">Watch</button>
      <button data-act="unwatch">Stop stream</button>
      <button data-act="record">Record</button>
      <button data-act="stop">Stop</button>
      <button data-act="retry">Retry uploads now</button>
    </div>
    <div class="ups"></div>`;
  el.onclick = (e) => {
    const act = e.target.dataset?.act;
    if (act === 'watch') watch(p.session);
    if (act === 'unwatch') unwatch(p.session);
    if (act === 'record') {
      const c = cams.get(p.session);
      const take = $('#take').value.trim();
      send(p.session, { type: 'record', take, rec_uid: recordingId(take), expected: 1, letter: c?.letter, rotation: c ? viewTurn(c) : 0, ...chosenQuality() });
    }
    if (act === 'retry') send(p.session, { type: 'retry' });
    if (act === 'rotate') rotateView(p.session);
    if (act === 'full') {
      const v = el.querySelector('.video');
      if (document.fullscreenElement) document.exitFullscreen(); else v.requestFullscreen?.();
    }
    if (act === 'stop') send(p.session, { type: 'stop' });
  };
  el.querySelector('[data-act=letter]').onchange = (e) => setLetter(p.session, e.target.value);
  $('#grid').appendChild(el);
  cams.set(p.session, { el, pc: null, status: null, name: p.name, answered: false, askedAt: 0 });
  if (!unwatched.has(p.session)) watch(p.session);
}

function render(id) {
  const cam = cams.get(id);
  if (!cam) return;
  const s = cam.status || {};
  const el = cam.el;
  el.classList.toggle('recording', Boolean(s.recording));
  el.querySelector('h3').textContent = `${s.letter ? 'Camera ' + s.letter + ' · ' : ''}${cam.name}`;
  const clock = el.querySelector('.clock');
  clock.textContent = (s.screen_on === false ? '⚠ Screen can sleep: turn off battery saver on this phone and tap its screen. ' : '') + (s.clock || 'Waiting for the phone to report…');
  clock.className = 'clock ' + (s.clock ? (s.clock_good && s.screen_on !== false ? 'good' : 'bad') : '');
  el.querySelector('.line').textContent = [s.res ? `Set to ${s.res}p ${s.fps} fps` : '', s.settings ? `camera gives ${s.settings}` : '', s.take ? 'take ' + s.take : ''].filter(Boolean).join(' · ');
  const a = s.actual || {};
  if (s.res && a.height) {
    const short = Math.min(a.width, a.height);
    const mismatch = Math.abs(short - Number(s.res)) > 8;
    el.querySelector('.line').className = 'line ' + (mismatch ? 'bad' : '');
    if (mismatch) el.querySelector('.line').textContent += ` · the camera is not giving ${s.res}p`;
  }
  if (a.height > a.width) {
    el.querySelector('.line').className = 'line bad';
    el.querySelector('.line').textContent += ' · ⚠ Portrait picture: on the phone, tap the yellow landscape button (or turn on auto-rotate) and turn it sideways';
  }
  const space = el.querySelector('.space');
  if (typeof s.free_bytes === 'number' && s.bitrate) {
    const mins = s.free_bytes / (s.bitrate / 8) / 60;
    space.textContent = `${mb(s.free_bytes)} MB free · about ${mins < 10 ? mins.toFixed(1) : Math.floor(mins)} min of recording at this quality`;
    space.className = 'space ' + (mins < 3 ? 'bad' : 'good');
  } else space.textContent = s.storage || '';
  const up = s.uploads_pending ? `${s.uploads_pending} take(s) still to upload` : s.uploads_done ? `All takes uploaded (${s.uploads_done})` : '';
  el.querySelector('.up').textContent = [s.recording ? s.stats : '', up].filter(Boolean).join(' · ');
  // Each take's report: frames against what its length should hold, so a short file shows why.
  const lt = s.last_take;
  const rep = el.querySelector('.take');
  if (lt) {
    const expected = lt.seconds * lt.fps;
    const got = expected ? lt.frames / expected : 1;
    const bad = got < 0.85 || lt.error || lt.interrupted;
    rep.className = 'take ' + (bad ? 'bad' : 'good');
    rep.textContent = `Last take: ${lt.seconds} s, ${lt.frames} frames (${expected ? Math.round(got * 100) : 100}% of ${lt.fps} fps), ${mb(lt.size)} MB`
      + (lt.dropped ? ` · ${lt.dropped} dropped` : '') + (lt.resized ? ` · ${lt.resized} refitted after the picture changed shape` : '')
      + (lt.interrupted ? ' · cut short: the phone left the camera page' : '') + (lt.error ? ` · ${lt.error}` : '');
  } else rep.textContent = s.error ? 'Recording problem: ' + s.error : '';
  el.querySelector('.ups').innerHTML = (s.uploads || []).slice().reverse().map((u) => {
    const pct = u.size ? Math.floor((u.sent * 100) / u.size) : 0;
    let right;
    if (u.state === 'uploaded') right = `Uploaded ✓ ${mb(u.size)} MB`;
    else if (u.state === 'failed') right = 'Failed';
    else if (u.state === 'uploading') {
      const eta = u.rate ? Math.round((u.size - u.sent) / u.rate) : null;
      right = `${pct}% · ${mb(u.sent)} / ${mb(u.size)} MB${u.rate ? ` · ${(u.rate * 8 / 1e6).toFixed(1)} Mbit/s` : ''}${eta !== null ? ` · ${eta < 60 ? eta + ' s' : Math.ceil(eta / 60) + ' min'} left` : ''}`;
    } else if (u.state === 'waiting') {
      const secs = u.retry_at ? Math.max(0, Math.round((u.retry_at - Date.now()) / 1000)) : 0;
      right = `${pct}% · retry ${u.attempt + 1} in ${secs} s`;
    } else right = u.state === 'connecting' ? `${pct}% · connecting…` : 'Waiting to upload';
    const cls = u.state === 'uploaded' ? 'done' : u.state;
    const err = u.error && u.state !== 'uploaded' ? `<div class="err">${esc(u.error)}</div>` : '';
    return `<div class="up1 ${cls}"><div class="row1"><span class="nm">${esc(u.name)}</span><span>${esc(right)}</span></div>
      <div class="barbg"><div class="barfg" style="width:${u.state === 'uploaded' ? 100 : pct}%"></div></div>${err}</div>`;
  }).join('');
  const rec = el.querySelector('.rec');
  rec.hidden = !s.recording;
  if (s.recording) rec.textContent = s.stopping ? 'SAVING' : `● REC ${String(Math.floor(s.elapsed / 60)).padStart(2, '0')}:${String(s.elapsed % 60).padStart(2, '0')}`;
  const state = cam.pc?.connectionState;
  const off = el.querySelector('.off');
  off.hidden = state === 'connected';
  off.textContent = !cam.pc ? 'Stream off. Press Watch to see this camera.'
    : state === 'failed' ? 'The feed could not connect. Put the laptop on the same Wi-Fi or hotspot as the phone, then press Watch.'
      : 'Connecting the feed…';
  el.querySelector('[data-act=watch]').disabled = Boolean(cam.pc) && state !== 'failed';
  el.querySelector('[data-act=unwatch]').disabled = !cam.pc;
  el.querySelector('[data-act=record]').disabled = Boolean(s.recording) || s.can_record === false;
  el.querySelector('[data-act=stop]').disabled = !s.recording || s.stopping;
  el.querySelector('[data-act=retry]').disabled = !s.uploads_pending;
  const turn = viewTurn(cam);
  const box = el.querySelector('.video');
  for (const r of [90, 180, 270]) box.classList.toggle('r' + r, turn === r);
  const ls = el.querySelector('[data-act=letter]');
  if (cam.letter && document.activeElement !== ls) ls.value = cam.letter;
  ls.disabled = Boolean(s.recording);
}

// ------------------------------------------------------------------ laptop runs the rig
//
// The laptop decides each phone's camera letter and the rig's quality. A phone keeps its letter
// across reconnects (remembered by phone name); a new phone gets the first free letter. Any phone
// whose letter or quality differs from the laptop's is set again, between takes.

const LETTERS_KEY = 'varbox.monitor.letters';
const ROTATE_KEY = 'varbox.monitor.rotation';
const savedRotation = () => { try { return JSON.parse(localStorage.getItem(ROTATE_KEY) || '{}'); } catch (err) { return {}; } };

/** The view's turn for a phone: the one chosen, else upright for a portrait picture. */
function viewTurn(cam) {
  const chosen = savedRotation()[cam.name];
  if (typeof chosen === 'number') return chosen;
  const a = cam.status?.actual || {};
  return a.height > a.width ? 270 : 0;
}

function rotateView(id) {
  const cam = cams.get(id);
  if (!cam) return;
  const next = (viewTurn(cam) + 90) % 360;
  localStorage.setItem(ROTATE_KEY, JSON.stringify({ ...savedRotation(), [cam.name]: next }));
  render(id);
}
const savedLetters = () => { try { return JSON.parse(localStorage.getItem(LETTERS_KEY) || '{}'); } catch (err) { return {}; } };

function setLetter(id, letter) {
  const cam = cams.get(id);
  if (!cam) return;
  cam.letter = letter;
  localStorage.setItem(LETTERS_KEY, JSON.stringify({ ...savedLetters(), [cam.name]: letter }));
  // Another phone on the same letter moves to the first free one.
  for (const [other, c] of cams) {
    if (other !== id && c.letter === letter) c.letter = freeLetter(other);
  }
  for (const [cid] of cams) enforce(cid, true);
}

function freeLetter(exceptId) {
  const used = new Set([...cams].filter(([id]) => id !== exceptId).map(([, c]) => c.letter));
  return 'ABCDEF'.split('').find((l) => !used.has(l)) || 'F';
}

/** Push the laptop's letter and quality to one phone if it differs (at most every 4 s). */
function enforce(id, force = false) {
  const cam = cams.get(id);
  const s = cam?.status;
  if (!s || s.recording) return;
  if (!cam.letter) {
    const remembered = savedLetters()[cam.name];
    const want = remembered || s.letter;
    const taken = [...cams].some(([o, c]) => o !== id && c.letter === want);
    cam.letter = want && !taken ? want : freeLetter(id);
  }
  const now = performance.now();
  if (!force && now - (cam.enforcedAt || 0) < 4000) return;
  const q = chosenQuality();
  let sent = false;
  if (s.letter !== cam.letter) { send(id, { type: 'letter', letter: cam.letter }); sent = true; }
  if (q.res && (s.res !== q.res || s.fps !== q.fps) && (s.supports || []).some((o) => o.res === q.res && o.fps.includes(q.fps))) {
    send(id, { type: 'quality', ...q });
    sent = true;
  }
  if (sent) cam.enforcedAt = now;
}

const mb = (b) => (b / 1e6).toFixed(1);

/** A recording id unique to this press of Record: the take name plus the time. */
function recordingId(take) {
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\..+/, '');
  return `${take}_${stamp}`.replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 80);
}

/** Qualities every online camera supports, best first. */
function commonQualities() {
  const list = [...cams.values()].map((c) => c.status?.supports).filter((x) => Array.isArray(x) && x.length);
  if (!list.length || list.length < cams.size) return [];
  const out = [];
  for (const q of list[0]) {
    for (const f of q.fps) {
      if (list.every((sup) => sup.some((o) => o.res === q.res && o.fps.includes(f)))) out.push({ res: q.res, fps: f });
    }
  }
  return out.sort((a, b) => b.res - a.res || b.fps - a.fps);
}

function chosenQuality() {
  const v = $('#quality').value;
  if (!v) return {};
  const [res, fps] = v.split('-');
  return { res, fps: Number(fps) };
}

let qualityKey = '';
function renderQuality() {
  const common = commonQualities();
  const key = JSON.stringify(common);
  const sel = $('#quality');
  if (key !== qualityKey) {
    qualityKey = key;
    const keep = sel.value || localStorage.getItem('varbox.monitor.quality') || '';
    const minFree = Math.min(...[...cams.values()].map((c) => c.status?.free_bytes ?? Infinity));
    sel.innerHTML = common.length ? common.map((q) => {
      const rate = BITRATE[`${q.res}-${q.fps}`] || 0;
      const mbMin = rate / 8 / 1e6 * 60;
      const mins = Number.isFinite(minFree) && rate ? ` · ${(minFree / (rate / 8) / 60).toFixed(1)} min on the phone with least space` : '';
      return `<option value="${q.res}-${q.fps}">${q.res}p ${q.fps} fps · ${Math.round(mbMin)} MB/min${mins}</option>`;
    }).join('') : '<option value="">Waiting for cameras…</option>';
    const fallback = common.find((q) => Number(q.res) <= 1080) || common[0];
    sel.value = common.some((q) => `${q.res}-${q.fps}` === keep) ? keep : fallback ? `${fallback.res}-${fallback.fps}` : '';
  }
  $('#applyq').disabled = !common.length || [...cams.values()].some((c) => c.status?.recording);
  // The cameras of one take must match; say so when they do not.
  const settings = [...cams.values()].map((c) => c.status && `${c.status.res}-${c.status.fps}`).filter(Boolean);
  const mixed = new Set(settings).size > 1;
  const want = sel.value;
  const off = want && settings.some((x) => x !== want);
  $('#qnote').hidden = !(mixed || off);
  $('#qnote').textContent = mixed
    ? 'The cameras are on different qualities; the laptop is setting them to the one chosen above.'
    : 'The laptop is setting the cameras to the quality chosen above.';
}

// The phone's bitrates, for the MB-per-minute figures (kept in step with camera.js).
const BITRATE = {
  '2160-60': 50e6, '2160-30': 35e6, '1440-60': 24e6, '1440-30': 16e6, '1080-60': 16e6, '1080-30': 10e6,
  '720-60': 8e6, '720-30': 5e6, '480-60': 4e6, '480-30': 2.5e6,
};

$('#quality').onchange = () => {
  localStorage.setItem('varbox.monitor.quality', $('#quality').value);
  renderQuality();
  for (const id of cams.keys()) enforce(id, true);
};
$('#applyq').onclick = () => {
  const q = chosenQuality();
  if (!q.res) return;
  for (const id of cams.keys()) send(id, { type: 'quality', ...q });
  flush();
};

function renderBar() {
  const list = [...cams.values()];
  const any = list.length > 0;
  $('#empty').hidden = any;
  const letters = list.map((c) => c.status?.letter).filter(Boolean);
  const clash = new Set(letters).size < letters.length;
  $('#rec').disabled = !any || clash || list.every((c) => c.status?.recording);
  $('#rec').title = clash ? 'Two phones share a camera letter; the laptop is fixing it.' : '';
  $('#stopall').disabled = !list.some((c) => c.status?.recording && !c.status?.stopping);
}

$('#rec').onclick = () => {
  const take = $('#take').value.trim();
  if (!take) { $('#take').focus(); return; }
  const q = chosenQuality();
  // One recording per press: its own id, and the number of cameras it waits for.
  const recUid = recordingId(take);
  for (const [id, cam] of cams) send(id, { type: 'record', take, rec_uid: recUid, expected: cams.size, letter: cam.letter, rotation: viewTurn(cam), ...q });
  flush();
};
$('#stopall').onclick = () => { for (const id of cams.keys()) send(id, { type: 'stop' }); flush(); };
$('#watchall').onclick = () => { for (const id of cams.keys()) watch(id); };
$('#unwatchall').onclick = () => { for (const id of cams.keys()) unwatch(id); };

// ------------------------------------------------------------------ rig link

let wake = null;
async function poll() {
  const signals = outbox.splice(0);
  try {
    const res = await fetch('/api/monitor/peer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Varbox': '1' },
      body: JSON.stringify({ session, signals }),
      cache: 'no-store',
      credentials: 'same-origin',
    });
    if (res.status === 401) { location.href = '/login'; return; }
    if (!res.ok) throw new Error('poll ' + res.status);
    const out = await res.json();
    const phones = out.peers.filter((p) => !p.monitor);
    $('#net').textContent = phones.length ? `${phones.length} camera${phones.length > 1 ? 's' : ''} online` : 'Waiting for cameras';
    for (const p of phones) if (!cams.has(p.session)) addCard(p);
    for (const [id, cam] of cams) {
      if (!phones.some((p) => p.session === id)) {
        cam.pc?.close();
        cam.el.remove();
        cams.delete(id);
      }
    }
    for (const msg of out.inbox) {
      const cam = cams.get(msg.from);
      const d = msg.data || {};
      if (!cam) continue;
      if (d.type === 'status') cam.status = d;
      if (d.type === 'watching' && cam.pc && !cam.answered) {
        cam.answered = true;
        await cam.pc.setRemoteDescription({ type: 'answer', sdp: d.sdp }).catch(() => {});
      }
      render(msg.from);
    }
    // A request that got no answer (the phone reloaded, or a poll was lost) is asked again.
    for (const [id, cam] of cams) {
      if (cam.pc && !cam.answered && performance.now() - cam.askedAt > 12000) watch(id);
      render(id);
    }
    renderQuality();
    for (const id of cams.keys()) enforce(id);
    renderBar();
  } catch (err) {
    outbox.unshift(...signals);
    $('#net').textContent = 'Cannot reach VAR Box. Retrying…';
  }
}

async function flush() {
  if (wake) wake();
}

(async function loop() {
  for (;;) {
    await poll();
    await new Promise((r) => { wake = r; setTimeout(r, POLL_MS); });
    wake = null;
  }
})();
