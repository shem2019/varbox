// VAR Box web camera: any phone records for the rig from a link, with every frame stamped on a
// clock shared with the other phones, and the take kept on the phone until it has uploaded.

import { RigClock } from '/assets/camera/peer.js';
import { Uploader } from '/assets/camera/upload.js';

const TOKEN_KEY = 'varbox.camera.token';
const PREFS_KEY = 'varbox.camera.prefs';
const $ = (sel) => document.querySelector(sel);

const state = {
  token: null,
  phone: null,
  stream: null,
  clock: null,
  worker: null,
  recording: false,
  stopping: false,
  wakeLock: null,
  procTrack: null,
  procAudio: null,
  rvfcActive: false,
  started: 0,
  take: null,
  uploader: null,
};

function load(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback; } catch (err) { return fallback; }
}
function save(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch (err) { /* private mode */ }
}

function prefs() {
  return {
    letter: $('#letter').value,
    take: $('#take').value.trim(),
    res: $('#res').value,
    fps: Number($('#fps').value),
  };
}

const RES = { '2160': [3840, 2160], '1440': [2560, 1440], '1080': [1920, 1080], '720': [1280, 720], '480': [854, 480] };
const BITRATE = {
  '2160-60': 50e6, '2160-30': 35e6, '1440-60': 24e6, '1440-30': 16e6, '1080-60': 16e6, '1080-30': 10e6,
  '720-60': 8e6, '720-30': 5e6, '480-60': 4e6, '480-30': 2.5e6,
};
const CODECS = ['avc1.640033', 'avc1.64002A', 'avc1.640028', 'avc1.4D4028', 'avc1.42E028', 'avc1.42E01F'];

/**
 * The qualities this phone can record: the camera must deliver the size and frame rate, and the
 * phone's H.264 encoder must accept them. The laptop offers only what every camera supports.
 */
async function detectSupport() {
  const track = state.stream?.getVideoTracks()[0];
  const caps = typeof track?.getCapabilities === 'function' ? track.getCapabilities() : {};
  const long = Math.max(caps.width?.max || 0, caps.height?.max || 0);
  const short = Math.min(caps.width?.max || 0, caps.height?.max || 0);
  const maxFps = caps.frameRate?.max || 30;
  const out = [];
  for (const res of Object.keys(RES).sort((a, b) => b - a)) {
    const [w, h] = RES[res];
    if (long ? long < w || short < h : Number(res) > 1080) continue;
    const fps = [];
    for (const f of [30, 60]) {
      // 30 fps is always offered (a camera that tops out lower records what it gives); 60 only
      // where the camera reaches it.
      if (f === 60 && maxFps < 59.5) continue;
      let ok = !('VideoEncoder' in window);
      for (const codec of CODECS) {
        if (ok) break;
        try { ok = (await VideoEncoder.isConfigSupported({ codec, width: w, height: h, bitrate: BITRATE[`${res}-${f}`], framerate: f })).supported; } catch (err) { /* next */ }
      }
      if (ok) fps.push(f);
    }
    if (fps.length) out.push({ res, fps });
  }
  state.supports = out.length ? out : [{ res: '720', fps: [30] }];
  fillQualityMenus();
}

/** Rebuild the Quality and Frame rate menus from what this phone supports, keeping the choice. */
function fillQualityMenus() {
  const list = state.supports || [];
  const resSel = $('#res');
  const fpsSel = $('#fps');
  const keepRes = resSel.value;
  resSel.innerHTML = list.map((q) => `<option value="${q.res}">${q.res}p</option>`).join('');
  resSel.value = list.some((q) => q.res === keepRes) ? keepRes : (list.find((q) => Number(q.res) <= 1080) || list[0]).res;
  const fpsList = (list.find((q) => q.res === resSel.value) || { fps: [30] }).fps;
  const keepFps = fpsSel.value;
  fpsSel.innerHTML = fpsList.map((f) => `<option value="${f}">${f} fps</option>`).join('');
  fpsSel.value = fpsList.includes(Number(keepFps)) ? keepFps : String(fpsList[0]);
}

/** Switch quality (from this page or the laptop); reopens the camera between takes only. */
async function applyQuality(res, fps) {
  if (state.recording) return false;
  const q = (state.supports || []).find((x) => x.res === String(res));
  if (!q || !q.fps.includes(Number(fps))) return false;
  if ($('#res').value === String(res) && $('#fps').value === String(fps) && state.stream) return true;
  $('#res').value = String(res);
  fillQualityMenus();
  $('#fps').value = String(fps);
  save(PREFS_KEY, prefs());
  await openCamera();
  return true;
}

/** Which route this browser has for per-frame capture times, best first. */
function captureRoute() {
  if ('MediaStreamTrackProcessor' in window && 'VideoEncoder' in window) return 'videoframe';
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype && 'VideoEncoder' in window && 'VideoFrame' in window) return 'rvfc';
  return null;
}

function renderCapabilities() {
  const rows = [
    ['Frame stamps from the camera (MediaStreamTrackProcessor)', 'MediaStreamTrackProcessor' in window],
    ['Frame callback (requestVideoFrameCallback)', 'requestVideoFrameCallback' in HTMLVideoElement.prototype],
    ['Video encoder (WebCodecs)', 'VideoEncoder' in window],
    ['Audio encoder (WebCodecs)', 'AudioEncoder' in window],
    ['Phone storage (Origin Private File System)', Boolean(navigator.storage?.getDirectory)],
    ['Keep screen on (Wake Lock)', 'wakeLock' in navigator],
  ];
  $('#caps').innerHTML = rows.map(([label, ok]) => `<li class="${ok ? 'ok' : 'no'}">${ok ? '✓' : '✗'} ${label}</li>`).join('');
  const route = captureRoute();
  $('#route').textContent = route === 'videoframe'
    ? 'This browser stamps every frame from the camera.'
    : route === 'rvfc'
      ? 'This browser stamps frames as they reach the page. The sync test shows how close that is.'
      : 'This browser cannot stamp frames yet, so it cannot record for the rig. Use Chrome on Android.';
  $('#record').disabled = !route;
}

// ------------------------------------------------------------------ sign-in

async function signIn() {
  const fromLink = location.hash.length > 1 ? location.hash.slice(1) : '';
  if (/^[a-f0-9]{48}$/.test(fromLink)) {
    save(TOKEN_KEY, fromLink);
    history.replaceState(null, '', location.pathname);
  }
  state.token = load(TOKEN_KEY, null);
  if (!state.token) {
    $('#who').textContent = 'Not signed in';
    showNote('Open this page by scanning the camera QR on the dashboard (Team → Add a phone).', 'warn');
    return false;
  }
  const res = await fetch('/api/phone/ping', { headers: { Authorization: 'Bearer ' + state.token }, cache: 'no-store' }).catch(() => null);
  if (res && res.status === 401) {
    showNote('This phone was revoked. Add it again on the Team page and scan the new QR.', 'warn');
    return false;
  }
  if (res && res.ok) {
    state.phone = (await res.json()).phone;
    $('#who').textContent = state.phone.name;
    const letter = /([A-F])$/i.exec(state.phone.name || '');
    if (letter && !load(PREFS_KEY, null)) $('#letter').value = letter[1].toUpperCase();
  } else {
    $('#who').textContent = 'Offline';
  }
  return true;
}

function showNote(text, kind = '') {
  const n = $('#note');
  n.textContent = text;
  n.className = 'note ' + kind;
  n.hidden = !text;
}

// ------------------------------------------------------------------ clock

function renderClock() {
  const el = $('#sync');
  const c = state.clock;
  if (!c || !c.ready) { el.textContent = 'Measuring the clock…'; el.className = 'sync'; return; }
  const others = c.cameras.filter((p) => p.session !== c.session).length;
  const halfFrame = 500 / prefs().fps;
  const u = c.uncertainty;
  let text;
  let good;
  if (c.mode === 'reference') {
    text = others ? `Clock reference for the rig (${others} other phone${others > 1 ? 's' : ''} joined)` : 'Clock reference for the rig. Open the camera on the other phones.';
    good = true;
  } else if (c.mode === 'peer') {
    good = u <= halfFrame;
    text = `Synced to ${c.referenceName || 'the reference phone'} ±${u.toFixed(1)} ms`;
  } else {
    good = u <= halfFrame;
    text = `Server clock ±${u.toFixed(0)} ms. Put the phones on the same Wi-Fi to sync them directly.`;
  }
  el.textContent = text;
  el.className = 'sync ' + (good ? 'good' : 'bad');
}

// ------------------------------------------------------------------ laptop monitor
//
// The dashboard's /monitor page joins the rig link from a laptop. It asks each camera for a live
// feed (a small WebRTC video stream over the local network), and starts and stops takes, so a
// phone mounted high up never needs touching. Each camera reports its state back every 2 s.

const watchers = new Map(); // monitor session → RTCPeerConnection
let lastStatus = 0;

async function onMonitorCommand(from, data) {
  if (data.type === 'watch' && typeof data.sdp === 'string') {
    watchers.get(from)?.close();
    const pc = new RTCPeerConnection({ iceServers: [] });
    watchers.set(from, pc);
    pc.onconnectionstatechange = () => {
      if (['failed', 'closed'].includes(pc.connectionState) && watchers.get(from) === pc) watchers.delete(from);
    };
    if (!state.stream) await openCamera();
    const track = state.stream.getVideoTracks()[0];
    await pc.setRemoteDescription({ type: 'offer', sdp: data.sdp });
    const tr = pc.getTransceivers().find((t) => t.receiver.track?.kind === 'video');
    if (tr) { tr.direction = 'sendonly'; await tr.sender.replaceTrack(track); } else pc.addTrack(track, state.stream);
    await pc.setLocalDescription(await pc.createAnswer());
    // Keep the feed light, so the phone's encoder stays free for the recording.
    const sender = pc.getSenders().find((x) => x.track?.kind === 'video');
    if (sender) {
      const params = sender.getParameters();
      params.encodings = params.encodings?.length ? params.encodings : [{}];
      const h = track.getSettings().height || 720;
      params.encodings[0].scaleResolutionDownBy = Math.max(1, h / 360);
      params.encodings[0].maxBitrate = 600000;
      params.encodings[0].maxFramerate = 15;
      await sender.setParameters(params).catch(() => {});
      if (state.recording) setFeedLight(true);
    }
    await new Promise((resolve) => {
      if (pc.iceGatheringState === 'complete') return resolve();
      pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState === 'complete') resolve(); });
      setTimeout(resolve, 3000);
    });
    state.clock.send(from, { type: 'watching', sdp: pc.localDescription.sdp });
    showNote('The laptop is watching this camera.');
  } else if (data.type === 'unwatch') {
    watchers.get(from)?.close();
    watchers.delete(from);
    if (!watchers.size) showNote('');
  } else if (data.type === 'quality') {
    const ok = await applyQuality(data.res, data.fps).catch(() => false);
    if (!ok && !state.recording) showNote(`This phone cannot record ${data.res}p at ${data.fps} fps.`, 'warn');
    await reconnectWatchers();
  } else if (data.type === 'letter') {
    if (!state.recording && /^[A-F]$/.test(data.letter || '')) {
      $('#letter').value = data.letter;
      save(PREFS_KEY, prefs());
    }
  } else if (data.type === 'retry') {
    state.uploader?.retryNow();
  } else if (data.type === 'record') {
    if (typeof data.take === 'string' && data.take.trim()) $('#take').value = data.take.trim().slice(0, 60);
    if (!state.recording && /^[A-F]$/.test(data.letter || '')) $('#letter').value = data.letter;
    if (!state.recording) state.rotation = [0, 90, 180, 270].includes(data.rotation) ? data.rotation : 0;
    // The laptop names the take's recording and says how many cameras it started.
    if (!state.recording) {
      state.nextRec = typeof data.rec_uid === 'string' && /^[A-Za-z0-9_.~-]{1,80}$/.test(data.rec_uid)
        ? { uid: data.rec_uid, expected: Math.max(1, Math.min(6, Number(data.expected) || 2)) } : null;
    }
    if (!state.recording && data.res) {
      const ok = await applyQuality(data.res, data.fps).catch(() => false);
      if (!ok) { showNote(`This phone cannot record ${data.res}p at ${data.fps} fps.`, 'warn'); sendStatus(true); return; }
      await reconnectWatchers();
    }
    if (!state.recording) await startTake().catch((err) => { state.clock?.unlock(); showNote(err.message, 'warn'); });
  } else if (data.type === 'stop') {
    stopTake(false);
  }
  sendStatus(true);
}

function sendStatus(now = false) {
  if (!state.screenLock || state.screenLock.released) keepScreenOn();
  const c = state.clock;
  if (!c || !c.monitors.length) return;
  if (!now && performance.now() - lastStatus < 2000) return;
  lastStatus = performance.now();
  const q = state.uploader?.queue || [];
  const st = state.uploader?.status || {};
  const pending = q.filter((e) => !e.done);
  const up = pending.map((e) => st[e.name]).find((x) => x && x.state === 'uploading');
  const track = state.stream?.getVideoTracks()[0];
  const actual = track ? track.getSettings() : {};
  const status = {
    supports: state.supports || [],
    screen_on: Boolean(state.screenLock && !state.screenLock.released),
    landscape_locked: Boolean(state.landscapeLocked),
    last_take: state.lastTake || null,
    error: state.lastError || null,
    res: $('#res').value,
    fps: Number($('#fps').value),
    bitrate: BITRATE[`${$('#res').value}-${$('#fps').value}`] || 0,
    actual: { width: actual.width || 0, height: actual.height || 0, fps: Math.round(actual.frameRate || 0) },
    free_bytes: state.freeBytes ?? null,
    uploads: q.slice(-4).map((e) => {
      const x = st[e.name] || {};
      return {
        name: e.name, size: e.size, done: Boolean(e.done), error: e.error || x.error || null,
        state: e.done ? (e.error ? 'failed' : 'uploaded') : x.state || 'queued',
        sent: e.done ? e.size : x.sent || 0, rate: x.rate || 0, attempt: x.attempt || 0, retry_at: x.retry_at || null,
      };
    }),
    type: 'status',
    name: state.phone?.name || '',
    letter: $('#letter').value,
    take: $('#take').value.trim(),
    recording: state.recording,
    stopping: state.stopping,
    elapsed: state.recording ? Math.floor((performance.now() - state.started) / 1000) : 0,
    stats: $('#stats').textContent,
    clock: $('#sync').textContent,
    clock_good: $('#sync').classList.contains('good'),
    settings: $('#actual').textContent,
    storage: $('#storage').textContent,
    uploads_pending: pending.length,
    upload_pct: up ? up.pct || 0 : null,
    uploads_done: q.filter((e) => e.done && !e.error).length,
    can_record: captureRoute() !== null,
  };
  for (const m of c.monitors) c.send(m.session, status);
}

function startClock() {
  state.clock = new RigClock(state.token);
  state.clock.onCommand = onMonitorCommand;
  state.clock.onChange((m) => {
    renderClock();
    if (m) state.worker?.postMessage({ type: 'clock', measurement: m });
    else sendStatus();
  });
  renderClock();
  state.clock.start().catch(() => {
    $('#sync').textContent = 'Cannot reach VAR Box to measure the clock.';
    $('#sync').className = 'sync bad';
  });
}

// ------------------------------------------------------------------ camera

async function openCamera() {
  const { res, fps } = prefs();
  const [width, height] = RES[res];
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: 'environment' }, width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: fps } },
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  }).catch(() => navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: 'environment' }, width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: fps } },
  }));
  const video = $('#preview');
  video.srcObject = state.stream;
  await video.play().catch(() => {});
  renderSettings();
  await reconnectWatchers();
}

/**
 * The live feed shares the phone's video encoder with the recording. During a take it drops to a
 * thumbnail (240p, 5 fps) so the recording keeps every frame; it returns to full after.
 */
function setFeedLight(light) {
  for (const pc of watchers.values()) {
    const sender = pc.getSenders().find((x) => x.track?.kind === 'video');
    if (!sender) continue;
    const params = sender.getParameters();
    if (!params.encodings?.length) continue;
    const h = sender.track.getSettings().height || 720;
    const w = sender.track.getSettings().width || 1280;
    params.encodings[0].scaleResolutionDownBy = Math.max(1, Math.min(w, h) / (light ? 240 : 360));
    params.encodings[0].maxFramerate = light ? 5 : 15;
    params.encodings[0].maxBitrate = light ? 150000 : 600000;
    sender.setParameters(params).catch(() => {});
  }
}

/** Point every live feed to the laptop at the current camera track (after a quality change). */
async function reconnectWatchers() {
  const track = state.stream?.getVideoTracks()[0];
  if (!track) return;
  for (const pc of watchers.values()) {
    const sender = pc.getSenders().find((x) => x.track?.kind === 'video' || x.track === null);
    if (sender && sender.track !== track) {
      await sender.replaceTrack(track).catch(() => {});
      const params = sender.getParameters();
      if (params.encodings?.length) {
        params.encodings[0].scaleResolutionDownBy = Math.max(1, (track.getSettings().height || 720) / 360);
        sender.setParameters(params).catch(() => {});
      }
    }
  }
}

/** Lock exposure, focus and white balance where the camera allows it; return what held. */
async function lockCamera(track) {
  const caps = typeof track.getCapabilities === 'function' ? track.getCapabilities() : {};
  const now = track.getSettings();
  const wanted = [];
  if (caps.exposureMode?.includes('manual') && now.exposureTime) wanted.push(['exposure', { exposureMode: 'manual', exposureTime: now.exposureTime }]);
  if (caps.focusMode?.includes('manual') && now.focusDistance !== undefined) wanted.push(['focus', { focusMode: 'manual', focusDistance: now.focusDistance }]);
  else if (caps.focusMode?.includes('single-shot')) wanted.push(['focus', { focusMode: 'single-shot' }]);
  if (caps.whiteBalanceMode?.includes('manual') && now.colorTemperature) wanted.push(['white_balance', { whiteBalanceMode: 'manual', colorTemperature: now.colorTemperature }]);
  const locked = [];
  const refused = [];
  for (const [name, constraint] of wanted) {
    try { await track.applyConstraints({ advanced: [constraint] }); locked.push(name); } catch (err) { refused.push(name); }
  }
  for (const name of ['exposure', 'focus', 'white_balance']) {
    if (!locked.includes(name) && !refused.includes(name)) refused.push(name);
  }
  return { locked, refused };
}

function renderSettings() {
  const track = state.stream?.getVideoTracks()[0];
  if (!track) return;
  const s = track.getSettings();
  $('#actual').textContent = `${s.width}×${s.height} at ${Math.round(s.frameRate || 0)} fps`;
}

// ------------------------------------------------------------------ recording

function takeName(p) {
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\..+/, '');
  return `${p.take}_${p.letter}_${stamp}`.replace(/[^A-Za-z0-9_-]+/g, '_');
}

async function startTake() {
  const route = captureRoute();
  if (!route || state.recording) return;
  const p = prefs();
  if (!p.take) { showNote('Give the take a name. Every camera of one take uses the same name.', 'warn'); return; }
  save(PREFS_KEY, p);
  showNote('');
  if (!state.stream) await openCamera();
  const videoTrack = state.stream.getVideoTracks()[0];
  const audioTrack = state.stream.getAudioTracks()[0] || null;
  const locks = await lockCamera(videoTrack);
  const settings = videoTrack.getSettings();
  navigator.storage.persist?.().catch(() => {});
  try { state.wakeLock = await navigator.wakeLock?.request('screen'); } catch (err) { state.wakeLock = null; }

  const name = takeName(p);
  const [width, height] = RES[p.res];
  state.clock.lock();
  state.take = {
    name, ...p, startAt: state.clock.now(), cameraFps: Math.round(settings.frameRate || p.fps),
    recUid: state.nextRec?.uid || p.take, expected: state.nextRec?.expected || 2,
  };
  state.nextRec = null;
  const worker = new Worker(document.body.dataset.worker, { type: 'module' });
  state.worker = worker;
  worker.onmessage = (e) => onWorker(e.data);
  const meta = {
    recording_id: p.take,
    round: '',
    camera: p.letter,
    device: navigator.userAgent,
    width,
    height,
    start_at_ms: state.take.startAt,
    settings: { width, height, fps: p.fps },
    applied: { ...settings, locked: locks.locked, refused: locks.refused },
    capture_route: route,
    rotation: state.rotation || 0,
    clock: { mode: state.clock.mode, reference: state.clock.referenceName, reference_session: state.clock.reference },
  };
  const msg = {
    type: 'start', name, meta, fps: p.fps, bitrate: BITRATE[`${p.res}-${p.fps}`],
    mainTimeOrigin: performance.timeOrigin, clockHistory: state.clock.history, audio: Boolean(audioTrack),
  };
  if (route === 'videoframe') {
    state.procTrack = videoTrack.clone();
    const vp = new MediaStreamTrackProcessor({ track: state.procTrack });
    const transfer = [vp.readable];
    msg.videoReadable = vp.readable;
    if (audioTrack && 'AudioEncoder' in window) {
      state.procAudio = audioTrack.clone();
      const ap = new MediaStreamTrackProcessor({ track: state.procAudio });
      msg.audioReadable = ap.readable;
      transfer.push(ap.readable);
    } else {
      msg.audio = false;
    }
    worker.postMessage(msg, transfer);
  } else {
    msg.audio = false;
    worker.postMessage(msg);
  }
  state.recording = true;
  state.lastError = null;
  setFeedLight(true);
  state.started = performance.now();
  document.body.classList.add('recording');
  $('#record').textContent = 'Stop';
  tick();
}

/** Safari route: stamp each frame as it reaches the page and hand it to the worker. */
function startRvfc() {
  const video = $('#preview');
  state.rvfcActive = true;
  const step = (now, md) => {
    if (!state.rvfcActive) return;
    const capture = typeof md.captureTime === 'number' ? performance.timeOrigin + md.captureTime : null;
    const local = capture ?? performance.timeOrigin + (md.presentationTime ?? now);
    try {
      const frame = new VideoFrame(video, { timestamp: Math.round(local * 1000) });
      state.worker.postMessage({ type: 'frame', frame, captureLocal: local, source: capture ? 'web-rvfc-capture' : 'web-arrival' }, [frame]);
    } catch (err) { /* a frame not ready yet is skipped */ }
    video.requestVideoFrameCallback(step);
  };
  video.requestVideoFrameCallback(step);
}

function onWorker(m) {
  if (m.type === 'started') {
    if (captureRoute() === 'rvfc') startRvfc();
  } else if (m.type === 'progress') {
    $('#stats').textContent = `${m.frames} frames · ${(m.size / 1e6).toFixed(1)} MB${m.dropped ? ` · ${m.dropped} dropped` : ''}`;
  } else if (m.type === 'done') {
    finishTake(m);
  } else if (m.type === 'error') {
    state.lastError = m.message;
    showNote('Recording problem: ' + m.message, 'warn');
    sendStatus(true);
  }
}

function stopTake(interrupted = false) {
  if (!state.recording || state.stopping) return;
  state.stopping = true;
  if (state.take) state.take.stopAt = state.clock.now();
  state.rvfcActive = false;
  $('#record').textContent = 'Saving…';
  $('#record').disabled = true;
  state.worker.postMessage({ type: 'stop', interrupted });
}

function finishTake(m) {
  state.clock.unlock();
  const t = state.take;
  state.procTrack?.stop();
  state.procAudio?.stop();
  state.procTrack = null;
  state.procAudio = null;
  state.wakeLock?.release().catch(() => {});
  state.wakeLock = null;
  state.worker.terminate();
  state.worker = null;
  state.recording = false;
  state.stopping = false;
  setFeedLight(false);
  const secs = state.take?.startAt ? ((state.take.stopAt || state.clock.now()) - state.take.startAt) / 1000 : 0;
  state.lastTake = {
    name: m.name, frames: m.written ?? m.frames, size: m.size, dropped: m.dropped || 0, resized: m.resized || 0,
    seconds: Math.round(secs * 10) / 10, fps: state.take?.cameraFps || Number($('#fps').value), error: state.lastError,
    interrupted: Boolean(m.sidecar?.interrupted),
  };
  document.body.classList.remove('recording');
  $('#record').textContent = 'Record';
  $('#record').disabled = false;
  $('#stats').textContent = `Saved ${m.frames} frames (${(m.size / 1e6).toFixed(1)} MB), stamps: ${m.sidecar.frame_times_source}`;
  state.uploader.add({
    name: m.name, rec_uid: t.recUid || t.take, letter: t.letter, fps: t.fps, title: t.take,
    expected_cameras: t.expected || 2, device: navigator.userAgent.slice(0, 120), size: m.size,
  });
  renderUploads();
  refreshStorage();
}

function tick() {
  if (!state.recording) return;
  const s = Math.floor((performance.now() - state.started) / 1000);
  $('#timer').textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  setTimeout(tick, 250);
}

// ------------------------------------------------------------------ storage and uploads

async function refreshStorage() {
  try {
    const { quota, usage } = await navigator.storage.estimate();
    const free = quota - usage;
    state.freeBytes = free;
    $('#storage').textContent = free < 1e9 ? `${Math.round(free / 1e6)} MB free for takes` : `${(free / 1e9).toFixed(1)} GB free for takes`;
  } catch (err) { $('#storage').textContent = ''; }
}

function renderUploads(status = state.uploader?.status || {}) {
  const q = state.uploader?.queue || [];
  const recent = q.slice(-6).reverse();
  const mb = (b) => (b / 1e6).toFixed(1);
  $('#uploads').innerHTML = recent.length ? recent.map((e) => {
    const s = status[e.name] || {};
    let label;
    if (e.done) label = e.error ? 'Failed: ' + e.error : 'Uploaded ✓';
    else if (s.state === 'uploading') label = `${s.pct || 0}% · ${mb(s.sent || 0)} of ${mb(e.size)} MB${s.rate ? ` · ${(s.rate * 8 / 1e6).toFixed(1)} Mbit/s` : ''}`;
    else if (s.state === 'waiting') label = `${s.error || 'Waiting'} · retrying${s.retry_at ? ' in ' + Math.max(0, Math.round((s.retry_at - Date.now()) / 1000)) + ' s' : ''}`;
    else label = s.state === 'connecting' ? 'Connecting…' : 'Waiting to upload';
    return `<li><span class="mono">${e.name}</span><span>${label}</span></li>`;
  }).join('') : '<li class="muted">No takes yet.</li>';
}

// ------------------------------------------------------------------ landscape
//
// The rig films in landscape. Chrome turns the camera picture to match the screen, so a phone
// held sideways with auto-rotate off records a sideways, portrait picture. The page locks the
// screen to landscape: the installed app can do it at once; in the browser it needs one tap
// (fullscreen first). A lock also stops a mid-take rotation from changing the frame size.

const isLandscape = () => (screen.orientation?.type || '').startsWith('landscape') || innerWidth > innerHeight;

async function lockLandscape(fromTap = false) {
  // Turning the screen mid-take would change the picture's shape; only between takes.
  if (state.recording) return;
  try {
    if (fromTap && !document.fullscreenElement && document.documentElement.requestFullscreen) {
      await document.documentElement.requestFullscreen({ navigationUI: 'hide' }).catch(() => {});
    }
    await screen.orientation.lock('landscape');
    state.landscapeLocked = true;
  } catch (err) {
    state.landscapeLocked = false;
  }
  renderLandscape();
}

function renderLandscape() {
  $('#landscape').hidden = Boolean(state.landscapeLocked);
  $('#landscape').textContent = isLandscape()
    ? 'Tap here to lock the camera to landscape, so the picture stays level if the phone turns'
    : 'Tap here, then turn the phone sideways: locks the camera to landscape';
}

// ------------------------------------------------------------------ boot

/** A mounted phone must not lock: that would end a take, pause uploads and drop the feed. */
async function keepScreenOn() {
  if (state.screenLock && !state.screenLock.released) return;
  try {
    state.screenLock = await navigator.wakeLock?.request('screen');
    // The system can drop the lock (battery saver, a call); take it back as soon as the page shows.
    state.screenLock?.addEventListener('release', () => { if (!document.hidden) setTimeout(keepScreenOn, 1000); });
  } catch (err) { state.screenLock = null; }
}

async function boot() {
  const p = load(PREFS_KEY, null);
  if (p) {
    $('#letter').value = p.letter || 'A';
    $('#take').value = p.take || '';
    $('#res').value = p.res || '1080';
    $('#fps').value = String(p.fps || 30);
  }
  if (!$('#take').value) $('#take').value = 'sync-' + new Date().toISOString().slice(0, 10).replace(/-/g, '');
  renderCapabilities();
  const ok = await signIn();
  if (!ok) { $('#record').disabled = true; return; }
  state.uploader = new Uploader(state.token, renderUploads);
  renderUploads();
  state.uploader.run();
  refreshStorage();
  startClock();
  openCamera().then(detectSupport).catch((err) => showNote('The camera did not open: ' + err.message, 'warn'));
  keepScreenOn();
  setInterval(refreshStorage, 10000);
  lockLandscape(false);
  $('#landscape').onclick = () => lockLandscape(true);
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && !matchMedia('(display-mode: fullscreen), (display-mode: standalone)').matches) {
      state.landscapeLocked = false;
      renderLandscape();
    }
  });
  screen.orientation?.addEventListener('change', () => { renderLandscape(); renderSettings(); sendStatus(true); });

  $('#local').ontoggle = () => document.body.classList.toggle('local', $('#local').open);
  $('#record').onclick = () => (state.recording ? stopTake(false) : startTake().catch((err) => { state.clock?.unlock(); showNote(err.message, 'warn'); }));
  for (const id of ['#res', '#fps']) {
    $(id).onchange = () => {
      if (id === '#res') fillQualityMenus();
      save(PREFS_KEY, prefs());
      if (!state.recording) openCamera().catch(() => {});
      renderClock();
    };
  }
  // A phone that leaves the page stops recording; close the file cleanly and mark it.
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && state.recording) stopTake(true);
    if (!document.hidden) keepScreenOn();
  });
}

// Chrome offers to install the camera page as an app (under 1 MB, no app store). The installed app
// shares this page's storage, so it opens already paired.
let installPrompt = null;
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  installPrompt = e;
  $('#install').hidden = false;
});
$('#install').onclick = async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice.catch(() => null);
  installPrompt = null;
  $('#install').hidden = true;
};
window.addEventListener('appinstalled', () => {
  $('#install').hidden = true;
  showNote('Installed. Open VAR Box Camera from the home screen; it is already paired.');
});

boot();
