// Uploads finished takes from the phone's storage to VAR Box, resuming after any drop.
//
// The queue lives in localStorage and the files in the Origin Private File System, so a reload,
// a dead network or a closed tab only delays an upload. Each 2 MB piece goes up on its own with a
// timeout, so a stalled connection is abandoned and retried instead of hanging. Before every
// attempt the uploader asks the server how much it holds and carries on from there, so nothing is
// sent twice and nothing is skipped. It never gives up on a network error: it waits 2 s, then
// longer, up to 30 s, and tries again; going back online or a Retry from the laptop tries at once.
// A take's files are deleted from the phone once the server confirms it holds the whole video
// and its sidecar.

const CHUNK = 2 * 1024 * 1024;
const QUEUE_KEY = 'varbox.camera.uploads';
const API_TIMEOUT_MS = 30000;
// A piece may take this long at the least: time for 2 MB at about 100 kbit/s, plus headroom.
const CHUNK_TIMEOUT_MS = 180000;

function readQueue() {
  try { return JSON.parse(localStorage.getItem(QUEUE_KEY) || '[]'); } catch (err) { return []; }
}
function writeQueue(q) {
  try { localStorage.setItem(QUEUE_KEY, JSON.stringify(q)); } catch (err) { /* private mode: in-memory only */ }
}

async function takesDir() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle('takes', { create: true });
}

const fatal = (message) => Object.assign(new Error(message), { fatal: true });

export class Uploader {
  constructor(token, onChange) {
    this.token = token;
    this.onChange = onChange || (() => {});
    this.running = false;
    this.status = {}; // name → { state, pct, sent, size, rate, attempt, retry_at, error }
    this.wakeSleep = null;
    window.addEventListener('online', () => this.retryNow());
  }

  get queue() {
    return readQueue();
  }

  /** Add a finished take. `entry` carries name, rec_uid, letter, size and the recording fields. */
  add(entry) {
    const q = readQueue().filter((e) => e.name !== entry.name);
    q.push({ ...entry, upload_id: null, done: false });
    writeQueue(q);
    this.setStatus(entry.name, { state: 'queued', pct: 0, sent: 0, size: entry.size, attempt: 0, error: null });
    this.run();
  }

  /** Cut a back-off short and try again now. */
  retryNow() {
    if (this.wakeSleep) this.wakeSleep();
    this.run();
  }

  update(name, patch) {
    writeQueue(readQueue().map((e) => (e.name === name ? { ...e, ...patch } : e)));
  }

  setStatus(name, s) {
    this.status[name] = { ...(this.status[name] || {}), ...s };
    this.onChange(this.status);
  }

  sleep(ms) {
    return new Promise((resolve) => {
      let t = null;
      const done = () => { clearTimeout(t); this.wakeSleep = null; resolve(); };
      t = setTimeout(done, ms);
      this.wakeSleep = done;
    });
  }

  async api(path, opts = {}) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), API_TIMEOUT_MS);
    try {
      const res = await fetch('/api/phone/' + path, {
        ...opts,
        headers: { Authorization: 'Bearer ' + this.token, ...(opts.headers || {}) },
        cache: 'no-store',
        signal: ctl.signal,
      });
      let body = null;
      try { body = await res.json(); } catch (err) { body = null; }
      return { status: res.status, body };
    } catch (err) {
      throw new Error(err.name === 'AbortError' ? 'The server took too long to answer.' : 'No connection to VAR Box.');
    } finally {
      clearTimeout(timer);
    }
  }

  /** One piece, with progress as its bytes leave the phone and a timeout if it stalls. */
  putChunk(uploadId, offset, blob, onBytes) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('PUT', `/api/phone/uploads/${uploadId}?offset=${offset}`);
      xhr.setRequestHeader('Authorization', 'Bearer ' + this.token);
      xhr.setRequestHeader('X-Chunk-Length', String(blob.size));
      xhr.timeout = CHUNK_TIMEOUT_MS;
      xhr.upload.onprogress = (e) => onBytes(e.loaded);
      xhr.onload = () => {
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch (err) { body = null; }
        resolve({ status: xhr.status, body });
      };
      xhr.onerror = () => reject(new Error('The connection dropped mid-upload.'));
      xhr.ontimeout = () => reject(new Error('The upload stalled, so it was restarted.'));
      xhr.send(blob);
    });
  }

  /** Work through the queue until it is empty; network errors back off and retry, forever. */
  async run() {
    if (this.running) return;
    this.running = true;
    try {
      let wait = 2000;
      for (;;) {
        const next = readQueue().find((e) => !e.done);
        if (!next) return;
        const attempt = (this.status[next.name]?.attempt || 0) + 1;
        this.setStatus(next.name, { attempt, retry_at: null });
        try {
          await this.uploadOne(next);
          wait = 2000;
        } catch (err) {
          if (err.fatal) {
            this.update(next.name, { done: true, error: err.message });
            this.setStatus(next.name, { state: 'failed', error: err.message });
            continue;
          }
          const message = navigator.onLine ? err.message : 'Offline. The take is safe on this phone.';
          this.setStatus(next.name, { state: 'waiting', error: message, rate: 0, retry_at: Date.now() + wait });
          await this.sleep(wait);
          wait = Math.min(wait * 2, 30000);
        }
      }
    } finally {
      this.running = false;
    }
  }

  async uploadOne(entry) {
    const dir = await takesDir();
    let file;
    let sidecar;
    try {
      file = await (await dir.getFileHandle(entry.name + '.mp4')).getFile();
      sidecar = await (await (await dir.getFileHandle(entry.name + '.json')).getFile()).text();
    } catch (err) {
      throw fatal('The take is no longer on this phone.');
    }
    this.setStatus(entry.name, { state: 'connecting', size: file.size });

    let uploadId = entry.upload_id;
    if (!uploadId) {
      const r = await this.api('uploads', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rec_uid: entry.rec_uid, letter: entry.letter, name: entry.name + '.mp4', size: file.size,
          fps: entry.fps, title: entry.title, expected_cameras: entry.expected_cameras, device: entry.device,
        }),
      });
      if (r.status === 401) throw fatal('This phone was revoked. Add it again on the Team page.');
      if (r.status !== 200) throw new Error(r.body?.error || 'The server did not open the upload.');
      uploadId = r.body.upload.id;
      this.update(entry.name, { upload_id: uploadId });
    }

    // Where the server stands, so a resumed upload carries on instead of starting over.
    const st = await this.api('uploads/' + uploadId);
    if (st.status === 401) throw fatal('This phone was revoked. Add it again on the Team page.');
    if (st.status === 404) {
      // The server lost the upload slot; open a new one on the next attempt.
      this.update(entry.name, { upload_id: null });
      throw new Error('The server lost this upload; starting it again.');
    }
    if (st.status !== 200) throw new Error(st.body?.error || 'The server did not report the upload.');

    // The sidecar goes first: the last video byte completes the recording, and the pending task it
    // creates reads the sidecar.
    if (!st.body.sidecar) {
      const sc = await this.api(`uploads/${uploadId}/sidecar`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: sidecar });
      if (sc.status !== 200) throw new Error(sc.body?.error || 'The sidecar did not upload.');
    }

    let offset = st.body.received;
    let rate = 0;
    const report = (sent) => this.setStatus(entry.name, {
      state: 'uploading', sent, size: file.size, pct: Math.floor((sent * 100) / file.size), rate, error: null,
    });
    report(offset);
    while (offset < file.size) {
      const part = file.slice(offset, Math.min(file.size, offset + CHUNK));
      const t0 = performance.now();
      const r = await this.putChunk(uploadId, offset, part, (loaded) => report(offset + loaded));
      if (r.status === 401) throw fatal('This phone was revoked. Add it again on the Team page.');
      if (r.status !== 200 && r.status !== 409) throw new Error(r.body?.error || `Upload interrupted (${r.status}).`);
      if (typeof r.body?.received !== 'number') throw new Error('The server gave no position.');
      const secs = (performance.now() - t0) / 1000;
      if (r.status === 200 && secs > 0) rate = rate ? rate * 0.6 + (part.size / secs) * 0.4 : part.size / secs;
      offset = r.body.received;
      report(offset);
    }
    const done = await this.api('uploads/' + uploadId);
    if (done.status !== 200 || done.body.received !== file.size || !done.body.sidecar) {
      throw new Error('The server does not yet hold the whole take.');
    }
    this.update(entry.name, { done: true });
    this.setStatus(entry.name, { state: 'uploaded', pct: 100, sent: file.size, rate: 0 });
    await dir.removeEntry(entry.name + '.mp4').catch(() => {});
    await dir.removeEntry(entry.name + '.json').catch(() => {});
  }
}
