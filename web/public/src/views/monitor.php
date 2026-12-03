<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live cameras · VAR Box</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap">
<link rel="stylesheet" href="<?= asset('varbox.css') ?>">
<link rel="icon" href="/assets/icon.svg" type="image/svg+xml">
<style>
  body { background: var(--stage); color: #eceef3; min-height: 100dvh; margin: 0; font-family: var(--body); }
  .wrap { max-width: none; margin: 0 auto; padding: 16px 20px 40px; display: grid; gap: 14px; }
  .top { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  .brand { display: inline-flex; align-items: center; gap: 8px; font: 800 22px/1 var(--display); letter-spacing: .06em; text-transform: uppercase; color: inherit; text-decoration: none; }
  .brand img { width: 26px; height: 26px; }
  .bar { display: flex; gap: 10px; align-items: end; flex-wrap: wrap; background: #171a21; padding: 12px; border-radius: var(--radius); }
  .bar label { display: grid; gap: 4px; font-size: 12px; color: #b2b8c6; }
  .bar select { background: #1f232c; color: #eceef3; border: 1px solid #2a2f3a; border-radius: 8px; padding: 10px; font: 500 15px var(--body); min-width: 260px; }
  .qnote { background: #3a2a0c; color: #f0b43a; padding: 10px 12px; border-radius: var(--radius); font-size: 14px; }
  .ups { display: grid; gap: 8px; padding: 0 12px 12px; }
  .up1 { background: #1f232c; border-radius: 8px; padding: 8px 10px; display: grid; gap: 6px; font-size: 13px; }
  .up1 .row1 { display: flex; justify-content: space-between; gap: 8px; }
  .up1 .nm { font-family: var(--mono); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #eceef3; }
  .up1 .barbg { height: 8px; background: #2a2f3a; border-radius: 4px; overflow: hidden; }
  .up1 .barfg { height: 100%; background: #4f8cff; transition: width .4s; }
  .up1.done .barfg { background: #3fca84; } .up1.waiting .barfg { background: #f0b43a; } .up1.failed .barfg { background: #f0566a; }
  .up1 .err { color: #f0b43a; }
  .space { font-size: 13px; }
  .bar input { background: #1f232c; color: #eceef3; border: 1px solid #2a2f3a; border-radius: 8px; padding: 10px; font: 500 15px var(--body); min-width: 220px; }
  button { font: 700 16px/1 var(--display); letter-spacing: .06em; text-transform: uppercase; padding: 12px 16px; border-radius: 10px; border: 0; cursor: pointer; background: #2a2f3a; color: #eceef3; }
  button:disabled { opacity: .45; cursor: default; }
  #rec { background: #f0566a; color: #fff; }
  #stopall { background: #eceef3; color: #12151c; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 620px), 1fr)); gap: 14px; }
  .card { background: #171a21; border-radius: var(--radius); overflow: hidden; display: grid; animation: pop .35s ease-out; }
  .card.recording { outline: 3px solid #f0566a; }
  @keyframes pop { from { transform: scale(.96); opacity: 0; } to { transform: none; opacity: 1; } }
  .video { position: relative; background: #000; aspect-ratio: 16 / 9; container-type: size; overflow: hidden; }
  .video video { width: 100%; height: 100%; object-fit: contain; display: block; }
  /* A phone held sideways sends a portrait picture; turn it upright for viewing. */
  .video.r90 video, .video.r270 video { position: absolute; top: 50%; left: 50%; width: 100cqh; height: 100cqw; }
  .video.r90 video { transform: translate(-50%, -50%) rotate(90deg); }
  .video.r270 video { transform: translate(-50%, -50%) rotate(-90deg); }
  .video.r180 video { transform: rotate(180deg); }
  .video:fullscreen { aspect-ratio: auto; width: 100vw; height: 100vh; }
  .video .tools { position: absolute; top: 10px; right: 10px; display: flex; gap: 6px; }
  .video .tools button { font-size: 13px; padding: 7px 10px; background: rgba(0,0,0,.6); }
  .video .off { position: absolute; inset: 0; display: grid; place-items: center; color: #848b9b; font-size: 14px; text-align: center; padding: 12px; }
  .video .rec { position: absolute; top: 10px; left: 10px; background: #f0566a; color: #fff; font: 600 14px/1 var(--mono); padding: 6px 8px; border-radius: 6px; }
  .info { padding: 10px 12px; display: grid; gap: 6px; font-size: 13px; color: #b2b8c6; }
  .info h3 { margin: 0; font: 800 20px/1 var(--display); letter-spacing: .05em; color: #eceef3; text-transform: uppercase; }
  .info .good { color: #3fca84; } .info .bad { color: #f0b43a; }
  .actions { display: flex; gap: 8px; padding: 0 12px 12px; flex-wrap: wrap; }
  .actions button { font-size: 14px; padding: 9px 12px; }
  .actions .lt { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: #b2b8c6; }
  .actions .lt select { background: #1f232c; color: #eceef3; border: 1px solid #2a2f3a; border-radius: 8px; padding: 8px; font: 700 15px var(--body); }
  .empty { background: #171a21; border-radius: var(--radius); padding: 28px; color: #b2b8c6; line-height: 1.5; }
  #net { font-size: 13px; color: #848b9b; }
</style>
</head>
<body>
  <main class="wrap">
    <div class="top">
      <a class="brand" href="/app"><img src="/assets/icon.svg" alt="">VAR Box · Live cameras</a>
      <span id="net">Connecting…</span>
      <a href="/app" style="margin-left:auto;color:#b2b8c6;font-size:14px">← Back to the dashboard</a>
    </div>
    <div class="bar">
      <label>Take (every camera records under this name)
        <input id="take" autocapitalize="none" spellcheck="false" maxlength="60">
      </label>
      <label>Quality for every camera (only what all of them support)
        <select id="quality"><option value="">Waiting for cameras…</option></select>
      </label>
      <button id="applyq" type="button" disabled>Apply again</button>
      <button id="rec" type="button" disabled>Record all</button>
      <button id="stopall" type="button" disabled>Stop all</button>
      <button id="watchall" type="button">Watch all</button>
      <button id="unwatchall" type="button">Stop all streams</button>
    </div>
    <div id="qnote" class="qnote" hidden></div>
    <div id="grid" class="grid"></div>
    <div id="empty" class="empty">
      No cameras yet. On each phone, scan the camera QR from <a href="/app" style="color:#eceef3">Team → Add a phone</a>
      (or reopen the camera page). Each phone appears here as it opens, and its feed starts.
      The laptop and the phones must be on the same Wi-Fi or one phone's hotspot.
    </div>
  </main>
  <script type="module" src="<?= e(asset('monitor.js')) ?>"></script>
</body>
</html>
