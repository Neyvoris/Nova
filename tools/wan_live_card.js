/* Round V16.3: "Video generation" section shared by Nova Monitor (monitor/index.html, /api/video) and the media
   dashboard (multimodal/monitor.html, /v1/video/live). One telemetry source: outputs/wan/live, read by
   tools/wan_live.read_status() on the server. Works for CMD runs (bench, chain, direct) and Hermes jobs alike.
   Uses the host page's CSS variables (with fallbacks), so it keeps each page's style. No dependencies. */
(function () {
  'use strict';
  const CSS = `
.nv-video { background: var(--surface-1, #17171a); border: 1px solid var(--border, #2c2c32); border-radius: 12px;
  padding: 14px 16px 12px; margin-bottom: 16px; }
.nv-video h2 { font-size: 14px; font-weight: 600; margin: 0 0 4px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.nv-video .nv-pill { font-size: 12px; font-weight: 600; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--border, #2c2c32); }
.nv-video .nv-sub { color: var(--text-secondary, #9c9c9c); font-size: 12px; margin-bottom: 8px; }
.nv-video .nv-grid { display: grid; grid-template-columns: minmax(250px, 1fr) minmax(250px, 1.2fr); gap: 16px; }
@media (max-width: 760px) { .nv-video .nv-grid { grid-template-columns: 1fr; } }
.nv-video .nv-bar { height: 8px; background: var(--surface-2, #212126); border-radius: 4px; overflow: hidden; margin: 3px 0 9px; }
.nv-video .nv-bar > div { height: 100%; border-radius: 4px; background: var(--series-1, #338ced); transition: width .8s ease; }
.nv-video .nv-bar.cur > div { background: var(--series-3, #00a888); }
.nv-video .nv-row { display: grid; grid-template-columns: 52px 1fr auto; gap: 8px; font-size: 13px; padding: 2px 0; font-variant-numeric: tabular-nums; }
.nv-video .nv-kv { display: grid; grid-template-columns: 118px 1fr; gap: 2px 10px; font-size: 13px; font-variant-numeric: tabular-nums; }
.nv-video .nv-kv .k { color: var(--text-secondary, #9c9c9c); }
.nv-video .s-DONE { color: var(--good, #0aac23); } .nv-video .s-RUN { color: var(--series-1, #338ced); font-weight: 600; }
.nv-video .s-WAIT { color: var(--text-secondary, #9c9c9c); } .nv-video .s-FAIL { color: var(--critical, #dc3c3d); font-weight: 600; }
.nv-video .s-STOP { color: var(--warning, #fbb315); font-weight: 600; }
.nv-video .nv-warn { color: var(--warning, #fbb315); font-size: 12.5px; margin-top: 6px; }
.nv-video .nv-err { color: var(--critical, #dc3c3d); font-size: 12.5px; margin-top: 6px; }
.nv-video .nv-opt { display: inline-block; font-size: 11.5px; padding: 1px 7px; margin: 2px 4px 0 0; border-radius: 6px;
  background: var(--surface-2, #212126); color: var(--text-secondary, #9c9c9c); }
.nv-video .nv-last { color: var(--text-secondary, #9c9c9c); font-size: 12.5px; margin-top: 10px; border-top: 1px solid var(--border, #2c2c32); padding-top: 8px; }
`;
  const esc = v => String(v == null ? '' : v).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const n = (v, d = 2) => (v == null || v === '' || isNaN(v)) ? '--' : Number(v).toFixed(d);
  function hms(s) {
    if (s == null) return '--:--:--';
    s = Math.max(0, Math.round(s));
    return [Math.floor(s / 3600), Math.floor(s % 3600 / 60), s % 60].map(x => String(x).padStart(2, '0')).join(':');
  }
  const dur = s => s == null ? '' : (s < 60 ? Number(s).toFixed(1) + ' s' : hms(s));
  const clock = t => t ? new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '--:--:--';
  const STATUS = {
    running: ['Running', 'var(--series-1, #338ced)'], stalled: ['Stalled', 'var(--warning, #fbb315)'],
    finished: ['Finished', 'var(--good, #0aac23)'], failed: ['Failed', 'var(--critical, #dc3c3d)'],
    cancelled: ['Cancelled', 'var(--warning, #fbb315)'], interrupted: ['Interrupted', 'var(--critical, #dc3c3d)'],
    idle: ['Idle', 'var(--text-secondary, #9c9c9c)'], 'between-runs': ['Between benchmark runs', 'var(--series-1, #338ced)'],
    unavailable: ['Unavailable', 'var(--text-secondary, #9c9c9c)']
  };
  function pill(state, demo) {
    const [t, c] = STATUS[state] || [state, 'inherit'];
    return `<span class="nv-pill" style="color:${c};border-color:${c}">${esc(t)}</span>` +
      (demo ? '<span class="nv-pill" style="color:var(--warning,#fbb315)">DEMO (simulated)</span>' : '');
  }
  function detail(hb) {
    const life = hb.lifecycle;
    if ((life === 'DENOISING_HIGH' || life === 'DENOISING_LOW') && hb.step) {
      let t = `Step ${hb.step} / ${hb.steps} (${hb.expert === 'low' ? 'low' : 'high'}-noise expert)`;
      if (hb.block_display) t += ` · block ${hb.block_display} / ${hb.blocks || 40}`;
      return t;
    }
    if ((life === 'VAE_ENCODING' || life === 'VAE_DECODING')) {
      const kind = life === 'VAE_ENCODING' ? 'encode' : 'decode';
      if (hb.vae_total && (!hb.vae_kind || hb.vae_kind === kind)) {
        let t = `VAE ${kind} call ${hb.vae_done || 0} / ${hb.vae_total}`;
        if (hb.vae_tile) t += ` · tile ${hb.vae_tile}/${hb.vae_tiles}, latent frame ${hb.vae_chunk}/${hb.vae_chunks}`;
        return t;
      }
      return `VAE ${kind}: preparing`;
    }
    return hb.detail || '';
  }
  function jobBlock(st, hb, suite, now) {
    const used = (hb.ram_total_gb != null && hb.ram_avail_gb != null) ? hb.ram_total_gb - hb.ram_avail_gb : null;
    const total = hb.dev_total_gb || (hb.smi_total_mb ? hb.smi_total_mb / 1024 : null);
    const vram = hb.gpu_dedicated_gb != null ? hb.gpu_dedicated_gb : hb.reserved_gb;
    const terminal = ['FINISHED', 'FAILED', 'CANCELLED'].includes(hb.lifecycle);
    const overall = hb.lifecycle === 'FINISHED' ? 100 : hb.progress_pct;
    const stagePct = hb.lifecycle === 'FINISHED' ? 100 : hb.stage_pct;
    const label = hb.lifecycle_display === 'INTERRUPTED' ? 'Interrupted' : (hb.lifecycle_label || hb.lifecycle || 'Starting');
    let elapsed = hb.elapsed_s;
    if (!terminal && elapsed != null && hb.heartbeat_at) elapsed += Math.max(now - hb.heartbeat_at, 0);
    const conf = hb.eta_confidence && hb.eta_confidence !== 'final' ? ` (${esc(hb.eta_confidence)})` : '';
    const left = terminal ? '00:00:00' : (hb.eta_s == null ? 'Estimating…' :
      hms(hb.eta_s) + (hb.eta_err_s ? ` ±${dur(hb.eta_err_s)}` : '') + conf);
    const bench = (suite && suite.total) || hb.bench_total ?
      `${(suite && suite.index) || hb.bench_index} / ${(suite && suite.total) || hb.bench_total} · ${esc((suite && suite.label) || hb.bench_label || '')}` : '';
    const rows = (hb._rows || []).map(r => `<div class="nv-row"><span class="s-${r.status}">[${r.status === 'RUN' ? 'RUN ' : r.status}]</span>` +
      `<span class="s-${r.status === 'DONE' ? '' : r.status}">${esc(r.label)}</span><span class="s-${r.status}">${r.s != null ? dur(r.s) : (r.status === 'DONE' ? 'skipped' : '')}</span></div>`).join('');
    const warns = [];
    if (st === 'stalled') warns.push(`No heartbeat for ${Math.round(hb._age_s || 0)} s (the process is still alive)`);
    if (hb.lifecycle_display === 'INTERRUPTED') warns.push('The worker process ended without a final heartbeat');
    (hb.warnings || []).slice(-3).forEach(w => warns.push(w));
    const pres = hb.pressure && hb.pressure.level && hb.pressure.level !== 'ok' ? `Memory ${hb.pressure.level}` : '';
    const opts = (hb.optimizations || []).map(o => `<span class="nv-opt">${esc(o)}</span>`).join('');
    const err = hb.lifecycle === 'FAILED' && hb.error ? `<div class="nv-err">${esc(String(hb.error).slice(0, 300))}${hb.failed_in ? ' (during ' + esc(hb.failed_in) + ')' : ''}</div>` : '';
    return `<div class="nv-grid"><div>
      <div class="nv-kv"><span class="k">Model</span><span>${esc(hb.model || 'Wan 2.2 I2V A14B')}</span>
      <span class="k">Profile</span><span>${esc(hb.profile_label || hb.profile || '?')}${hb.approximate ? ' (approximate)' : ''}</span>
      <span class="k">Video</span><span>${esc(hb.width)} × ${esc(hb.height)} · ${esc(hb.frames)} frames @ ${esc(hb.fps)} FPS · ${esc(hb.steps)} steps</span>
      ${bench ? `<span class="k">Benchmark</span><span>${bench}</span>` : ''}
      <span class="k">Job</span><span>${esc(hb.job || '-')}</span></div>
      <div style="margin-top:10px;font-size:12px" class="nv-sub">Overall ${overall == null ? '--' : Math.round(overall)} %</div>
      <div class="nv-bar"><div style="width:${overall == null ? 0 : Math.min(overall, 100)}%"></div></div>
      <div style="font-size:12px" class="nv-sub">Current: ${esc(label)} ${stagePct == null ? '' : Math.round(stagePct) + ' %'}</div>
      <div class="nv-bar cur"><div style="width:${stagePct == null ? 0 : Math.min(stagePct, 100)}%"></div></div>
      ${rows}</div><div>
      <div class="nv-kv">
      <span class="k">Progress</span><span>${esc(detail(hb)) || '-'}</span>
      <span class="k">Operation</span><span>${esc(hb.operation || hb.child_stage || '-')}</span>
      <span class="k">GPU</span><span>${hb.util_pct != null ? n(hb.util_pct, 0) + ' %' : '-- %'} · ${hb.temp_c != null ? n(hb.temp_c, 0) + ' °C' : '-- °C'}</span>
      <span class="k">VRAM</span><span>${n(vram)} / ${n(total || 8)} GiB dedicated</span>
      <span class="k">Shared GPU</span><span style="${(hb.gpu_shared_gb || 0) > 1.3 ? 'color:var(--warning,#fbb315)' : ''}">${n(hb.gpu_shared_gb)} GiB</span>
      <span class="k">RAM</span><span style="${(hb.ram_avail_gb ?? 99) < 2 ? 'color:var(--warning,#fbb315)' : ''}">${n(used, 1)} / ${n(hb.ram_total_gb, 1)} GiB${pres ? ' · ' + esc(pres) : ''}</span>
      <span class="k">Elapsed</span><span>${hms(elapsed)}</span>
      <span class="k">Remaining</span><span>${left}</span>
      <span class="k">Finish ETA</span><span>${terminal ? clock(hb.heartbeat_at) : (hb.finish_at ? clock(hb.finish_at) : 'Estimating…')}</span>
      ${suite && suite.total ? `<span class="k">Suite ETA</span><span>${suite.eta_s != null ? hms(suite.eta_s) + ' (' + suite.total + ' runs)' : 'Estimating…'}</span>` : ''}
      <span class="k">ETA basis</span><span class="nv-sub" style="margin:0">${esc(hb.eta_basis || '')}</span>
      </div>${opts ? `<div style="margin-top:6px">${opts}</div>` : ''}
      ${warns.map(w => `<div class="nv-warn">! ${esc(w)}</div>`).join('')}${err}
      </div></div>`;
  }
  function lastLine(last) {
    if (!last) return '';
    const res = last.result || {};
    const st = last.lifecycle_display === 'INTERRUPTED' ? 'interrupted' : (last.lifecycle || 'FINISHED').toLowerCase();
    const [t] = STATUS[st] || [st];
    return `<div class="nv-last">Last generation: <b>${esc(t)}</b> ${last.demo ? '[DEMO] ' : ''}· ${esc(last.job || '')} · ` +
      `${esc(last.width)}×${esc(last.height)}×${esc(last.frames)} · ${esc(last.profile_label || '')}` +
      `${res.total_s != null ? ' · ' + dur(res.total_s) : ''} · ended ${clock(last.heartbeat_at)}` +
      `${last.error ? ' · ' + esc(String(last.error).slice(0, 120)) : ''}</div>`;
  }
  function render(el, data) {
    const now = Date.now() / 1000;
    if (!data || data.state === 'unavailable') {
      el.innerHTML = `<h2>Video generation ${pill('unavailable')}</h2><div class="nv-sub">${esc((data && data.error) || 'No video telemetry')}</div>`;
      return;
    }
    const a = data.active, s = data.suite;
    let head = `<h2>Video generation ${pill(data.state, (a && a.demo) || (s && s.demo))}</h2>`;
    let body;
    if (a) body = jobBlock(a._status, a, s, now);
    else if (s) body = `<div class="nv-sub">Benchmark ${esc(s.index)} / ${esc(s.total)} · ${esc(s.label || '')} · starting the next run…</div>`;
    else body = '<div class="nv-sub">No video job is running. Runs started from the CMD (benchmarks, Wan-Chain, Wan-Animate) and from Hermes appear here automatically.</div>';
    el.innerHTML = head + body + lastLine(data.last);
  }
  function mount(el, url, every) {
    if (!el) return;
    if (!document.getElementById('nv-video-css')) {
      const st = document.createElement('style'); st.id = 'nv-video-css'; st.textContent = CSS;
      document.head.appendChild(st);
    }
    el.classList.add('nv-video');
    let busy = false;
    async function tick() {
      if (!busy) {
        busy = true;
        try {
          const r = await fetch(url, { cache: 'no-store' });
          render(el, r.ok ? await r.json() : { state: 'unavailable', error: 'HTTP ' + r.status + ' (restart the server to enable video telemetry)' });
        } catch (e) { render(el, { state: 'unavailable', error: 'server not reachable' }); }
        busy = false;
      }
      setTimeout(tick, every || 1000);
    }
    tick();
  }
  window.NovaVideoLive = { mount, render };
})();
