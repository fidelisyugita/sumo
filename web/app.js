/* sumo — local meeting memory. No build step, no framework, no CDN. */

const state = {
  meetings: [],
  current: null,     // meeting detail payload
  tab: 'summary',
  lang: 'source',
  transcript: null,
  chats: {},         // key -> [{role, content, citations}]
  busy: false,
  query: '',
  status: null,
};

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'html') node.innerHTML = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return node;
};

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function api(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* non-JSON error */ }
    throw new Error(detail);
  }
  const type = res.headers.get('content-type') || '';
  return type.includes('json') ? res.json() : res.text();
}

let toastTimer;
function toast(message) {
  const node = $('#toast');
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 4200);
}

const fmtDur = (s) => {
  s = Math.round(s || 0);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
};

const fmtClock = (s) => {
  s = Math.max(0, Math.round(s || 0));
  const parts = [Math.floor(s / 3600), Math.floor((s % 3600) / 60), s % 60];
  return (parts[0] ? [parts[0], String(parts[1]).padStart(2, '0')] : [parts[1]])
    .concat(String(parts[2]).padStart(2, '0')).join(':');
};

function dayLabel(iso) {
  const date = new Date(iso);
  const today = new Date();
  const days = Math.floor((today.setHours(0, 0, 0, 0) - new Date(iso).setHours(0, 0, 0, 0)) / 86400000);
  if (days === 0) return 'Today';
  if (days === 1) return 'Yesterday';
  if (days < 7) return 'This week';
  if (days < 30) return 'This month';
  return date.toLocaleDateString(undefined, { month: 'long', year: 'numeric' });
}

/* --------------------------------------------------------------- markdown */

function markdown(src) {
  const lines = String(src || '').split('\n');
  const out = [];
  let list = null;

  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const inline = (t) => esc(t)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|\W)_(.+?)_(?=\W|$)/g, '$1<em>$2</em>')
    .replace(/`(.+?)`/g, '<code>$1</code>');

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) { closeList(); continue; }

    const head = line.match(/^(#{1,4})\s+(.*)$/);
    if (head) { closeList(); out.push(`<h${head[1].length}>${inline(head[2])}</h${head[1].length}>`); continue; }

    const task = line.match(/^[-*]\s+\[([ xX])\]\s+(.*)$/);
    if (task) {
      if (list !== 'ul') { closeList(); out.push('<ul>'); list = 'ul'; }
      const done = task[1].toLowerCase() === 'x';
      out.push(`<li class="task"><span class="box">${done ? '☑' : '☐'}</span><span>${inline(task[2])}</span></li>`);
      continue;
    }
    const bullet = line.match(/^[-*]\s+(.*)$/);
    if (bullet) {
      if (list !== 'ul') { closeList(); out.push('<ul>'); list = 'ul'; }
      out.push(`<li>${inline(bullet[1])}</li>`);
      continue;
    }
    const num = line.match(/^\d+[.)]\s+(.*)$/);
    if (num) {
      if (list !== 'ol') { closeList(); out.push('<ol>'); list = 'ol'; }
      out.push(`<li>${inline(num[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  closeList();
  return out.join('\n');
}

/* Turn [M12 @ 00:14:22] citations into buttons that jump to the transcript. */
function linkCitations(html) {
  return html.replace(/\[M(\d+)\s*@\s*(\d{1,2}:\d{2}(?::\d{2})?)\]/g,
    (_, id, ts) => `<button class="cite" data-meeting="${id}" data-ts="${ts}">M${id} @ ${ts}</button>`);
}

function tsToSeconds(ts) {
  const parts = ts.split(':').map(Number);
  return parts.length === 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1];
}

/* --------------------------------------------------------------- sidebar */

function renderRecorder() {
  const host = $('#recorder');
  const rec = state.status?.recording || {};
  const live = !!rec.recording;
  host.replaceChildren();

  const button = el('button', {
    class: `recbtn${live ? ' live' : ''}`,
    onclick: toggleRecord,
  }, el('span', { class: 'pip' }), live ? 'Stop recording' : 'Record this meeting');
  host.append(button);

  if (live) {
    host.append(el('div', { class: 'recmeta' },
      el('span', {}, rec.title || 'Meeting'),
      el('span', {}, `${fmtClock(rec.elapsed_s)} · ${rec.segments || 0} lines`)));
    const levels = el('div', { class: 'levels' });
    for (const [track, value] of Object.entries(rec.levels || {})) {
      const bar = el('div', { class: 'level', title: track });
      bar.append(el('i', { style: `width:${Math.min(100, value * 900)}%` }));
      levels.append(bar);
    }
    host.append(levels);
    if ((rec.capture_errors || []).length) {
      host.append(el('div', { class: 'detected' }, `⚠ ${rec.capture_errors[0]}`));
    }
  } else if (state.status?.detected) {
    const d = state.status.detected;
    host.append(el('div', { class: 'detected' }, `Detected: ${d.app} — ${d.title}`));
  }
}

function renderMeetingList() {
  const nav = $('#meetingList');
  nav.replaceChildren();
  if (!state.meetings.length) {
    nav.append(el('div', { class: 'grouphead' }, state.query ? 'No matches' : 'No meetings yet'));
    return;
  }
  let group = null;
  for (const meeting of state.meetings) {
    const label = dayLabel(meeting.started_at);
    if (label !== group) { group = label; nav.append(el('div', { class: 'grouphead' }, label)); }
    const active = state.current?.meeting?.uid === meeting.uid;
    nav.append(el('button', {
      class: `mtg${active ? ' active' : ''}`,
      onclick: () => openMeeting(meeting.uid),
    },
      el('span', { class: 't' }, meeting.title || 'Untitled'),
      el('span', { class: 'm' },
        el('span', {}, new Date(meeting.started_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })),
        el('span', {}, fmtDur(meeting.duration_s)),
        meeting.status === 'processing' ? el('span', { class: 'badge' }, 'processing…') : null,
        meeting.status === 'recording' ? el('span', { class: 'badge' }, 'live') : null,
        meeting.status === 'empty' ? el('span', { class: 'badge' }, 'no audio') : null,
      )));
  }
}

/* --------------------------------------------------------------- views */

function renderEmpty() {
  $('#main').replaceChildren(el('div', { class: 'wrap' },
    el('div', { class: 'empty' },
      el('h2', {}, 'Nothing selected'),
      el('p', {}, 'Pick a meeting, or hit record when your next one starts.'),
      el('p', { class: 'hint' }, 'sumo captures whatever your speakers play, so it works with Teams, Zoom, Meet, Webex or anything else.'))));
}

function meetingHeader(meeting) {
  const bits = [
    new Date(meeting.started_at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }),
    fmtDur(meeting.duration_s),
    meeting.app || null,
    meeting.language ? meeting.language.toUpperCase() : null,
    `${state.current.segments} lines`,
  ].filter(Boolean);

  return el('div', { class: 'mhead' },
    el('h1', {}, meeting.title || 'Untitled meeting'),
    el('div', { class: 'sub' }, bits.map((b) => el('span', {}, b))),
    meeting.error ? el('div', { class: 'hint', style: 'margin-top:8px' }, `⚠ ${meeting.error}`) : null);
}

function renderTabs() {
  const tabs = el('div', { class: 'tabs' });
  for (const [key, label] of [['summary', 'Summary'], ['transcript', 'Transcript'], ['ask', 'Ask']]) {
    tabs.append(el('button', {
      class: `tab${state.tab === key ? ' on' : ''}`,
      onclick: () => { state.tab = key; renderMeeting(); },
    }, label));
  }
  tabs.append(el('div', { class: 'spacer' }));
  tabs.append(el('button', { class: 'pill', onclick: translatePrompt }, '🌐 Translate'));
  return tabs;
}

function renderSummary() {
  const summary = state.current.summary;
  const body = el('div', { class: 'doc' });

  if (!summary || !summary.markdown) {
    body.append(el('p', { class: 'hint' }, 'No summary yet.'),
      el('button', { class: 'primary', onclick: () => summarize(false) }, 'Summarize now'));
    return body;
  }

  const langs = state.current.available_languages || [];
  if (langs.length > 1) {
    const row = el('div', { class: 'row', style: 'margin-bottom:18px' });
    for (const lang of langs) {
      row.append(el('button', {
        class: `pill${state.lang === lang ? ' on' : ''}`,
        onclick: () => { state.lang = lang; openMeeting(state.current.meeting.uid); },
      }, lang === 'source' ? 'Original' : lang));
    }
    body.append(row);
  }

  body.insertAdjacentHTML('beforeend', markdown(summary.markdown));

  const actions = state.current.actions || [];
  if (actions.length) {
    body.append(el('h2', {}, 'Track these'));
    const list = el('div', { class: 'actions-list' });
    for (const item of actions) {
      list.append(actionRow(item, false));
    }
    body.append(list);
  }

  body.append(el('div', { class: 'row', style: 'margin-top:28px' },
    el('button', { class: 'pill', onclick: () => summarize(true) }, 'Regenerate summary'),
    el('button', { class: 'pill', onclick: copySummary }, 'Copy as markdown')));
  return body;
}

function actionRow(item, showMeeting) {
  const row = el('div', { class: `action${item.done ? ' done' : ''}` });
  const box = el('input', { type: 'checkbox', ...(item.done ? { checked: 'checked' } : {}) });
  box.addEventListener('change', async () => {
    await api(`/actions/${item.id}`, { method: 'POST', body: { done: box.checked } });
    row.classList.toggle('done', box.checked);
  });
  const meta = [item.owner, item.due].filter(Boolean).join(' · ');
  row.append(box, el('div', {},
    el('div', { class: 'txt' }, item.text),
    (meta || showMeeting)
      ? el('div', { class: 'meta' }, [meta, showMeeting ? `${item.title} · ${item.started_at?.slice(0, 10)}` : null].filter(Boolean).join('  —  '))
      : null));
  return row;
}

async function renderTranscript() {
  const host = el('div', {});
  if (!state.transcript) {
    // Fetch before building the node. Re-entering renderMeeting() here instead
    // would race its own caller, which then overwrites the result with a spinner.
    try {
      const data = await api(`/meetings/${state.current.meeting.uid}/transcript`);
      state.transcript = data.segments;
    } catch (err) {
      host.append(el('p', { class: 'hint' }, `Could not load the transcript: ${err.message}`));
      return host;
    }
  }
  if (!state.transcript.length) {
    host.append(el('p', { class: 'hint' }, 'No speech was recognized in this recording.'));
    return host;
  }

  const filter = el('input', {
    type: 'search', placeholder: 'Filter lines…',
    style: 'width:100%;background:var(--panel-2);border:1px solid var(--line);border-radius:10px;padding:8px 10px;outline:none;margin-bottom:16px',
  });
  const lines = el('div', {});
  const paint = (needle = '') => {
    lines.replaceChildren();
    const lower = needle.toLowerCase();
    for (const seg of state.transcript) {
      if (lower && !seg.text.toLowerCase().includes(lower)) continue;
      const text = lower
        ? esc(seg.text).replace(new RegExp(`(${lower.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi'), '<mark>$1</mark>')
        : esc(seg.text);
      lines.append(el('div', { class: `line ${seg.source}`, id: `seg-${Math.round(seg.start_s)}` },
        el('div', { class: 'ts' }, seg.timestamp),
        el('div', {}, el('span', { class: 'who' }, seg.speaker), el('span', { html: text }))));
    }
    if (!lines.children.length) lines.append(el('p', { class: 'hint' }, 'No lines match.'));
  };
  filter.addEventListener('input', () => paint(filter.value.trim()));
  paint();
  host.append(filter, lines);
  return host;
}

function chatKey() {
  return state.current ? state.current.meeting.uid : '__all__';
}

function renderAsk(scopeLabel) {
  const key = chatKey();
  const turns = state.chats[key] || [];
  const host = el('div', { class: 'askwrap' });

  if (!turns.length) {
    host.append(el('p', { class: 'hint' },
      `Ask anything about ${scopeLabel}. Answers cite the exact moment they came from.`));
  }

  for (const turn of turns) {
    const node = el('div', { class: `msg ${turn.role}` },
      el('div', { class: 'role' }, turn.role === 'user' ? 'You' : 'Claude'));
    const body = el('div', { class: 'doc' });
    body.innerHTML = turn.role === 'assistant'
      ? linkCitations(markdown(turn.content))
      : markdown(turn.content);
    node.append(body);
    host.append(node);
  }

  if (state.busy) {
    host.append(el('div', { class: 'msg assistant' },
      el('span', { class: 'spinner' }), ' Searching your meetings…'));
  }

  const box = el('textarea', { placeholder: 'e.g. what did we decide about the launch date?', rows: 2 });
  const send = el('button', { class: 'primary', onclick: () => submitAsk(box) }, 'Ask');
  box.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && (ev.metaKey || ev.ctrlKey || !ev.shiftKey)) {
      ev.preventDefault();
      submitAsk(box);
    }
  });
  host.append(el('div', { class: 'askbar' }, box, send));
  setTimeout(() => box.focus(), 30);
  return host;
}

async function submitAsk(box) {
  const question = box.value.trim();
  if (!question || state.busy) return;
  const key = chatKey();
  state.chats[key] = state.chats[key] || [];
  state.chats[key].push({ role: 'user', content: question });
  box.value = '';
  state.busy = true;
  rerender();

  try {
    const history = state.chats[key].slice(0, -1).slice(-6)
      .map((t) => ({ role: t.role, content: t.content }));
    const result = await api('/ask', {
      method: 'POST',
      body: {
        question,
        meeting: state.current ? state.current.meeting.uid : null,
        history,
      },
    });
    state.chats[key].push({ role: 'assistant', content: result.answer, citations: result.citations });
  } catch (err) {
    state.chats[key].push({ role: 'assistant', content: `Could not answer: ${err.message}` });
  } finally {
    state.busy = false;
    rerender();
  }
}

/* --------------------------------------------------------------- actions */

async function toggleRecord() {
  const live = state.status?.recording?.recording;
  try {
    if (live) {
      const res = await api('/record/stop', { method: 'POST' });
      toast('Stopped. Transcribing and summarizing…');
      setTimeout(refreshMeetings, 1200);
      return res;
    }
    await api('/record/start', { method: 'POST', body: {} });
    toast('Recording.');
  } catch (err) {
    toast(err.message);
  }
  await refreshStatus();
}

async function summarize(force) {
  if (state.busy) return;
  state.busy = true;
  toast(force ? 'Regenerating summary…' : 'Summarizing…');
  try {
    await api(`/meetings/${state.current.meeting.uid}/summarize`, { method: 'POST', body: { force } });
    await openMeeting(state.current.meeting.uid);
    toast('Summary ready.');
  } catch (err) {
    toast(err.message);
  } finally {
    state.busy = false;
    rerender();
  }
}

async function translatePrompt() {
  const lang = prompt('Translate into which language?\n(e.g. Indonesian, Japanese, Spanish, French)');
  if (!lang) return;
  const kind = state.tab === 'transcript' ? 'transcript' : 'summary';
  toast(`Translating ${kind} to ${lang}…`);
  try {
    await api(`/meetings/${state.current.meeting.uid}/translate`, { method: 'POST', body: { lang, kind } });
    if (kind === 'summary') {
      state.lang = lang;
      await openMeeting(state.current.meeting.uid);
    } else {
      const text = await api(`/meetings/${state.current.meeting.uid}/transcript?lang=${encodeURIComponent(lang)}`);
      state.transcript = String(text).split('\n').filter(Boolean).map((line) => {
        const match = line.match(/^\[(\d+:\d+:\d+)\]\s*([^:]+):\s*(.*)$/);
        return match
          ? { timestamp: match[1], speaker: match[2], text: match[3], source: 'system', start_s: tsToSeconds(match[1]) }
          : { timestamp: '', speaker: '', text: line, source: 'system', start_s: 0 };
      });
      rerender();
    }
    toast(`Translated to ${lang}.`);
  } catch (err) {
    toast(err.message);
  }
}

async function copySummary() {
  try {
    await navigator.clipboard.writeText(state.current.summary.markdown);
    toast('Copied.');
  } catch {
    toast('Could not access the clipboard.');
  }
}

async function showActions() {
  state.current = null;
  const data = await api('/actions?open_only=false');
  const wrap = el('div', { class: 'wrap' },
    el('div', { class: 'mhead' }, el('h1', {}, 'Action items')));
  const list = el('div', { class: 'actions-list', style: 'margin-top:20px' });
  if (!data.actions.length) {
    list.append(el('p', { class: 'hint' }, 'Nothing tracked yet. Action items appear here once meetings are summarized.'));
  }
  for (const item of data.actions) list.append(actionRow(item, true));
  wrap.append(list);
  $('#main').replaceChildren(wrap);
  renderMeetingList();
}

function showAskAll() {
  state.current = null;
  state.transcript = null;
  renderMeetingList();
  $('#main').replaceChildren(el('div', { class: 'wrap' },
    el('div', { class: 'mhead' },
      el('h1', {}, 'Ask your meetings'),
      el('div', { class: 'sub' }, el('span', {}, `${state.meetings.length} meetings indexed`))),
    el('div', { style: 'margin-top:24px' }, renderAsk('anything you have recorded'))));
}

/* --------------------------------------------------------------- render */

async function renderMeeting() {
  const wrap = el('div', { class: 'wrap' });
  wrap.append(meetingHeader(state.current.meeting), renderTabs());

  if (state.tab === 'summary') wrap.append(renderSummary());
  else if (state.tab === 'transcript') wrap.append(await renderTranscript());
  else wrap.append(renderAsk('this meeting'));

  $('#main').replaceChildren(wrap);
}

function rerender() {
  if (state.current) renderMeeting();
  else if (document.querySelector('.askwrap')) showAskAll();
  renderRecorder();
}

async function openMeeting(uid) {
  state.transcript = null;
  state.current = await api(`/meetings/${uid}?lang=${encodeURIComponent(state.lang)}`);
  if (!state.current.summary?.markdown && state.lang !== 'source') {
    state.lang = 'source';
    state.current = await api(`/meetings/${uid}`);
  }
  renderMeetingList();
  await renderMeeting();
}

async function refreshMeetings() {
  const data = await api(`/meetings?limit=100${state.query ? `&q=${encodeURIComponent(state.query)}` : ''}`);
  state.meetings = data.meetings;
  renderMeetingList();
}

async function refreshStatus() {
  try {
    state.status = await api('/status');
  } catch {
    state.status = null;
  }
  renderRecorder();
  const tag = $('#engineTag');
  if (state.status) {
    const llm = state.status.llm || {};
    const active = String(llm.active || '');
    if (active.startsWith('local:') && llm.local?.ready) {
      tag.textContent = 'local';
      tag.title = `Whisper ${state.status.whisper.model} · ${llm.local.model} (${llm.local.context_tokens} tokens) — nothing leaves this machine`;
    } else if (active.startsWith('anthropic:') && llm.anthropic?.ready) {
      tag.textContent = 'claude';
      tag.title = `Whisper ${state.status.whisper.model} · ${llm.anthropic.model}`;
    } else {
      tag.textContent = 'no model';
      tag.title = `No LLM available. Local: ${llm.local?.error || '—'}. Claude: ${llm.anthropic?.error || '—'}`;
    }
  }
}

/* --------------------------------------------------------------- events */

document.addEventListener('click', (ev) => {
  const cite = ev.target.closest('.cite');
  if (!cite) return;
  const seconds = tsToSeconds(cite.dataset.ts);
  const jump = async () => {
    state.tab = 'transcript';
    await renderMeeting();
    setTimeout(() => {
      let best = null;
      for (const node of document.querySelectorAll('.line')) {
        const ts = node.querySelector('.ts')?.textContent;
        if (ts && Math.abs(tsToSeconds(ts) - seconds) < 6) { best = node; break; }
      }
      if (best) {
        best.scrollIntoView({ block: 'center', behavior: 'smooth' });
        best.classList.add('hit');
      }
    }, 120);
  };
  const target = String(cite.dataset.meeting);
  if (state.current && String(state.current.meeting.id) === target) jump();
  else openMeeting(target).then(jump);
});

let searchTimer;
$('#searchInput').addEventListener('input', (ev) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    state.query = ev.target.value.trim();
    refreshMeetings();
  }, 220);
});

$('#askAllBtn').addEventListener('click', showAskAll);
$('#actionsBtn').addEventListener('click', showActions);

/* Quitting from here matters: started from the Start Menu, sumo has no window
   to close and no console to Ctrl+C. Two clicks rather than a confirm dialog,
   and recording is called out because stopping mid-meeting ends it. */
let quitArmed = false;
$('#quitBtn').addEventListener('click', async (ev) => {
  const btn = ev.currentTarget;
  const recording = !!state.status?.recording?.recording;

  if (!quitArmed) {
    quitArmed = true;
    btn.classList.add('armed');
    btn.textContent = recording ? 'Recording — click again to stop & quit' : 'Click again to quit';
    setTimeout(() => {
      if (!quitArmed) return;
      quitArmed = false;
      btn.classList.remove('armed');
      btn.textContent = 'Quit sumo';
    }, 5000);
    return;
  }

  quitArmed = false;
  btn.disabled = true;
  btn.textContent = recording ? 'Finishing transcript…' : 'Shutting down…';
  (state.timers || []).forEach(clearInterval);  // stop polling a dying daemon
  try {
    if (recording) await api('/record/stop', { method: 'POST', body: {} });
    await api('/shutdown', { method: 'POST', body: {} });
  } catch (err) {
    // A daemon that exits before answering looks like a network error; that is
    // success, not failure.
    if (!/Failed to fetch|NetworkError|load failed/i.test(String(err))) {
      toast(`Could not stop sumo: ${err.message}`);
      btn.disabled = false;
      btn.textContent = 'Quit sumo';
      return;
    }
  }
  document.body.innerHTML =
    '<div class="goodbye"><h1>sumo has stopped.</h1>'
    + '<p>Start it again from the Start Menu, or run <code>sumo app</code>.</p></div>';
});

/* --------------------------------------------------------------- boot */

(async function boot() {
  renderEmpty();
  await Promise.all([refreshStatus(), refreshMeetings()]);
  if (state.meetings.length) openMeeting(state.meetings[0].uid);

  let lastRecording = false;
  state.timers = [
    setInterval(async () => {
      await refreshStatus();
      const recording = !!state.status?.recording?.recording;
      if (lastRecording && !recording) setTimeout(refreshMeetings, 1500);
      lastRecording = recording;
    }, 2000),
    setInterval(refreshMeetings, 15000),
  ];
})();
