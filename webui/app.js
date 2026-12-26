// The playtest page. The server holds the whole event (Forge's draft and match, our agent); this page shows the
// state it is sent and posts the tester's clicks. Nothing here decides what is legal or what the tester may see:
// a hidden card arrives as {hidden: true} and nothing more.
'use strict';

const $ = (id) => document.getElementById(id);
// *** ONE PAGE, SEVERAL SERVERS. *** Each draft format is its own play server, mounted under its own path of one origin
// (/ for M10-M15, /fdn/ for Foundations), so every request is relative to the page's path and the session token is kept
// per path: a token is one server's, and the other server does not know it.
const TOKEN_KEY = 'pt_token:' + location.pathname;
const FORMATS = [{ path: '/', name: 'M10-M15' }, { path: '/fdn/', name: 'Foundations' }];
// A token in the URL fragment (#token=...) is taken as the session's: it lets a second view of a session (a headless
// screenshot of the board) open without logging in again. A fragment is never sent to the server.
const hashToken = new URLSearchParams(location.hash.slice(1)).get('token');
if (hashToken) sessionStorage.setItem(TOKEN_KEY, hashToken);
let token = sessionStorage.getItem(TOKEN_KEY) || '';
// The invite code a login in this tab used, kept under one key for every path: a lobby button to another format's
// server goes there in this tab, and that page logs in with it, so a tester never types the code twice.
const CODE_KEY = 'pt_code';
let state = null;
let version = -1;
let polling = false;
const deckSel = new Set();     // build screen: pool indices in the deck
const basics = { Plains: 0, Island: 0, Swamp: 0, Mountain: 0, Forest: 0 };

// ------------------------------------------------------------------ server

async function post(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(Object.assign({ token }, body)) });
  const j = await r.json().catch(() => ({ error: 'bad response' }));
  if (!r.ok || j.error) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}

async function act(body) {
  try {
    const j = await post('api/act', body);
    if (j.ok === false && j.error) toast(j.error);
  } catch (e) {
    toast(e.message);
    if (/not logged in/.test(e.message)) logout();
  }
}

async function poll() {
  if (polling) return;
  polling = true;
  while (token) {
    try {
      const r = await fetch('api/state?token=' + encodeURIComponent(token) + '&v=' + version);
      const j = await r.json();
      // A 200 that carries an error is the event's state (a refused deck, an event whose thread failed): rendered,
      // not retried. Only a failed request is a lost connection.
      if (!r.ok) {
        if (/not logged in/.test(j.error || '')) { logout(); break; }
        throw new Error(j.error || 'HTTP ' + r.status);
      }
      version = j.v;
      state = j;
      render();
      $('status').textContent = '';
    } catch (e) {
      $('status').textContent = 'Reconnecting…';
      await new Promise((res) => setTimeout(res, 2000));
    }
  }
  polling = false;
}

function logout() {
  token = '';
  sessionStorage.removeItem(TOKEN_KEY);
  show('login');
}

// The code field leaves focus before the screen changes, so no browser popup anchored to it outlives the login screen.
async function login() {
  $('loginErr').textContent = '';
  if (!$('code').value.trim()) return;
  $('code').blur();
  try {
    const j = await fetch('api/login', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code: $('code').value.trim() }) }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    token = j.token;
    sessionStorage.setItem(CODE_KEY, $('code').value.trim());
    if (j.consent && j.consent.needed) {
      // a pending token can only agree: it is kept out of sessionStorage, so a reload asks for the code again
      await showConsent(j.consent.prior_events > 0);
      return;
    }
    startSession();
  } catch (e) {
    $('loginErr').textContent = e.message;
  }
}
$('loginBtn').onclick = login;

// A self-serve code. The server says whether codes are being given; the page asks only then. A code this browser
// was given is kept (localStorage) and shown again instead of the form, so a reload never asks for a second one.
const GIVEN_KEY = 'pt_given_code';
function showGiven(code) {
  $('codeAsk').classList.add('hidden');
  $('codeShown').textContent = code;
  $('codeGiven').classList.remove('hidden');
  $('codeMail').classList.add('hidden');
  if (!$('code').value.trim()) $('code').value = code;
}
(async () => {
  let given = null;
  try { given = localStorage.getItem(GIVEN_KEY); } catch (e) { /* storage blocked: the form still works */ }
  if (given) { showGiven(given); return; }
  try {
    const j = await fetch('api/code', { cache: 'no-store' }).then((r) => r.json());
    if (j.open) {
      $('codeAsk').classList.remove('hidden');
      $('codeMailLead').textContent = 'Or:';
    }
  } catch (e) { /* the email link stays */ }
})();
$('codeBtn').onclick = async () => {
  $('codeErr').textContent = '';
  const limited = $('rankLimited').value;
  if (!limited) { $('codeErr').textContent = 'Choose your Arena Limited rank, or "Prefer not to say".'; return; }
  $('codeBtn').disabled = true;
  try {
    const j = await fetch('api/code', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ limited, constructed: $('rankConstructed').value }) }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    try { localStorage.setItem(GIVEN_KEY, j.code); } catch (e) { /* shown on screen regardless */ }
    showGiven(j.code);
  } catch (e) {
    $('codeErr').textContent = e.message;
  } finally {
    $('codeBtn').disabled = false;
  }
};
// the login screen names the format this server drafts and links to the others (same invite code)
(() => {
  const here = FORMATS.find((f) => f.path === location.pathname) || FORMATS[0];
  const box = $('formats');
  const others = FORMATS.filter((f) => f !== here);
  box.append('Drafting ' + here.name + '.');
  if (!others.length) return;
  box.append(' Also: ');
  others.forEach((f, i) => {
    if (i) box.append(', ');
    const a = el('a', '', f.name);
    a.href = f.path;
    box.append(a);
  });
  box.append(' (same invite code).');
})();
$('code').addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); login(); } });

function startSession() {
  sessionStorage.setItem(TOKEN_KEY, token);
  version = -1;
  poll();
}

// The consent statement is consent.html itself, so what the gate shows is the file whose sha256 the server records.
async function showConsent(prior) {
  const html = await fetch('consent.html', { cache: 'no-store' }).then((r) => r.text());
  const doc = new DOMParser().parseFromString(html, 'text/html');
  $('consentText').replaceChildren(...doc.getElementById('statement').childNodes);
  $('consentPrior').classList.toggle('hidden', !prior);
  $('leaveOutPrior').checked = false;
  $('consentErr').textContent = '';
  show('consent');
}

$('agree').addEventListener('click', async () => {
  try {
    await post('api/consent', { agree: true, leave_out_prior: $('leaveOutPrior').checked });
    startSession();
  } catch (e) {
    $('consentErr').textContent = e.message;
    if (/not logged in/.test(e.message)) logout();
  }
});

// ------------------------------------------------------------------ helpers

function show(id) {
  for (const s of document.querySelectorAll('.screen')) s.classList.toggle('on', s.id === id);
}

let toastTimer = 0;
function toast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), 4000);
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

// The server serves card images from its own cache (filled from Scryfall once per card), so a page full of cards
// is not a burst of requests to Scryfall.
function imgUrl(c) {
  return 'img?name=' + encodeURIComponent(c.name) + '&set=' + encodeURIComponent(c.set || '');
}

// The board is redrawn on every update, so each card's image is loaded once and cloned afterwards: a clone of a
// decoded image paints at once, where a fresh <img> flashes blank while it decodes.
const loadedImages = new Map();
// url -> when it last failed: a failure is retried after FAIL_RETRY_MS (the server may have been waiting out a
// Scryfall limit), not remembered for the life of the page
const failedImages = new Map();
const FAIL_RETRY_MS = 30000;
const recentlyFailed = (url) => failedImages.has(url) && Date.now() - failedImages.get(url) < FAIL_RETRY_MS;
function imageFor(c, onFail) {
  const url = imgUrl(c);
  let base = loadedImages.get(url);
  if (!base) {
    base = new Image();
    base.alt = c.name;
    base.src = url;
    loadedImages.set(url, base);
  }
  const img = base.cloneNode();
  img.onerror = () => { failedImages.set(url, Date.now()); loadedImages.delete(url); img.remove(); onFail(); };
  return img;
}

// A card face: its image when it loads, otherwise the card's own text. Hidden cards are a card back.
function cardEl(c, opts = {}) {
  const d = el('div', 'card');
  d.cardData = c;                                            // the touch zoom shows it (TOUCH, below)
  if (c && c.id !== undefined) d.dataset.id = c.id;          // arrows find cards by id
  if (!c || c.hidden) {
    d.classList.add('hidden');
    if (c && c.power !== undefined) d.appendChild(badge('pt', c.power + '/' + c.toughness));
    if (c && c.tapped && opts.board) d.classList.add('tapped');
    return d;
  }
  const txt = el('div', 'txt');
  txt.innerHTML = '';
  const b = el('b', '', c.name + (c.cost ? ' ' + c.cost : ''));
  txt.appendChild(b);
  txt.appendChild(el('div', '', c.type || ''));
  txt.appendChild(el('div', '', c.text || ''));
  if (!c.token && !recentlyFailed(imgUrl(c))) {
    d.appendChild(imageFor(c, () => d.appendChild(txt)));
  } else {
    d.appendChild(txt);
  }
  // Forge's card overlays on the board: the name across the top, P/T bottom right, and its summoning-sickness mark
  if (opts.board) d.appendChild(el('div', 'nm', c.name));
  if (c.power !== undefined && (c.creature || c.token)) d.appendChild(badge('pt', c.power + '/' + c.toughness));
  if (c.loyalty) d.appendChild(badge('pt', c.loyalty));
  if (c.damage) d.appendChild(badge('dmg', c.damage + ' dmg'));
  if (c.counters) d.appendChild(badge('ctr', Object.entries(c.counters).map(([k, v]) => v + ' ' + k).join(', ')));
  if (c.sick && c.creature && opts.board) {
    const s = el('span', 'sickmark', '⟳');
    s.title = 'Summoning sick: cannot attack or tap this turn';
    d.appendChild(s);
  }
  if (c.tapped && opts.board) d.classList.add('tapped');
  if (c.selectable) d.classList.add('selectable');
  if (c.highlighted) d.classList.add('highlighted');
  if (!TOUCH) {
    d.addEventListener('mouseenter', () => showDetail(c));
    d.addEventListener('mouseleave', () => $('zoom').classList.add('hidden'));
  }
  return d;
}

// *** ON A TOUCH SCREEN THE FIRST TAP ON A CARD SHOWS IT; ONLY A SECOND ONE ACTS. *** A phone has no hover, so the large
// view never opened, cards are drawn too small to read, and a tap picked or played the card at once: a draft was
// unplayable. So a tap on a card shows it large (its image and text, floating, above everything); tapping the large
// card, or the same card again, does what the tap would have done (pick, play, choose); a tap anywhere else closes
// it. Caught in the capture phase, before any card's own handler, so every screen and dialog gets it.
const TOUCH = window.matchMedia('(hover: none)').matches;
let armed = null;                                           // the card element the large view shows
function disarm() {
  armed = null;
  $('zoom').classList.add('hidden');
}
if (TOUCH) {
  document.addEventListener('click', (ev) => {
    const z = $('zoom');
    if (z.contains(ev.target)) {                            // the large card: act as the card itself would
      ev.stopPropagation();
      ev.preventDefault();
      const target = armed;
      if (target && target.isConnected && target.onclick) {
        target.click();                                     // still armed: this listener lets it through, and disarms
      } else {
        disarm();
      }
      return;
    }
    const card = ev.target.closest && ev.target.closest('.card');
    if (!card || !card.cardData || card.classList.contains('hidden')) {
      if (armed) disarm();
      return;
    }
    if (card === armed) {                                   // the second tap: let it through
      disarm();
      return;
    }
    ev.stopPropagation();
    ev.preventDefault();
    armed = card;
    showDetail(card.cardData, card.onclick ? 'Tap the card to choose it · tap elsewhere to close'
      : 'Tap elsewhere to close');
  }, true);
  // iPhone Safari turns a tap into a click only on an element it deems clickable: a link, a control, one with a click
  // listener of its own, or cursor: pointer (style.css). A listener on the document does not count, so without these a
  // tap on the large card or on the page around the cards never reached the listener above: the large card could be
  // neither chosen nor closed. Empty listeners, there only to mark the elements clickable.
  for (const e of [$('zoom'), document.querySelector('main')]) if (e) e.addEventListener('click', () => {});
}

function badge(cls, text) {
  return el('span', 'badge ' + cls, text);
}

// The card under the pointer, large, with its rules text: Forge's Card Detail and Card Picture panels. On the draft
// and deck screens (no side panel) it floats; on the board it is the side panel's first section and stays put.
let detailCard = null;
function showDetail(c, touchHint) {
  detailCard = c;
  // a touch screen always floats it: its side panel sits below the board, out of sight
  const inMatch = $('match').classList.contains('on') && !touchHint;
  const z = inMatch ? $('detail') : $('zoom');
  z.innerHTML = '';
  if (!c.token && !recentlyFailed(imgUrl(c))) z.appendChild(imageFor(c, () => {}));
  z.appendChild(el('div', 'ztxt', [c.name + (c.cost ? '  ' + c.cost : ''), c.type, c.text,
    c.power !== undefined ? c.power + '/' + c.toughness : ''].filter(Boolean).join('\n')));
  if (touchHint) z.appendChild(el('div', 'hint', touchHint));
  if (!inMatch) z.classList.remove('hidden');
}

// ------------------------------------------------------------------ screens

function render() {
  const s = state;
  if (!s) return;
  $('failBar').classList.toggle('hidden', !s.failed);
  if (s.failed) $('failMsg').textContent = s.error;
  else if (s.error) toast(s.error);
  renderEvents(s);
  $('endEvent').style.display = ['DRAFT', 'BUILD', 'MATCH'].includes(s.phase) ? '' : 'none';
  switch (s.phase) {
    case 'LOBBY': renderLobby(); break;
    case 'DRAFT': renderDraft(); break;
    case 'BUILD': renderBuild(); break;
    case 'MATCH': renderMatch(); break;
    case 'DONE': renderDone(); break;
  }
}

function renderLobby() {
  show('lobby');
  // a new event (the first, or another after a finished one) builds its deck from scratch
  buildInit = false;
  deckSel.clear();
  for (const k of Object.keys(basics)) basics[k] = 0;
  const box = $('sets');
  box.innerHTML = '';
  for (const set of state.sets) {
    const b = el('button', '', set);
    b.onclick = () => act({ action: 'start', set });
    box.appendChild(b);
  }
  // the other formats are other servers: their button goes to that server's page, which logs in with this tab's code
  for (const f of FORMATS.filter((f) => f.path !== location.pathname)) {
    const b = el('button', '', f.name);
    b.title = 'Draft ' + f.name + ' (same invite code)';
    b.onclick = () => { location.href = f.path; };
    box.appendChild(b);
  }
}

function renderDraft() {
  show('draft');
  const d = state.draft || { pack: [], pool: [] };
  $('draftTitle').textContent = state.set + ' draft, pick ' + d.pick;
  const pack = $('pack');
  pack.innerHTML = '';
  d.pack.forEach((c, i) => {
    const e = cardEl(c);
    e.onclick = () => { pack.replaceChildren(el('p', 'hint', 'Waiting for the next pack\u2026')); act({ action: 'pick', index: i }); };
    pack.appendChild(e);
  });
  renderPool($('pool'), d.pool);
  $('poolCount').textContent = d.pool.length;
}

function sortCards(list) {
  const order = (c) => (c.land ? 9 : 0) + (c.cmc || 0) / 100;
  return list.slice().sort((a, b) => order(a.c) - order(b.c) || a.c.name.localeCompare(b.c.name));
}

// A pile of cards laid out as a curve: one column per mana value (lands last), each column a stack that shows every
// card's name strip, as deckbuilders lay out a pool. items are {c, i}; make(c, i) builds a card's element.
const CURVE_COLS = [['0–1', (v) => v <= 1], ['2', (v) => v === 2], ['3', (v) => v === 3], ['4', (v) => v === 4],
  ['5', (v) => v === 5], ['6+', (v) => v >= 6]];
function renderCurve(box, items, make) {
  box.innerHTML = '';
  box.classList.add('curve');
  const cols = CURVE_COLS.map(([label, has]) => [label, items.filter(({ c }) => !c.land && has(c.cmc || 0))]);
  cols.push(['Lands', items.filter(({ c }) => c.land)]);
  for (const [label, list] of cols) {
    if (!list.length) continue;
    const col = el('div', 'col');
    col.appendChild(el('div', 'colhead', `${label} (${list.length})`));
    for (const { c, i } of sortCards(list)) col.appendChild(make(c, i));
    box.appendChild(col);
  }
}

function renderPool(box, pool) {
  renderCurve(box, pool.map((c, i) => ({ c, i })), (c) => cardEl(c));
}

let buildInit = false;
function renderBuild() {
  show('build');
  const pool = state.build.pool;
  if (!buildInit) {
    // a first suggestion: every nonland card of the two colours with the most cards, plus lands to 40
    buildInit = true;
    deckSel.clear();
    const count = {};
    pool.forEach((c) => { for (const ch of (c.colors || '').replace(/[^WUBRG]/gi, '')) count[ch] = (count[ch] || 0) + 1; });
    const top = Object.entries(count).sort((a, b) => b[1] - a[1]).slice(0, 2).map((x) => x[0]);
    pool.forEach((c, i) => {
      const cs = (c.colors || '').replace(/[^WUBRG]/gi, '');
      if (!c.land && (cs === '' || [...cs].every((ch) => top.includes(ch)))) deckSel.add(i);
    });
  }
  const items = pool.map((c, i) => ({ c, i }));
  const make = (c, i) => {
    const e = cardEl(c);
    e.onclick = () => { deckSel.has(i) ? deckSel.delete(i) : deckSel.add(i); renderBuild(); };
    return e;
  };
  renderCurve($('deckCards'), items.filter(({ i }) => deckSel.has(i)), make);
  renderCurve($('sideCards'), items.filter(({ i }) => !deckSel.has(i)), make);
  const bx = $('basics');
  bx.innerHTML = '';
  for (const name of state.build.basics) {
    const w = el('span', '');
    w.style.marginRight = '14px';
    const minus = el('button', 'ghost', '−');
    const plus = el('button', 'ghost', '+');
    minus.onclick = () => { basics[name] = Math.max(0, basics[name] - 1); renderBuild(); };
    plus.onclick = () => { basics[name]++; renderBuild(); };
    w.append(name + ' ', minus, el('b', '', ' ' + basics[name] + ' '), plus);
    bx.appendChild(w);
  }
  const n = deckSel.size + Object.values(basics).reduce((a, b) => a + b, 0);
  $('deckCount').textContent = n;
  $('submitDeck').disabled = n < 40;
  $('buildErr').textContent = state.error || '';
}

$('submitDeck').onclick = () => act({ action: 'deck', main: [...deckSel], basics });

// ------------------------------------------------------------------ the board

// Forge's phase strip: every step but the untap step, with its labels. Clicking a step on a player's strip toggles
// whether you get priority there on that player's turn (lit = you stop), exactly Forge's "stops".
const PHASES = [['UPKEEP', 'UP'], ['DRAW', 'DR'], ['MAIN1', 'M1'], ['COMBAT_BEGIN', 'BC'],
  ['COMBAT_DECLARE_ATTACKERS', 'DA'], ['COMBAT_DECLARE_BLOCKERS', 'DB'], ['COMBAT_FIRST_STRIKE_DAMAGE', 'FS'],
  ['COMBAT_DAMAGE', 'CD'], ['COMBAT_END', 'EC'], ['MAIN2', 'M2'], ['END_OF_TURN', 'ET'], ['CLEANUP', 'CL']];
const PHASE_NAMES = { UPKEEP: 'upkeep', DRAW: 'draw step', MAIN1: 'precombat main', COMBAT_BEGIN: 'beginning of combat',
  COMBAT_DECLARE_ATTACKERS: 'declare attackers', COMBAT_DECLARE_BLOCKERS: 'declare blockers',
  COMBAT_FIRST_STRIKE_DAMAGE: 'first-strike damage', COMBAT_DAMAGE: 'combat damage', COMBAT_END: 'end of combat',
  MAIN2: 'postcombat main', END_OF_TURN: 'end step', CLEANUP: 'cleanup' };

function renderMatch() {
  show('match');
  const g = state.game;
  const m = state.match;
  $('matchInfo').innerHTML = '';
  $('matchInfo').append(el('div', '', `Round ${m.round + 1} of ${m.rounds}, game ${m.game || 1}`),
    el('div', 'hint', m.results.length ? 'Results: ' + m.results.join(', ') : ''));
  if (!g) {
    $('promptMsg').textContent = 'Starting the match…';
    $('buttons').style.visibility = 'hidden';
    renderDialog();
    return;
  }
  const attackers = new Map(), blockers = new Set();
  for (const a of g.combat) {
    attackers.set(a.attacker, a);
    a.blockers.forEach((b) => blockers.add(b));
  }
  const me = g.players.find((p) => p.me) || g.players[0];
  const opp = g.players.find((p) => p !== me);
  renderPlayer($('opp'), opp, g, attackers, blockers, false);
  renderPlayer($('me'), me, g, attackers, blockers, true);
  const hand = $('hand');
  hand.innerHTML = '';
  hand.appendChild(row(me.hand || [], attackers, blockers, false));

  const active = g.players.find((p) => p.id === g.activePlayer);
  $('phase').textContent = `Turn ${g.turn} · ${active ? active.name : ''} · ${PHASE_NAMES[g.phase] || g.phase.toLowerCase()}`;
  const st = $('stack');
  st.innerHTML = '';
  for (const it of g.stack) {
    const row = el('div', 'item');
    row.dataset.stack = it.id;
    if (it.source) {
      const c = cardEl(it.source);
      c.style.setProperty('--card-w', '56px');
      c.style.width = '56px'; c.style.height = '78px';
      row.appendChild(c);
    }
    row.appendChild(el('span', '', it.text));
    st.appendChild(row);
  }

  const p = state.prompt || {};
  if (g.gameOver) {
    $('promptMsg').textContent = (g.winner ? g.winner + ' won the game. ' : 'The game is over. ')
      + (state.matchOver ? 'The match is over.' : '');
    $('buttons').style.visibility = 'visible';
    const last = m.round + 1 >= m.rounds;
    setButton($('b1'), state.matchOver ? (last ? 'Finish' : 'Next round') : 'Next game', true, () => act({ action: 'next' }));
    setButton($('b2'), '', false);
  } else {
    $('promptMsg').textContent = p.message || '';
    $('buttons').style.visibility = 'visible';
    setButton($('b1'), p.b1, p.e1, () => act({ action: 'ok' }));
    setButton($('b2'), p.b2, p.e2, () => act({ action: 'cancel' }));
  }

  // the server sends Forge's default log (its medium verbosity), newest first, each line with its card's thumbnail
  // as Forge's log panel has it
  const log = $('log');
  log.innerHTML = '';
  for (const e of g.log) {
    const li = el('li', e.type === 'TURN' ? 'turn' : '');
    if (e.card) {
      const t = imageFor({ name: e.card, set: e.set }, () => {});
      t.className = 'thumb';
      li.appendChild(t);
    }
    li.appendChild(el('span', '', e.text));
    if (e.type !== 'TURN') {
      li.title = 'Click to flag this as a bad move by Ariadne';
      li.onclick = () => flagLine(e.text, g.turn);
    }
    log.appendChild(li);
  }
  for (const n of state.notices || []) toast(n);
  renderDialog();
  // after layout; a timer rather than an animation frame, which a background tab never runs
  setTimeout(() => drawArrows(g), 0);
}

// ---- arrows: attackers to what they attack (red), blockers to what they block (green), spells and abilities on the
// stack to their targets (orange), drawn over the board as Forge draws them over its play area.
function drawArrows(g) {
  const board = $('board');
  const svg = $('arrows');
  const box = board.getBoundingClientRect();
  svg.setAttribute('width', box.width);
  svg.setAttribute('height', box.height);
  svg.querySelectorAll('line').forEach((l) => l.remove());
  const centre = (node) => {
    if (!node) return null;
    const r = node.getBoundingClientRect();
    return r.width ? [r.left - box.left + r.width / 2, r.top - box.top + r.height / 2] : null;
  };
  const cardNode = (id) => board.querySelector(`.card[data-id="${id}"]`);
  const target = (id) => cardNode(id) || board.querySelector(`[data-player="${id}"]`);
  const line = (a, b, cls) => {
    if (!a || !b) return;
    const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    l.setAttribute('x1', a[0]); l.setAttribute('y1', a[1]);
    l.setAttribute('x2', b[0]); l.setAttribute('y2', b[1]);
    l.setAttribute('class', cls);
    l.setAttribute('marker-end', `url(#head-${cls})`);
    svg.appendChild(l);
  };
  // player and card ids are separate numberings and can coincide: a defender that is a player is found by name
  const playerNode = (id, name) => g.players.some((p) => p.id === id && p.name === name)
    ? board.querySelector(`[data-player="${id}"]`) : null;
  for (const a of g.combat) {
    const from = centre(cardNode(a.attacker));
    if (a.blockers.length) {
      for (const b of a.blockers) line(centre(cardNode(b)), from, 'block');
    } else {
      line(from, centre(playerNode(a.defender, a.defenderName) || target(a.defender)), 'attack');
    }
  }
  for (const it of g.stack) {
    const from = centre(board.querySelector(`[data-stack="${it.id}"]`));
    for (const t of it.targetCards) line(from, centre(cardNode(t)), 'target');
    for (const t of it.targetPlayers) line(from, centre(board.querySelector(`[data-player="${t}"]`)), 'target');
  }
}
window.addEventListener('resize', () => { if (state && state.game) drawArrows(state.game); });

function setButton(b, label, enabled, fn) {
  b.textContent = label || '';
  b.style.display = label ? '' : 'none';
  b.disabled = !enabled;
  b.onclick = enabled ? fn : null;
}

// A player's area as Forge lays it out: an info column (name, life, the zone counts, the mana pool), the phase
// strip, then the battlefield. The opponent's lands sit at the top edge, yours at the bottom.
function renderPlayer(box, p, g, attackers, blockers, mine) {
  box.innerHTML = '';
  if (!p) return;
  const col = el('div', 'pcol');
  col.appendChild(el('div', 'pname', p.name + (p.priority ? ' ⏳' : '')));
  const life = el('div', 'life' + (p.highlighted ? ' highlighted' : ''), String(p.life));
  life.dataset.player = p.id;
  life.title = 'Life. Click to target this player.';
  life.onclick = () => act({ action: 'player', id: p.id });
  col.appendChild(life);
  const stat = (icon, label, n, list) => {
    const s = el('div', 'stat' + (list && list.length ? ' link' : ''));
    s.title = label;
    s.append(el('span', 'ico', icon), el('b', '', String(n)));
    if (list && list.length) s.onclick = () => showZone((mine ? 'Your' : p.name + "'s") + ' ' + label.toLowerCase(), list, mine);
    return s;
  };
  col.append(stat('✋', 'Hand', p.handCount), stat('\u{1f4da}', 'Library', p.libraryCount),
    stat('⚰', 'Graveyard', (p.graveyard || []).length, p.graveyard),
    stat('✖', 'Exile', (p.exile || []).length, p.exile));
  if (p.counters) {
    for (const [k, v] of Object.entries(p.counters)) col.appendChild(stat('☠', k, v));
  }
  const mana = el('div', 'mana');
  for (const k of ['W', 'U', 'B', 'R', 'G', 'C']) {
    const v = (p.mana && p.mana[k]) || 0;
    const s = el('span', 'm m-' + k + (v ? '' : ' zero'), k + (v ? ' ' + v : ''));
    if (mine && v) { s.title = 'Pay with this floating mana'; s.onclick = () => act({ action: 'mana', color: k }); }
    mana.appendChild(s);
  }
  col.appendChild(mana);

  // the phase strip: lit = you get priority there on this player's turn; the current step is marked
  const strip = el('div', 'phases');
  const side = mine ? 'own' : 'opp';
  const stops = (state.stops && state.stops[side]) || [];
  for (const [ph, label] of PHASES) {
    const b = el('div', 'ph' + (stops.includes(ph) ? ' on' : '')
      + (g.activePlayer === p.id && g.phase === ph ? ' now' : ''), label);
    b.title = (stops.includes(ph) ? 'You stop at ' : 'You skip ') + (PHASE_NAMES[ph] || ph)
      + (mine ? ' on your turn' : " on your opponent's turn") + '. Click to change.';
    b.onclick = () => {
      const own = new Set(state.stops.own), opp = new Set(state.stops.opp);
      const set = mine ? own : opp;
      set.has(ph) ? set.delete(ph) : set.add(ph);
      act({ action: 'stops', own: [...own], opp: [...opp] });
    };
    strip.appendChild(b);
  }

  const field = el('div', 'field');
  const bf = boardOf(p, g);
  const stacks = battlefieldStacks(bf);
  const isLand = (s) => s.cards[0].land && !s.cards[0].creature;
  const rowOthers = stackRow(stacks.filter((s) => !isLand(s)), attackers, blockers);
  const rowLands = stackRow(stacks.filter(isLand), attackers, blockers);
  if (mine) {
    field.append(rowOthers, rowLands);
  } else {
    const backs = row(p.hand || [], attackers, blockers, false);
    backs.classList.add('backs');
    field.append(backs, rowLands, rowOthers);
  }
  // a zone Forge opened for a choice (a library search) is shown in full while it is open
  if (p.library && p.library.length && p.library.some((c) => c.selectable)) {
    field.append(el('div', 'hint', 'Library:'), row(p.library, attackers, blockers, false));
  }
  box.append(col, strip, field);
}

// ---- battlefield layout, after Forge's desktop PlayArea (forge.view.arcane.PlayArea) ----
// A STACK is a permanent with everything attached to it (auras, equipment, and what is attached to those), or a pile
// of identical lands (same name, same tapped state, nothing attached). Within a stack each card sits a fixed fraction
// of a card further down and right than the one behind it, so the front card is the host and its attachments peek
// out above and to the left; a pile shows at most MAX_DEPTH cards and a count. Stacks are spaced by the height minus
// the width of a card, so a tapped (sideways) card never covers the next stack.
const BOARD_W = 100, BOARD_H = 140;
const STACK_DX = Math.round(BOARD_W * 0.12), STACK_DY = Math.round(BOARD_H * 0.12);
const STACK_GAP = BOARD_H - BOARD_W + Math.round(BOARD_W * 0.04);
const MAX_DEPTH = 4;

// *** AN ATTACHMENT IS DRAWN WITH ITS HOST, ON THE HOST'S SIDE. *** An opponent's Pacifism on your creature is on their
// battlefield (they control it) but belongs in your creature's stack, as Forge's desktop draws it. So each side lays out
// every battlefield card whose attachment chain ends at one of its own permanents, whoever controls the card; a card
// with no id, or whose host is not on any battlefield, stays with its controller.
function boardOf(p, g) {
  const all = new Map(), side = new Map();
  for (const q of g.players) {
    for (const c of q.battlefield || []) {
      if (c.id !== undefined) { all.set(c.id, c); side.set(c.id, q.id); }
    }
  }
  const rootSide = (c, own) => {
    const seen = new Set();
    let x = c;
    while (x.attachedTo !== undefined && all.has(x.attachedTo) && !seen.has(x.id)) {
      seen.add(x.id);
      x = all.get(x.attachedTo);
    }
    return x === c ? own : side.get(x.id);
  };
  const out = [];
  for (const q of [p, ...g.players.filter((o) => o !== p)]) {
    for (const c of q.battlefield || []) {
      if ((c.id === undefined ? q.id : rootSide(c, q.id)) === p.id) out.push(c);
    }
  }
  return out;
}

function battlefieldStacks(cards) {
  const byId = new Map(cards.filter((c) => c.id !== undefined).map((c) => [c.id, c]));
  const attachedTo = (c) => (c.attachedTo !== undefined && byId.has(c.attachedTo) ? c.attachedTo : undefined);
  const children = new Map();
  for (const c of cards) {
    const h = attachedTo(c);
    if (h !== undefined) {
      if (!children.has(h)) children.set(h, []);
      children.get(h).push(c);
    }
  }
  const withAttachments = (host) => {
    const out = [host];
    for (const a of children.get(host.id) || []) out.push(...withAttachments(a));
    return out;
  };
  const stacks = [];
  for (const c of cards) {
    if (attachedTo(c) !== undefined) continue;                 // drawn in its host's stack
    const own = withAttachments(c);
    const pileable = c.land && !c.creature && own.length === 1 && !c.hidden;
    const pile = pileable && stacks.find((s) => s.pile && s.cards[0].name === c.name && !!s.cards[0].tapped === !!c.tapped);
    if (pile) pile.cards.push(c);
    else stacks.push({ cards: own, pile: pileable });
  }
  return stacks;
}

function stackRow(stacks, attackers, blockers) {
  const r = el('div', 'row zone');
  for (const s of stacks) {
    // the front card (the host, or the pile's top) is drawn last, furthest down and right
    const shown = s.pile ? s.cards.slice(0, MAX_DEPTH) : s.cards;
    const n = shown.length;
    const box = el('div', 'stack');
    box.style.width = (BOARD_W + (n - 1) * STACK_DX + STACK_GAP) + 'px';
    box.style.height = (BOARD_H + (n - 1) * STACK_DY) + 'px';
    shown.forEach((c, i) => {
      const pos = n - 1 - i;                                    // index 0 (host / pile top) at the front position
      const e = cardEl(c, { board: true });
      e.style.left = pos * STACK_DX + 'px';
      e.style.top = pos * STACK_DY + 'px';
      e.style.zIndex = String(n - i);
      if (attackers.has(c.id)) e.classList.add('attacking');
      if (blockers.has(c.id)) e.classList.add('blocking');
      if (c.id !== undefined) e.onclick = (ev) => { ev.stopPropagation(); act({ action: 'card', id: c.id }); };
      box.appendChild(e);
    });
    if (s.pile && s.cards.length > 1) {
      const b = badge('count', '×' + s.cards.length);
      b.style.left = (n - 1) * STACK_DX + 2 + 'px';
      b.style.top = (n - 1) * STACK_DY + 18 + 'px';             // below the front card's name strip
      box.appendChild(b);
    }
    r.appendChild(box);
  }
  return r;
}

function row(cards, attackers, blockers, board = true) {
  const r = el('div', 'row zone');
  for (const c of cards) {
    const e = cardEl(c, { board });
    if (attackers.has(c.id)) e.classList.add('attacking');
    if (blockers.has(c.id)) e.classList.add('blocking');
    if (c.id !== undefined) e.onclick = () => act({ action: 'card', id: c.id });
    r.appendChild(e);
  }
  return r;
}

// A card in your own zone takes a click as a card on the board does: Forge offers whatever can be activated or cast
// from there (an ability that works from the graveyard, flashback), so the click must reach it even when Forge is not
// asking for a choice. An opponent's card is clickable only while Forge offers it for a choice.
function showZone(title, list, mine) {
  const d = $('dialog');
  d.innerHTML = '';
  d.append(el('h3', '', title));
  const box = el('div', 'cards small');
  for (const c of list) {
    const e = cardEl(c);
    if ((mine || c.selectable) && c.id !== undefined) {
      e.onclick = () => { closeOverlay(); act({ action: 'card', id: c.id }); };
    }
    box.appendChild(e);
  }
  const close = el('button', 'ghost', 'Close');
  close.onclick = closeOverlay;
  d.append(box, el('div', 'actions'));
  d.lastChild.appendChild(close);
  $('overlay').classList.remove('hidden');
  overlayFor = -1;
}

function flagLine(text, turn) {
  const note = prompt('What was wrong with this move?\n\n' + text);
  if (note === null) return;
  act({ action: 'flag', logLine: text, turn, note });
  toast('Thanks, flagged.');
}

$('concede').onclick = () => { if (confirm('Concede this game?')) act({ action: 'concede' }); };
$('concedeMatch').onclick = () => {
  if (confirm('Concede this match and go on to the next opponent?')) act({ action: 'concedematch' });
};

// ------------------------------------------------------------------ dialogs (questions Forge asks the human)

// An option's face in a dialog: its card's image when it is a card the server let us see, otherwise its label.
function optionFace(o) {
  if (o.card && !o.card.hidden) {
    const c = cardEl(o.card);
    c.title = o.label;
    return c;
  }
  return el('div', 'opt', o.label);
}

const SEARCH_FROM = 24;     // a list of names longer than this gets a search box
const SEARCH_SHOW = 60;     // and at most this many of its matches are drawn at once

// A name as a search compares it: lower case, accents and ligatures folded, so "aether" finds "Æther".
function fold(s) {
  return s.toLowerCase().replace(/æ/g, 'ae').normalize('NFD').replace(/[̀-ͯ]/g, '');
}

let overlayFor = 0;     // the dialog id the overlay shows; -1 for a zone viewer
function closeOverlay() {
  $('overlay').classList.add('hidden');
  overlayFor = 0;
}

function renderDialog() {
  const dlg = state.dialog;
  if (!dlg) {
    if (overlayFor > 0) closeOverlay();
    return;
  }
  if (overlayFor === dlg.id) return;    // already showing it: keep the tester's half-made selection
  overlayFor = dlg.id;
  const q = dlg.q;
  const d = $('dialog');
  d.innerHTML = '';
  d.appendChild(el('h3', '', q.message || ''));
  const answer = (a) => act(Object.assign({ action: 'answer', id: dlg.id }, a));
  const actions = el('div', 'actions');
  const kind = dlg.kind;
  if (q.revealed) {
    const rv = el('div', 'cards small');
    q.revealed.forEach((c) => rv.appendChild(cardEl(c)));
    d.append(el('div', 'hint', 'Revealed:'), rv);
  }
  if (q.card) d.appendChild(cardEl(q.card));

  if (kind === 'confirm') {
    q.options.forEach((o, i) => {
      const b = el('button', i ? 'ghost' : '', o.label);
      b.onclick = () => answer({ index: i });
      actions.appendChild(b);
    });
  } else if (kind === 'choose') {
    const picked = new Set(q.selected || []);
    const opts = el('div', 'opts');
    const ok = el('button', '', 'OK');
    const face = (i) => {
      const o = q.options[i];
      const e = o.card ? cardEl(o.card) : el('div', 'opt', o.label);
      if (o.card) e.title = o.label;
      const sync = () => e.classList.toggle(o.card ? 'chosen' : 'on', picked.has(i));
      sync();
      e.onclick = () => {
        if (q.max === 1) { picked.clear(); picked.add(i); answer({ picks: [i] }); return; }
        picked.has(i) ? picked.delete(i) : (picked.size < q.max && picked.add(i));
        sync();
        ok.disabled = picked.size < q.min;
      };
      return e;
    };
    // A long list of names (a card to name: Forge offers every card name in the game; a creature type) gets a search
    // box, and only its matches are drawn: thousands of buttons are slow to draw and impossible to scan.
    if (q.options.length > SEARCH_FROM && !q.options.some((o) => o.card)) {
      const box = el('input', 'search');
      box.type = 'search';
      box.placeholder = 'Type to search…';
      box.autocomplete = 'off';
      const more = el('div', 'hint');
      const keys = q.options.map((o) => fold(o.label));
      let shown = [];
      const draw = () => {
        const s = fold(box.value.trim());
        const first = [], rest = [];
        keys.forEach((k, i) => {
          if (!s || k.startsWith(s)) first.push(i);
          else if (k.includes(s)) rest.push(i);
        });
        shown = first.concat(rest);         // names that start with the search before names that contain it
        opts.replaceChildren(...shown.slice(0, SEARCH_SHOW).map(face));
        more.textContent = shown.length > SEARCH_SHOW ? `${shown.length - SEARCH_SHOW} more: keep typing.`
          : shown.length ? '' : 'Nothing matches.';
      };
      box.oninput = draw;
      box.onkeydown = (ev) => {
        if (ev.key === 'Enter' && q.max === 1 && shown.length) answer({ picks: [shown[0]] });
      };
      draw();
      d.append(box, opts, more);
      setTimeout(() => box.focus(), 0);
    } else {
      q.options.forEach((_, i) => opts.appendChild(face(i)));
      d.appendChild(opts);
    }
    d.appendChild(el('div', 'hint', `Choose ${q.min === q.max ? q.min : q.min + ' to ' + q.max}.`));
    ok.disabled = picked.size < q.min;
    ok.onclick = () => answer({ picks: [...picked] });
    if (q.max !== 1 || q.min === 0) actions.appendChild(ok);
    if (q.min === 0 && q.max === 1) { ok.textContent = 'None'; ok.disabled = false; ok.onclick = () => answer({ picks: [] }); }
  } else if (kind === 'order') {
    // the cards in a row, the first (or top) on the left; each moves with the arrows under it
    const order = q.options.map((_, i) => i);
    const rowBox = el('div', 'opts');
    const draw = () => {
      rowBox.innerHTML = '';
      order.forEach((idx, pos) => {
        const o = q.options[idx];
        const cell = el('div', 'ordercell');
        cell.appendChild(optionFace(o));
        const ctl = el('div', 'orderctl');
        const left = el('button', 'ghost', '◀');
        const right = el('button', 'ghost', '▶');
        left.disabled = pos === 0;
        right.disabled = pos === order.length - 1;
        left.onclick = () => { [order[pos - 1], order[pos]] = [order[pos], order[pos - 1]]; draw(); };
        right.onclick = () => { [order[pos + 1], order[pos]] = [order[pos], order[pos + 1]]; draw(); };
        ctl.append(left, el('span', 'hint', String(pos + 1)), right);
        cell.appendChild(ctl);
        rowBox.appendChild(cell);
      });
    };
    draw();
    d.append(el('div', 'hint', (q.top ? q.top + ': ' : '') + 'leftmost is first (on top).'), rowBox);
    const ok = el('button', '', 'OK');
    ok.onclick = () => answer({ order });
    actions.appendChild(ok);
  } else if (kind === 'sideboard') {
    const all = q.main.map((c) => ({ c, inMain: true })).concat(q.side.map((c) => ({ c, inMain: false })));
    const mainBox = el('div', 'cards small'), sideBox = el('div', 'cards small');
    const count = el('b');
    const draw = () => {
      mainBox.innerHTML = '';
      sideBox.innerHTML = '';
      all.forEach((x) => {
        const e = cardEl(x.c);
        e.onclick = () => { x.inMain = !x.inMain; draw(); };
        (x.inMain ? mainBox : sideBox).appendChild(e);
      });
      count.textContent = all.filter((x) => x.inMain).length;
    };
    draw();
    d.append(el('div', 'hint', 'Click cards to move them between your deck and sideboard.'),
      el('h4', '', 'Deck: '), mainBox, el('h4', '', 'Sideboard'), sideBox);
    d.querySelector('h4').appendChild(count);
    // ticked: every later match of this event starts with this deck, not the deck as built
    const keepLabel = el('label', 'hint');
    const keep = el('input');
    keep.type = 'checkbox';
    keep.checked = !!q.kept;
    keepLabel.append(keep, ' Keep this deck for the rest of the event (every later match starts with it)');
    d.append(keepLabel);
    const ok = el('button', '', 'Done');
    ok.onclick = () => answer({ main: all.map((x, i) => (x.inMain ? i : -1)).filter((i) => i >= 0), keep: keep.checked });
    actions.appendChild(ok);
  } else if (kind === 'damage' || kind === 'divide') {
    // each target as its card (or its name, for a player), with its amount under it
    const targets = kind === 'damage' ? q.blockers.map((c) => ({ label: c.name || 'blocker', card: c })) : q.targets.slice();
    if (kind === 'damage' && q.trample) targets.push({ label: 'Defending player or planeswalker' });
    const total = kind === 'damage' ? q.damage : q.amount;
    if (kind === 'damage' && q.attacker) d.append(el('div', 'hint', 'Attacker:'), cardEl(q.attacker));
    const rowBox = el('div', 'opts');
    const inputs = targets.map((t) => {
      const cell = el('div', 'ordercell');
      cell.appendChild(optionFace(t));
      const inp = el('input');
      inp.type = 'number'; inp.min = 0; inp.value = 0; inp.style.width = '64px';
      cell.appendChild(inp);
      rowBox.appendChild(cell);
      return inp;
    });
    d.appendChild(rowBox);
    if (inputs.length) inputs[0].value = total;
    d.appendChild(el('div', 'hint', `Assign ${total} in total.`));
    const ok = el('button', '', 'OK');
    ok.onclick = () => answer({ amounts: inputs.map((i) => parseInt(i.value || '0', 10)) });
    actions.appendChild(ok);
    if (q.maySkip) {
      const sk = el('button', 'ghost', 'Skip');
      sk.onclick = () => answer({ skip: true });
      actions.appendChild(sk);
    }
  } else if (kind === 'input') {
    if (q.options) {
      q.options.forEach((o) => {
        const b = el('button', 'ghost', o.label);
        b.onclick = () => answer({ value: o.label });
        actions.appendChild(b);
      });
    } else {
      const inp = el('input');
      inp.value = q.initial || '';
      if (q.numeric) inp.type = 'number';
      d.appendChild(inp);
      const ok = el('button', '', 'OK');
      ok.onclick = () => answer({ value: inp.value });
      actions.appendChild(ok);
    }
  }
  d.appendChild(actions);
  $('overlay').classList.remove('hidden');
}

function renderDone() {
  show('done');
  const ul = $('results');
  ul.innerHTML = '';
  (state.match.results || []).forEach((r, i) => ul.appendChild(el('li', '', `Round ${i + 1}: ${r}`)));
}

$('again').onclick = () => act({ action: 'newevent' });

// ---- the tester's events: several can run at once; the list switches which one this page shows. Each event keeps
// its own deck-building choices here, so switching away from a half-built deck and back finds it as it was.
const savedBuild = {};
let viewing = null;
function switchBuildState(id) {
  if (viewing !== null) savedBuild[viewing] = { sel: [...deckSel], basics: { ...basics }, init: buildInit };
  const b = savedBuild[id];
  deckSel.clear();
  if (b) b.sel.forEach((i) => deckSel.add(i));
  for (const k of Object.keys(basics)) basics[k] = b ? b.basics[k] : 0;
  buildInit = b ? b.init : false;
  viewing = id;
}
const STAGE = { LOBBY: () => 'choosing a set', DRAFT: () => 'drafting', BUILD: () => 'building',
  MATCH: (e) => `round ${e.round + 1} of ${e.rounds}`, DONE: (e) => `done, ${e.wins}-${e.played - e.wins}` };
let eventsKey = '';
function renderEvents(s) {
  if (s.event !== viewing) switchBuildState(s.event);
  const evs = s.events || [];
  $('eventBar').style.display = evs.length ? '' : 'none';
  const key = JSON.stringify([s.event, evs]);
  if (key === eventsKey) return;              // rebuilt only on a change, so an open list is not reset under the mouse
  eventsKey = key;
  const sel = $('eventSel');
  sel.innerHTML = '';
  for (const e of evs) {
    const stage = e.failed ? 'stopped (server error)' : (STAGE[e.phase] || (() => e.phase))(e);
    const o = el('option', '', `Event ${e.n}${e.set ? ' · ' + e.set : ''} · ${stage}`);
    o.value = e.id;
    o.selected = e.id === s.event;
    sel.appendChild(o);
  }
}
$('eventSel').onchange = () => act({ action: 'switch', event: $('eventSel').value });
// Why a tester leaves an event. Events left unfinished are not a random sample of decks (a tester may drop the
// ones they dislike), so the reason is asked every time and logged with the event it is about.
const LEAVE_REASONS = [['bad_deck', "I don't like my deck"], ['no_time', 'No time / lost interest'], ['other', 'Another reason']];
function askLeave(title, sub, choices, send) {
  $('leaveTitle').textContent = title;
  $('leaveSub').textContent = sub;
  $('leaveNote').value = '';
  const btns = $('leaveBtns');
  btns.innerHTML = '';
  for (const [code, label] of choices) {
    const b = el('button', code === 'kept' ? '' : 'ghost', label);
    b.onclick = () => { $('leaveBox').classList.add('hidden'); send(code, $('leaveNote').value.trim()); };
    btns.appendChild(b);
  }
  $('leaveBox').classList.remove('hidden');
}
$('leaveCancel').onclick = () => $('leaveBox').classList.add('hidden');
function eventLabel(s) {
  const e = (s.events || []).find((x) => x.id === s.event);
  return e ? `Event ${e.n}${e.set ? ' (' + e.set + ', ' + (STAGE[e.phase] || (() => e.phase))(e) + ')' : ''}` : 'this event';
}
$('newEvent').onclick = () => {
  const running = state && ['DRAFT', 'BUILD', 'MATCH'].includes(state.phase) && !state.failed;
  if (!running) { act({ action: 'newevent' }); return; }
  askLeave('Starting a new draft', `What about ${eventLabel(state)}?`,
    [['kept', "Keep it, I'll come back to it"], ...LEAVE_REASONS.map(([c, l]) => [c, 'Leaving it: ' + l])],
    (reason, note) => act({ action: 'newevent', reason, note }));
};
$('failNew').onclick = () => act({ action: 'newevent' });
$('resumeEvent').onclick = () => act({ action: 'resume', event: state && state.event });
$('endEvent').onclick = () => {
  askLeave('End this event?', 'A game in progress is conceded; everything you played so far is kept. Why are you ending it?',
    LEAVE_REASONS, (reason, note) => act({ action: 'endevent', reason, note }));
};

// ------------------------------------------------------------------ start

if (token) poll();
else if (sessionStorage.getItem(CODE_KEY)) { $('code').value = sessionStorage.getItem(CODE_KEY); show('login'); login(); }
else show('login');
