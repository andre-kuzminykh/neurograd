'use strict'
/* A run as a graph of operations. The engine's reducer (neuronium/opgraph.py) says what each event changed, as patches;
   this page folds them up to a moment, lays the graph out and draws it: at the last moment while the run works, at any
   other when the time line is dragged. Texts of a run come from models and from the web: they are always set as text. */
{
const $ = id => document.getElementById(id)
const RECORD = JSON.parse($('record').textContent)  // {patches, …} in a recording; null when a server gives this page
const CALM = matchMedia('(prefers-reduced-motion: reduce)').matches
const later = f => requestAnimationFrame(f)

function el(tag, cls, ...inside) {
  const e = document.createElement(tag)
  if (cls) e.className = cls
  e.append(...inside.filter(x => x != null && x !== ''))
  return e
}
function svg(tag, attrs = {}, ...inside) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v)
  e.append(...inside)
  return e
}

// == words: each in English and in Russian ===========================================================================
let RU = false
const {words: WORDS, counts: COUNTS} = /*words*/null
const t = key => WORDS[key] ? WORDS[key][RU ? 1 : 0] : String(key ?? '')
const known = key => key in WORDS
const tr = text => known(text) ? t(text) : text  // what the engine says of itself, where it has a translation
const num = n => Number(n || 0).toLocaleString(RU ? 'ru' : 'en')
function many(n, what) {
  const [en, ru] = COUNTS[what], d = n % 10, h = n % 100
  return num(n) + '\u00a0' + (RU ? ru[d === 1 && h !== 11 ? 0 : d >= 2 && d <= 4 && (h < 12 || h > 14) ? 1 : 2] : en[n === 1 ? 0 : 1])
}
function span(ms) {  // how long: "0,8 с", "12 с", "3:07"
  if (ms < 0 || ms == null || isNaN(ms)) return ''
  const s = ms / 1000, unit = RU ? ' с' : ' s'
  if (s < 10) return s.toFixed(1).replace('.', RU ? ',' : '.') + unit
  return s < 100 ? Math.round(s) + unit : clock(ms)
}
const clock = ms => { const s = Math.max(0, Math.floor(ms / 1000)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` }
const cut = (text, n) => { text = String(text ?? '').replace(/\s+/g, ' ').trim(); return text.length > n ? text.slice(0, n - 1) + '…' : text }

// == icons ===========================================================================================================
const ICONS = {
  task: 'M12 3a9 9 0 1 0 9 9M12 8a4 4 0 1 0 4 4M12 12l8.500-8.500M16.500 3.500V7.500h4',
  recall: 'M5 4h11a2 2 0 0 1 2 2v14H7a2 2 0 0 1-2-2zM5 18a2 2 0 0 1 2-2h11M9 8h5',
  plan: 'M10 6h10M10 12h10M10 18h10M3.500 6l1.300 1.300L7.300 4.800M3.500 12l1.300 1.300 2.500-2.500M3.500 18l1.300 1.300 2.500-2.500',
  llm: 'M11 3l1.900 5.600L18.500 10.500l-5.600 1.900L11 18l-1.900-5.600L3.500 10.500l5.600-1.900zM19 16.500v4M17 18.500h4',
  think: 'M20 12a8 8 0 1 1-2.500-5.800M20 3.500v4h-4M12 8.500V12l2.500 1.800',
  tool: 'M14.600 6.200a4.300 4.300 0 0 0-5.700 5.400l-5.300 5.300a1.900 1.900 0 0 0 0 2.700l.800.800a1.900 1.900 0 0 0 2.700 0l5.300-5.300a4.300 4.300 0 0 0 5.400-5.700l-2.700 2.700-2.600-.700-.700-2.600z',
  globe: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM3 12h18M12 3c2.400 2.500 3.600 5.500 3.600 9s-1.200 6.500-3.600 9c-2.400-2.500-3.600-5.500-3.600-9s1.200-6.500 3.600-9z',
  search: 'M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20.500 20.500 16 16', file: 'M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h6',
  pencil: 'M4 20l1-4L16.500 4.500a2.100 2.100 0 0 1 3 3L8 19zM14.500 6.500l3 3', folder: 'M3 6h6l2 2h10v11H3z',
  shell: 'M3.500 5h17v14h-17zM7.500 9.500l2.500 2.500-2.500 2.500M12.500 15H16', calc: 'M6 3h12v18H6zM9 7h6M9 12h.010M12 12h.010M15 12h.010M9 16h.010M12 16h.010M15 16h.010',
  code: 'M9 4C7 4 6 5 6 7v2c0 1.500-.800 2.500-2 3 1.200.500 2 1.500 2 3v2c0 2 1 3 3 3M15 4c2 0 3 1 3 3v2c0 1.500.800 2.500 2 3-1.200.500-2 1.500-2 3v2c0 2-1 3-3 3',
  skill: 'M12 3l8 4.500v9L12 21l-8-4.500v-9zM12 12l8-4.500M12 12v9M12 12L4 7.500',
  agent: 'M12 3.500a2.500 2.500 0 1 0 0 5 2.500 2.500 0 0 0 0-5zM5.500 15.500a2.500 2.500 0 1 0 0 5 2.500 2.500 0 0 0 0-5zM18.500 15.500a2.500 2.500 0 1 0 0 5 2.500 2.500 0 0 0 0-5zM10.800 8.300l-4 7.200M13.200 8.300l4 7.200',
  human: 'M12 4a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM4.500 20c.800-3.600 3.800-5.500 7.500-5.500s6.700 1.900 7.500 5.500', words: 'M4 5h16v11H10l-4 4v-4H4zM8 9h8M8 12h5',
  check: 'M12 3l7.500 3v5.500c0 4.600-3 7.900-7.500 9.500-4.500-1.600-7.500-4.900-7.500-9.500V6zM8.500 11.800l2.500 2.500 4.500-4.800', answer: 'M5.500 21V4M5.500 4.500H18l-2.700 4.200L18 13H5.500',
  learn: 'M9 18h6M10 21h4M12 3a6 6 0 0 0-3.800 10.600c.800.700 1.300 1.500 1.300 2.400h5c0-.900.500-1.700 1.300-2.400A6 6 0 0 0 12 3z',
  way: 'M4 7h2.500c2 0 3.300 1 4.500 3l1.500 2.500c1.200 2 2.500 3 4.500 3h3M17.500 13l2.500 2.500-2.500 2.500M4 17h2.500c1.300 0 2.300-.400 3.200-1.300M14.500 8.200c.800-.800 1.500-1.200 2.500-1.200h3M17.500 4.500 20 7l-2.500 2.500',
  repair: 'M4 11a8 8 0 0 1 13.500-4.800L20 8.500M20 4v4.500h-4.500M20 13a8 8 0 0 1-13.500 4.800L4 15.500M4 20v-4.500h4.500', ask: 'M9.200 9.200a2.900 2.900 0 1 1 4.200 2.600c-1 .500-1.400 1.100-1.400 2.200M12 17h.010M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z',
  ok: 'M5 12.500l4.500 4.500L19 7.500', no: 'M6.500 6.500l11 11M17.500 6.500l-11 11', busy: 'M12 3.500a8.500 8.500 0 1 0 8.500 8.500', skip: 'M6 12h12', wait: 'M12 12h.010',
  play: 'M8 5.500l10.500 6.500L8 18.500z', pause: 'M8.500 6v12M15.500 6v12', fit: 'M4 9V4.500h4.500M20 9V4.500h-4.500M4 15v4.500h4.500M20 15v4.500h-4.500', aim: 'M12 5a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM12 2.500V7M12 17v4.500M2.500 12H7M17 12h4.500',
  ghost: 'M5 20V10.500a7 7 0 0 1 14 0V20l-2.300-1.800L14.300 20 12 18.200 9.700 20l-2.400-1.800zM9.500 10.500h.010M14.500 10.500h.010', save: 'M12 4v11M7.500 10.500 12 15l4.500-4.500M4.500 20h15', last: 'M6 5.500l9 6.500-9 6.500zM18 5.500v13',
  list: 'M4 6h16M4 12h16M4 18h10', left: 'M14.500 6l-6 6 6 6', down: 'M7 10l5 5 5-5', up: 'M7 14l5-5 5 5', plus: 'M12 5v14M5 12h14', minus: 'M5 12h14', stop: 'M7 7h10v10H7z',
}
const icon = name => svg('svg', {class: 'i', viewBox: '0 0 24 24', 'aria-hidden': 'true'}, svg('path', {d: ICONS[name] || ICONS.tool}))
const TOOL_ICONS = [[/^web_search|search$/, 'search'], [/^http|browser|url/, 'globe'], [/^fs_read|^send_file/, 'file'], [/^fs_(write|edit)/, 'pencil'],
  [/^fs_/, 'folder'], [/^shell/, 'shell'], [/^python/, 'code'], [/^calc/, 'calc'], [/^(memory|records|remember|company)/, 'recall'], [/^ask_person/, 'ask'],
  [/^delegate|agent|claude_code|codex/, 'agent'], [/^skill/, 'skill']]
const HUES = {llm: 'think', think: 'think', plan: 'think', tool: 'act', code: 'act', agent: 'act', skill: 'act', task: 'person', human: 'person', answer: 'person'}
const CODE_ICONS = {repair: 'repair', revise: 'repair', amend: 'repair', part: 'plan', words: 'words', guard: 'check', compact: 'recall', links: 'globe', search: 'search', queries: 'search'}

// == the scene: patches folded up to a moment ========================================================================
class Scene {
  constructor() { this.runs = new Map(); this.nodes = new Map(); this.edges = new Map(); this.changes = []; this.read = 0; this.t = 0 }
  take(p) {
    this.t = Math.max(this.t, p.t); this.read++
    for (const [key, to] of [['run', this.runs], ['node', this.nodes], ['edge', this.edges]])
      if (p[key]) { const had = to.get(p[key].id); had ? Object.assign(had, p[key]) : to.set(p[key].id, {...p[key]}) }
    if (p.cut) this.edges.delete(p.cut)
    if (p.line) { const n = this.nodes.get(p.line.node); if (n) (n.log ??= []).push(p.line) }
    if (p.change) this.changes.push(p.change)
  }
  root() { return this.runs.get('r1') }
  inside(id) { return [...this.runs.values()].filter(r => r.in === id) }
}
let patches = [], full = new Scene(), view = new Scene()

// == what an operation says of itself ================================================================================
const isStage = n => n.code && !(n.kind === 'human' && n.op)
const toolOf = n => n.does || (n.kind === 'tool' ? n.name : '')
const hueOf = n => n.code === 'repair' || n.code === 'check' ? 'calm' : HUES[n.kind] || 'calm'
function iconOf(n) {
  if (n.status === 'asking' && n.ask?.kind === 'question') return 'ask'
  if (n.code && CODE_ICONS[n.code]) return CODE_ICONS[n.code]
  const tool = n.kind === 'tool' && toolOf(n)
  return tool && TOOL_ICONS.find(([rx]) => rx.test(tool))?.[1] || n.kind
}
function detailOf(n) {  // the one thing that tells a tool's call from another of the same tool
  let what = String(n.what || '')
  if (what.startsWith('{')) try { const o = JSON.parse(what); what = String(o.query ?? o.url ?? o.path ?? o.command ?? o.expression ?? o.task ?? o.text ?? o.question ?? what) } catch { }
  return what.replace(/^https?:\/\/(www\.)?/, '')
}
function told(n) {  // {name, kind, more, bad} for a card, a line of the story and the panel
  const tool = toolOf(n), named = n.name && n.name !== tool && !/^t\d+$/.test(n.name)
  let name = n.name || t(n.kind), kind = t(n.kind), more = '', bad = false
  if (n.kind === 'task') more = ''
  else if (n.kind === 'answer') { name = t('answer'); kind = t(n.end === 'ok' ? 'done' : known(n.end) ? n.end : 'failed'); more = n.out }
  else if (isStage(n)) {
    name = t(n.kind === 'way' && n.code === 'method' ? 'c_method_way' : 'c_' + n.code)
    if (n.code === 'words') { kind = name; name = n.name }
    else if (n.code === 'turn') { name = n.out ? cut(n.out, 110) : name }
    else if (n.code === 'recall') more = [n.lessons && many(n.lessons, 'lesson'), n.cases && many(n.cases, 'case'), n.skills?.length && many(n.skills.length, 'skill')].filter(Boolean).join(' · ')
    else if (n.kind === 'plan' && n.steps) more = many(n.steps, 'step')
    else if (n.code === 'compact') more = n.removed ? '−' + many(n.removed, 'message') : ''
    else if (n.code === 'compare' || n.code === 'choose') more = n.decision ? t('d_' + n.decision) : n.why
    else if (n.kind === 'check') more = (n.issues || [])[0] || ''
    else if (n.name) more = n.name
    else if (n.kind === 'way') more = n.out
    if (n.why && n.kind !== 'check' && !(n.kind === 'way' && n.name)) more = tr(n.why)
  } else {
    if (!named) name = known('t_' + tool) ? t('t_' + tool) : tool || t(n.kind)
    else if (tool) kind = known('t_' + tool) ? t('t_' + tool) : tool
    if (n.status === 'done' && n.out) more = n.out
    else if (!named || n.kind === 'tool') more = detailOf(n)
    if (n.status === 'skipped' && n.why) more = n.why
  }
  if (n.status === 'failed' && n.error) { more = tr(n.error); bad = true }
  if (n.code === 'check' && n.status === 'failed') bad = true
  return {name: String(name || ''), kind, more: String(more || ''), bad}
}
const tookOf = (n, now) => n.t0 == null ? null : (n.t1 ?? now) - n.t0
function printOf(n) {  // the small print of a card: words, which may be cut, and numbers, which may not
  const say = told(n), words = across() && say.kind !== say.name ? [say.kind] : [], numbers = []  // a phone has the icon only
  if (n.verdict) words.splice(0, 1, t('v_' + n.verdict))
  if (n.gone) words.push(t('gone'))
  else if (n.status === 'waiting' || n.status === 'asking') words.push(t(n.status))
  if (n.score != null && (n.kind === 'check' || n.kind === 'way')) numbers.push(num(n.score))
  if (n.tries > 1) numbers.push('×' + n.tries)
  if (n.rounds > 1) numbers.push('↻' + n.rounds)
  const took = tookOf(n, now.t)
  if (took != null && !['task', 'answer'].includes(n.kind) && n.code !== 'words' && !n.verdict && (took >= 50 || n.status === 'running')) numbers.push(span(took))
  if (!words.length && !numbers.length) words.push(say.kind)
  return [words.join(' · '), numbers.join(' · ')]
}

// == the page's own state ============================================================================================
const now = {t: 0, live: false, playing: false, speed: 1, came: 0}  // the moment shown; when the last patch came
let picked = '', ghosts = true, server = null, connected = false
const folded = new Map()  // a sub-agent's step → folded or not, as the person set it
const cards = new Map(), beds = new Map(), lanes = new Map(), wires = new Map()
const stage = $('stage'), world = $('world')
const across = () => stage.clientWidth >= 620  // left to right with rows; on a phone, down
const shown = n => ghosts || !(n.gone && n.t0 == null)

// == cards ===========================================================================================================
const signs = n => JSON.stringify([RU, n.status, n.gone, n.name, n.out, n.error, n.why, n.ticks, n.items?.length, n.thoughts?.length, n.tries, n.rounds, n.score,
  n.issues, n.ask, n.steps, n.lessons, n.cases, n.chosen, n.verdict, n.guard, n.alert, n.doubt, n.what, n.version, connected])

function mind(shape, width, height, big) {  // a reasoning graph: its thoughts in the order they came from each other
  const at = new Map(shape.map(s => [s.id, s])), deep = new Map()
  const depth = s => { if (deep.has(s.id)) return deep.get(s.id); deep.set(s.id, 0); const d = Math.max(-1, ...(s.parents || []).filter(p => at.has(p)).map(p => depth(at.get(p)))) + 1; deep.set(s.id, d); return d }
  shape.forEach(depth)
  const layers = []
  for (const s of shape) (layers[deep.get(s.id)] ??= []).push(s)
  const x = i => layers.length < 2 ? width / 2 : 16 + i * (width - 32) / (layers.length - 1)
  const spot = new Map()
  layers.forEach((l, i) => l.forEach((s, j) => spot.set(s.id, [x(i), height * (j + 1) / (l.length + 1)])))
  const best = shape.filter(s => !shape.some(o => (o.parents || []).includes(s.id))).at(-1)
  const out = svg('svg', {class: 'mind', viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: 'xMidYMid meet'})
  for (const s of shape) for (const p of s.parents || []) if (spot.has(p)) { const [a, b] = [spot.get(p), spot.get(s.id)]; out.append(svg('line', {x1: a[0], y1: a[1], x2: b[0], y2: b[1]})) }
  for (const s of shape) {
    const [cx, cy] = spot.get(s.id), dot = svg('circle', {cx, cy, r: big ? 7 : 3.6})
    if (s === best) dot.classList.add('best')
    if (big) { dot.append(svg('title', {}, `${s.kind}${s.score != null ? ' · ' + num(s.score) : ''}\n${s.text || ''}`)); if (s.score != null) { const label = svg('text', {x: cx, y: cy - 11}, num(s.score)); out.append(label) } }
    out.append(dot)
  }
  return out
}

function card(n) {
  let c = cards.get(n.id)
  if (!c) {
    c = {id: n.id, el: el('div', 'op'), sign: '', w: 0, h: 0}
    c.el.dataset.id = n.id; c.el.tabIndex = 0; c.el.setAttribute('role', 'button')
    $('ops').append(c.el); cards.set(n.id, c)
  }
  const sign = signs(n)
  if (c.sign === sign) return c
  c.sign = sign; c.h = 0
  const say = told(n), mark = {done: 'ok', failed: 'no', running: 'busy', asking: 'ask', skipped: 'skip', waiting: 'wait'}[n.status] || 'wait'
  c.el.className = `op ${hueOf(n)} is-${n.status}${n.gone ? ' gone' : ''}${n.kind === 'answer' ? ' end' : ''}${n.chosen ? ' chosen' : ''}${n.id === picked ? ' picked' : ''}${c.fresh ? ' fresh' : ''}${c.added ? ' added' : ''}`
  c.el.setAttribute('aria-label', `${say.name}. ${t(n.status)}`)
  const tile = el('span', 'tile', icon(iconOf(n)))
  c.kind = [el('span'), el('b')]
  const row = el('div', 'row', tile, el('div', '', el('div', 'name', say.name), el('div', 'kind', ...c.kind)), el('span', 'mark', icon(mark)))
  const parts = [row]
  if (n.ask) parts.push(asker(n))
  else {
    if (n.thoughts?.length) parts.push(mind(n.thoughts.at(-1), 186, 50))
    if (n.ticks?.length) { const pips = el('div', 'pips'); for (const v of n.ticks.slice(0, 24)) pips.append(el('i', v > 0 ? 'ok' : v < 0 ? 'no' : '')); parts.push(pips) }
    if (say.more && cut(say.more, 160) !== cut(say.name, 160)) parts.push(el('div', 'more' + (say.bad ? ' bad' : ''), cut(say.more, 160)))
  }
  if (c.added) parts.push(el('span', 'halo'))
  c.el.replaceChildren(...parts)
  small(c, n)
  return c
}
function small(c, n) {  // the line that ticks while it runs
  printOf(n).forEach((text, i) => { if (c.kind[i].textContent !== text) c.kind[i].textContent = text })
}

function asker(n) {  // a person's yes or answer, asked at the step that waits for it
  const box = el('div', 'ask'), ask = n.ask
  const said = String(ask.prompt || ''), args = ask.kind === 'question' ? '' : said.slice(said.indexOf(' with {') + 6)
  let text = said
  if (args) try { text = Object.entries(JSON.parse(args)).map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join('\n') } catch { }
  if (text) box.append(el('p', '', text.length > 600 ? text.slice(0, 600) + '…' : text))
  const send = async (answer, button) => {
    box.querySelectorAll('button,input').forEach(b => { b.disabled = true })
    try { await server.call(`/approvals/${encodeURIComponent(ask.approval)}`, {answer}) } catch (e) { box.append(el('p', '', e.message)) }
  }
  if (!connected || !now.live) return box
  if (!ask.approval) { box.append(el('p', '', t('elsewhere'))); return box }
  const button = (cls, text, answer) => { const b = el('button', 'btn ' + cls, text); b.onclick = e => { e.stopPropagation(); send(answer) }; return b }
  if (ask.kind === 'question') {
    for (const o of (ask.options || []).slice(0, 6)) box.append(button('', cut(o.label ?? o, 60), o.label ?? o))
    const field = el('input'); field.placeholder = t('send'); field.setAttribute('aria-label', t('answered'))
    field.onclick = e => e.stopPropagation()
    field.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter' && field.value.trim()) send(field.value.trim()) }
    box.append(field)
  } else box.append(button('go', t('allow'), 'allow'), button('no', t('deny'), 'deny'), button('', t('always'), 'always'))
  return box
}

// == where everything goes ===========================================================================================
/* Layers by the longest way from the start; rows of layers when a graph is wider than the screen, as lines of a text.
   Only what stands before a node decides its place, so a graph that grows leaves what is already there where it was. */
const GAP = {along: 50, beside: 20, row: 54, pad: 18}
const foldedNow = n => folded.get(n.id) ?? (cards.size > 90 && n.status !== 'running' && n.status !== 'asking')

function pack(items, gap) {  // side by side, each as near as it can be to where it wants to be (least squares, in order)
  const blocks = []
  let sum = 0
  items.forEach((it, i) => {
    if (i) sum += items[i - 1].down + gap + it.up
    it.shift = sum; blocks.push({s: it.want - sum, n: 1})
    while (blocks.length > 1 && blocks.at(-2).s / blocks.at(-2).n > blocks.at(-1).s / blocks.at(-1).n) { const b = blocks.pop(), a = blocks.at(-1); a.s += b.s; a.n += b.n }
  })
  let i = 0
  for (const b of blocks) for (let k = 0; k < b.n; k++, i++) items[i].c = b.s / b.n + items[i].shift
}
function squeeze(it, placed, gap) {  // the nearest free place beside those that have theirs
  const tops = placed.map(p => [p.c - p.up - gap - it.down, p.c + p.down + gap + it.up]).sort((a, b) => a[0] - b[0])
  const free = c => !tops.some(([a, b]) => c > a + .01 && c < b - .01)
  const spots = [it.want, ...tops.flat()].filter(free)
  it.c = spots.reduce((best, c) => Math.abs(c - it.want) + (c < it.want ? 6 : 0) < Math.abs(best - it.want) + (best < it.want ? 6 : 0) ? c : best, spots[0] ?? it.want)
}

function layRun(id, room, wide) {  // one run's graph: {w, h, nodes: [[id, x, y, box]], wires: [[id, via]], runs: […]}
  const lr = wide, nodes = [...view.nodes.values()].filter(n => n.run === id && shown(n))
  const out = {w: 0, h: 0, nodes: [], wires: [], lanes: []}
  if (!nodes.length) return out
  const boxes = new Map(), order = new Map(nodes.map((n, i) => [n.id, i]))
  for (const n of nodes) {
    const c = cards.get(n.id), box = {n, w: c.w, h: c.h, inner: null}
    const runs = view.inside(n.id)
    if (runs.length && !foldedNow(n)) {
      const list = runs.map(r => [r, layRun(r.id, Math.max(room - 2 * GAP.pad, 300), lr)])
      box.inner = []
      if (lr) {
        let y = c.h + 10, w = c.w
        for (const [r, g] of list) { box.inner.push({r, g, x: GAP.pad, y: y + 24}); y += 24 + Math.max(g.h, 30) + 18; w = Math.max(w, g.w + 2 * GAP.pad, 240) }
        box.w = w; box.h = y - 2
      } else {  // on a phone the sub-agents stand side by side while they fit, then below
        let x = 10, y = c.h + 8, line = 0, w = c.w
        for (const [r, g] of list) {
          const gw = Math.max(g.w, 130)
          if (x > 10 && x + gw + 10 > 2 * c.w + 60) { x = 10; y += line; line = 0 }
          box.inner.push({r, g, x, y: y + 22}); x += gw + 14; line = Math.max(line, g.h + 38); w = Math.max(w, x - 4)
        }
        box.w = w; box.h = y + line
      }
    }
    boxes.set(n.id, box)
  }
  // layers
  const edges = [...view.edges.values()].filter(e => boxes.has(e.src) && boxes.has(e.dst)), into = new Map(), deep = new Map()
  for (const e of edges) if (e.kind !== 'again') into.has(e.dst) ? into.get(e.dst).push(e) : into.set(e.dst, [e])
  const depth = key => {
    if (deep.has(key)) return deep.get(key)
    deep.set(key, 0)
    const d = Math.max(-1, ...(into.get(key) || []).map(e => depth(e.src))) + 1
    deep.set(key, d); return d
  }
  const layers = [], items = new Map()
  for (const n of nodes) {
    const b = boxes.get(n.id), d = depth(n.id), size = lr ? b.h : b.w, port = lr ? cards.get(n.id).h / 2 : b.w / 2
    const item = {id: n.id, along: lr ? b.w : b.h, up: port, down: size - port, from: [], rank: order.get(n.id), main: !n.gone && n.kind !== 'learn'}
    items.set(n.id, item); (layers[d] ??= []).push(item)
  }
  const ways = new Map()  // a wire → the places it passes through between its ends
  for (const e of edges) {
    if (e.kind === 'again') { ways.set(e.id, []); continue }
    let last = items.get(e.src), pass = []
    for (let d = deep.get(e.src) + 1; d < deep.get(e.dst); d++) {
      const v = {along: 0, up: 5, down: 5, from: [last], rank: items.get(e.dst).rank + .5, main: false, way: true}
      layers[d].push(v); pass.push(v); last = v
    }
    items.get(e.dst).from.push(last); ways.set(e.id, pass)
  }
  // rows
  const thick = layers.map(l => Math.max(...l.map(i => i.along))), links = k => layers[k].reduce((s, i) => s + new Set(i.from).size, 0)
  const rows = []
  let start = 0
  for (let k = 0, used = 0; k < layers.length; k++) {
    if (lr && k > start && used + GAP.along + thick[k] > room) {
      let at = k
      if (k - 1 > start && links(k - 1) < links(k) && used - thick[k - 1] > room * .6) at = k - 1  // where fewer wires cross
      rows.push([start, at]); start = at; used = -GAP.along
      for (let j = at; j < k; j++) used += GAP.along + thick[j]
    }
    used += (k > start ? GAP.along : 0) + thick[k]
  }
  rows.push([start, layers.length])
  // places: along the row by layers, across it by what each comes after
  let top = 0, widest = 0
  const lines = rows.map(([a, b], r) => {
    let x = 0, low = Infinity, high = -Infinity
    for (let k = a; k < b; k++) {
      const layer = layers[k], cold = k === a
      if (cold && k) layer.forEach(i => { i.before = i.from.length ? i.from.reduce((s, f) => s + f.c, 0) / i.from.length : 0 })
      layer.forEach(i => { i.at = x; i.row = r; i.want = cold ? 0 : i.from.length ? i.from.reduce((s, f) => s + f.c, 0) / i.from.length : 0 })
      const by = (p, q) => (cold ? (p.before || 0) - (q.before || 0) : p.want - q.want) || p.rank - q.rank
      const main = layer.filter(i => i.main).sort(by), rest = layer.filter(i => !i.main).sort(by)
      pack(main, GAP.beside)
      const placed = [...main]
      for (const i of rest) { squeeze(i, placed, i.way ? 9 : GAP.beside); placed.push(i) }
      for (const i of layer) { low = Math.min(low, i.c - i.up); high = Math.max(high, i.c + i.down) }
      x += thick[k] + GAP.along
    }
    const cross = r ? [...new Set(layers[a].flatMap(i => i.from))].length : 0
    const line = {top: top + (r ? cross * 7 : 0), low, high, right: x - GAP.along, a, b}
    top = line.top + high - low + GAP.row; widest = Math.max(widest, line.right)
    return line
  })
  const spot = i => ({m: i.at, c: lines[i.row].top + i.c - lines[i.row].low})
  for (const [key, i] of items) {
    const p = spot(i), b = boxes.get(key), x = lr ? p.m : p.c - i.up, y = lr ? p.c - i.up : p.m
    out.nodes.push({id: key, x, y, w: b.w, h: b.h, bed: !!b.inner})
    for (const q of b.inner || []) {
      out.lanes.push({run: q.r, node: key, x: x + q.x, y: y + q.y - 22, w: b.w - 2 * GAP.pad})
      for (const m of q.g.nodes) out.nodes.push({...m, x: x + q.x + m.x, y: y + q.y + m.y, deep: (m.deep || 0) + 1})
      for (const m of q.g.lanes) out.lanes.push({...m, x: x + q.x + m.x, y: y + q.y + m.y})
      for (const m of q.g.wires) out.wires.push({...m, via: m.via.map(v => shift(v, lr ? x + q.x : y + q.y, lr ? y + q.y : x + q.x))})
    }
  }
  const turns = new Map()
  for (const e of edges) {
    const via = []
    let last = items.get(e.src)
    for (const i of [...ways.get(e.id), items.get(e.dst)]) {
      if (e.kind !== 'again' && i.row > last.row) {  // to the next row: out at the right, back under this row, in at the left
        const key = `${last.row}`, n = turns.get(key) || 0, up = lines[last.row], next = lines[i.row]
        turns.set(key, n + 1)
        via.push([1, up.right + 20 + n * 7, up.top + up.high - up.low + 16 + n * 7, -20 - n * 7])
      }
      if (i.way) { const p = spot(i); via.push([0, p.m - 6, p.c], [0, p.m + thick[deepOf(i)] + 6, p.c]) }
      last = i
    }
    out.wires.push({id: e.id, via})
  }
  function deepOf(i) { return layers.findIndex(l => l.includes(i)) }
  out.w = lr ? widest : Math.max(...lines.map(l => l.high - l.low)); out.h = lr ? top - GAP.row : widest
  return out
}
const shift = (v, m, c) => v[0] ? [1, v[1] + m, v[2] + c, v[3] + m] : [0, v[1] + m, v[2] + c]

let plan = {nodes: [], wires: [], lanes: [], w: 0, h: 0}, room = 0
const fits = g => Math.min(1.05, (stage.clientWidth - 60) / g.w, (stage.clientHeight - 80) / g.h)
function layAll(wide) {  // rows as long as shows the whole graph largest; another length only when it shows it much larger
  if (!wide) return layRun('r1', Infinity, false)
  const W = stage.clientWidth, sizes = [W, W * 1.25, W * 1.55, W * 1.9, W * 2.4, W * 3]
  if (!sizes.includes(room)) room = sizes[1]
  let best = layRun('r1', room, true)
  if (view.read < patches.length && paced) return best  // played again: rows stay as the whole graph has them
  for (const size of sizes) if (size !== room) { const g = layRun('r1', size, true); if (fits(g) > fits(best) * 1.12) { best = g; room = size } }
  paced = view.read === patches.length
  return best
}
let paced = false
function arrange(still) {
  const wide = across(), far = world.classList.contains('far')
  $('ops').style.setProperty('--wide', wide ? '208px' : '164px')
  for (const n of view.nodes.values()) if (shown(n)) { const had = cards.has(n.id), c = card(n); if (!had) c.fresh = !still }
  for (const [id, c] of cards) { const n = view.nodes.get(id); if (!n || !shown(n)) { c.el.remove(); cards.delete(id) } }
  const blank = [...cards.values()].filter(c => !c.h || c.wide !== wide)
  if (blank.length) {
    world.classList.remove('far')
    for (const c of blank) c.el.style.height = ''
    for (const c of blank) { c.w = c.el.offsetWidth; c.h = c.el.offsetHeight; c.wide = wide }
    world.classList.toggle('far', far)
  }
  plan = layAll(wide)
  const kept = new Set(), beddings = new Set(), signsOf = new Set(), lines = new Set()
  for (const p of plan.nodes) {
    const c = cards.get(p.id)
    kept.add(p.id)
    if (c.x == null || still) { const from = !still && comesFrom(p.id); c.x = from ? from.x + (p.x - from.x) * .55 : p.x; c.y = from ? from.y + (p.y - from.y) * .55 : p.y; c.bw = p.w; c.bh = p.h }
    Object.assign(c, {tx: p.x, ty: p.y, tw: p.w, th: p.h})
    c.el.style.display = ''; c.el.style.zIndex = 10 + (p.deep || 0); c.el.style.height = c.h + 'px'
    c.el.style.setProperty('--lines', Math.max(1, Math.floor((c.h - 14) / 22)))
    if (p.bed) {
      let b = beds.get(p.id)
      if (!b) { beds.set(p.id, b = el('div', 'bed')); $('beds').append(b) }
      b.className = 'bed ' + view.nodes.get(p.id).status; b.style.zIndex = p.deep || 0; beddings.add(p.id)
    }
  }
  for (const [id, c] of cards) if (!kept.has(id)) { c.el.style.display = 'none'; c.x = null }  // inside a folded step
  for (const [id, b] of beds) if (!beddings.has(id)) { b.remove(); beds.delete(id) }
  for (const l of plan.lanes) {
    let had = lanes.get(l.run.id)
    if (!had) { had = {el: el('div', 'lane'), x: null}; lanes.set(l.run.id, had); $('ops').append(had.el) }
    signsOf.add(l.run.id)
    const step = view.nodes.get(l.node), item = step?.items?.find(i => String(l.run.task || '').includes(cut(i, 60).replace(/…$/, '')))
    const label = item ? cut(item, 60) : step && step.kind === 'way' ? '' : cut(l.run.skill && l.run.kind === 'skill' ? l.run.skill : l.run.task, 90)
    had.el.className = 'lane ' + (l.run.status === 'ok' ? 'ok' : l.run.status === 'running' ? 'running' : 'failed')
    had.el.replaceChildren(el('i'), el('span', '', label), l.run.reads ? el('span', '', '· ' + t('reads')) : '')
    had.el.style.maxWidth = Math.max(l.w, 120) + 'px'
    if (had.x == null || still) { had.x = l.x; had.y = l.y }
    had.tx = l.x; had.ty = l.y
  }
  for (const [id, l] of lanes) if (!signsOf.has(id)) { l.el.remove(); lanes.delete(id) }
  for (const p of plan.wires) {
    const e = view.edges.get(p.id)
    let w = wires.get(p.id)
    if (!w) { w = {line: svg('path'), flow: null, now: []}; wires.set(p.id, w); $('lines').append(w.line) }
    lines.add(p.id)
    const same = !still && w.now.length === p.via.length && w.now.every((v, i) => v[0] === p.via[i][0])
    w.to = p.via; if (!same) w.now = p.via.map(v => [...v])
    dress(w, e)
  }
  for (const [id, w] of wires) if (!lines.has(id)) { w.line.remove(); w.flow?.remove(); w.label?.remove(); wires.delete(id) }
  folders()
  wake()
}
function comesFrom(id) {
  for (const e of view.edges.values()) if (e.dst === id && e.kind !== 'again') { const c = cards.get(e.src); if (c?.x != null) return c }
  const n = view.nodes.get(id), up = view.runs.get(n.run)?.in
  return up && cards.get(up)?.x != null ? cards.get(up) : null
}
function dress(w, e) {  // how a wire looks by what is at its ends
  const a = view.nodes.get(e.src), b = view.nodes.get(e.dst)
  const on = b.status === 'running' || b.status === 'asking', next = b.status === 'waiting'
  const ghost = a.gone || b.gone || b.status === 'skipped'
  const cls = `${['data', 'flow'].includes(e.kind) ? '' : e.kind} ${w.to.some(v => v[0]) ? 'turn' : ''} ${ghost ? 'ghost' : on ? 'on' : next ? 'next' : ''} ${picked && (e.src === picked || e.dst === picked) ? 'lit' : ''}`
  const tip = on && !ghost ? 'tipOn' : {repair: 'tipBad', error: 'tipBad', fallback: 'tipBad', again: 'tipWarn', words: 'tipWords'}[e.kind] || 'tip'
  if (w.cls !== cls) { w.cls = cls; w.line.setAttribute('class', cls); w.line.setAttribute('marker-end', `url(#${tip}M)`) }
  if (on && !ghost && !w.flow) { w.flow = svg('path', {class: 'flow'}); $('flows').append(w.flow) }
  if (!(on && !ghost) && w.flow) { w.flow.remove(); w.flow = null }
  if (e.label && !w.label) { w.label = svg('text', {}, cut(e.label, 34)); $('labels').append(w.label) }
}
function folders() {  // the button that folds a sub-agent's graph
  for (const [id, c] of cards) {
    const inside = view.inside(id), has = c.el.querySelector(':scope > .shut')
    if (!inside.length) { has?.remove(); continue }
    const shut = foldedNow(view.nodes.get(id)), count = [...view.nodes.values()].filter(n => inside.some(r => r.id === n.run)).length
    const b = has || el('button', 'shut')
    b.replaceChildren(shut ? num(count) : '', icon(shut ? 'down' : 'up')); b.title = t('collapse')
    b.onclick = e => { e.stopPropagation(); folded.set(id, !shut); arrange() }
    if (!has) c.el.append(b)
  }
}

// == drawing: everything glides to its place ==========================================================================
const glide = (at, to, k) => Math.abs(to - at) < .3 ? to : at + (to - at) * k
function place(dt) {
  const k = CALM ? 1 : 1 - Math.exp(-dt / 110)
  let moving = false
  for (const c of cards.values()) {
    if (c.x == null || c.tx == null) continue
    const was = c.x + c.y + c.bw + c.bh
    c.x = glide(c.x, c.tx, k); c.y = glide(c.y, c.ty, k); c.bw = glide(c.bw, c.tw, k); c.bh = glide(c.bh, c.th, k)
    if (was !== c.x + c.y + c.bw + c.bh) moving = true
    c.el.style.transform = `translate(${c.x.toFixed(1)}px, ${c.y.toFixed(1)}px)`
    const b = beds.get(c.id)
    if (b) { b.style.transform = `translate(${(c.x - 7).toFixed(1)}px, ${(c.y - 7).toFixed(1)}px)`; b.style.width = c.bw + 14 + 'px'; b.style.height = c.bh + 7 + 'px' }
  }
  for (const l of lanes.values()) {
    const was = l.x + l.y
    l.x = glide(l.x, l.tx, k); l.y = glide(l.y, l.ty, k); moving ||= was !== l.x + l.y
    l.el.style.transform = `translate(${l.x.toFixed(1)}px, ${l.y.toFixed(1)}px)`
  }
  const lr = across()
  for (const [id, w] of wires) {
    w.now.forEach((v, i) => { for (let j = 1; j < v.length; j++) { const to = glide(v[j], w.to[i][j], k); if (to !== v[j]) { v[j] = to; moving = true } } })
    const e = view.edges.get(id), a = e && cards.get(e.src), b = e && cards.get(e.dst)
    if (!a || !b || a.x == null || b.x == null) { w.line.removeAttribute('d'); continue }
    const d = route(a, b, w.now, lr, e.kind === 'again')
    w.line.setAttribute('d', d); w.flow?.setAttribute('d', d)
    if (w.label) { w.label.setAttribute('x', (a.x + (lr ? a.bw : a.bw / 2) + b.x + (lr ? 0 : b.bw / 2)) / 2); w.label.setAttribute('y', (a.y + (lr ? a.h / 2 : a.bh) + b.y + (lr ? b.h / 2 : 0)) / 2 - 7) }
  }
  return moving
}
function route(a, b, via, lr, back) {
  const P = lr ? (m, c) => `${m.toFixed(1)} ${c.toFixed(1)}` : (m, c) => `${c.toFixed(1)} ${m.toFixed(1)}`
  if (back) {  // a step tried again: the only way that leads back
    if (lr) return `M${a.x + a.w / 2} ${a.y}C${a.x + a.w / 2} ${a.y - 44} ${b.x + b.w / 2} ${b.y - 44} ${b.x + b.w / 2} ${b.y - 3}`
    return `M${a.x} ${a.y + a.h / 2}C${a.x - 44} ${a.y + a.h / 2} ${b.x - 44} ${b.y + b.h / 2} ${b.x - 3} ${b.y + b.h / 2}`
  }
  const start = lr ? [a.x + a.bw, a.y + a.h / 2] : [a.y + a.bh, a.x + a.bw / 2], end = lr ? [b.x - 3, b.y + b.h / 2] : [b.y - 3, b.x + b.bw / 2]
  const bed = lr && a.bw > a.w ? 7 : 0
  let [m, c] = [start[0] + bed, start[1]], d = 'M' + P(m, c), turn = null
  const on = (m2, c2) => {
    if (turn) {  // out at the right of the row, under it, and in at the left of the next
      const [, right, under, left] = turn, r = 9, up = c2 > under ? 1 : -1
      d += `L${P(right - r, c)}Q${P(right, c)} ${P(right, c + r)}L${P(right, under - r)}Q${P(right, under)} ${P(right - r, under)}L${P(left + r, under)}Q${P(left, under)} ${P(left, under + r * up)}L${P(left, c2 - r * up)}Q${P(left, c2)} ${P(left + r, c2)}L${P(m2, c2)}`
      turn = null
    } else if (Math.abs(c2 - c) < .6) d += 'L' + P(m2, c2)
    else { const h = Math.max(16, (m2 - m) / 2); d += `C${P(m + h, c)} ${P(m2 - h, c2)} ${P(m2, c2)}` }
    m = m2; c = c2
  }
  for (const v of via) if (v[0]) turn = v; else on(v[1], v[2])
  on(end[0], end[1])
  return d
}

// == the camera =======================================================================================================
const cam = {x: 0, y: 0, z: 1, tx: 0, ty: 0, tz: 1, mode: 'follow'}
function aim() {
  if (cam.mode === 'free' || !plan.nodes.length) return
  const W = stage.clientWidth, H = stage.clientHeight, lr = across(), side = lr ? 46 : 14, foot = $('say').hidden ? lr ? 60 : 24 : 84
  const fit = Math.min((W - 2 * side) / plan.w, (H - 40 - foot) / plan.h)
  const whole = z => { cam.tz = z; cam.tx = (W - plan.w * z) / 2; cam.ty = 40 + (H - 40 - foot - plan.h * z) / 2 }
  if (cam.mode === 'all' && (lr || fit >= .4) || fit >= .8) return whole(Math.min(fit, 1.05))
  const hot = plan.nodes.filter(p => { const n = view.nodes.get(p.id); return n.status === 'running' || n.status === 'asking' })
  const look = hot.filter(p => !hot.some(q => q !== p && view.runs.get(view.nodes.get(q.id).run)?.in === p.id))
  const asks = look.filter(p => view.nodes.get(p.id).status === 'asking')  // a question is read and answered: whole, and near
  const at = asks.length ? asks.slice(0, 1) : look.length ? look : plan.nodes.slice(-1), tall = asks.length ? 400 : 160
  const box = {x: Math.min(...at.map(p => p.x)), y: Math.min(...at.map(p => p.y)), r: Math.max(...at.map(p => p.x + Math.min(p.w, 260))), b: Math.max(...at.map(p => p.y + Math.min(p.h, tall)))}
  // on a phone the whole of a long graph is a thread: it is shown as wide as the screen, or half that, at its last steps
  const z = !lr ? cam.mode === 'all' ? .4 : asks.length ? 1 : Math.max(.62, Math.min(1, (W - 2 * side) / plan.w))
    : Math.max(.62, Math.min(.95, (W - 2 * side) / Math.min(plan.w, box.r - box.x + 560), (H - 60 - foot) / (box.b - box.y + 160)))
  cam.tz = z
  cam.tx = plan.w * z <= W - 2 * side + 1 ? (W - plan.w * z) / 2 : Math.min(side, Math.max(W - side - plan.w * z, W / 2 - (box.x + box.r) / 2 * z))
  cam.ty = plan.h * z <= H - 40 - foot ? 40 : Math.min(40, Math.max(H - foot - plan.h * z, (H - foot) * .46 - (box.y + box.b) / 2 * z))
}
function look(dt) {
  const k = CALM || cam.jump ? 1 : 1 - Math.exp(-dt / (cam.mode === 'free' ? 70 : 220))
  cam.jump = false
  const was = [cam.x, cam.y, cam.z]
  cam.x += (cam.tx - cam.x) * k; cam.y += (cam.ty - cam.y) * k; cam.z += (cam.tz - cam.z) * k
  if (Math.abs(cam.tx - cam.x) + Math.abs(cam.ty - cam.y) < .4 && Math.abs(cam.tz - cam.z) < .0008) Object.assign(cam, {x: cam.tx, y: cam.ty, z: cam.tz})
  world.style.transform = `translate(${cam.x}px, ${cam.y}px) scale(${cam.z})`
  world.classList.toggle('far', cam.z < (across() ? .6 : .5))
  const step = 26 * cam.z * (cam.z < .5 ? 2 : 1)
  stage.style.backgroundSize = `${step}px ${step}px`; stage.style.backgroundPosition = `${cam.x}px ${cam.y}px`
  return was[0] !== cam.x || was[1] !== cam.y || was[2] !== cam.z
}
function zoom(by, x = stage.clientWidth / 2, y = stage.clientHeight / 2) {
  const z = Math.min(2.2, Math.max(.12, cam.tz * by))
  cam.tx = x - (x - cam.tx) * z / cam.tz; cam.ty = y - (y - cam.ty) * z / cam.tz; cam.tz = z; camera('free')
}
function camera(mode) {
  cam.mode = mode
  $('all').setAttribute('aria-pressed', mode === 'all'); $('follow').setAttribute('aria-pressed', mode === 'follow')
  aim(); wake()
}
function show(id) {  // bring one operation to the middle
  const p = plan.nodes.find(q => q.id === id)
  if (!p) return
  const z = Math.max(cam.tz, .8), c = cards.get(id)
  cam.tz = z; cam.tx = stage.clientWidth / 2 - (p.x + c.w / 2) * z; cam.ty = stage.clientHeight / 2 - (p.y + c.h / 2) * z; camera('free')
}

// == the loop: time goes, patches are taken, the graph is laid out and drawn ===========================================
let awake = false, last = 0, stale = false
function wake() { if (!awake) { awake = true; last = performance.now(); later(frame) } }
function frame(at) {
  const dt = Math.min(80, Math.max(1, at - last)); last = at
  if (now.playing) { goOn(dt); if (now.t >= full.t) { now.playing = false; now.t = full.t; if (!running()) camera('all'); controls() } }
  if (now.live) now.t = running() ? full.t + (performance.now() - now.came) : full.t
  if (stale || view.read < patches.length && patches[view.read].t <= now.t) fold()
  aim()
  const moving = place(dt), looking = look(dt)
  head()
  if (now.playing || moving || looking) later(frame); else awake = false
}
const running = () => full.root()?.status === 'running'
function fold(still) {
  const before = view.changes.length
  if (stale || view.read && patches[view.read - 1].t > now.t) { view = new Scene(); still = true; stale = false }
  while (view.read < patches.length && patches[view.read].t <= now.t) view.take(patches[view.read])
  const fresh = still ? [] : view.changes.slice(before)
  for (const c of cards.values()) if (c.added && now.t - c.added > 3000 || still) c.added = 0
  for (const change of fresh) for (const id of change.add) { const n = view.nodes.get(id); if (n) { const had = cards.get(id); if (!had) card(n); cards.get(id).added = now.t; cards.get(id).sign = '' } }
  arrange(still)
  if (fresh.length) banner(fresh.at(-1))
  if (still) $('banner').hidden = true
  story(); if (picked) one(); top()
}
function go(ms, still) {  // to a moment of the run
  now.live = false; now.t = Math.max(0, Math.min(full.t, ms)); stale = stale || now.t < view.t
  fold(still); controls(); wake()
}

/* A replay goes as the work went where something happens, and hurries through long waits (a model thinks for a minute in
   three seconds): the time line stays true, only the hand runs over it faster. */
let paces = {of: -1}
function pace() {
  if (paces.of === patches.length) return paces
  const real = [0], play = [0]
  for (const p of patches) if (p.t > real.at(-1)) {
    const gap = p.t - real.at(-1)
    real.push(p.t); play.push(play.at(-1) + (gap < 600 ? gap : 600 + 420 * Math.log2(gap / 600)))
  }
  const all = play.at(-1) || 1, k = all > 70000 ? all / 70000 : 1
  return paces = {of: patches.length, real, play, k}
}
function goOn(dt) {
  const {real, play, k} = pace()
  let i = real.findIndex(r => r > now.t); if (i < 0) i = real.length - 1
  const a = Math.max(0, i - 1), part = (now.t - real[a]) / (real[i] - real[a] || 1)
  let at = play[a] + part * (play[i] - play[a]) + dt * now.speed * k, j = play.findIndex(p => p > at)
  now.t = j < 0 ? full.t : real[j - 1] + (at - play[j - 1]) / (play[j] - play[j - 1]) * (real[j] - real[j - 1])
}

// == on top, below and beside ========================================================================================
function top() {
  const root = view.root(), nodes = [...view.nodes.values()]
  $('task').textContent = root ? cut(root.task, 160) : t('untitled')
  document.title = root ? cut(root.task, 60) : t('untitled')
  const state = $('state'), status = root ? root.status : ''
  state.hidden = !root; state.className = 'chip ' + status
  state.replaceChildren(el('i'), el('span', 'wide', t(known(status) ? status : 'failed') + ' ·'), el('span', '', clock(root?.t1 ?? now.t)))
  const calls = nodes.reduce((s, n) => s + (n.calls || 0), 0), tokens = nodes.reduce((s, n) => s + (n.tin || 0) + (n.tout || 0), 0)
  const facts = [[nodes.filter(n => n.op && !n.gone).length, 'step'], [view.runs.size - 1, 'agent'], [calls, 'call'], [tokens, 'token'], [view.changes.length, 'rebuild']]
  $('facts').replaceChildren(...facts.filter(([n]) => n > 0).map(([n, what]) => { const [a, ...b] = many(n, what).split('\u00a0'); return el('span', '', el('b', '', a), ' ' + b.join(' ')) }))
}
let bannerTimer = 0
function banner(c) {
  const box = $('banner'), added = c.add.length, less = c.drop.length
  const lines = el('div', '', el('b', '', t('x_' + c.kind), added ? el('em', 'plus', '+' + added) : '', less ? el('em', 'less', '−' + less) : ''))
  if (c.why) lines.append(el('p', '', tr(cut(c.why, 170))))
  box.replaceChildren(el('span', 'tile', icon('repair')), lines); box.hidden = true; void box.offsetWidth; box.hidden = false
  clearTimeout(bannerTimer); bannerTimer = setTimeout(() => { box.hidden = true }, 5200)
}

const lineOf = c => ({t: c.t, icon: 'repair', hue: 'warn', title: t('x_' + c.kind), text: tr(c.why), node: c.add[0] || c.at, plus: c.add.length, less: c.drop.length})
function moments() {  // what a person would tell of how the work went
  const out = [], root = [...full.nodes.values()].filter(n => n.run === 'r1')
  for (const n of root) {
    const say = told(n), item = {t: n.t1 ?? n.t0, icon: iconOf(n), hue: hueOf(n), title: say.name, node: n.id}
    if (n.t0 == null) continue
    if (n.kind === 'task') out.push({...item, title: t('task'), text: n.name, t: 0})
    else if (n.code === 'plan' && n.status !== 'running') out.push({...item, text: n.steps ? many(n.steps, 'step') : n.error})
    else if (n.code === 'check' && n.status !== 'running') out.push({...item, title: `${say.name}${n.score != null ? ': ' + num(n.score) : ''}`, text: (n.issues || []).join('; '), hue: n.status === 'done' ? 'good' : 'bad'})
    else if (n.kind === 'learn' && n.status === 'done') out.push({...item, text: say.more})
    else if (n.kind === 'way' && n.t1 != null) out.push({...item, title: say.name + (n.verdict ? ': ' + t('v_' + n.verdict) : ''), text: [n.name || n.out, n.why].filter(Boolean).join(' — ')})
    else if (['compare', 'choose'].includes(n.code) && n.t1 != null) out.push({...item, text: say.more})
    else if (n.code === 'method' || n.code === 'recall') out.push({...item, text: say.more})
    else if (n.kind === 'agent' && n.op && n.t1 != null) out.push({...item, text: n.items ? n.items.map(i => cut(i, 30)).join(', ') : n.out})
  }
  for (const n of full.nodes.values()) for (const l of n.log || []) if (['yes', 'no', 'answered', 'unanswered', 'held', 'alert'].includes(l.code))
    out.push({t: l.t, icon: l.code === 'alert' || l.code === 'held' ? 'check' : 'human', hue: l.code === 'alert' || l.code === 'held' ? 'bad' : 'person', title: t(l.code), text: l.text || told(n).name, node: n.id})
  for (const c of full.changes) out.push(lineOf(c))
  return out.sort((a, b) => a.t - b.t)
}
let told_ = ''
function story() {
  const box = $('story'), end = view.nodes.get('r1.answer'), list = moments()
  const sign = JSON.stringify([RU, list, end, connected, now.live])
  if (sign !== told_) {
    told_ = sign
    const parts = []
    if (end) parts.push(answer(end))
    parts.push(el('h2', '', t('story')))
    const ol = el('ol')
    for (const m of list) {
      const li = el('li', '', el('span', 'tile', icon(m.icon)), el('div', '', el('b', '', m.title, m.plus ? el('em', 'plus', ` +${m.plus}`) : '', m.less ? el('em', 'less', ` −${m.less}`) : ''), m.text ? el('p', '', cut(m.text, 260)) : ''), el('time', '', clock(m.t)))
      li.style.setProperty('--hue', `var(--${m.hue})`); li.dataset.t = m.t; li.tabIndex = 0
      li.onclick = () => { if (!running() || !now.live) go(m.t + 1); if (m.node) { show(m.node) } }
      li.onkeydown = e => { if (e.key === 'Enter') li.onclick() }
      ol.append(li)
    }
    parts.push(ol); box.replaceChildren(...parts)
  }
  for (const li of box.querySelectorAll('li')) li.classList.toggle('later', +li.dataset.t > now.t + 1)
}
function answer(n) {
  const ok = n.end === 'ok', box = el('section', 'answer' + (ok && !n.doubt ? '' : ' bad'), el('h2', '', t(ok ? 'answer' : known(n.end) ? n.end : 'failed') + (n.score != null ? ` · ${num(n.score)}` : '')))
  box.append(el('div', 'text', n.out || n.error || ''))
  if (n.doubt) box.append(el('p', 'note', t('doubt')))
  if (n.files?.length) box.append(el('p', 'note', `${t('files')}: ` + n.files.map(f => f.path).join(', ')))
  if (connected && now.live) {
    const foot = el('footer'), run = full.root().run
    const act = (text, name, does) => { const b = el('button', 'btn', text); b.onclick = async () => { b.disabled = true; try { const r = await does(); b.textContent = r?.said || t('thanks'); b.setAttribute('aria-pressed', 'true') } catch (e) { box.append(el('p', 'note', e.message)); b.disabled = false } }; foot.append(b) }
    act('👍 ' + t('good'), 'good', () => server.call(`/runs/${run}/feedback`, {rating: '+'})); act('👎 ' + t('bad'), 'bad', () => server.call(`/runs/${run}/feedback`, {rating: '-'}))
    act('🔀 ' + t('ways'), 'ways', async () => { const r = await server.call(`/runs/${run}/ways`, {wait: false}); if (r.run_id) server.watch(r.run_id) })
    box.append(foot)
  }
  return box
}

let oneSign = ''
function one() {  // everything about one operation
  const n = view.nodes.get(picked), box = $('one')
  if (!n) { pick(''); return }
  const sign = JSON.stringify([RU, n, picked]), say = told(n)
  if (sign === oneSign) return
  oneSign = sign
  const open = new Set([...box.querySelectorAll('details[open]')].map(d => d.dataset.n))
  const back = el('button', 'back', icon('left'), t('back')); back.onclick = () => pick('')
  const head = el('div', 'head', el('span', 'tile', icon(iconOf(n))), el('div', '', el('h2', '', say.name), el('div', 'note', [say.kind, n.gone ? t('gone') : t(n.status)].join(' · '))))
  head.style.setProperty('--hue', `var(--${hueOf(n)})`); head.querySelector('.note').style.margin = '2px 0 0'
  const dl = el('dl'), fact = (key, v) => { if (v != null && v !== '' && v !== 0) dl.append(el('dt', '', t(key)), el('dd', '', String(v))) }
  if (n.kind !== 'task') { fact('when', n.t0 != null ? clock(n.t0) : ''); fact('took', n.t1 != null && n.t0 != null && n.t1 - n.t0 >= 50 ? span(n.t1 - n.t0) : '') }
  fact('model', n.model); fact('calls', n.calls ? num(n.calls) : ''); fact('tokens', n.tin || n.tout ? `${num(n.tin)} → ${num(n.tout)}` : ''); fact('tries', n.tries > 1 ? n.tries : ''); fact('rounds', n.rounds > 1 ? n.rounds : '')
  fact('score', n.score != null ? num(n.score) : ''); fact('how', n.strategy && n.strategy !== 'cot' ? n.strategy : ''); fact('if', n.when); fact('until', n.until); fact('each', n.each)
  const parts = [back, head, dl]
  const add = (key, text, bad) => { if (text) parts.push(el('h3', '', t(key)), el('div', 'block' + (bad ? ' bad' : ''), text)) }
  add('error', tr(n.error), true); add('why', tr(n.why))
  if (n.issues?.length) { const ul = el('ul'); for (const i of n.issues) ul.append(el('li', '', i)); parts.push(el('h3', '', t('issues')), el('div', 'block bad', ul)) }
  add('todo', n.kind === 'task' || n.code ? '' : n.what); add('result', n.out)
  if (n.thoughts?.length) { parts.push(el('h3', '', `${t('thoughts')} · ${many(n.thoughts.reduce((s, x) => s + x.length, 0), 'thought')}`)); for (const s of n.thoughts.slice(-4)) parts.push(mind(s, 330, Math.max(96, 46 * Math.max(...widths(s))), true)) }
  if (n.log?.length) {
    parts.push(el('h3', '', t('log')))
    n.log.forEach((l, i) => {
      const d = el('details', '', el('summary', '', el('b', '', t(l.code)), el('i', '', cut([l.tool, l.text].filter(Boolean).join(' '), 90)), el('span', '', clock(l.t))), el('div', 'block', l.text || ''))
      d.dataset.n = i; d.open = open.has(String(i)); parts.push(d)
    })
  }
  box.replaceChildren(...parts)
}
function widths(shape) { const by = {}, deep = new Map(); for (const s of shape) { const d = Math.max(-1, ...(s.parents || []).map(p => deep.get(p) ?? -1)) + 1; deep.set(s.id, d); by[d] = (by[d] || 0) + 1 } return Object.values(by) }
function pick(id) {
  const was = picked; picked = id
  for (const x of [was, id]) cards.get(x)?.el.classList.toggle('picked', x === id && !!id)
  for (const [key, w] of wires) { const e = view.edges.get(key); if (e) dress(w, e) }
  $('one').hidden = !id; $('story').hidden = !!id; oneSign = ''
  if (id) { one(); $('side').scrollTop = 0; $('side').classList.add('up') } else if (was) $('side').classList.remove('up')
  for (const b of $('bars').children) b.classList.toggle('picked', b.dataset.id === id && !!id)
}

// == the time line ====================================================================================================
let lined = ''
function bars() {
  const end = Math.max(full.t, now.live ? now.t : 0, 1), list = [...full.nodes.values()].filter(n => n.t0 != null && !['task', 'answer'].includes(n.kind) && (n.t1 ?? end) - n.t0 > 0)
  const sign = list.length + ':' + full.changes.length + ':' + Math.round(end / 300) + RU + list.filter(n => n.t1 != null).length
  if (sign === lined) return
  lined = sign
  const free = [], tall = $('bars').clientHeight || 40
  const rows = list.sort((a, b) => a.t0 - b.t0).map(n => { let r = free.findIndex(x => x <= n.t0 + 1); if (r < 0) r = free.length; free[r] = n.t1 ?? end; return r })
  const h = Math.min(7, tall / Math.max(free.length, 1) - 1.5)
  $('bars').replaceChildren(...list.map((n, i) => {
    const b = el('i', (n.status === 'failed' ? 'bad' : '') + (n.gone ? ' off' : '') + (n.id === picked ? ' picked' : ''))
    b.style.cssText = `left:${n.t0 / end * 100}%;width:${Math.max(.25, ((n.t1 ?? end) - n.t0) / end * 100)}%;top:${rows[i] * (h + 1.5)}px;height:${Math.max(2, h)}px;--hue:var(--${hueOf(n)})`
    b.dataset.id = n.id; return b
  }))
  let edge = -20
  $('marks').replaceChildren(...full.changes.map((c, i) => {
    const b = el('button', '', num(i + 1))
    edge = Math.max(edge + 18, c.t / end * $('track').clientWidth)  // those that would lie on each other stand side by side
    b.style.left = edge + 'px'; b.dataset.n = i; b.setAttribute('aria-label', t('x_' + c.kind)); return b
  }))
  const wide = $('track').clientWidth || 600, ticks = []
  const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200].find(s => end / 1000 / s <= (wide < 480 ? 4 : 8)) || 14400
  for (let s = 0; s * 1000 < end * (1 - 44 / wide) && clock(s * 1000) !== clock(end); s += step) ticks.push(s * 1000)  // the last one is the end itself
  $('scale').replaceChildren(...[...ticks, end].map(ms => { const s = el('span', '', clock(ms)); s.style.left = ms / end * 100 + '%'; return s }))
}
function head() {
  bars()
  const end = Math.max(full.t, now.live ? now.t : 0, 1), at = Math.min(1, now.t / end)
  $('head').style.left = at * 100 + '%'; $('later').style.width = (1 - at) * 100 + '%'
}
function controls() {
  const on = now.playing || now.live && running()
  $('play').replaceChildren(icon(now.playing ? 'pause' : 'play')); $('play').title = t(now.playing ? 'pause' : 'play'); $('play').setAttribute('aria-label', $('play').title)
  $('now').replaceChildren(icon('last'), el('span', 'wide', t(connected && running() ? 'live' : 'end'))); $('now').title = t(connected && running() ? 'live' : 'end'); $('now').setAttribute('aria-pressed', String(now.live))
  $('speed').textContent = '×' + now.speed
  $('app').classList.toggle('on', on)
  composer()
}
function toEnd() { now.playing = false; now.live = true; now.t = full.t; stale = true; fold(true); if (running()) camera('follow'); else camera('all'); controls() }
function play() {
  if (now.playing) { now.playing = false; return controls() }
  if (now.t >= full.t - 1 || now.live) { now.t = 0; stale = true; fold(true) }
  now.live = false; now.playing = true; camera('follow'); controls(); wake()
}

// == a server behind the page: live events, tasks, words, answers ======================================================
class Server {
  constructor() { this.token = sessionStorage.getItem('neuronium.token') || ''; this.reading = null }
  async call(path, body) {
    const r = await this.fetch(path, body), d = await r.json().catch(() => ({}))
    if (!r.ok) throw new Error(d.error || r.statusText)
    return d
  }
  async fetch(path, body, signal) {
    const headers = {...(this.token ? {Authorization: 'Bearer ' + this.token} : {}), ...(body ? {'Content-Type': 'application/json'} : {})}
    const r = await fetch('/v1' + path, {method: body ? 'POST' : 'GET', headers, body: body ? JSON.stringify(body) : undefined, signal})
    if (r.status === 401) { await this.door(); return this.fetch(path, body, signal) }
    return r
  }
  door() {  // asks for the token; it stays in this tab
    return this.asking ??= new Promise(done => {
      $('door').hidden = false; $('token').focus()
      $('door').onsubmit = e => { e.preventDefault(); this.token = $('token').value.trim(); $('token').value = ''; try { sessionStorage.setItem('neuronium.token', this.token) } catch { } $('door').hidden = true; this.asking = null; done() }
    })
  }
  async watch(run) {  // follow a run's graph, from its beginning to its end
    this.reading?.abort()
    const reading = this.reading = new AbortController()
    $('app').classList.remove('blank'); $('empty').hidden = true; stage.append($('say'))
    reset(); room = 0; paced = false; this.run = run; history.replaceState(null, '', '#' + run)
    now.live = true; camera('follow'); controls()
    for (let seen = 0, wait = 800, over = false; !over && !reading.signal.aborted;) {
      try {
        const r = await this.fetch(`/runs/${encodeURIComponent(run)}/operations/stream?after=${seen}`, null, reading.signal)
        if (!r.ok) { const d = await r.json().catch(() => ({})); throw Object.assign(new Error(d.error || r.statusText), {final: r.status < 500}) }
        const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
        for (let rest = ''; ;) {
          const {done, value} = await reader.read()
          if (done) break
          const blocks = (rest + value).split('\n\n'); rest = blocks.pop(); wait = 800
          for (const b of blocks) {
            const data = b.split('\n').filter(l => l.startsWith('data: ')).map(l => l.slice(6)).join('\n')
            if (b.startsWith('event: end') || b.includes('\nevent: end')) over = true
            else if (data) { const list = JSON.parse(data); if (list.length) { seen = Math.max(seen, list.at(-1).e); take(list) } }
          }
        }
      } catch (e) { if (reading.signal.aborted) return; if (e.final) { notice(e.message); return } notice(t('lost')) }
      if (!over) await new Promise(f => setTimeout(f, wait = Math.min(wait * 1.6, 10000)))
    }
    if (reading.signal.aborted) return
    if (now.live) { toEnd(); if (!across()) $('side').classList.add('up') }  // on a phone the answer comes up by itself
    controls(); story()
  }
  async list() { return ((await this.call('/runs?limit=60')).runs || []).filter(r => ['agent', 'run', 'skill', 'think', 'ask', 'records'].includes(r.kind)).slice(0, 30) }
}
function notice(text) { $('banner').replaceChildren(el('span', 'tile', icon('repair')), el('div', '', el('b', '', cut(text, 200)))); $('banner').hidden = false; clearTimeout(bannerTimer); bannerTimer = setTimeout(() => { $('banner').hidden = true }, 5200) }
function reset() { patches = []; full = new Scene(); view = new Scene(); stale = true; now.t = 0; now.playing = false; told_ = ''; lined = ''; folded.clear(); if (picked) pick(''); fold(true) }
function take(list) {
  for (const p of list) { patches.push(p); full.take(p) }
  now.came = performance.now()
  if (now.live) { now.t = full.t; fold(view.read === 0) }
  story(); controls(); wake()
}
function composer() {
  const form = $('say'), on = connected && now.live
  form.hidden = !on
  if (!on) return
  const busy = running()
  $('words').placeholder = t(busy ? 'add' : 'new'); $('words').setAttribute('aria-label', t(busy ? 'add' : 'new')); $('stop').hidden = !busy; $('send').textContent = t('send'); $('stop').textContent = t('stop')
}
function listed(list) {  // the tasks there are, as buttons
  return list.map(r => {
    const b = el('button', '', el('i', r.status === 'ok' ? 'ok' : r.status === 'running' ? 'running' : 'failed'), el('span', '', cut(r.task, 120)), el('time', '', when(r.started)))
    if (r.id === server.run) b.setAttribute('aria-current', 'true')
    b.onclick = () => { $('runs').hidden = true; server.watch(r.id) }
    return b
  })
}
async function openRuns() {
  const box = $('runs')
  if (!box.hidden) { box.hidden = true; return }
  const list = await server.list().catch(e => { notice(e.message); return [] })
  const fresh = el('button', '', icon('plus'), el('span', '', t('new')))
  fresh.onclick = () => { box.hidden = true; blank(list) }
  box.replaceChildren(fresh, ...listed(list)); box.hidden = false
}
function blank(list) {  // no task on the page: where one is given
  server.reading?.abort(); server.run = ''; reset(); now.live = true
  history.replaceState(null, '', location.pathname)
  $('app').classList.add('blank'); $('empty').hidden = false
  $('empty').replaceChildren(el('b', '', t('hello')), el('p', '', t('hint')), $('say'), el('div', 'list', ...listed(list.slice(0, 6))))
  controls(); $('words').focus({preventScroll: true})
}
const when = iso => { const d = new Date(iso); return isNaN(d) ? '' : d.toLocaleString(RU ? 'ru' : 'en', {day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'}) }
async function save() {  // this page with what it has seen, in one file that needs no server
  const page = await (await fetch(location.pathname)).text(), data = JSON.stringify({patches, lang: RU ? 'ru' : 'en'}).replace(/</g, '\\u003c')
  const a = el('a'); a.href = URL.createObjectURL(new Blob([page.replace(/(<script type="application\/json" id="record">)null(<\/script>)/, (_, x, y) => x + data + y)], {type: 'text/html'}))
  a.download = `${full.root()?.run || 'run'}.html`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000)
}

// == hands ============================================================================================================
function hands() {
  const at = new Map()
  let moved = 0, pinch = 0
  stage.addEventListener('pointerdown', e => { if (e.target.closest('button,input,form')) return; at.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; pinch = 0 })
  stage.addEventListener('pointermove', e => {
    if (!at.has(e.pointerId)) return
    const [x, y] = at.get(e.pointerId), dx = e.clientX - x, dy = e.clientY - y
    moved += Math.abs(dx) + Math.abs(dy)
    if (moved > 5 && !stage.hasPointerCapture(e.pointerId)) { stage.setPointerCapture(e.pointerId); stage.classList.add('held') }
    at.set(e.pointerId, [e.clientX, e.clientY])
    if (at.size === 2) {
      const [a, b] = [...at.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), r = stage.getBoundingClientRect()
      if (pinch) zoom(d / pinch, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top)
      pinch = d
    } else if (moved > 5) { cam.tx += dx; cam.ty += dy; cam.x += dx; cam.y += dy; camera('free') }
  })
  const up = e => {
    if (!at.delete(e.pointerId)) return
    stage.classList.remove('held'); pinch = 0
    if (moved > 5 || e.type !== 'pointerup' || !$('empty').hidden) return
    const c = e.target.closest?.('.op')
    pick(c && c.dataset.id !== picked ? c.dataset.id : ''); $('runs').hidden = true
    if (!c) $('side').classList.remove('up')
  }
  stage.addEventListener('pointerup', up); stage.addEventListener('pointercancel', up)
  stage.addEventListener('wheel', e => {
    e.preventDefault()
    const r = stage.getBoundingClientRect()
    if (e.ctrlKey || e.metaKey) zoom(Math.exp(-e.deltaY * (e.deltaMode ? .05 : .01)), e.clientX - r.left, e.clientY - r.top)
    else { const k = e.deltaMode ? 24 : 1; cam.tx -= e.deltaX * k; cam.ty -= e.deltaY * k; camera('free') }
  }, {passive: false})
  stage.addEventListener('dblclick', e => { if (!e.target.closest('.op,button,form')) camera('all') })
  $('ops').addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.classList.contains('op')) pick(e.target.dataset.id) })
  const track = $('track')
  const seek = e => { const r = track.getBoundingClientRect(); now.playing = false; go((e.clientX - r.left) / r.width * full.t, true) }
  track.addEventListener('pointerdown', e => {
    const mark = e.target.closest('#marks button')
    if (mark) { const c = full.changes[+mark.dataset.n]; now.playing = false; go(c.t + 1); banner(c); if (c.add[0] || c.at) show(c.add[0] || c.at); return }
    const bar = e.target.dataset?.id
    track.setPointerCapture(e.pointerId); seek(e); if (bar && view.nodes.has(bar)) { pick(bar); show(bar) }
  })
  track.addEventListener('pointermove', e => { if (track.hasPointerCapture(e.pointerId)) seek(e); else hint(e) })
  track.addEventListener('pointerleave', () => { $('hint').hidden = true })
  $('play').onclick = play; $('now').onclick = toEnd
  $('speed').onclick = () => { now.speed = {1: 2, 2: 4, 4: .5, .5: 1}[now.speed]; controls() }
  $('all').onclick = () => camera('all'); $('follow').onclick = () => camera('follow')
  $('ghosts').onclick = () => { ghosts = !ghosts; $('ghosts').setAttribute('aria-pressed', ghosts); arrange() }
  $('more').onclick = () => zoom(1.25); $('less').onclick = () => zoom(.8)
  $('sheet').onclick = () => $('side').classList.toggle('up')
  $('lang').onclick = () => { speak(!RU); try { localStorage.setItem('neuronium.lang', RU ? 'ru' : 'en') } catch { } }
  $('save').onclick = () => save().catch(e => notice(e.message)); $('pick').onclick = openRuns
  $('stop').onclick = () => server.call(`/runs/${server.run}/cancel`, {}).catch(e => notice(e.message))
  $('say').onsubmit = async e => {
    e.preventDefault()
    const text = $('words').value.trim()
    if (!text) return
    $('words').value = ''
    try { if (running()) await server.call(`/runs/${server.run}/say`, {text}); else server.watch((await server.call('/runs', {task: text, wait: false})).run_id) } catch (err) { $('words').value = text; notice(err.message) }
  }
  addEventListener('keydown', e => {
    if (e.target.closest?.('input,textarea') || e.metaKey || e.ctrlKey || e.altKey) return
    const jump = d => { const list = full.changes.map(c => c.t), to = d > 0 ? list.find(x => x > now.t + 2) : list.findLast(x => x < now.t - 60); now.playing = false; go(to == null ? (d > 0 ? full.t : 0) : to + 1); const c = full.changes.find(x => x.t === to); if (c) banner(c) }
    const keys = {' ': play, ArrowRight: () => jump(1), ArrowLeft: () => jump(-1), f: () => camera('all'), Escape: () => { pick(''); $('runs').hidden = true }, '+': () => zoom(1.25), '=': () => zoom(1.25), '-': () => zoom(.8)}
    if (keys[e.key] && !(e.key === ' ' && e.target.closest?.('button'))) { e.preventDefault(); keys[e.key]() }
  })
  new ResizeObserver(() => { lined = ''; cam.jump = true; arrange(true) }).observe(stage)
}
function hint(e) {
  const box = $('hint'), mark = e.target.closest('#marks button'), n = full.nodes.get(e.target.dataset?.id)
  box.hidden = !(mark || n)
  if (mark) { const c = full.changes[+mark.dataset.n]; box.textContent = `${t('x_' + c.kind)}${c.why ? ': ' + tr(cut(c.why, 140)) : ''}` }
  else if (n) box.textContent = `${cut(told(n).name, 90)} · ${span((n.t1 ?? now.t) - n.t0)}`
  if (!box.hidden) { const w = box.offsetWidth; box.style.left = Math.min(innerWidth - w - 8, Math.max(8, e.clientX - w / 2)) + 'px'; box.style.top = $('time').getBoundingClientRect().top - box.offsetHeight - 6 + 'px' }
}
function speak(ru) {
  RU = ru; document.documentElement.lang = ru ? 'ru' : 'en'
  for (const [id, key, name] of [['all', 'all', 'fit'], ['follow', 'follow', 'aim'], ['ghosts', 'ghosts', 'ghost'], ['save', 'save', 'save'], ['sheet', 'story', 'list'], ['more', '', 'plus'], ['less', '', 'minus']]) {
    $(id).replaceChildren(icon(name), ...(['all', 'follow'].includes(id) ? [el('span', 'wide', t(key))] : [])); if (key) { $(id).title = t(key); $(id).setAttribute('aria-label', t(key)) }
  }
  $('lang').textContent = ru ? 'EN' : 'RU'
  $('door').querySelector('b').textContent = t('door'); $('door').querySelector('p').textContent = t('door2'); $('door').querySelector('button').textContent = t('enter')
  told_ = ''; oneSign = ''; lined = ''
  if (view.nodes.size) { arrange(true); top(); story(); if (picked) one() } else top()
  controls()
}

// == the beginning ====================================================================================================
async function open() {
  $('plain').remove(); $('app').hidden = false
  $('pick').append(icon('down')); document.querySelector('.logo').append(icon('agent'))
  let asked = RECORD?.lang; try { asked ||= localStorage.getItem('neuronium.lang') } catch { }
  hands(); speak((asked || navigator.language || '').startsWith('ru'))
  setInterval(() => {  // the seconds of what runs
    if (!(now.live && running() || now.playing)) return
    for (const n of view.nodes.values()) if (n.status === 'running' && cards.has(n.id)) small(cards.get(n.id), n)
    top(); if (now.live) wake()
  }, 200)
  if (RECORD) {
    $('pick').disabled = true; $('pick').lastChild.remove(); $('save').hidden = true
    for (const p of RECORD.patches) { patches.push(p); full.take(p) }
    now.t = full.t; stale = true; fold(true); cam.jump = true; camera('all'); controls()
    if (RECORD.play && !CALM) setTimeout(() => { if (!now.playing && now.t >= full.t && !picked) play() }, 1400)
    return
  }
  server = new Server(); connected = true; now.live = true; controls()
  const key = /^#token=(.+)$/.exec(location.hash)  // the command that opened the page gives its token; it goes no further
  if (key) { server.token = decodeURIComponent(key[1]); sessionStorage.setItem('neuronium.token', server.token); history.replaceState(null, '', location.pathname) }
  const runs = await server.list().catch(e => { notice(e.message); return [] })
  const run = location.hash.slice(1) || runs.find(r => r.status === 'running')?.id || ''
  if (run) server.watch(run); else blank(runs)
  addEventListener('hashchange', () => { const id = location.hash.slice(1); if (id && id !== server.run) server.watch(id) })
}
globalThis.neuroniumGraph = {go, play, pick, camera, toEnd, get state() { return {t: now.t, end: full.t, playing: now.playing, live: now.live, nodes: view.nodes.size, plan, cam, view} }}  // for tests and the console
open()
}
