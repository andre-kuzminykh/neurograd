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
function span(ms) {  // how long: "0,8 с", "12 с", "3:07", "9:12:05"
  if (ms < 0 || ms == null || isNaN(ms)) return ''
  const s = ms / 1000, unit = RU ? ' с' : ' s'
  if (s < 10) return s.toFixed(1).replace('.', RU ? ',' : '.') + unit
  return s < 100 ? Math.round(s) + unit : clock(ms)
}
const clock = ms => {
  const s = Math.max(0, Math.floor(ms / 1000)), two = x => String(x % 60).padStart(2, '0'), m = Math.floor(s / 60), h = Math.floor(m / 60)
  return `${h ? h + ':' + two(m) : m}:${two(s)}`
}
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
  right: 'M9.500 6l6 6-6 6', send: 'M12 19V5.500M6 11.500l6-6 6 6',
  list: 'M4 6h16M4 12h16M4 18h10', left: 'M14.500 6l-6 6 6 6', down: 'M7 10l5 5 5-5', up: 'M7 14l5-5 5 5', plus: 'M12 5v14M5 12h14', minus: 'M5 12h14', stop: 'M7 7h10v10H7z',
}
const icon = name => svg('svg', {class: 'i', viewBox: '0 0 24 24', 'aria-hidden': 'true'}, svg('path', {d: ICONS[name] || ICONS.tool}))
const TOOL_ICONS = [[/^web_search|search$/, 'search'], [/^http|browser|url/, 'globe'], [/^fs_read|^send_file/, 'file'], [/^fs_(write|edit)/, 'pencil'],
  [/^fs_/, 'folder'], [/^shell/, 'shell'], [/^python/, 'code'], [/^calc/, 'calc'], [/^(memory|records|remember|company)/, 'recall'], [/^ask_person/, 'ask'],
  [/^delegate|agent|claude_code|codex/, 'agent'], [/^skill/, 'skill']]
const HUES = {llm: 'ai', think: 'ai', plan: 'ai', agent: 'ai', check: 'ai', learn: 'ai', way: 'ai', answer: 'ai', task: 'person', human: 'person'}  // who does it; the rest is code
const CODE_ICONS = {repair: 'repair', revise: 'repair', amend: 'repair', part: 'plan', words: 'words', guard: 'check', compact: 'recall', links: 'globe', search: 'search', queries: 'search'}

// == the scene: patches folded up to a moment ========================================================================
class Scene {
  constructor() { this.runs = new Map(); this.nodes = new Map(); this.edges = new Map(); this.files = new Map(); this.trail = []; this.changes = []; this.read = 0; this.t = 0 }
  take(p) {
    this.t = Math.max(this.t, p.t); this.read++
    for (const [key, to] of [['run', this.runs], ['node', this.nodes], ['edge', this.edges]])
      if (p[key]) { const had = to.get(p[key].id); had ? Object.assign(had, p[key]) : to.set(p[key].id, {...p[key]}) }
    if (p.cut) this.edges.delete(p.cut)
    if (p.line) { const n = this.nodes.get(p.line.node); if (n) (n.log ??= []).push(p.line) }
    if (p.change) this.changes.push(p.change)
    if (p.file) {
      const f = this.files.get(p.file.id) || {}, was = (f.read || 0) + (f.wrote || 0)
      this.files.set(p.file.id, Object.assign(f, p.file))
      const how = p.file.now || ['wrote', 'sent', 'read', 'found'].find(k => p.file[k]), by = this.nodes.get(p.file.by ?? f.by)
      if (by && how) (by.touched ??= new Map()).set(f.id, how)
      if ((f.read || 0) + (f.wrote || 0) > was && this.trail.at(-1) !== f.id) this.trail.push(f.id)  // in the order they were read
    }
  }
  root() { return this.runs.get('r1') }
  inside(id) { return [...this.runs.values()].filter(r => r.in === id) }
}
let patches = [], full = new Scene(), view = new Scene()

// == what an operation says of itself ================================================================================
const isStage = n => n.code && !(n.kind === 'human' && n.op)
const toolOf = n => n.does || (n.kind === 'tool' ? n.name : '')
const hueOf = n => HUES[n.kind] || 'system'
const placeOf = n => n.gone ? t('c_step') : `${t('c_step')} ${n.no} ${t('of')} ${n.of}`  // of a step of the list the tool loop works by
const stateOf = n => n.code === 'step' && n.status === 'skipped' && n.why ? t(n.why) : t(n.status)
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
    else if (n.code === 'step') { kind = placeOf(n); name = n.name }
    else if (n.code === 'turn') { name = n.out ? cut(n.out, 110) : name }
    else if (n.code === 'recall') more = [n.lessons && many(n.lessons, 'lesson'), n.cases && many(n.cases, 'case'), n.skills?.length && many(n.skills.length, 'skill')].filter(Boolean).join(' · ')
    else if (n.kind === 'plan' && n.steps) more = many(n.steps, 'step')
    else if (n.code === 'compact') more = n.removed ? '−' + many(n.removed, 'message') : ''
    else if (n.code === 'compare' || n.code === 'choose') more = n.decision ? t('d_' + n.decision) : n.why
    else if (n.kind === 'check') more = (n.issues || [])[0] || ''
    else if (n.name) more = n.name
    else if (n.kind === 'way') more = n.out
    if (n.why && n.kind !== 'check' && !(n.kind === 'way' && n.name)) more = n.code === 'step' && n.status !== 'skipped' ? '' : tr(n.why)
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
// == the page's own state ============================================================================================
const now = {t: 0, live: false, playing: false, speed: 1, came: 0}  // the moment shown; when the last patch came
let picked = '', ghosts = true, server = null, connected = false
const folded = new Map()  // a sub-agent's step → folded or not, as the person set it
const cards = new Map(), beds = new Map(), lanes = new Map(), wires = new Map()
const stage = $('stage'), world = $('world')
const across = () => stage.clientWidth >= 620  // left to right with rows; on a phone, down
const FONT = getComputedStyle(document.body).fontFamily
const shown = n => ghosts || !(n.gone && n.t0 == null)

// == cards ===========================================================================================================
const signs = n => JSON.stringify([RU, n.status, n.gone, n.name, n.out, n.what, n.why, n.ticks, n.items?.length, n.thoughts?.length, n.tries, n.rounds,
  n.score, n.note, n.ask?.approval, n.steps, n.lessons, n.cases, n.chosen, n.verdict, n.no, n.of, n.t1 === n.t0, connected])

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

function brief(n, say) {  // the second line of a card, where the name alone does not say which one it is
  if (n.gone) return t('gone')
  if (n.status === 'asking') return t('asking')
  if (n.verdict) return t('v_' + n.verdict)
  if (n.note) return n.note
  if (n.code === 'step') return n.t0 == null || n.t0 === n.t1 ? [placeOf(n), n.status === 'skipped' && n.why && t(n.why)].filter(Boolean).join(' · ') : ''  // one with work in it stands in a frame that says it
  if (n.code === 'recall' || n.kind === 'plan' && n.steps && n.code !== 'repair') return n.kind === 'plan' ? many(n.steps, 'step') : say.more
  if (n.kind === 'check') return n.score != null ? `${t('score')} ${num(n.score)}` : ''
  if (n.kind === 'answer') return say.kind
  return n.kind === 'tool' && !(n.name && n.name !== toolOf(n) && !/^t\d+$/.test(n.name)) ? detailOf(n) : ''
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
  const ended = c.status === 'running' && n.status === 'done' && !CALM
  c.sign = sign; c.h = 0; c.status = n.status
  const say = told(n), sub = cut(brief(n, say), 60)
  c.el.className = `op ${hueOf(n)} is-${n.status}${n.gone ? ' gone' : ''}${n.kind === 'answer' ? ' end' : ''}${n.chosen ? ' chosen' : ''}${n.id === picked ? ' picked' : ''}${c.fresh ? ' fresh' : ''}${c.added || ended ? ' just' : ''}`
  c.el.setAttribute('aria-label', `${say.name}. ${stateOf(n)}`)
  c.took = el('span', 'took')
  const parts = [el('span', 'mark', icon(iconOf(n))), el('div', 'says', el('b', 'name', cut(say.name, 84)), sub ? el('i', 'sub', sub) : ''), c.took]
  if (n.tries > 1 || n.rounds > 1) parts.push(el('span', 'over', n.tries > 1 ? '×' + n.tries : '↻' + n.rounds))
  if (n.thoughts?.length) parts.push(mind(n.thoughts.at(-1), 186, 46))
  if (n.ticks?.length) { const pips = el('div', 'pips'); for (const v of n.ticks.slice(0, 24)) pips.append(el('i', v > 0 ? 'ok' : v < 0 ? 'no' : '')); parts.push(pips) }
  if (n.kind !== 'task') parts.push(el('i', 'port in'))
  if (n.kind !== 'answer') parts.push(el('i', 'port out'))
  c.el.replaceChildren(...parts)
  small(c, n)
  return c
}
function small(c, n) {  // the seconds of a step, on its lower edge
  const took = tookOf(n, now.t), text = took != null && !['task', 'answer'].includes(n.kind) && n.code !== 'words' && (n.status === 'running' || took >= 1000) ? span(took) : ''
  if (c.took.textContent !== text) c.took.textContent = text
}

function asker(n) {  // a person's yes or answer, on the card at the right
  const box = el('div', 'ask'), ask = n.ask
  const said = String(ask.prompt || ''), args = ask.kind === 'question' ? '' : said.slice(said.indexOf(' with {') + 6)
  let text = said
  if (args) try { text = Object.entries(JSON.parse(args)).map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join('\n') } catch { }
  if (text) box.append(el('p', '', text.length > 1500 ? text.slice(0, 1500) + '…' : text))
  const send = async answer => {
    box.querySelectorAll('button,input').forEach(b => { b.disabled = true })
    try { await server.call(`/approvals/${encodeURIComponent(ask.approval)}`, {answer}) } catch (e) { box.append(el('p', 'why', e.message)) }
  }
  if (!connected || !now.live) return box
  if (!ask.approval) { box.append(el('p', 'why', t('elsewhere'))); return box }
  const button = (cls, text, answer) => { const b = el('button', 'btn ' + cls, text); b.onclick = () => send(answer); return b }
  if (ask.kind === 'question') {
    for (const o of (ask.options || []).slice(0, 6)) box.append(button('', cut(o.label ?? o, 60), o.label ?? o))
    const field = el('input'); field.placeholder = t('send'); field.setAttribute('aria-label', t('answered'))
    field.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter' && field.value.trim()) send(field.value.trim()) }
    box.append(field)
  } else box.append(button('quiet', t('deny'), 'deny'), button('', t('always'), 'always'), button('go', t('allow'), 'allow'))
  return box
}

// == where everything goes ===========================================================================================
/* The work is read as a text. Its chapters (preparation, work, the check, every rebuild with the steps it added; of the
   tool loop's list, each step with what was done for it) stand one after another in rows; in a chapter the steps stand in
   columns by the longest way from its start. Only what stands before a node decides its place, so a graph that grows
   leaves what is already there where it was. */
const GAP = {along: 56, beside: 26, row: 40, next: 42, side: 26, head: 46, foot: 28, lane: 8}
const PREP = new Set(['recall', 'search', 'queries', 'method', 'fits', 'plan', 'rules'])
// a sub-agent's graph folds into its step once it is done, in a graph that is large; a press opens it again
const foldedNow = n => folded.get(n.id) ?? (cards.size > 26 && !['running', 'asking', 'failed'].includes(n.status))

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

function chapters(nodes) {  // [{key, name, nodes}] in the order they began
  const of = new Map(), names = new Map([['prep', t('g_prep')], ['work', t('g_work')], ['ways', t('c_ways')], ['learn', t('learn')], ['finish', t('answer')]])
  const instead = new Map(), open = [], into = new Map()
  for (const e of view.edges.values()) if (e.kind !== 'again') into.has(e.dst) ? into.get(e.dst).push(e.src) : into.set(e.dst, [e.src])
  for (const c of view.changes) if (c.run === 'r1') {
    if (!['person', 'check', 'part', 'replan', 'loop', 'method', 'deeper'].includes(c.kind)) { for (const id of c.add) instead.set(id, c.at); continue }
    const key = 'x' + c.n, plan = view.nodes.get(c.at)
    names.set(key, t('x_' + c.kind).split(':')[0])
    if (!c.add.length || c.at === c.add[0]) open.push([c.t, key])  // what the tool loop does from here on: after a check, after a person's words
    if (!c.add.length) continue
    for (const id of c.add) if (!view.nodes.get(id)?.step) of.set(id, key)  // (what a step of the list took in stays in it)
    if (plan?.kind === 'plan' && !of.has(c.at) && c.kind !== 'loop') { of.set(c.at, key); for (const id of into.get(c.at) || []) if (view.nodes.get(id).code === 'words') of.set(id, key) }
  }
  const find = (n, deep = 0) => {
    if (!n || deep > 40) return 'work'
    if (n.code === 'step' || n.step) return n.step || n.id
    if (of.has(n.id)) return of.get(n.id)
    const before = (into.get(n.id) || []).map(id => view.nodes.get(id))
    let key = 'work'
    if (n.kind === 'task' || n.kind === 'answer') key = n.id
    else if (PREP.has(n.code)) key = 'prep'
    else if (n.kind === 'check') key = n.id
    else if (n.kind === 'learn') key = 'learn'
    else if (n.kind === 'way' || ['ways', 'compare', 'choose', 'before'].includes(n.code)) key = 'ways'
    else if (n.code === 'reword' || n.code === 'links') key = 'finish'
    else if (n.code === 'repair') key = find(before[0], deep + 1)
    else if (instead.has(n.id)) key = find(view.nodes.get(instead.get(n.id)), deep + 1)
    else if (n.code === 'compact' && before.some(b => b?.kind === 'task' || PREP.has(b?.code))) key = 'prep'  // of the talk before, not of this work
    else if (n.code === 'turn' || n.code === 'compact') key = open.findLast(([at]) => at <= (n.t0 ?? 0) + 1)?.[1] || 'work'
    else if (before.some(b => b?.code === 'turn')) key = find(before.find(b => b?.code === 'turn'), deep + 1)
    of.set(n.id, key)
    return key
  }
  const out = new Map(), stepOf = p => { const n = view.nodes.get(p.key); return n?.code === 'step' ? n : null }
  for (const n of nodes) { const key = find(n); out.has(key) ? out.get(key).nodes.push(n) : out.set(key, {key, name: names.get(key) || '', nodes: [n]}) }
  const all = [...out.values()], steps = all.filter(stepOf)
  if (!steps.length) return all
  // a list of steps: each stands where its work began, those still ahead after the one the work is at, one that was
  // dropped before it began after the step it hung on
  const began = p => stepOf(p)?.t0 ?? Math.min(...p.nodes.map(n => n.t0 ?? Infinity)), ahead = steps.filter(p => stepOf(p).t0 == null)
  for (const p of steps) p.name = placeOf(stepOf(p))
  const row = all.filter(p => !ahead.includes(p)).sort((a, b) => began(a) - began(b) || 0)
  row.splice(row.findLastIndex(stepOf) + 1, 0, ...ahead.filter(p => !stepOf(p).gone).sort((a, b) => stepOf(a).no - stepOf(b).no))
  for (const p of ahead.filter(p => stepOf(p).gone).reverse()) row.splice(row.findIndex(q => q.nodes.some(n => into.get(p.key)?.includes(n.id))) + 1 || row.length, 0, p)
  return row
}

/* The steps of a chapter, or of a sub-agent's run: {w, h, nodes: [{id, x, y, w, h}], wires: [{id, via}], lanes, rows, enter, leave}.
   Along is where the work goes (right; on a phone down), across is the other way. */
function layPart(nodes, room, lr) {
  const out = {w: 0, h: 0, nodes: [], wires: [], lanes: [], rows: 0, enter: 0, leave: 0}
  if (!nodes.length) return out
  const boxes = new Map(), order = new Map(nodes.map((n, i) => [n.id, i]))
  for (const n of nodes) {
    const c = cards.get(n.id), box = {n, w: c.w, h: c.h, inner: null}, runs = view.inside(n.id)
    if (runs.length && !foldedNow(n)) {
      const list = runs.map(r => [r, layPart([...view.nodes.values()].filter(m => m.run === r.id && shown(m)), Math.max(room - 2 * GAP.side, 300), lr)])
      box.inner = []
      if (lr) {
        let y = c.h + 14, w = c.w
        for (const [r, g] of list) { box.inner.push({r, g, x: GAP.side, y: y + 26}); y += 26 + Math.max(g.h, 30) + 18; w = Math.max(w, g.w + 2 * GAP.side, 240) }
        box.w = w; box.h = y - 2
      } else {  // on a phone the sub-agents stand side by side while they fit, then below
        let x = 10, y = c.h + 12, line = 0, w = c.w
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
    const cross = r ? new Set(layers[a].flatMap(i => i.from)).size : 0
    const line = {top: top + (r ? cross * 6 : 0), low, high, right: x - GAP.along, a, b}
    top = line.top + high - low + GAP.row; widest = Math.max(widest, line.right)
    return line
  })
  const spot = i => ({m: i.at, c: lines[i.row].top + i.c - lines[i.row].low})
  for (const [key, i] of items) {
    const p = spot(i), b = boxes.get(key), x = lr ? p.m : p.c - i.up, y = lr ? p.c - i.up : p.m, k = deep.get(key)
    out.nodes.push({id: key, x, y, w: b.w, h: b.h, bed: !!b.inner, first: k === 0, last: k === layers.length - 1})
    for (const q of b.inner || []) {
      out.lanes.push({run: q.r, node: key, x: x + q.x, y: y + q.y - 24, w: b.w - 2 * GAP.side})
      for (const m of q.g.nodes) out.nodes.push({...m, x: x + q.x + m.x, y: y + q.y + m.y, deep: (m.deep || 0) + 1})
      for (const m of q.g.lanes) out.lanes.push({...m, x: x + q.x + m.x, y: y + q.y + m.y})
      for (const m of q.g.wires) out.wires.push({...m, via: m.via.map(v => shift(v, lr ? x + q.x : y + q.y, lr ? y + q.y : x + q.x))})
    }
  }
  const turns = new Map(), layerOf = i => layers.findIndex(l => l.includes(i))
  for (const e of edges) {
    const via = []
    let last = items.get(e.src)
    for (const i of [...ways.get(e.id), items.get(e.dst)]) {
      if (e.kind !== 'again' && i.row > last.row) {  // to the next row: out at the right, back under this row, in at the left
        const n = turns.get(last.row) || 0, up = lines[last.row]
        turns.set(last.row, n + 1)
        via.push([1, up.right + 13 + n % 3 * 4, up.top + up.high - up.low + 14 + n * 6, -13 - n % 3 * 4])
      }
      if (i.way) { const p = spot(i); via.push([0, p.m - 6, p.c, p.m + thick[layerOf(i)] + 6]) }
      last = i
    }
    out.wires.push({id: e.id, via})
  }
  const mean = l => { const main = l.filter(i => i.main), of = main.length ? main : l; return of.reduce((s, i) => s + spot(i).c, 0) / of.length }
  out.rows = rows.length; out.enter = mean(layers[0]); out.leave = mean(layers.at(-1))
  out.w = lr ? widest : Math.max(...lines.map(l => l.high - l.low)); out.h = lr ? top - GAP.row : widest
  return out
}
const shift = (v, m, c) => [v[0], v[1] + m, v[2] + c, v[3] + m]

function layRun(room, lr) {  // the whole graph: its chapters in rows, frames round them, wires between them
  const out = {w: 0, h: 0, nodes: [], wires: [], lanes: [], frames: []}, rows = [], where = new Map()
  const side = lr ? GAP.side : 14, head = lr ? GAP.head : 38, foot = lr ? GAP.foot : 18
  for (const p of chapters([...view.nodes.values()].filter(n => n.run === 'r1' && shown(n)))) {
    const framed = p.nodes.length > 1 && !!p.name, g = layPart(p.nodes, room - 2 * side, lr)
    Object.assign(p, {g, framed, dx: framed ? side : 0, dy: framed ? head : 0, w: g.w + (framed ? 2 * side : 0), h: g.h + (framed ? head + foot : 0)})
    p.along = lr ? p.w : p.h; p.off = lr ? p.dy : p.dx
    let row = rows.at(-1)
    if (!row || lr && (row.end + GAP.next + p.along > room || p.g.rows > 1 || row.tall)) rows.push(row = {parts: [], end: -GAP.next, tall: false, lanes: 0})
    p.m = row.end + GAP.next; row.end = p.m + p.along; row.tall ||= p.g.rows > 1; p.row = rows.length - 1; p.nth = row.parts.length; row.parts.push(p)
    for (const n of g.nodes) if (!n.deep) where.set(n.id, {p, n})
  }
  const between = []
  for (const e of view.edges.values()) {
    const a = where.get(e.src), b = where.get(e.dst)
    if (!a || !b || a.p === b.p) continue
    const straight = a.p.row === b.p.row && b.p.nth === a.p.nth + 1 && a.n.last && b.n.first
    between.push({e, a, b, lane: straight ? -1 : rows[a.p.row].lanes++})
  }
  let top = 0
  for (const row of rows) {
    let low = 0, high = 0
    row.parts.forEach((p, i) => {
      const q = row.parts[i - 1]
      p.c = q ? q.c + q.off + q.g.leave - p.off - p.g.enter : 0
      low = Math.min(low, p.c); high = Math.max(high, p.c + (lr ? p.h : p.w))
    })
    for (const p of row.parts) p.c += top - low
    row.bottom = top + high - low; top = row.bottom + GAP.row + row.lanes * GAP.lane
    out.w = Math.max(out.w, lr ? row.end : row.bottom); out.h = Math.max(out.h, lr ? row.bottom : row.end)
  }
  for (const {parts} of rows) for (const p of parts) {
    const x = (lr ? p.m : p.c) + p.dx, y = (lr ? p.c : p.m) + p.dy
    for (const n of p.g.nodes) { Object.assign(n, {x: n.x + x, y: n.y + y}); out.nodes.push(n) }
    for (const l of p.g.lanes) out.lanes.push({...l, x: l.x + x, y: l.y + y})
    for (const w of p.g.wires) out.wires.push({id: w.id, via: w.via.map(v => shift(v, lr ? x : y, lr ? y : x))})
    if (p.framed) out.frames.push({key: p.key, name: p.name, x: x - p.dx, y: y - p.dy, w: p.w, h: p.h, on: p.nodes.some(n => n.status === 'running')})
  }
  for (const {e, a, b, lane} of between) {
    const from = lr ? a.n.x + a.n.w : a.n.y + a.n.h, to = lr ? b.n.x : b.n.y, by = 13 + lane % 3 * 4
    out.wires.push({id: e.id, via: lane < 0 ? [] : [[1, from + by, rows[a.p.row].bottom + 14 + lane * GAP.lane, to - by]]})
  }
  return out
}

let plan = {nodes: [], wires: [], lanes: [], frames: [], w: 0, h: 0}, room = 0, paced = false
function free() {  // the part of the stage that nothing lies on
  const lr = across(), W = stage.clientWidth, H = stage.clientHeight, blank = $('app').classList.contains('blank')
  const right = lr && !blank && !$('app').classList.contains('alone') ? $('side').offsetWidth + 16 : 0, left = lr && mode === 'files' ? $('files').offsetWidth : 0
  const top = lr ? 84 : 64, foot = lr ? 34 : 96
  return {x: left + (lr ? 28 : 14), y: top, w: Math.max(200, W - left - right - (lr ? 56 : 28)), h: Math.max(120, H - top - foot)}
}
const fits = g => { const f = free(); return Math.min(1, f.w / g.w, f.h / g.h) }
function layAll(lr) {  // rows as long as shows the whole graph largest; another length only when it shows it much larger
  if (!lr) return layRun(Infinity, false)
  const W = free().w, sizes = [1, 1.2, 1.45, 1.8, 2.3, 3].map(k => W * k)
  if (!sizes.includes(room)) room = 0
  let best = layRun(room || sizes[0], true)
  if (view.read < patches.length && paced && room) return best  // played again: rows stay as the whole graph has them
  room ||= sizes[0]
  for (const size of sizes) if (size !== room) { const g = layRun(size, true); if (fits(g) > fits(best) * 1.1) { best = g; room = size } }
  paced = view.read === patches.length
  return best
}
function arrange(still) {
  const wide = across(), far = world.classList.contains('far')
  $('ops').style.setProperty('--wide', wide ? '214px' : '178px')
  for (const n of view.nodes.values()) if (shown(n)) { const had = cards.has(n.id), c = card(n); if (!had) c.fresh = !still }
  for (const [id, c] of cards) { const n = view.nodes.get(id); if (!n || !shown(n)) { c.el.remove(); cards.delete(id) } }
  const blank = [...cards.values()].filter(c => !c.h || c.wide !== wide)
  if (blank.length) {
    world.classList.remove('far')
    for (const c of blank) c.el.style.height = c.el.style.display = ''  // one in a folded step has no size
    for (const c of blank) { c.w = c.el.offsetWidth; c.h = c.el.offsetHeight; c.wide = wide }
    world.classList.toggle('far', far)
  }
  plan = layAll(wide)
  const kept = new Set(), beddings = new Set(), signsOf = new Set(), lines = new Set()
  for (const p of plan.nodes) {
    const c = cards.get(p.id)
    kept.add(p.id)
    if (c.x == null || still) { const from = !still && comesFrom(p.id); c.x = from ? from.x + (p.x - from.x) * .55 : p.x; c.y = from ? from.y + (p.y - from.y) * .55 : p.y }
    Object.assign(c, {tx: p.x, ty: p.y, bw: p.w})
    c.el.style.display = ''; c.el.style.zIndex = 10 + (p.deep || 0); c.el.style.height = c.h + 'px'
    if (p.bed) bed(p.id, '', p.x - 10, p.y - 10, p.w + 20, p.h + 12, p.deep || 1, view.nodes.get(p.id).status === 'running', still, beddings)
  }
  for (const f of plan.frames) bed('chapter:' + f.key, f.name, f.x, f.y, f.w, f.h, 0, f.on, still, beddings)
  for (const [id, c] of cards) if (!kept.has(id)) { c.el.style.display = 'none'; c.x = null }  // inside a folded step
  for (const [id, b] of beds) if (!beddings.has(id)) { b.el.remove(); beds.delete(id) }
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
  const alight = cameBy()
  for (const p of plan.wires) {
    const e = view.edges.get(p.id)
    let w = wires.get(p.id)
    if (!w) { w = {line: svg('path'), now: []}; wires.set(p.id, w); $('lines').append(w.line); if (!still) w.line.classList.add('new') }
    lines.add(p.id)
    const same = !still && w.now.length === p.via.length && w.now.every((v, i) => v[0] === p.via[i][0])
    w.to = p.via; if (!same) w.now = p.via.map(v => [...v])
    dress(w, e, alight.has(p.id))
  }
  for (const [id, w] of wires) if (!lines.has(id)) { w.line.remove(); w.dot?.remove(); w.label?.remove(); wires.delete(id) }
  folders()
  wake()
}
function bed(id, name, x, y, w, h, deep, on, still, kept) {  // the frame of a chapter, or of a step with sub-agents
  let b = beds.get(id)
  if (!b) { b = {el: el('div', 'bed', el('b'))}; beds.set(id, b); $('beds').append(b.el) }
  if (b.x == null || still) Object.assign(b, {x, y, w, h})
  Object.assign(b, {tx: x, ty: y, tw: w, th: h}); kept.add(id)
  b.el.className = `bed${on ? ' running' : ''}${name ? '' : ' step'}`; b.el.style.zIndex = deep; b.el.firstChild.textContent = name
}
function comesFrom(id) {
  for (const e of view.edges.values()) if (e.dst === id && e.kind !== 'again') { const c = cards.get(e.src); if (c?.x != null) return c }
  const n = view.nodes.get(id), up = view.runs.get(n.run)?.in
  return up && cards.get(up)?.x != null ? cards.get(up) : null
}
// what runs, without what only waits for what is inside it: a step for its sub-agents, one of the list for its work
const innermost = on => on.filter(n => !on.some(m => m !== n && (view.runs.get(m.run)?.in === n.id || m.step === n.id)))
function cameBy() {  // the wires the work has just come by: into what runs now, from the last of what it comes after
  const out = new Set(), list = [...view.edges.values()], pairs = new Set(list.map(e => e.src + '>' + e.dst))
  const on = [...view.nodes.values()].filter(n => n.status === 'running'), came = n => n && (['done', 'failed'].includes(n.status) || n.code === 'step')
  for (const n of on) if (n.code !== 'step' || !on.some(m => m.step === n.id)) {
    const into = list.filter(e => e.dst === n.id && came(view.nodes.get(e.src)))
    for (const e of into) if (!into.some(f => f !== e && pairs.has(e.src + '>' + f.src))) out.add(e.id)
  }
  return out
}
function dress(w, e, alight) {  // how a wire looks by what is at its ends
  const a = view.nodes.get(e.src), b = view.nodes.get(e.dst)
  if (!a || !b) return
  if (alight != null) w.on = alight
  const ghost = a.gone || b.gone || b.status === 'skipped', next = b.status === 'waiting' || a.status === 'waiting'
  const cls = `${['data', 'flow'].includes(e.kind) ? '' : e.kind} ${ghost ? 'ghost' : w.on ? 'on' : next ? 'next' : ''} ${picked && (e.src === picked || e.dst === picked) ? 'lit' : ''}`
  if (w.cls !== cls) { w.cls = cls; w.line.setAttribute('class', cls); e.kind === 'again' ? w.line.setAttribute('marker-end', 'url(#tip)') : w.line.removeAttribute('marker-end') }
  if (!w.on && w.dot) { w.dot.remove(); w.dot = null }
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
  const step = (o, keys) => { for (const [at, to] of keys) if (o[at] !== o[to]) { o[at] = glide(o[at], o[to], k); moving = true } }
  for (const c of cards.values()) {
    if (c.x == null || c.tx == null) continue
    step(c, [['x', 'tx'], ['y', 'ty']])
    c.el.style.transform = `translate(${c.x.toFixed(1)}px, ${c.y.toFixed(1)}px)`
  }
  for (const b of beds.values()) {
    step(b, [['x', 'tx'], ['y', 'ty'], ['w', 'tw'], ['h', 'th']])
    b.el.style.transform = `translate(${b.x.toFixed(1)}px, ${b.y.toFixed(1)}px)`; b.el.style.width = b.w + 'px'; b.el.style.height = b.h + 'px'
  }
  for (const l of lanes.values()) { step(l, [['x', 'tx'], ['y', 'ty']]); l.el.style.transform = `translate(${l.x.toFixed(1)}px, ${l.y.toFixed(1)}px)` }
  const lr = across()
  for (const [id, w] of wires) {
    w.now.forEach((v, i) => { for (let j = 1; j < v.length; j++) { const to = glide(v[j], w.to[i][j], k); if (to !== v[j]) { v[j] = to; moving = true } } })
    const e = view.edges.get(id), a = e && cards.get(e.src), b = e && cards.get(e.dst)
    if (!a || !b || a.x == null || b.x == null) { w.line.removeAttribute('d'); continue }
    const from = !lr && beds.get(e.src) || a  // from top to bottom a step's own graph stands under it: the way goes on below that graph
    const d = route(from, b, w.now, lr, e.kind === 'again')
    if (w.d === d) continue
    w.d = d; w.line.setAttribute('d', d); w.dot?.firstChild.setAttribute('path', d)
    if (w.label) {
      const v = w.now.find(v => v[0]), at = v ? [(v[1] + v[3]) / 2, v[2]] : lr ? [(a.x + a.w + b.x) / 2, (a.y + a.h / 2 + b.y + b.h / 2) / 2] : [(from.y + from.h + b.y) / 2, (from.x + from.w / 2 + b.x + b.w / 2) / 2]
      w.label.setAttribute('x', lr ? at[0] : at[1]); w.label.setAttribute('y', (lr ? at[1] : at[0]) + 4)
    }
  }
  for (const w of wires.values()) if (w.on && w.d && !w.dot && !CALM) {  // made with its way: a light that began without one stands still for good
    w.dot = svg('circle', {r: 4, class: 'dot'}, svg('animateMotion', {dur: '1.3s', repeatCount: 'indefinite', path: w.d})); $('flows').append(w.dot)
  }
  return moving
}
function bent(points, r, P) {  // a way with round corners
  let d = ''
  for (let i = 1; i < points.length - 1; i++) {
    const [p, q, s] = [points[i - 1], points[i], points[i + 1]], a = Math.hypot(q[0] - p[0], q[1] - p[1]), b = Math.hypot(s[0] - q[0], s[1] - q[1])
    const k = Math.min(r, a / 2, b / 2), to = (o, far) => far ? [q[0] + (o[0] - q[0]) * k / far, q[1] + (o[1] - q[1]) * k / far] : q
    d += `L${P(...to(p, a))}Q${P(...q)} ${P(...to(s, b))}`
  }
  return d + 'L' + P(...points.at(-1))
}
function route(a, b, via, lr, back) {
  const P = lr ? (m, c) => `${m.toFixed(1)} ${c.toFixed(1)}` : (m, c) => `${c.toFixed(1)} ${m.toFixed(1)}`
  const start = lr ? [a.x + a.w, a.y + a.h / 2] : [a.y + a.h, a.x + a.w / 2], end = lr ? [b.x, b.y + b.h / 2] : [b.y, b.x + b.w / 2]
  if (back) {  // a step tried again: under the cards, back to where it begins
    const low = Math.max(lr ? a.y + a.h : a.x + a.w, lr ? b.y + b.h : b.x + b.w) + 16
    return 'M' + P(...start) + bent([start, [start[0] + 13, start[1]], [start[0] + 13, low], [end[0] - 13, low], [end[0] - 13, end[1]], [end[0] - 5, end[1]]], 14, P)
  }
  let [m, c] = start, d = 'M' + P(m, c), turn = null
  if (lr && a.bw > a.w) { m = a.x + a.bw + 10; d += 'L' + P(m, c) }  // a step with sub-agents: from the edge of its frame
  const on = (m2, c2) => {
    if (turn) { const [, right, under, left] = turn; d += bent([[m, c], [Math.max(right, m), c], [Math.max(right, m), under], [left, under], [left, c2], [m2, c2]], 14, P); turn = null }
    else if (Math.abs(c2 - c) < .6) d += 'L' + P(m2, c2)
    else { const h = Math.max(14, (m2 - m) / 2); d += `C${P(m + h, c)} ${P(m2 - h, c2)} ${P(m2, c2)}` }
    m = m2; c = c2
  }
  for (const v of via) if (v[0]) turn = v; else { on(v[1], v[2]); d += 'L' + P(v[3], v[2]); m = v[3] }
  on(...end)
  return d
}

// == the camera =======================================================================================================
const cam = {x: 0, y: 0, z: 1, tx: 0, ty: 0, tz: 1, mode: 'follow'}
function aim() {
  if (cam.mode === 'free' || !plan.nodes.length) return
  const f = free(), lr = across(), fit = Math.min(f.w / plan.w, f.h / plan.h)
  const whole = z => { cam.tz = z; cam.tx = f.x + (f.w - plan.w * z) / 2; cam.ty = f.y + Math.max(0, (f.h - plan.h * z) / 2) }
  if (cam.mode === 'all' && (lr || fit >= .4) || fit >= .8) return whole(Math.min(fit, 1))
  const hot = new Set(innermost(plan.nodes.map(p => view.nodes.get(p.id)).filter(n => n.status === 'running' || n.status === 'asking')).map(n => n.id))
  const at = hot.size ? plan.nodes.filter(p => hot.has(p.id)) : plan.nodes.slice(-1)
  const box = {x: Math.min(...at.map(p => p.x)), y: Math.min(...at.map(p => p.y)), r: Math.max(...at.map(p => p.x + Math.min(p.w, 260))), b: Math.max(...at.map(p => p.y + Math.min(p.h, 160)))}
  // on a phone the whole of a long graph is a thread: it is shown as wide as the screen, at its last steps
  const z = !lr ? cam.mode === 'all' ? .4 : Math.max(.62, Math.min(1, f.w / plan.w)) : Math.max(.7, Math.min(.95, f.w / plan.w, f.h / (box.b - box.y + 120)))
  cam.tz = z
  const inside = (from, size, whole, middle) => whole * z <= size ? from + (size - whole * z) / 2 : Math.min(from, Math.max(from + size - whole * z, from + size / 2 - middle * z))
  cam.tx = inside(f.x, f.w, plan.w, (box.x + box.r) / 2); cam.ty = inside(f.y, f.h, plan.h, (box.y + box.b) / 2)
}
function look(dt) {
  const k = CALM || cam.jump ? 1 : 1 - Math.exp(-dt / (cam.mode === 'free' ? 70 : 200))
  cam.jump = false
  const was = [cam.x, cam.y, cam.z]
  cam.x += (cam.tx - cam.x) * k; cam.y += (cam.ty - cam.y) * k; cam.z += (cam.tz - cam.z) * k
  if (Math.abs(cam.tx - cam.x) + Math.abs(cam.ty - cam.y) < .4 && Math.abs(cam.tz - cam.z) < .0008) Object.assign(cam, {x: cam.tx, y: cam.ty, z: cam.tz})
  world.style.transform = `translate(${cam.x}px, ${cam.y}px) scale(${cam.z})`
  world.classList.toggle('far', cam.z < .5)
  return was[0] !== cam.x || was[1] !== cam.y || was[2] !== cam.z
}
function zoom(by, x, y) {
  if (mode === 'files') return chart.zoom(by, x, y)
  const f = free(); x ??= f.x + f.w / 2; y ??= f.y + f.h / 2
  const z = Math.min(1.6, Math.max(.15, cam.tz * by))
  cam.tx = x - (x - cam.tx) * z / cam.tz; cam.ty = y - (y - cam.ty) * z / cam.tz; cam.tz = z; camera('free')
}
let before = null  // where the camera was before "fit", which pressed again gives it back
function camera(to) {
  cam.mode = to
  $('follow').hidden = !(to !== 'follow' && (now.playing || now.live && running()))
  aim(); wake()
}
function whole() {
  if (mode === 'files') return chart.whole()
  if (cam.mode === 'all' && before) { Object.assign(cam, before); before = null; return camera('free') }
  before = cam.mode === 'free' ? {tx: cam.tx, ty: cam.ty, tz: cam.tz} : null; camera('all')
}
function show(id) {  // bring one operation into the free part of the stage
  const p = plan.nodes.find(q => q.id === id), c = cards.get(id)
  if (!p) return
  const f = free(), z = Math.max(cam.tz, .8), inside = (at, size, from, room) => Math.min(from + room - 24 - size, Math.max(from + 24, at))
  cam.tx = inside(cam.tx + p.x * cam.tz, c.w * z, f.x, f.w) - p.x * z; cam.ty = inside(cam.ty + p.y * cam.tz, c.h * z, f.y, f.h) - p.y * z; cam.tz = z; camera('free')
}

// == the loop: time goes, patches are taken, the graph is laid out and drawn ===========================================
let awake = false, last = 0, stale = false
function wake() { if (!awake) { awake = true; last = performance.now(); later(frame) } }
function frame(at) {
  const dt = Math.min(80, Math.max(1, at - last)); last = at
  if (now.playing) { goOn(dt); if (now.t >= full.t) { now.playing = false; now.t = full.t; if (!running()) camera('all'); controls() } }
  if (now.live) now.t = running() ? full.t + (performance.now() - now.came) : full.t
  if (stale || view.read < patches.length && patches[view.read].t <= now.t) fold()
  if (mode === 'ops') aim()
  const moving = mode === 'files' ? chart.step(dt) : place(dt), looking = mode === 'ops' && look(dt)
  head()
  if (now.playing || moving || looking) later(frame); else awake = false
}
const running = () => full.root()?.status === 'running'
function fold(still) {
  const before = view.changes.length
  if (stale || view.read && patches[view.read - 1].t > now.t) { view = new Scene(); still = true; stale = false; chart.forget() }
  const touched = []
  while (view.read < patches.length && patches[view.read].t <= now.t) { const p = patches[view.read]; view.take(p); if (p.file) { touched.push(p.file.id); if (p.file.added || p.file.removed || p.file.wrote) listSoon() } }
  const fresh = still ? [] : view.changes.slice(before)
  for (const c of cards.values()) if (c.added && now.t - c.added > 3000 || still) c.added = 0
  for (const change of fresh) for (const id of change.add) { const n = view.nodes.get(id); if (n) { const had = cards.get(id); if (!had) card(n); cards.get(id).added = now.t; cards.get(id).sign = '' } }
  arrange(still)
  if (fresh.length) banner(fresh.at(-1))
  if (still) $('banner').hidden = true
  if (!still && touched.length) chart.touch(touched)
  if (mode === 'files' && (still || touched.length)) { chart.grow(); tree() }
  waits(); story(); if (picked) one(); top()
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
const hotNow = () => innermost([...view.nodes.values()].filter(n => ['running', 'asking'].includes(n.status)))
function top() {
  const root = view.root(), nodes = [...view.nodes.values()]
  $('task').textContent = root ? cut(root.task, 160) : t('untitled')
  document.title = root ? cut(root.task, 60) : t('untitled')
  const state = $('state'), status = root ? root.status : ''
  state.hidden = !root; state.className = 'chip ' + status
  state.replaceChildren(el('i'), el('span', 'wide', t(known(status) ? status : 'failed') + ' ·'), el('span', '', clock(root?.t1 ?? now.t)))
  const calls = nodes.reduce((s, n) => s + (n.calls || 0), 0), tokens = nodes.reduce((s, n) => s + (n.tin || 0) + (n.tout || 0), 0)
  const listed = nodes.filter(n => n.code === 'step' && !n.gone && n.why !== 'later').length  // where there is a list, its steps are the steps
  const facts = [[listed, 'step'], [nodes.filter(n => n.op && !n.gone).length, listed ? 'action' : 'step'], [view.runs.size - 1, 'agent'], [calls, 'call'], [tokens, 'token'], [view.files.size, 'file'], [view.changes.filter(c => c.kind !== 'resumed').length, 'rebuild']]
  $('facts').textContent = facts.filter(([n]) => n > 0).map(([n, what]) => many(n, what)).join(' · ')
  const hot = hotNow(), doing = $('doing')
  doing.hidden = !hot.length || !!picked
  const at = nodes.find(n => n.code === 'step' && n.status === 'running' && n.run === 'r1' && !hot.includes(n))
  const text = [...(at ? [placeOf(at)] : []), ...hot.slice(0, 3).map(n => cut(told(n).name, 60))].join(' · ')
  if (doing.textContent !== text) doing.textContent = text
}
let bannerTimer = 0
function banner(c) {
  const box = $('banner'), added = c.add.length, less = c.drop.length
  box.replaceChildren(el('b', '', t('x_' + c.kind), added ? el('em', 'plus', '+' + added) : '', less ? el('em', 'less', '−' + less) : ''), whyOf(c, 170) ? el('p', '', whyOf(c, 170)) : '')
  box.hidden = true; void box.offsetWidth; box.hidden = false
  clearTimeout(bannerTimer); bannerTimer = setTimeout(() => { box.hidden = true }, 5200)
}

const whyOf = (c, n) => c.stood >= 1000 ? `${t('stood')} ${span(c.stood)}` : tr(n ? cut(c.why, n) : c.why)
const lineOf = c => ({t: c.t, icon: 'repair', hue: 'warn', title: t('x_' + c.kind), text: whyOf(c), node: c.add[0] || c.at, plus: c.add.length, less: c.drop.length})
function moments() {  // what a person would tell of how the work went
  const out = [], root = [...full.nodes.values()].filter(n => n.run === 'r1')
  for (const n of root) {
    const say = told(n), item = {t: n.t1 ?? n.t0, icon: iconOf(n), hue: hueOf(n), title: say.name, node: n.id}
    if (n.t0 == null) continue
    if (n.kind === 'task') out.push({...item, title: t('task'), text: n.name, t: 0})
    else if (n.code === 'plan' && n.status !== 'running') out.push({...item, text: n.steps ? many(n.steps, 'step') : n.error})
    else if (n.code === 'step') { if (n.t1 != null && !n.gone) out.push({...item, text: [say.kind, n.status !== 'done' && (say.more || stateOf(n))].filter(Boolean).join(' · '), hue: n.status === 'done' ? 'good' : 'bad'}) }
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
let told_ = '', opened = false
function story() {
  const box = $('story'), end = [...view.nodes.values()].findLast(n => n.kind === 'answer' && !n.gone), list = moments(), root = full.root()
  const sign = JSON.stringify([RU, list, end, connected, now.live])
  if (sign !== told_) {
    told_ = sign
    const ol = el('ol')
    for (const m of list) {
      const li = el('li', '', icon(m.icon), el('div', '', el('b', '', m.title, m.plus ? el('em', 'plus', ` +${m.plus}`) : '', m.less ? el('em', 'less', ` −${m.less}`) : ''), m.text ? el('p', '', cut(m.text, 260)) : ''), el('time', '', clock(m.t)))
      li.style.setProperty('--hue', `var(--${m.hue})`); li.dataset.t = m.t; li.tabIndex = 0
      li.onclick = () => { if (!running() || !now.live) go(m.t + 1); if (m.node) { see('ops'); show(m.node) } }
      li.onkeydown = e => { if (e.key === 'Enter') li.onclick() }
      ol.append(li)
    }
    const fold = el('details', 'steps', el('summary', '', `${t('story')} · ${list.length}`, icon('down')), ol)
    fold.open = opened; fold.ontoggle = () => { opened = fold.open }
    box.replaceChildren(root ? el('p', 'said', cut(root.task, 700)) : '', list.length > 1 ? fold : '', end ? answer(end) : '')
  }
  for (const li of box.querySelectorAll('li')) li.classList.toggle('later', +li.dataset.t > now.t + 1)
}
function answer(n) {
  const ok = n.end === 'ok', box = el('section', 'answer' + (ok ? '' : ' bad'))
  if (!ok) box.append(el('h2', '', t(known(n.end) ? n.end : 'failed')))
  box.append(el('div', 'text', markdown(n.out || n.error || '')))
  if (n.doubt) box.append(el('p', 'why', t('doubt')))
  for (const f of (n.files || []).slice(0, 12)) box.append(fileLink(f.path))
  if (connected && now.live) {
    const foot = el('footer'), run = full.root().run
    const act = (text, does) => { const b = el('button', 'btn', text); b.onclick = async () => { b.disabled = true; try { const r = await does(); b.textContent = r?.said || t('thanks') } catch (e) { box.append(el('p', 'why', e.message)); b.disabled = false } }; foot.append(b) }
    act('👍 ' + t('good'), () => server.call(`/runs/${run}/feedback`, {rating: '+'})); act('👎 ' + t('bad'), () => server.call(`/runs/${run}/feedback`, {rating: '-'}))
    act('🔀 ' + t('ways'), async () => { const r = await server.call(`/runs/${run}/ways`, {wait: false}); if (r.run_id) server.watch(r.run_id) })
    box.append(foot)
  }
  return box
}
function fileLink(id, how) {  // a file or a page, as a row that opens it
  const b = el('button', 'row', icon(/^https?:/.test(id) ? 'globe' : 'file'), el('span', '', id.replace(/^https?:\/\/(www\.)?/, '')), how ? el('em', '', t('f_' + how)) : '')
  b.onclick = () => { see('files'); paper(id) }
  return b
}

let oneSign = ''
function one() {  // everything about one operation
  const n = view.nodes.get(picked), box = $('one')
  if (!n) { pick(''); return }
  const from = [...view.edges.values()].filter(e => e.dst === n.id && e.kind !== 'again').map(e => view.nodes.get(e.src)).filter(m => m && m.kind !== 'task')
  const sign = JSON.stringify([RU, n, picked, n.touched?.size, from.map(m => m.name), connected && now.live]), say = told(n)
  if (sign === oneSign) return
  oneSign = sign
  const open = new Set([...box.querySelectorAll('details[open]')].map(d => d.dataset.n))
  const back = el('button', 'back', icon('left'), t('back')); back.onclick = () => pick('')
  const who = el('p', 'who', icon(iconOf(n)), [...new Set([say.kind, n.gone ? t('gone') : stateOf(n)])].join(' · ')); who.style.setProperty('--hue', `var(--${hueOf(n)})`)
  const dl = el('dl'), fact = (key, v) => { if (v != null && v !== '' && v !== 0) dl.append(el('dt', '', t(key)), el('dd', '', String(v))) }
  if (n.kind !== 'task') fact('took', n.t1 != null && n.t0 != null && n.t1 - n.t0 >= 50 ? `${span(n.t1 - n.t0)} · ${clock(n.t0)}` : n.t0 != null ? clock(n.t0) : '')
  fact('model', n.model); fact('calls', n.calls ? num(n.calls) : ''); fact('tokens', n.tin || n.tout ? `${num(n.tin)} → ${num(n.tout)}` : ''); fact('tries', n.tries > 1 ? n.tries : ''); fact('rounds', n.rounds > 1 ? n.rounds : '')
  fact('score', n.score != null ? num(n.score) : ''); fact('how', n.strategy && n.strategy !== 'cot' ? n.strategy : ''); fact('if', n.when); fact('until', n.until); fact('each', n.each)
  const parts = [back, el('h2', '', say.name), who]
  const add = (key, ...inside) => { if (inside.some(x => x)) parts.push(el('h3', '', t(key)), ...inside) }
  if (n.ask) parts.push(asker(n))
  if (n.error) parts.push(el('p', 'why', tr(n.error)))
  if (n.why) parts.push(el('p', 'why calm', tr(n.why)))
  if (n.note) parts.push(el('p', 'why calm', n.note))
  if (n.issues?.length) add('issues', el('ul', '', ...n.issues.map(i => el('li', '', i))))
  add('takes', ...from.slice(0, 8).map(m => { const b = el('button', 'row', icon(iconOf(m)), el('span', '', told(m).name)); b.onclick = () => { pick(m.id); show(m.id) }; return b }))
  add('todo', n.kind === 'task' || n.code || n.ask || !n.what ? '' : el('div', 'block', n.what))
  add('result', n.out ? el('div', 'text', markdown(n.out)) : '')
  add('files', ...[...(n.touched || [])].slice(0, 20).map(([id, how]) => fileLink(id, how)))
  if (n.thoughts?.length) { parts.push(el('h3', '', `${t('thoughts')} · ${many(n.thoughts.reduce((s, x) => s + x.length, 0), 'thought')}`)); for (const s of n.thoughts.slice(-4)) parts.push(mind(s, 360, Math.max(96, 46 * Math.max(...widths(s))), true)) }
  if (dl.children.length) parts.push(el('h3', '', t('numbers')), dl)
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
  $('one').hidden = !id; $('story').hidden = !!id; oneSign = ''; if (id) $('doing').hidden = true
  if (id) { one(); $('body').scrollTop = 0; $('side').classList.add('up') } else if (was) $('side').classList.remove('up')
  for (const b of $('bars').children) b.classList.toggle('picked', b.dataset.id === id && !!id)
}
let asked = ''
function waits() {  // a step that waits for the person opens its question by itself, and closes it when it is answered
  const n = now.live && [...view.nodes.values()].find(n => n.status === 'asking' && n.ask)
  if (n && asked !== n.id + n.ask.approval) { asked = n.id + n.ask.approval; if (mode !== 'ops') see('ops'); pick(n.id); camera('follow') }
  else if (!n && asked) { if (asked.startsWith(picked) && picked) pick(''); asked = '' }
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

/*files*/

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
    $('app').classList.remove('blank'); $('empty').hidden = true; $('side').append($('say'))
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
    controls(); story(); listSoon()
  }
  async list() { return ((await this.call('/runs?limit=60')).runs || []).filter(r => ['agent', 'run', 'skill', 'process', 'think', 'ask', 'records'].includes(r.kind)).slice(0, 30) }
}
function notice(text) { $('banner').replaceChildren(el('b', '', cut(text, 200))); $('banner').hidden = false; clearTimeout(bannerTimer); bannerTimer = setTimeout(() => { $('banner').hidden = true }, 5200) }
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
  $('words').placeholder = t(busy ? 'add' : 'new'); $('words').setAttribute('aria-label', t(busy ? 'add' : 'new')); $('stop').hidden = !busy
  for (const [id, name] of [['send', 'send'], ['stop', 'stop']]) { $(id).replaceChildren(icon(name)); $(id).title = t(name); $(id).setAttribute('aria-label', t(name)) }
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
  server.reading?.abort(); server.run = ''; see('ops'); reset(); now.live = true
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
  stage.addEventListener('pointerdown', e => { if (e.target === map || e.target.closest('button,input,form')) return; at.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; pinch = 0 })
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
  stage.addEventListener('dblclick', e => { if (mode === 'ops' && !e.target.closest('.op,button,form')) camera('all') })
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
  $('all').onclick = whole; $('follow').onclick = () => camera('follow')
  $('ghosts').onclick = () => { ghosts = !ghosts; $('ghosts').setAttribute('aria-pressed', ghosts); arrange() }
  $('more').onclick = () => zoom(1.2); $('less').onclick = () => zoom(1 / 1.2)
  $('see-ops').onclick = () => see('ops'); $('see-files').onclick = () => { if (mode === 'files') $('app').classList.toggle('mapped'); else { $('app').classList.add('mapped'); see('files') } }
  $('find').oninput = () => { finding = $('find').value.trim().toLowerCase(); tree() }
  $('fold').onclick = () => { if (across()) $('side').classList.toggle('shutdown'); else $('side').classList.remove('up'); $('fold').replaceChildren(icon($('side').classList.contains('shutdown') ? 'up' : 'down')); wake() }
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
    const keys = {' ': play, ArrowRight: () => jump(1), ArrowLeft: () => jump(-1), f: whole, Escape: () => { shownFile ? paper('') : pick(''); $('runs').hidden = true }, '+': () => zoom(1.2), '=': () => zoom(1.2), '-': () => zoom(1 / 1.2)}
    if (keys[e.key] && !(e.key === ' ' && e.target.closest?.('button'))) { e.preventDefault(); keys[e.key]() }
  })
  new ResizeObserver(() => { lined = ''; cam.jump = true; arrange(true); if (mode === 'files') chart.whole() }).observe(stage)
}
function hint(e) {
  const box = $('hint'), mark = e.target.closest('#marks button'), n = full.nodes.get(e.target.dataset?.id)
  box.hidden = !(mark || n)
  if (mark) { const c = full.changes[+mark.dataset.n]; box.textContent = [t('x_' + c.kind), whyOf(c, 140)].filter(Boolean).join(': ') }
  else if (n) box.textContent = `${cut(told(n).name, 90)} · ${span((n.t1 ?? now.t) - n.t0)}`
  if (!box.hidden) { const w = box.offsetWidth; box.style.left = Math.min(innerWidth - w - 8, Math.max(8, e.clientX - w / 2)) + 'px'; box.style.top = $('time').getBoundingClientRect().top - box.offsetHeight - 6 + 'px' }
}
function speak(ru) {
  RU = ru; document.documentElement.lang = ru ? 'ru' : 'en'
  for (const [id, key, name] of [['all', 'all', 'fit'], ['follow', 'follow', 'aim'], ['ghosts', 'ghosts', 'ghost'], ['save', 'save', 'save'], ['sheet', 'story', 'list'], ['fold', 'collapse', 'down'], ['more', '', 'plus'], ['less', '', 'minus']]) {
    $(id).replaceChildren(icon(name)); if (key) { $(id).title = t(key); $(id).setAttribute('aria-label', t(key)) }
  }
  $('lang').textContent = ru ? 'EN' : 'RU'
  for (const [id, key, name] of [['see-ops', 'ops', 'agent'], ['see-files', 'files', 'file']]) { $(id).replaceChildren(icon(name), el('span', '', t(key))); $(id).setAttribute('aria-label', t(key)) }
  $('files').querySelector('h2').textContent = t('files'); $('find').placeholder = t('find'); $('find').setAttribute('aria-label', t('find')); $('tree').setAttribute('aria-label', t('files'))
  $('door').querySelector('b').textContent = t('door'); $('door').querySelector('p').textContent = t('door2'); $('door').querySelector('button').textContent = t('enter')
  told_ = ''; oneSign = ''; lined = ''
  if (mode === 'files') tree()
  if (view.nodes.size) { arrange(true); top(); story(); if (picked) one() } else top()
  controls()
}

// == the beginning ====================================================================================================
async function open() {
  $('plain').remove(); $('app').hidden = false
  $('pick').append(icon('down'))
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
globalThis.neuroniumGraph = {go, play, pick, camera, toEnd, see, paper, chart, get state() { return {t: now.t, end: full.t, playing: now.playing, live: now.live, nodes: view.nodes.size, plan, cam, view} }}  // for tests and the console
open()
}
