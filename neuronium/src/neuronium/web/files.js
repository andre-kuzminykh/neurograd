// == the view of files: a map of dots, the tree, a file as a paper ======================================================
/* A dot is a file of the project or a page of the web, a larger one its folder or site. The server lists the folder; what
   a task reads and writes comes with its patches and lights up at the moment of the time line. */
let mode = 'ops'
const map = $('map'), pen = map.getContext('2d')
const listing = {files: new Map(), links: [], total: 0}
const isPage = id => /^https?:/.test(id), nameOf = path => path.split('/').pop().replace(/\.(md|csv)$/i, '')
const siteOf = url => { try { return new URL(url).host.replace(/^www\./, '') } catch { return url } }

function see(to) {
  if (mode === to) return
  mode = to
  $('app').classList.toggle('files', to === 'files'); $('files').hidden = to !== 'files'; map.hidden = to !== 'files'; world.style.visibility = to === 'files' ? 'hidden' : ''
  for (const [id, m] of [['see-ops', 'ops'], ['see-files', 'files']]) $(id).setAttribute('aria-pressed', String(m === to))
  if (to === 'files') { chart.grow(); tree(); chart.whole(); listed_() } else { paper(''); cam.jump = true }
  camera(cam.mode)
}
let listingSoon = 0
async function listed_() {  // the project's folder as it is now
  if (!connected) return
  try { const d = await server.call('/files'); listing.files = new Map(d.files.map(f => [f.path, f])); listing.links = d.links; listing.total = d.total } catch (e) { return notice(e.message) }
  chart.grow(); tree()
}
const listSoon = () => { clearTimeout(listingSoon); if (connected && mode === 'files') listingSoon = setTimeout(listed_, 1200) }

const chart = (() => {
  let dots = [], by = new Map(), links = [], alpha = 0, moved = false, over = '', held = null, names = {sign: '', list: []}
  const at = {x: 0, y: 0, k: 1, tx: 0, ty: 0, tk: 1}, lit = new Map()
  const tint = name => getComputedStyle(document.documentElement).getPropertyValue('--' + name).trim()
  let hue = {}

  function things() {
    const out = new Map(), put = (id, name, kind, up) => { if (!out.has(id)) out.set(id, {id, name, kind, up}); return id }
    const dir = path => { const i = path.lastIndexOf('/'); return i < 0 ? put('dir:', t('project'), 'dir', '') : put('dir:' + path.slice(0, i), path.slice(0, i).split('/').pop(), 'dir', dir(path.slice(0, i))) }
    for (const id of new Set([...listing.files.keys(), ...view.files.keys()])) {
      if (isPage(id)) { const host = siteOf(id); put('site:' + host, host, 'site', ''); put(id, id.replace(/^https?:\/\/(www\.)?/, ''), 'page', 'site:' + host) }
      else put(id, nameOf(id), /\.(md|txt|rst|docx?|pdf|html?|pptx)$/i.test(id) ? 'doc' : 'thing', dir(id))
    }
    return out
  }
  function grow() {
    const want = things(), first = !dots.length, had = by
    if (want.size === had.size && [...want.keys()].every(id => had.has(id)) && links.of === listing.links) return
    let news = 0
    dots = [...want.values()].map((d, i) => {
      const old = had.get(d.id)
      if (old) return Object.assign(old, d)
      const up = had.get(d.up), a = i * 2.39996, r = first ? 14 * Math.sqrt(i + 1) : 26
      news++
      return {...d, x: (first || !up ? 0 : up.x) + r * Math.cos(a), y: (first || !up ? 0 : up.y) + r * Math.sin(a), vx: 0, vy: 0}
    })
    by = new Map(dots.map(d => [d.id, d]))
    links = [...dots.filter(d => d.up && by.has(d.up)).map(d => [d, by.get(d.up), 0]), ...listing.links.filter(([a, b]) => by.has(a) && by.has(b)).map(([a, b]) => [by.get(a), by.get(b), 1])]
    links.of = listing.links
    for (const d of dots) d.deg = 0
    for (const [a, b] of links) { a.deg++; b.deg++ }
    alpha = Math.max(alpha, first || news > 8 ? 1 : .3); names.sign = ''
    if (first) { for (let i = 0; i < 24; i++) tick(); if (CALM) while (alpha > .004) tick(); whole(true) }
    wake()
  }
  function tick() {  // one step of the forces: dots push each other, links pull, everything leans to the middle
    const cell = v => Math.floor(v / 100), grid = new Map()
    for (const d of dots) { const key = cell(d.x) * 100003 + cell(d.y); grid.has(key) ? grid.get(key).push(d) : grid.set(key, [d]) }
    for (const d of dots) {
      if (d === held?.dot) continue
      let fx = -d.x * .018 * alpha, fy = -d.y * .018 * alpha
      for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (const o of grid.get((cell(d.x) + i) * 100003 + cell(d.y) + j) || []) {
        if (o === d) continue
        const x = d.x - o.x, y = d.y - o.y, q = x * x + y * y
        if (q < 10000) { const r = Math.sqrt(q) || .01, f = 1450 * alpha / Math.max(q, 25); fx += x / r * f; fy += y / r * f }
      }
      d.vx = (d.vx + fx) * .62; d.vy = (d.vy + fy) * .62
    }
    for (const [a, b] of links) {
      const x = b.x - a.x, y = b.y - a.y, r = Math.hypot(x, y) || 1, f = (r - 46) * .06 * alpha / r, k = b.deg / (a.deg + b.deg)
      a.vx += x * f * k; a.vy += y * f * k; b.vx -= x * f * (1 - k); b.vy -= y * f * (1 - k)
    }
    for (const d of dots) if (d !== held?.dot) { const v = Math.hypot(d.vx, d.vy), k = v > 32 ? 32 / v : 1; d.x += d.vx *= k; d.y += d.vy *= k }
    alpha *= 1 - .0227
  }
  function fit(list, most, pad) {
    if (!list.length) return
    const f = free(), x = list.map(d => d.x), y = list.map(d => d.y), [l, r, u, b] = [Math.min(...x), Math.max(...x), Math.min(...y), Math.max(...y)]
    at.tk = Math.min(most, Math.max(.05, Math.min((f.w - 2 * pad) / Math.max(r - l, 1), (f.h - 2 * pad) / Math.max(b - u, 1))))
    at.tx = f.x + f.w / 2 - (l + r) / 2 * at.tk; at.ty = f.y + f.h / 2 - (u + b) / 2 * at.tk
  }
  function whole(now_) { moved = false; fit(dots, 2.2, 40); if (now_ || CALM) Object.assign(at, {x: at.tx, y: at.ty, k: at.tk}); wake() }
  function zoom(by_, x, y) {
    const f = free(); x ??= f.x + f.w / 2; y ??= f.y + f.h / 2
    const k = Math.min(8, Math.max(.05, at.tk * by_)); at.tx = x - (x - at.tx) * k / at.tk; at.ty = y - (y - at.ty) * k / at.tk; at.tk = k; moved = true; wake()
  }
  function touch(ids) {  // what the work has just come to
    const when = performance.now()
    for (const id of ids) lit.set(id, when)
    if (mode === 'files') { grow(); wake() }
  }
  const radius = d => Math.max(1.8, (3 + Math.min(2.4, Math.sqrt(d.deg || 0) / 2)) * Math.pow(at.k, .55))
  const spot = d => [d.x * at.k + at.x, d.y * at.k + at.y]
  const hot = () => { const when = performance.now(); return dots.filter(d => view.files.get(d.id)?.now || when - (lit.get(d.id) || -9e9) < 1500) }

  function step(dt) {  // one picture; true while something moves
    const begun = performance.now()
    let busy = alpha > .004
    while (alpha > .004 && performance.now() - begun < 6) tick()
    if (busy && alpha <= .004 && !moved && !hot().length) whole()
    const reading = hot()
    if (!moved) reading.length ? fit(reading, Math.min(2.2, Math.max(1.3, at.tk)), 120) : fit(dots, 2.2, 40)
    const k = CALM ? 1 : 1 - Math.exp(-dt / (moved ? 60 : 190))
    for (const [a, b] of [['x', 'tx'], ['y', 'ty'], ['k', 'tk']]) if (Math.abs(at[b] - at[a]) > (a === 'k' ? .0005 : .2)) { at[a] += (at[b] - at[a]) * k; busy = true } else at[a] = at[b]
    draw(reading)
    return busy || reading.length > 0 || !!held
  }
  function draw(reading) {
    const W = stage.clientWidth, H = stage.clientHeight, D = devicePixelRatio || 1, when = performance.now()
    if (map.width !== Math.round(W * D) || map.height !== Math.round(H * D)) { map.width = Math.round(W * D); map.height = Math.round(H * D); names.sign = '' }
    hue = Object.fromEntries(['ground', 'ink', 'dim', 'doc', 'thing', 'folder', 'read', 'ai', 'orange'].map(n => [n, tint(n)]))
    pen.setTransform(D, 0, 0, D, 0, 0); pen.clearRect(0, 0, W, H); pen.lineWidth = 1
    const near = over && by.get(over), lines = (list, colour, alpha_, width = 1) => { pen.beginPath(); for (const [a, b] of list) { pen.moveTo(...spot(a)); pen.lineTo(...spot(b)) } pen.strokeStyle = colour; pen.globalAlpha = alpha_; pen.lineWidth = width; pen.stroke() }
    lines(links.filter(l => !l[2]), hue.dim, near ? .05 : .13); lines(links.filter(l => l[2]), hue.dim, near ? .05 : .22)
    if (near) lines(links.filter(([a, b]) => a === near || b === near), hue.dim, .6, 1.15)
    const trail = view.trail.map(id => by.get(id)).filter(Boolean).slice(-80), pairs = trail.slice(1).map((d, i) => [trail[i], d])
    lines(pairs, hue.ai, .34); if (reading.length && pairs.length) lines(pairs.slice(-1), hue.ai, .6, 1.4)
    pen.globalAlpha = 1
    for (const d of dots) {
      const [x, y] = spot(d), r = radius(d), f = view.files.get(d.id)
      if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue
      pen.beginPath(); pen.arc(x, y, r, 0, 7)
      pen.fillStyle = f && (f.read || f.wrote || f.sent || f.now) ? hue.read : f?.found ? hue.ai : hue[{doc: 'doc', page: 'thing', thing: 'thing'}[d.kind] || 'folder']
      pen.globalAlpha = f?.missed && !f.read ? .45 : 1; pen.fill(); pen.globalAlpha = 1
      const age = when - (lit.get(d.id) || -9e9), ring = (grow_, colour, alpha_) => { pen.beginPath(); pen.arc(x, y, r + grow_, 0, 7); pen.strokeStyle = colour; pen.globalAlpha = alpha_; pen.lineWidth = 1.25; pen.stroke(); pen.globalAlpha = 1 }
      if (f?.now || age < 1500) { const p = CALM ? 1 : Math.min(1, age / 450); ring(12 - 8 * p, hue.ai, p) }
      else if (f?.wrote) { const g = pen.createLinearGradient(x - r - 4, y - r - 4, x + r + 4, y + r + 4); g.addColorStop(0, hue.ai); g.addColorStop(1, hue.orange); ring(3.5, g, 1) }
      if (d.id === over) ring(3, hue.dim, 1)
      if (d.id === shownFile) ring(4, hue.ink, 1)
    }
    label(reading, W, H)
  }
  function label(reading, W, H) {  // as many names as stand free of each other and of the dots, the most telling first
    const sign = [at.k.toFixed(3), at.x.toFixed(0), at.y.toFixed(0), over, shownFile, reading.map(d => d.id).join(), dots.length, RU, W, H].join('|')
    if (alpha > .004 || sign !== names.sign) {
      names = {sign, list: []}
      const near = over ? links.filter(([a, b]) => a.id === over || b.id === over).map(([a, b]) => a.id === over ? b : a).slice(0, 12) : []
      const first = [...reading, by.get(over), by.get(shownFile)].filter(Boolean), room_ = Math.min(40, Math.round(4 + Math.max(0, at.k - .5) * 8 + Math.max(0, at.k - 2) * 10))
      const list = [...new Set([...first, ...near, ...(reading.length ? [] : [...dots].sort((a, b) => b.deg - a.deg).slice(0, room_ + 8))])]
      const boxes = [], spots = dots.map(d => [...spot(d), radius(d)]).filter(([x, y]) => x > -9 && y > -9 && x < W + 9 && y < H + 9)
      const [low, high] = [Math.min(...spots.map(s => s[1])), Math.max(...spots.map(s => s[1]))], f = free()
      let left = first.length + near.length + room_
      for (const d of list) {
        if (!left) break
        const big = reading.includes(d), text = cut(d.name, 40), [x, y] = spot(d), r = radius(d) + 5
        pen.font = `${big ? 600 : 400} ${big ? 13.5 : 12.5}px ${FONT}`
        const w = pen.measureText(text).width, clear = (bx, by_) => bx >= f.x - 20 && bx + w <= f.x + f.w + 20 && by_ >= 4 && by_ + 16 <= H - 4 && !boxes.some(b => bx < b[0] + b[2] + 3 && bx + w + 3 > b[0] && by_ < b[1] + 19 && by_ + 19 > b[1])
        const open = (bx, by_) => clear(bx, by_) && !spots.some(s => s[0] + s[2] > bx - 1 && s[0] - s[2] < bx + w + 1 && s[1] + s[2] > by_ && s[1] - s[2] < by_ + 16)
        let place_ = [[x - w / 2, y + r], [x + r, y - 8], [x - w / 2, y - r - 16], [x - r - w, y - 8]].find(p => open(...p)), line = null
        if (!place_ && (first.includes(d) || boxes.length < 6)) {  // outside the cloud, with a hairline back to its dot
          const up = y - low < high - y, by_ = up ? Math.max(f.y - 6, low - 30) : Math.min(f.y + f.h, high + 14)
          if (clear(x - w / 2, by_)) { place_ = [x - w / 2, by_]; line = [x, up ? by_ + 18 : by_ - 2, x, y + (up ? -r : r)] }
          else if (first.includes(d)) place_ = [x - w / 2, y + r]
        }
        if (place_) { left--; boxes.push([...place_, w]); names.list.push({text, x: place_[0], y: place_[1], w, big, line}) }
      }
    }
    for (const n of names.list) {
      if (n.line) { pen.beginPath(); pen.moveTo(n.line[0], n.line[1]); pen.lineTo(n.line[2], n.line[3]); pen.strokeStyle = hue.dim; pen.globalAlpha = .4; pen.lineWidth = 1; pen.stroke() }
      pen.globalAlpha = .78; pen.fillStyle = hue.ground; pen.beginPath(); pen.roundRect(n.x - 4, n.y - 1, n.w + 8, 18, 5); pen.fill()
      pen.globalAlpha = 1; pen.fillStyle = n.big ? hue.ink : hue.dim; pen.font = `${n.big ? 600 : 400} ${n.big ? 13.5 : 12.5}px ${FONT}`; pen.textBaseline = 'top'; pen.fillText(n.text, n.x, n.y + 2)
    }
  }
  const under = e => { const box = map.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top; let best = null, far = 1e9; for (const d of dots) { const [a, b] = spot(d), q = Math.hypot(a - x, b - y); if (q < Math.max(radius(d), 6) + 5 && q < far) { best = d; far = q } } return best }
  const fingers = new Map()
  map.addEventListener('pointerdown', e => { map.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); held = {dot: fingers.size < 2 ? under(e) : null, far: 0, apart: 0}; wake() })
  map.addEventListener('pointermove', e => {
    const was = fingers.get(e.pointerId)
    if (!was || !held) { const d = under(e)?.id || ''; if (d !== over) { over = d; map.style.cursor = d ? 'pointer' : ''; names.sign = ''; wake() } return }
    const dx = e.clientX - was[0], dy = e.clientY - was[1]
    fingers.set(e.pointerId, [e.clientX, e.clientY]); held.far += Math.abs(dx) + Math.abs(dy)
    if (fingers.size === 2) { const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), r = map.getBoundingClientRect(); if (held.apart) zoom(d / held.apart, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top); held.apart = d }
    else if (held.far > 5) {
      if (held.dot) { held.dot.x += dx / at.k; held.dot.y += dy / at.k; alpha = Math.max(alpha, .2) } else { at.x += dx; at.y += dy; at.tx += dx; at.ty += dy }
      moved = true; wake()
    }
  })
  const up = e => { fingers.delete(e.pointerId); if (held && held.far <= 5 && e.type === 'pointerup') { const d = under(e); if (!d || d.kind === 'dir' || d.kind === 'site') { if (!d) paper(''); else if (d.kind === 'dir') unfold(d.id.slice(4)) } else paper(d.id) } if (!fingers.size) held = null; wake() }
  map.addEventListener('pointerup', up); map.addEventListener('pointercancel', up); map.addEventListener('pointerleave', () => { over = ''; names.sign = ''; wake() })
  map.addEventListener('wheel', e => { e.preventDefault(); e.stopPropagation(); const r = map.getBoundingClientRect(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? .05 : .0022)), e.clientX - r.left, e.clientY - r.top) }, {passive: false})
  map.addEventListener('dblclick', () => whole())
  return {grow, step, touch, whole: () => whole(), zoom, forget() { lit.clear() }, get size() { return dots.length }, get dots() { return dots }, at}
})()

// the tree
const wide = new Map(), long = new Set()  // folders opened or closed by hand; those shown with all their files
let finding = '', current = ''
function unfold(dir) { for (let d = dir; d; d = d.includes('/') ? d.slice(0, d.lastIndexOf('/')) : '') wide.set(d, true); current = 'dir:' + dir; tree(); $('tree').querySelector('[tabindex="0"]')?.scrollIntoView({block: 'nearest'}) }
function branches() {
  const root = {dirs: new Map(), files: []}
  for (const id of new Set([...listing.files.keys(), ...view.files.keys()])) if (!isPage(id)) {
    const parts = id.split('/'), file = parts.pop()
    let at = root, path = ''
    for (const p of parts) { path = path ? path + '/' + p : p; if (!at.dirs.has(p)) at.dirs.set(p, {path, name: p, dirs: new Map(), files: []}); at = at.dirs.get(p) }
    at.files.push({id, name: file, at: listing.files.get(id)?.modified || 0})
  }
  return root
}
function tree() {
  const box = $('tree'), rows = [], names_ = new Intl.Collator(RU ? 'ru' : 'en', {numeric: true}), changed = id => view.files.get(id)?.wrote
  const edits = d => d.files.filter(f => changed(f.id)).length + [...d.dirs.values()].reduce((s, x) => s + edits(x), 0)
  const walk = (d, level) => {
    for (const x of [...d.dirs.values()].sort((a, b) => names_.compare(a.name, b.name))) {
      const open = wide.get(x.path) ?? level < 2
      rows.push({id: 'dir:' + x.path, dir: x.path, name: x.name, level, open, edits: edits(x)})
      if (open) walk(x, level + 1)
    }
    const files = d.files.sort((a, b) => names_.compare(a.name, b.name)), newest = new Set([...files].sort((a, b) => b.at - a.at).slice(0, 12))
    const seen = long.has(d.path) || files.length < 15 ? files : files.filter(f => newest.has(f) || changed(f.id) || f.id === shownFile)
    if (seen.length < files.length) rows.push({id: 'more:' + d.path, more: d.path, name: `${t('earlier')}: ${num(files.length - seen.length)}`, level})
    for (const f of seen) rows.push({id: f.id, name: f.name.replace(/\.(md|csv)$/i, ''), file: f.name, level, changed: changed(f.id)})
  }
  if (finding) for (const id of new Set([...listing.files.keys(), ...view.files.keys()])) { if (!isPage(id) && id.toLowerCase().includes(finding) && rows.length < 200) rows.push({id, name: id, file: id, level: 0, changed: changed(id)}) }
  else walk(branches(), 0)
  if (!rows.some(r => r.id === current)) current = rows.find(r => r.id === shownFile)?.id || rows[0]?.id || ''
  box.replaceChildren(...rows.map(r => {
    const kind = r.dir != null ? 'folder' : r.more != null ? '' : /\.(py|js|ts|json|ya?ml|toml|sh|css|sql)$/i.test(r.file) ? 'code' : /\.html?$/i.test(r.file) ? 'globe' : 'file'
    const row = el('div', `leaf${r.dir != null ? ' dir' : ''}${r.more != null ? ' more' : ''}`, r.dir != null ? el('span', 'turn', icon(r.open ? 'down' : 'right')) : '', kind ? icon(kind) : '', el('span', '', r.name), r.changed ? el('i', 'new') : r.edits ? el('em', '', num(r.edits)) : '')
    row.style.setProperty('--level', r.level); row.setAttribute('role', 'treeitem'); row.setAttribute('aria-level', r.level + 1); row.tabIndex = r.id === current ? 0 : -1; row.dataset.id = r.id
    if (r.dir != null) row.setAttribute('aria-expanded', String(r.open))
    row.setAttribute('aria-selected', String(r.id === shownFile))
    row.onclick = () => { current = r.id; r.dir != null ? (wide.set(r.dir, !r.open), tree()) : r.more != null ? (long.add(r.more), tree()) : paper(r.id); $('tree').querySelector('[tabindex="0"]')?.focus({preventScroll: true}) }
    return row
  }), rows.length ? '' : el('p', 'note', t(connected ? 'nofiles' : 'norecord')))
  $('tree').onkeydown = e => {
    const i = rows.findIndex(r => r.id === current), r = rows[i], go_ = j => { const n = rows[Math.max(0, Math.min(rows.length - 1, j))]; if (!n) return; current = n.id; for (const x of box.children) x.tabIndex = x.dataset.id === current ? 0 : -1; const x = [...box.children].find(x => x.dataset.id === current); x.focus(); x.scrollIntoView({block: 'nearest'}) }
    const turn = open => { wide.set(r.dir, open); tree(); box.querySelector('[tabindex="0"]')?.focus() }
    const keys = {ArrowDown: () => go_(i + 1), ArrowUp: () => go_(i - 1), Home: () => go_(0), End: () => go_(rows.length - 1), Enter: () => box.children[i].click(),
      ArrowRight: () => r.dir != null && !r.open ? turn(true) : go_(i + 1), ArrowLeft: () => r.dir != null && r.open ? turn(false) : go_(Math.max(0, rows.slice(0, i).findLastIndex(x => x.level < r.level)))}
    if (r && keys[e.key]) { e.preventDefault(); e.stopPropagation(); keys[e.key]() }
  }
}

// a file as a paper
let shownFile = ''
async function paper(id) {
  const box = $('paper')
  if (!id) { if (shownFile) { shownFile = ''; box.hidden = true; tree(); wake() } return }
  shownFile = id; box.hidden = false; $('side').classList.remove('up')
  const close = el('button', 'tool', icon('no')); close.onclick = () => paper(''); close.setAttribute('aria-label', t('close'))
  const body = el('div', 'sheet'), page = isPage(id)
  box.replaceChildren(el('header', '', el('h1', '', page ? siteOf(id) : nameOf(id)), close), body)
  if (!page) { for (let d = id; d.includes('/');) { d = d.slice(0, d.lastIndexOf('/')); wide.set(d, true) } current = id }
  tree(); wake()
  if (page) { const a = el('a', '', id); a.href = id; a.target = '_blank'; a.rel = 'noopener noreferrer'; body.append(el('p', '', a), el('p', 'note', t('apage'))); return }
  if (!connected) { body.append(el('p', 'note', id), el('p', '', t('norecord'))); return }
  try {
    const d = await server.call('/files/content?path=' + encodeURIComponent(id))
    if (shownFile !== id) return
    if (d.kind === 'picture') body.append(await picture(d))
    else if (d.text == null) body.append(el('p', 'note', `${id} · ${num(Math.ceil((d.size || 0) / 1024))} KB`), el('p', '', d.what || t('notext')))
    else if (/\.(csv|tsv)$/i.test(id)) body.append(sheetOf(d.text, /\.tsv$/i.test(id)))
    else if (/\.(md|markdown|txt|rst|docx?|pdf|pptx|html?)$/i.test(id)) body.append(markdown(d.text))
    else body.append(el('pre', '', d.text))
    if (d.cut) body.append(el('p', 'note', t('cutfile')))
  } catch (e) { if (shownFile === id) body.append(el('p', 'why', e.message)) }
}
async function picture(d) {  // drawn, not loaded: the page asks nothing of an address
  const bytes = Uint8Array.from(atob(d.data), c => c.charCodeAt(0)), image = await createImageBitmap(new Blob([bytes], {type: d.type}))
  const c = el('canvas'); c.width = image.width; c.height = image.height; c.getContext('2d').drawImage(image, 0, 0); return c
}
function sheetOf(text, tabs) {
  const first = text.split('\n', 1)[0], by = tabs ? '\t' : first.split(';').length > first.split(',').length ? ';' : ',', rows = [[]]
  let cell = '', quoted = false
  for (let i = 0; i < text.length && rows.length <= 501; i++) {
    const c = text[i]
    if (quoted) { if (c === '"' && text[i + 1] === '"') { cell += c; i++ } else if (c === '"') quoted = false; else cell += c }
    else if (c === '"' && !cell) quoted = true
    else if (c === by) { rows.at(-1).push(cell); cell = '' }
    else if (c === '\n') { rows.at(-1).push(cell.replace(/\r$/, '')); cell = ''; rows.push([]) }
    else cell += c
  }
  if (cell || rows.at(-1).length) rows.at(-1).push(cell)
  return tableOf(rows.filter(r => r.length > 1 || r[0]).slice(0, 501))
}
const tableOf = (rows, inline = x => [x]) => el('div', 'wide-table', el('table', '', el('thead', '', el('tr', '', ...(rows[0] || []).map(c => el('th', '', ...inline(c))))), el('tbody', '', ...rows.slice(1).map(r => el('tr', '', ...r.map(c => el('td', '', ...inline(c))))))))

function markdown(text) {  // what models write: headings, lists, tables, code, quotes, bold, links; everything set as text
  const inline = s => {
    const out = []
    let last_ = 0
    for (const m of s.matchAll(/`([^`\n]+)`|\*\*([^*\n]+)\*\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()\]]*[^\s<>()\].,;:!?'"»])|(?<![\w*])\*([^*\s][^*\n]*)\*(?!\w)/g)) {
      out.push(s.slice(last_, m.index)); last_ = m.index + m[0].length
      if (m[1]) out.push(el('code', '', m[1])); else if (m[2]) out.push(el('b', '', m[2])); else if (m[6]) out.push(el('em', '', m[6]))
      else { const a = el('a', '', m[3] || m[5].replace(/^https?:\/\/(www\.)?/, '')); a.href = m[4] || m[5]; a.target = '_blank'; a.rel = 'noopener noreferrer'; out.push(a) }
    }
    return [...out, s.slice(last_)]
  }
  const out = document.createDocumentFragment(), lines = String(text).replace(/\r/g, '').split('\n')
  const cells = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim())
  for (let i = 0; i < lines.length;) {
    const l = lines[i], head = /^(#{1,6})\s+(.*)/.exec(l), item = /^(\s*)([-*•]|\d+[.)])\s+(.*)/.exec(l)
    if (!l.trim()) i++
    else if (/^\s*```/.test(l)) { const from = ++i; while (i < lines.length && !/^\s*```/.test(lines[i])) i++; out.append(el('pre', '', lines.slice(from, i++).join('\n'))) }
    else if (head) { out.append(el('h' + Math.min(4, head[1].length + 1), '', ...inline(head[2]))); i++ }
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { out.append(el('hr')); i++ }
    else if (l.includes('|') && /^\s*\|?\s*:?-{2,}[\s|:-]*$/.test(lines[i + 1] || '')) { const rows = [cells(l)]; for (i += 2; i < lines.length && lines[i].includes('|'); i++) rows.push(cells(lines[i])); out.append(tableOf(rows, inline)) }
    else if (/^\s*>/.test(l)) { const from = i; while (/^\s*>/.test(lines[i] || '')) i++; out.append(el('blockquote', '', ...inline(lines.slice(from, i).map(x => x.replace(/^\s*>\s?/, '')).join(' ')))) }
    else if (item) {
      const list = el(/\d/.test(item[2]) ? 'ol' : 'ul'); if (/\d/.test(item[2])) list.start = parseInt(item[2])
      for (let m; i < lines.length && (m = /^(\s*)([-*•]|\d+[.)])\s+(.*)/.exec(lines[i]));) { const li = el('li', '', ...inline(m[3])); if (m[1].length > 1) li.className = 'in'; list.append(li); i++; while (/^\s{2,}\S/.test(lines[i] || '') && !/^\s*([-*•]|\d+[.)])\s/.test(lines[i])) li.append(' ', ...inline(lines[i++].trim())) }
      out.append(list)
    } else { const p = el('p', '', ...inline(l)); for (i++; i < lines.length && lines[i].trim() && !/^\s*(#{1,6}\s|[-*•]\s|\d+[.)]\s|>|```|\|)/.test(lines[i]); i++) p.append(el('br'), ...inline(lines[i])); out.append(p) }
  }
  return out
}
