// Pictures of the page at moments of a run: node shot.js page.html|http://… prefix [width height dark|light] [ms,ms,…|end] [step to pick]
// VIEW=files shows the graph of files, CAM=all the whole graph.
const { chromium } = require('playwright')
;(async () => {
  const [page_, prefix, w = 1440, h = 900, theme = 'dark', times = 'end', pick = ''] = process.argv.slice(2)
  const b = await chromium.launch(), c = await b.newContext({viewport: {width: +w, height: +h}, colorScheme: theme, deviceScaleFactor: 1, reducedMotion: 'no-preference'})
  const p = await c.newPage()
  p.on('console', m => m.type() === 'error' && console.log('console:', m.text())); p.on('pageerror', e => console.log('ERROR', e.message, (e.stack || '').split('\n').slice(0, 4).join(' | ')))
  await p.goto(/^http/.test(page_) ? page_ : 'file://' + page_); await p.waitForTimeout(1700)
  await p.evaluate(view_ => { if (neuroniumGraph.state.playing) neuroniumGraph.play(); neuroniumGraph.see(view_) }, process.env.VIEW || 'ops')  // a recording plays by itself
  for (const t of times.split(',')) {
    await p.evaluate(ms => { neuroniumGraph.go(ms, true) }, t === 'end' ? 1e9 : +t); await p.evaluate(m => neuroniumGraph.camera(m), process.env.CAM || 'follow')
    if (pick) await p.evaluate(id => neuroniumGraph.pick(id), pick)
    await p.waitForTimeout(900)
    const s = await p.evaluate(() => { const s = neuroniumGraph.state; return {t: s.t, nodes: s.nodes, w: Math.round(s.plan.w), h: Math.round(s.plan.h), z: +s.cam.z.toFixed(2)} })
    console.log(t, JSON.stringify(s))
    await p.screenshot({path: `${prefix}-${t}.png`})
  }
  await b.close()
})()
