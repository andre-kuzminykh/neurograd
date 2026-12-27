// node shot.js page.html prefix [width height dark|light] [t1,t2,…|end] [pick]
const { chromium } = require('playwright')
;(async () => {
  const [page_, prefix, w = 1440, h = 900, theme = 'dark', times = 'end', pick = ''] = process.argv.slice(2)
  const b = await chromium.launch(), c = await b.newContext({viewport: {width: +w, height: +h}, colorScheme: theme, deviceScaleFactor: 1, reducedMotion: 'no-preference'})
  const p = await c.newPage()
  p.on('console', m => m.type() === 'error' && console.log('console:', m.text())); p.on('pageerror', e => console.log('ERROR', e.message, (e.stack || '').split('\n').slice(0, 4).join(' | ')))
  await p.goto('file://' + page_); await p.waitForTimeout(700)
  for (const t of times.split(',')) {
    if (t !== 'end') { await p.evaluate(ms => { neuroniumGraph.go(ms, true) }, +t); await p.evaluate(m => neuroniumGraph.camera(m), process.env.CAM || 'follow') }
    if (pick) await p.evaluate(id => neuroniumGraph.pick(id), pick)
    await p.waitForTimeout(900)
    const s = await p.evaluate(() => { const s = neuroniumGraph.state; return {t: s.t, nodes: s.nodes, w: Math.round(s.plan.w), h: Math.round(s.plan.h), z: +s.cam.z.toFixed(2)} })
    console.log(t, JSON.stringify(s))
    await p.screenshot({path: `${prefix}-${t}.png`})
  }
  await b.close()
})()
