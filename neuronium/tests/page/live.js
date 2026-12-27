// The page beside a working engine: node live.js http://127.0.0.1:8791/watch prefix [width height dark|light]
// First: python tests/page/demo.py --serve 8791 .3   It gives a task, looks at the files as they are read, adds words, allows
// the writing of a file, opens files as papers, rates the answer; a picture of each.
const { chromium } = require('playwright')
;(async () => {
  const [url, prefix, w = 1440, h = 900, theme = 'dark'] = process.argv.slice(2)
  const b = await chromium.launch(), c = await b.newContext({viewport: {width: +w, height: +h}, colorScheme: theme, hasTouch: +w < 600, isMobile: +w < 600})
  const p = await c.newPage(), shot = name => p.screenshot({path: `${prefix}-${name}.png`}), state = () => p.evaluate(() => { const s = neuroniumGraph.state; return {t: Math.round(s.t), nodes: s.nodes, live: s.live, dots: neuroniumGraph.chart.size, status: s.view.root()?.status} })
  p.on('console', m => m.type() === 'error' && console.log('console:', m.text())); p.on('pageerror', e => console.log('ERROR', e.message, (e.stack || '').split('\n').slice(0, 4).join(' | ')))
  await p.goto(url); await p.waitForTimeout(500); await shot('0-empty')
  await p.fill('#words', 'Сравни поставщиков кофемашин и напиши письмо'); await p.press('#words', 'Enter')
  await p.waitForFunction(() => neuroniumGraph.state.nodes > 3); await p.evaluate(() => neuroniumGraph.see('files')); await p.waitForTimeout(2200); await shot('1-files'); console.log('files', await state())
  await p.evaluate(() => neuroniumGraph.see('ops')); await p.waitForTimeout(700); await shot('2-ops'); console.log('ops', await state())
  for (let i = 0; i < 6; i++) {
    const over = await p.waitForFunction(() => document.querySelector('#one:not([hidden]) .ask .btn.go:not(:disabled)') ? 'ask' : neuroniumGraph.state.view.root()?.status !== 'running' ? 'end' : '', null, {timeout: 60000}).then(x => x.jsonValue())
    if (over === 'end') break
    await p.waitForTimeout(700); if (!i) await shot('3-ask'); console.log('ask', await state())
    await p.click('#one:not([hidden]) .ask .btn.go:not(:disabled)'); await p.waitForFunction(() => !document.querySelector('#one:not([hidden]) .ask .btn.go:not(:disabled)')); await p.waitForTimeout(300)
  }
  await p.waitForTimeout(1500); await shot('4-end'); console.log('end', await state())
  await p.evaluate(() => { neuroniumGraph.see('files'); neuroniumGraph.paper('письмо.md') }); await p.waitForTimeout(2500); await shot('5-paper')
  await p.evaluate(() => neuroniumGraph.paper('цены.csv')); await p.waitForTimeout(500); console.log('table', await p.evaluate(() => document.querySelectorAll('#paper tr').length))
  await p.evaluate(() => neuroniumGraph.paper('')); await p.waitForTimeout(1500); await shot('6-map')
  if (+w < 600) await p.evaluate(() => document.getElementById('side').classList.add('up'))
  const rate = await p.$('.answer footer .btn'); if (rate) { await rate.click(); await p.waitForTimeout(600); console.log('rated', await rate.textContent()) }
  await b.close()
})()
