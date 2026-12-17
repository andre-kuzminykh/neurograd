// Parse and render every mermaid block of a markdown file in Chromium; exit 1 on any error.
// Usage: node checkmermaid.js <article.md> [<directory for PNG screenshots>]
// Needs Playwright with a Chromium (preinstalled in Claude Code's cloud sessions; elsewhere `npm i playwright`).
const fs = require('fs');
const path = require('path');
const {chromium} = require('playwright');
(async () => {
  const md = fs.readFileSync(process.argv[2], 'utf8');
  const shots = process.argv[3];
  const blocks = [...md.matchAll(/```mermaid\n([\s\S]*?)```/g)].map(m => m[1]);
  const browser = await chromium.launch();
  const page = await browser.newPage({deviceScaleFactor: 1, viewport: {width: 1400, height: 1000}});
  await page.setContent('<html><body></body></html>');
  await page.addScriptTag({path: require.resolve('mermaid/dist/mermaid.min.js')});
  let failed = 0;
  for (let i = 0; i < blocks.length; i++) {
    const r = await page.evaluate(async ([src, i]) => {
      mermaid.initialize({startOnLoad: false});
      try {
        await mermaid.parse(src);
        const {svg} = await mermaid.render('d' + i, src);
        const div = document.createElement('div'); div.id = 'w' + i; div.innerHTML = svg; document.body.appendChild(div);
        return 'ok';
      } catch (e) { return 'ERROR ' + e.message; }
    }, [blocks[i], i]);
    console.log(`${process.argv[2]}: diagram ${i + 1} ${r}`);
    if (r !== 'ok') failed++;
    else if (shots) await page.locator('#w' + i).screenshot({path: path.join(shots, `diagram${i + 1}.png`)});
  }
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
