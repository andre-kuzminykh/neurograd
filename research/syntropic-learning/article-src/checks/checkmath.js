// Parse every $$...$$ and $...$ segment of a markdown file with MathJax's TeX input; exit 1 on any error.
// Usage: node checkmath.js <article.md> [...]
const fs = require('fs');
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
const {AllPackages} = require('mathjax-full/js/input/tex/AllPackages.js');
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({packages: AllPackages, formatError: (jax, err) => { throw err; }});
const doc = mathjax.document('', {InputJax: tex, OutputJax: new SVG({fontCache: 'none'})});
let failed = 0;
for (const path of process.argv.slice(2)) {
  let s = fs.readFileSync(path, 'utf8');
  s = s.replace(/```[\s\S]*?```/g, '');           // code and mermaid blocks
  s = s.replace(/`[^`\n]*`/g, '');                 // inline code
  const segs = [];
  s = s.replace(/\$\$([\s\S]*?)\$\$/g, (m, t) => { segs.push([t, true]); return ''; });
  for (const m of s.matchAll(/\$([^$\n]+?)\$/g)) segs.push([m[1], false]);
  let bad = 0;
  for (const [t, display] of segs) {
    try { doc.convert(t, {display}); }
    catch (e) { bad++; console.log('ERROR:', e.message, '\n  in:', t.slice(0, 160)); }
  }
  console.log(`${path}: ${segs.length} math segments, ${bad} errors`);
  failed += bad;
}
process.exit(failed ? 1 : 0);
