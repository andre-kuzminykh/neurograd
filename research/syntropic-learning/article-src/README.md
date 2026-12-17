# The article's sources and checks

`../article.md` (English) and `../article.ru.md` (Russian) are **generated** from the two sources here. Edit the
sources, never the generated files; `build.py --check` fails when a generated file was edited by hand.

| File | What it is |
|---|---|
| `article.en.src.md`, `article.ru.src.md` | the article with citations as `[pN]`: N is the work's number in `../paper.md`'s reference list; `REFERENCES_HERE` marks where the list goes |
| `build.py` | renumbers the citations by first mention, appends the cited references (tags translated for Russian), joins inline formulas split across lines, and refuses to write if the two languages differ in numbered headings, equation tags, tables or citation order. Standard library only |
| `checks/` | `checkmath.js` (every formula parses in MathJax) and `checkmermaid.js` (every mermaid diagram renders in Chromium) |

## Edit, build, check

```bash
python3 research/syntropic-learning/article-src/build.py
```

```bash
python3 research/syntropic-learning/article-src/build.py --check
```

The JavaScript checks need `mathjax-full` and `mermaid`; install them outside the repository, so that no
`node_modules` lands in it:

```bash
S=$(mktemp -d) && cp research/syntropic-learning/article-src/checks/* "$S" && (cd "$S" && npm install --no-audit --no-fund)
```

```bash
node "$S/checkmath.js" research/syntropic-learning/article.md research/syntropic-learning/article.ru.md
```

```bash
node "$S/checkmermaid.js" research/syntropic-learning/article.md "$S" && node "$S/checkmermaid.js" research/syntropic-learning/article.ru.md
```

`checkmermaid.js` needs Playwright with a Chromium; Claude Code's cloud sessions have both preinstalled. Look at the
PNGs it writes to `$S`: a diagram can render and still be unreadable.

Version 1.1 passes all of it: 341 formulas in English and 342 in Russian, 0 errors; two diagrams in each language.

## Rules for an edit

* **Both languages, every time.** A change of substance goes into both sources in the same commit. Section numbers,
  equation numbers (1)–(21), Tables 1–7, Statements 1–3 and the order of citations stay identical; `build.py`
  checks all but the wording.
* **Citations only from `../paper.md`'s list**, which was checked against primary sources on 2026-12-16. A new work
  would have to go into that list, and `paper.md` is the owner's material (they write their own paper): ask the owner
  before touching it. Read a new work on its primary page before citing it.
* **Numbers about the pipeline check** come from `../smoke-2026-12-16/*.json`; Appendix C shows the arithmetic.
* **A new numbered equation** renumbers every later one and every reference to it, in both languages.
* **Claims follow the code.** Table 3 says what is implemented; if Syntropy or Neuronium changes, update Table 3, the
  abstract, the contributions, Limitations and the closing note together.
* **Russian terms:** валидационная выборка (validation set), закрытый тест (locked test), срез (slice), рабочая
  модель (Work Model), охранные условия (guards), распределение заслуг (credit assignment), якорные данные (anchor
  data). Formal register.
