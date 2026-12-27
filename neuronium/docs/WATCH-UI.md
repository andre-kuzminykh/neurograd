# The page of the graphs: its design

What `neuronium watch` looks like and how it behaves (NG-1405). The owner chose the interface; this file
has its numbers, so that nobody needs the place it came from. **State: see the table at the end.** The engine part is
done: patches of operations (NG-1402), the page and its stream (NG-1403), files and pages (NG-1404).

One page, two views of the same work, with a switch (a pill at the top centre): **operations** and **files**. Both are
live, both can be a recording, both follow the time line. Everything is a graph, and the graph is rebuilt as the work
goes.

## The look

Plain ground: no dots, shadows, blur or glow. A violet to orange gradient only for the light that runs and for the
avatar. No text under 12 px. Only `transform`, `opacity` and the dash of a line are animated; under
`prefers-reduced-motion` nothing moves. Font: Montserrat 400/600/700 named first in a system stack (nothing is loaded).

| Token | Light | Dark |
|---|---|---|
| ground · surface | `#f4f3f8` · `#ffffff` | `#0a0a0f` · `#15151b` |
| heading · text · dim | `#0f172a` · `#1e293b` · `#475569` | `#ffffff` · `#e5e7eb` · `#94a3b8` |
| violet (AI) · its light one | `#8854f3` · `#6b3fd4` | `#8854f3` · `#a071ff` |
| orange · its ink · a person | `#f97316` · `#b45309` · `#ea580c` | `#f97316` · `#fb923c` · `#f97316` |
| code and tools · a line | `#7f889a` · `#a49dbc` | `#a7afbf` · `#544d6b` |
| name of a frame · quiet · strong line | `#4a4560` · `#6b6580` · `#c8c2dc` | `#b1b0bc` · `#7f7e8b` · `#3b3b47` |
| hover | `rgba(0,0,0,.06)` | `rgba(255,255,255,.08)` |

Edge = heading 14 %, line = heading 20 %, soft = violet 30 %, soft ink = light violet 55 % in heading. Easing
`cubic-bezier(.22,1,.36,1)`, for the camera `cubic-bezier(.2,.8,.2,1)`.

## The graph of operations

**Who does it** gives the colour: a model, a plan, a sub-agent, a check, a lesson: violet; the task, a person's words, a
question, a yes: orange; a tool or code: grey.

**A card:** 214 × 54, edge 2 px of the doer's colour, radius 10, mark 19 px, name 12.5 px/600 whole (more lines make the
card taller), a ring 9 px at each end where lines come in and go out. A person's card has an orange ground (10 %). States:
*waiting* and *skipped*: the edge in the colour of lines; *running*: a light (violet to orange) runs round the card,
1.7 s a turn, on a ring 7 px outside; *just done*: a ring that fades in 1.3 s; *waits for a person*, *failed*: an orange
outline 2 px, 3 px away; *picked*: a violet one. `×3` above the card: tried three times.

**Frames are the chapters of the work,** from left to right and on to the next row like lines of text: *preparation*
(memory, search, method, plan) → *work* → *check* → a new frame for every rebuild that added steps, named by its reason
(*the plan's next part*, *sent back by the check*, *rebuilt after your words*) with its plan and the steps it added →
*other ways* → the answer; *learning* last. The task and the answer have no frame, nor has a chapter of one step. A
repair stays in the frame of its step. Where the tool loop works by a list of steps, each step is a chapter with what was
done for it, *Step 2 of 5*; those ahead stand after the one that works, one card each, joined in their order, and one
dropped from the list stays where it stood, struck through. What sums up the history stands where the work was. A sub-agent's work is a frame inside, under the card of its step, folded by a
press. A frame: edge 1 px, radius 18, ground heading 3 %, name 12 px/600 at 14/10; insides 26 at the sides, 48 above, 34
below.

**Layout.** Steps of a chapter stand in columns by layer (gap 60, a line's words need 96, between rows 30). Try 2…n
columns a row: `k = min(1, width/w, height/h)`, worth `k − rows × .03 − (k < .93 ? .2 : 0)`; the best with k ≥ .8, else
read as a page from its beginning. Lines run straight ahead, bend between columns; those that go on to another row or
back run in a lane under the row with corners of radius 14. A line 1.8 px; one that leads back is dashed `5 5` and has
the only arrow. Along the line the work came by runs a light, a dot of radius 4, 1.3 s. On a phone: one column, names
at the left of a frame's head.

**The camera** shows the whole when it fits at ≥ .8, else the beginning, and follows the running step; a hand on it
stops that; *fit* pressed again gives the former view back. Zoom .3–1.6, wheel pans, Ctrl and wheel zooms, a throw goes
on and slows down.

## The graph of files

Files are dots, folders are hubs (pages of the web gather round their site), on a `<canvas>`. Data: `GET /v1/files` and
the `file` patches up to the moment shown; a recording has only what the run touched.

* **Forces:** start on a golden-angle spiral (spread 14, angle π(3−√5)); repulsion 1450 cut at 100 (floor of d² 25) with
  a grid; a link 46 long, strength .06; gravity .018; friction .62; speed ≤ 32; alpha decays .0227 to .004; ≤ 6 ms of
  ticks a frame, 24 before the first picture. A graph that grew by few keeps its places and its camera; a new dot starts
  26 beside what it is linked to.
* **Dots:** radius `max(1.8, (3 + min(2.4, √degree/2)) × k^.55)`. Colours (dark / light): document `#e5e7eb` / `#334155`,
  another thing `#94a3b8` / `#64748b`, folder `#6f6887` / `#8b84a3`, read `#a071ff` / `#6b3fd4`.
* **Lines** 1 px: file to folder 10 %, file to file 21 %, between files read one after another violet 32 %, being walked
  50 %, of the dot pointed at 60 %, the others then 5 %.
* **What the task does shows:** a file being read fills with violet while a ring settles on it (from 12 to 4 px outside),
  and stays violet when read; one written has a ring from violet to orange. The camera goes to what is read (.42–.62 s)
  and back to the whole when the reading ends, unless a hand moved it.
* **Names** 12.5 px, at most 40 characters, as many as fit (4 … 40 by the zoom): being read, pointed at, picked, their
  neighbours, then the best connected; on the first free side; the most important ones may stand outside the cloud with a
  hairline to their dot. While something is read only its names are shown.
* **Hands:** drag the ground, the wheel zooms to the pointer, a dot can be dragged, a press picks a dot and opens it.

**The panel at the left** (320 px, a sheet on a phone): the title, a search field, the tree. Folders before files, by
name; a folder shows its 12 newest files and a line *N earlier files…*; rows 36 px (44 for a finger), radius 10, one
level 22 px with a guide line; the picked row soft violet; a dot on a file the task changed, and how many on its folder.
Keys: ↑↓ → ← Home End Enter; roles `tree` and `treeitem`.

**A file opens as a paper** over the graph: at most 54 rem, radius 20, edge 1 px, a head of 3.5 rem with the name and ×,
text 16 px. Markdown is drawn (headings, lists, tables, code, bold, `http(s)` links), a `.csv` is a table (its first 500
rows), code is monospace, a picture is drawn on a canvas; anything else is named. A text that was cut says so.

## Beside and below

At the right foot a column `min(28rem, 36vw)`: the person's words in a bubble, a card (edge 1 px, radius 20, a disc with
the gradient and the name of what works; what it does now, or the answer, or the picked step: what it takes and gives,
its files, log, thoughts), and the line for a task or words to add (58 px high, radius 28). *Works* is a gleam over dim
letters. Zoom pill at the left foot (+, −, fit). The time line with the bars of the operations and the marks of the
rebuilds stays: it is ours, and what others do not have.

Kept from the page as it is: live and recording, the time line and its pace, nested runs, a yes or an answer given in
the step that waits, thoughts as a graph, words added to the work, 👍 👎 🔀, dropped steps, the banner of a rebuild, two
languages, the token's door, one file without a library or a request to another host (`tests/test_watch.py` holds it to
that).

**A run that was gone on with** after it had stopped is one graph: what was done stays as it stood, what was under way is
ahead again, and a chapter "Continued after an interruption" says how long nothing was done. That time is not counted: the
clock of the page stands with the work. An action cut short is asked about in its own node.

## State

| Part | State |
|---|---|
| Patches, stream, recording, `file` patches, `GET /v1/files`, `/v1/files/content` | done |
| The graph of operations in this look: cards, chapters, light, camera, the card at the right (`web/graph.js`, `graph.css`) | done |
| The view of files: map, tree, paper (`web/files.js`) | done |
| A throw of the camera that goes on and slows down; the light along the line that leads back; a file changed on the page itself | not done |

Scripts to see it: `tests/page/` (`demo.py`: a scripted engine that takes a minute and shows everything the graph can show,
live or as a file; `steps.py`: the tool loop with its list; `stopped.py`: a plan whose process dies and which goes on;
pictures of the page by a browser, and `live.js`, which gives a task, allows a step, opens files).
