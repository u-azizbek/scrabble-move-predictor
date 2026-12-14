# Third-party notices

This repository builds on the open-source project
[jheidel/scrabble-opencv](https://github.com/jheidel/scrabble-opencv) by Jeff Heidel,
released under the MIT License (full text below). The following parts come from it:

| In this repository | Origin in jheidel/scrabble-opencv |
|---|---|
| `data/raw/img_1.jpg` … `img_55.jpg` (board photos, renamed) | `scrabble_images/` |
| `data/training/` (labelled letter crops) | `vision/dataset/` |
| `src/board.py`, `src/scoring.py`, `src/scoreboard.py`, `src/configs.py` | top-level modules of the same names |
| `src/letter_finder.py`, `src/letter_model.py`, `src/blank_finder.py`, `src/perspective.py`, `src/util.py` | `vision/` (adapted) |
| `scrabble_vision/twl.py` (TWL06 dictionary as a compressed DAWG) | `twl.py` |

The `scrabble_vision/` package (v2 pipeline: board detection, tile detection, letter
classifier, rules engine, CLI), the tests, the evaluation script, the labels in
`data/labels/` and the course report were written for this project.

---

The MIT License (MIT)

Copyright (c) 2013 Jeff Heidel

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
