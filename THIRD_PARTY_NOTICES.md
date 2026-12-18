# Third-party notices

## Forma

Nova Desktop links the upstream Rust library `forma-core` 0.4.5.

- Upstream source: https://github.com/wrong-nebula/forma
- Commit: `20fd619dc243f4e904d3c71c2d15c256ec667dbd`
- Local upstream tree: `vendor/forma` (complete tracked source at that commit, unmodified)
- Upstream license: GPL-3.0-or-later, as declared in its workspace manifest.
  The GPL text is included in `vendor/forma/LICENSE`.
- Registry dependencies and their included licenses are in `vendor/registry`.
  Nova's `Cargo.lock` pins the dependency versions used by the desktop build.

The local executable links Forma into the same program. Before distributing
that executable, check and satisfy the GPL requirements for the combined work,
including compatible licensing, notices and corresponding source. See the
[GNU GPL FAQ on linking](https://www.gnu.org/licenses/gpl-faq.html#LinkingWithGPL).

## Basalt

Nova Round 9 (December 2026) adapts techniques and code structure from Basalt:

- Upstream source: https://github.com/jesdga95/basalt
- License: MIT License, Copyright (c) 2026 Jesús Gulfo
- Adapted parts: the prompt-lookup suffix drafter and the speculative
  controller (`src/spec.rs`, from `src/spec/suffix_drafter.cpp` and
  `src/spec/controller.cpp`); the 45% page-locked RAM roof on WDDM and the
  idea of keeping VRAM-resident experts in RAM and lending expert VRAM to
  prompt processing (from `src/core/expert_source_complement.cpp` and PR #2730).
  No Basalt CUDA kernels are used (Basalt targets sm_120 / NVFP4; Nova runs
  Q8_0 on sm_89).

MIT License text (from the Basalt repository):

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
