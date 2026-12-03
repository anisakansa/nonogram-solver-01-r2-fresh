// Nonogram solver, written from scratch in this session.
// Technique: exact line solving by forward/backward placement DP, propagated to a
// fixed point, then depth-first search that branches on whole lines (the line with
// the fewest consistent placements first). Fully deterministic: every budget is
// counted in work units (line solves / search nodes), never wall-clock or random.
// Reads puzzle.txt from MAKEFUN_INPUT_DIR, writes solution.txt per instance into
// MAKEFUN_OUTPUT_DIR (never a relative output/ path: the grader runs read-only).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty
const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const head = (lines[0] ?? '').trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// One puzzle's search engine. Scratch buffers are allocated once per puzzle and
// reused by every line solve, so no allocation happens inside the hot loop.
class Engine {
  p: Puzzle;
  w: number;
  h: number;
  maxL: number;
  maxK: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  ep: Int32Array;
  fp: Int32Array;
  canE: Uint8Array;
  canF: Uint8Array;
  cntF: Int32Array;
  cntB: Int32Array;
  fillCnt: Int32Array;
  work = 0; // line solves spent
  nodes = 0; // search nodes visited
  workBudget: number;
  nodeBudget: number;

  constructor(p: Puzzle, workBudget: number, nodeBudget: number) {
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.maxL = Math.max(p.w, p.h);
    let mk = 0;
    for (const c of p.rows) mk = Math.max(mk, c.length);
    for (const c of p.cols) mk = Math.max(mk, c.length);
    this.maxK = mk;
    const W1 = this.maxL + 1;
    this.fwd = new Uint8Array((mk + 1) * W1);
    this.bwd = new Uint8Array((mk + 1) * W1);
    this.ep = new Int32Array(this.maxL + 1);
    this.fp = new Int32Array(this.maxL + 1);
    this.canE = new Uint8Array(this.maxL);
    this.canF = new Uint8Array(this.maxL);
    this.line = new Int8Array(this.maxL);
    this.cntF = new Int32Array((mk + 1) * W1);
    this.cntB = new Int32Array((mk + 1) * W1);
    this.fillCnt = new Int32Array(this.maxL);
    this.workBudget = workBudget;
    this.nodeBudget = nodeBudget;
  }

  // Exact line solve on `cells` (length L, values U/F/E) against `clue`, in place.
  // Returns 0 = contradiction (no placement fits), 1 = consistent, no cell forced,
  // 2 = consistent and at least one cell forced. `cells` is only changed when the
  // return is 1 or 2; on 0 it may be partially changed, callers must not use it.
  solveLine(cells: Int8Array, clue: number[]): number {
    const L = cells.length;
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const ep = this.ep;
    const fp = this.fp;
    ep[0] = 0;
    fp[0] = 0;
    for (let i = 0; i < L; i++) {
      ep[i + 1] = ep[i] + (cells[i] === E ? 1 : 0);
      fp[i + 1] = fp[i] + (cells[i] === F ? 1 : 0);
    }
    const noE = (a: number, b: number): boolean => ep[b] - ep[a] === 0;
    const noF = (a: number, b: number): boolean => fp[b] - fp[a] === 0;
    // fwd[j*W1+i]: first j blocks fit inside cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && cells[i - 1] !== F) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noE(s, i)) {
            if (j === 1) {
              if (noF(0, s)) ok = 1;
            } else if (s >= 1 && cells[s - 1] !== F && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return 0;
    // bwd[j*W1+i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W1 + i] = noF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (cells[i] !== F && bwd[base + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noE(i, e)) {
            if (j === k - 1) {
              if (bwd[k * W1 + e] === 1) ok = 1;
            } else if (e < L && cells[e] !== F && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // canE[c]: some placement leaves c empty. canF[c]: some placement fills c.
    const canE = this.canE;
    const canF = this.canF;
    canE.fill(0, 0, L);
    canF.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (cells[c] === F) {
        canF[c] = 1;
        continue;
      }
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) {
          canE[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        let left: boolean;
        if (j === 0) left = noF(0, s);
        else left = s >= 1 && cells[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right: boolean;
        if (j === k - 1) right = noF(e, L);
        else right = e < L && cells[e] !== F && bwd[(j + 1) * W1 + e + 1] === 1;
        if (!right) continue;
        for (let c = s; c < e; c++) canF[c] = 1;
      }
    }
    let changed = false;
    for (let c = 0; c < L; c++) {
      if (cells[c] !== U) continue;
      const f = canF[c] === 1;
      const e = canE[c] === 1;
      if (!f && !e) return 0;
      if (f && !e) {
        cells[c] = F;
        changed = true;
      } else if (e && !f) {
        cells[c] = E;
        changed = true;
      }
    }
    return changed ? 2 : 1;
  }

  // Line solving to a fixed point on grid g. dR/dC mark the dirty rows/columns
  // (consumed in place). Returns 0 contradiction, 1 stuck (unknowns remain, or
  // work budget spent), 2 solved.
  propagate(g: Int8Array, dR: Uint8Array, dC: Uint8Array): number {
    const W = this.w;
    const H = this.h;
    for (let round = 0; round < 10000; round++) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!dR[y]) continue;
        dR[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = g[y * W + x]!;
          this.line[x] = v;
          if (v === U) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.workBudget) return 1;
        const r = this.solveLine(this.line.subarray(0, W), this.p.rows[y]!);
        if (r === 0) return 0;
        if (r === 2) {
          changed = true;
          for (let x = 0; x < W; x++) {
            if (this.line[x] !== g[y * W + x]) {
              g[y * W + x] = this.line[x]!;
              dC[x] = 1;
            }
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dC[x]) continue;
        dC[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = g[y * W + x]!;
          this.line[y] = v;
          if (v === U) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.workBudget) return 1;
        const r = this.solveLine(this.line.subarray(0, H), this.p.cols[x]!);
        if (r === 0) return 0;
        if (r === 2) {
          changed = true;
          for (let y = 0; y < H; y++) {
            if (this.line[y] !== g[y * W + x]) {
              g[y * W + x] = this.line[y]!;
              dR[y] = 1;
            }
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < g.length; i++) if (g[i] === U) return 1;
    return 2;
  }

  // ---- placement enumeration for one line (branching) ----
  // Enumerate placements of `clue` on `cells` (known F/E/U), up to `cap` of them.
  // Returns {count, placements}: count is capped at cap+1 when more exist.
  enumPlacements(cells: Int8Array, clue: number[], cap: number): { count: number; placements: Int8Array[] } {
    const L = cells.length;
    const k = clue.length;
    const placements: Int8Array[] = [];
    let count = 0;
    const cur = new Int8Array(L).fill(E);
    const minTail = new Int32Array(k + 1);
    minTail[k] = 0;
    for (let j = k - 1; j >= 0; j--) minTail[j] = minTail[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
    const rec = (j: number, pos: number): boolean => {
      // returns false when the caller should stop entirely (cap exceeded)
      if (count > cap) return false;
      if (j === k) {
        // Tail after the last block must hold no FILLED: pos is lastEnd+1, so
        // the tail starts at pos-1 (the cell right after the last block).
        const from = k === 0 ? 0 : pos - 1;
        for (let i = from; i < L; i++) if (cells[i] === F) return true;
        count++;
        if (count <= cap) placements.push(cur.slice());
        return true;
      }
      const len = clue[j]!;
      const last = L - minTail[j]!;
      for (let s = pos; s <= last; s++) {
        // gap [pos, s) must hold no FILLED; a FILLED in the gap kills every
        // later start too, so stop the loop.
        let ok = true;
        for (let i = pos; i < s; i++) if (cells[i] === F) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + len; i++) if (cells[i] === E) { ok = false; break; }
        if (!ok) continue;
        // The cell right after this block is the separator for the next block:
        // it must not be FILLED when another block follows.
        if (j + 1 < k && s + len < L && cells[s + len] === F) continue;
        for (let i = s; i < s + len; i++) cur[i] = F;
        const go = rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = E;
        if (!go) return false;
      }
      return true;
    };
    rec(0, 0);
    return { count, placements };
  }

  // Count the placements of `clue` on `cells` exactly (capped at INF), and fill
  // this.fillCnt[c] with how many of them fill cell c. Returns the total count.
  // Forward count: cntF[j*W1+i] = ways to place the first j blocks in [0, i).
  // Backward count: cntB[j*W1+i] = ways to place blocks j..k-1 in [i, L).
  countLine(cells: Int8Array, clue: number[]): number {
    const INF = 1000000000;
    const L = cells.length;
    const k = clue.length;
    const W1 = L + 1;
    const cntF = this.cntF;
    const cntB = this.cntB;
    const ep = this.ep;
    const fp = this.fp;
    ep[0] = 0;
    fp[0] = 0;
    for (let i = 0; i < L; i++) {
      ep[i + 1] = ep[i] + (cells[i] === E ? 1 : 0);
      fp[i + 1] = fp[i] + (cells[i] === F ? 1 : 0);
    }
    const noE = (a: number, b: number): boolean => ep[b] - ep[a] === 0;
    const noF = (a: number, b: number): boolean => fp[b] - fp[a] === 0;
    const cap = (v: number): number => (v > INF ? INF : v);
    for (let i = 0; i <= L; i++) cntF[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      cntF[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = cells[i - 1] !== F ? cntF[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) {
            if (noF(0, s)) v += 1;
          } else if (s >= 1 && cells[s - 1] !== F) {
            v += cntF[prev + s - 1]!;
          }
        }
        cntF[base + i] = cap(v);
      }
    }
    const total = cntF[k * W1 + L]!;
    for (let i = 0; i <= L; i++) cntB[k * W1 + i] = noF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      cntB[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = cells[i] !== F ? cntB[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) {
            if (cntB[k * W1 + e] === 1) v += 1;
          } else if (e < L && cells[e] !== F) {
            v += cntB[next + e + 1]!;
          }
        }
        cntB[base + i] = cap(v);
      }
    }
    const fillCnt = this.fillCnt;
    fillCnt.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        let left = 0;
        if (j === 0) left = noF(0, s) ? 1 : 0;
        else if (s >= 1 && cells[s - 1] !== F) left = cntF[j * W1 + s - 1]!;
        if (left === 0) continue;
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = noF(e, L) ? 1 : 0;
        else if (e < L && cells[e] !== F) right = cntB[(j + 1) * W1 + e + 1]!;
        if (right === 0) continue;
        const ways = Math.min(INF, left * right);
        for (let c = s; c < e; c++) fillCnt[c] = Math.min(INF, fillCnt[c]! + ways);
      }
    }
    return total;
  }

  // Pick the branch, cheaply: the row or column with the fewest unknown cells
  // (>0). Count that line's placements once (countLine fills this.fillCnt).
  // Small count (<= 24): branch on the whole line's placements; otherwise
  // branch on one cell of that line, the most balanced one (fill count closest
  // to half the placements), majority value first. Deterministic throughout.
  pickBranch(g: Int8Array):
    | { kind: 'line'; isRow: boolean; idx: number; placements: Int8Array[] }
    | { kind: 'cell'; cell: number; first: number }
    | null {
    const W = this.w;
    const H = this.h;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestUnk = Infinity;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === U) unk++;
      if (unk > 0 && unk < bestUnk) {
        bestUnk = unk;
        bestIsRow = true;
        bestIdx = y;
        if (unk === 1) break;
      }
    }
    if (bestUnk !== 1) {
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) if (g[y * W + x] === U) unk++;
        if (unk > 0 && unk < bestUnk) {
          bestUnk = unk;
          bestIsRow = false;
          bestIdx = x;
          if (unk === 1) break;
        }
      }
    }
    if (bestIdx < 0) return null;
    const L = bestIsRow ? W : H;
    const cells = new Int8Array(L);
    if (bestIsRow) {
      for (let x = 0; x < W; x++) cells[x] = g[bestIdx * W + x]!;
    } else {
      for (let y = 0; y < H; y++) cells[y] = g[y * W + bestIdx]!;
    }
    const clue = bestIsRow ? this.p.rows[bestIdx]! : this.p.cols[bestIdx]!;
    const total = this.countLine(cells, clue);
    if (total >= 2 && total <= 24) {
      const r = this.enumPlacements(cells, clue, 24);
      if (r.count >= 2 && r.count <= 24) {
        return { kind: 'line', isRow: bestIsRow, idx: bestIdx, placements: r.placements };
      }
    }
    if (total < 2) return null; // line has <2 placements but propagation left it: give up here
    // Cell branch on the best line: most balanced unknown cell, majority first.
    const fill = this.fillCnt;
    let cell = -1;
    let cellScore = Infinity;
    let cellFirst = F;
    for (let i = 0; i < L; i++) {
      const pos = bestIsRow ? bestIdx * W + i : i * W + bestIdx;
      if (g[pos] !== U) continue;
      const fc = fill[i]!;
      const score = Math.abs(2 * fc - total);
      if (score < cellScore) {
        cellScore = score;
        cell = pos;
        cellFirst = fc * 2 >= total ? F : E;
      }
    }
    if (cell < 0) return null;
    return { kind: 'cell', cell, first: cellFirst };
  }

  // Depth-first search from grid g (mutated by propagation only on copies below).
  // Returns a solved grid, or null when the budget is spent / no solution found.
  dfs(g0: Int8Array): Int8Array | null {
    const W = this.w;
    const H = this.h;
    const self = this;
    const visit = (g: Int8Array, dR: Uint8Array, dC: Uint8Array): Int8Array | null => {
      if (self.nodes >= self.nodeBudget || self.work >= self.workBudget) return null;
      self.nodes++;
      const st = self.propagate(g, dR, dC);
      if (st === 2) return g;
      if (st === 0) return null;
      if (self.nodes >= self.nodeBudget || self.work >= self.workBudget) return null;
      const br = self.pickBranch(g);
      if (!br) return null;
      if (br.kind === 'line') {
        for (const pl of br.placements) {
          const g2 = g.slice();
          const nR = new Uint8Array(H);
          const nC = new Uint8Array(W);
          if (br.isRow) {
            const y = br.idx;
            for (let x = 0; x < W; x++) {
              if (g2[y * W + x] === U) {
                g2[y * W + x] = pl[x]!;
                nC[x] = 1;
              }
            }
          } else {
            const x = br.idx;
            for (let y = 0; y < H; y++) {
              if (g2[y * W + x] === U) {
                g2[y * W + x] = pl[y]!;
                nR[y] = 1;
              }
            }
          }
          const r = visit(g2, nR, nC);
          if (r) return r;
          if (self.nodes >= self.nodeBudget || self.work >= self.workBudget) return null;
        }
        return null;
      }
      // Cell branch: try the majority value first, then the other.
      for (const v of [br.first, 3 - br.first]) {
        const g2 = g.slice();
        g2[br.cell] = v;
        const nR = new Uint8Array(H);
        const nC = new Uint8Array(W);
        nR[(br.cell / W) | 0] = 1;
        nC[br.cell % W] = 1;
        const r = visit(g2, nR, nC);
        if (r) return r;
        if (self.nodes >= self.nodeBudget || self.work >= self.workBudget) return null;
      }
      return null;
    };
    const dR = new Uint8Array(H).fill(1);
    const dC = new Uint8Array(W).fill(1);
    return visit(g0, dR, dC);
  }

  // Probing at the root: try each unknown cell both ways (propagation on a copy);
  // a value that contradicts is ruled out, cells both trials agree on are kept.
  // Runs at most `trialBudget` propagation trials. Returns 2 solved, 1 stuck, 0 contradiction.
  probeRoot(g: Int8Array, trialBudget: number): number {
    const W = this.w;
    const H = this.h;
    let trials = 0;
    for (let pass = 0; pass < 50; pass++) {
      let moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== U) continue;
        if (trials + 2 > trialBudget) return 1;
        const y = (cell / W) | 0;
        const x = cell % W;
        const results: { st: number; grid: Int8Array }[] = [];
        let solved: Int8Array | null = null;
        for (const v of [F, E]) {
          const g2 = g.slice();
          g2[cell] = v;
          const dR = new Uint8Array(H);
          const dC = new Uint8Array(W);
          dR[y] = 1;
          dC[x] = 1;
          trials++;
          const st = this.propagate(g2, dR, dC);
          if (st === 2) {
            solved = g2;
            break;
          }
          results.push({ st, grid: g2 });
          if (this.work >= this.workBudget) return 1;
        }
        if (solved) {
          g.set(solved);
          return 2;
        }
        if (results.length !== 2) continue;
        const a = results[0]!;
        const b = results[1]!;
        if (a.st === 0 && b.st === 0) return 0;
        if (a.st === 0) {
          g.set(b.grid);
          moved = true;
        } else if (b.st === 0) {
          g.set(a.grid);
          moved = true;
        } else {
          // Cells both trials agree on are forced; re-propagate only when this
          // cell's agreement actually set something (not on the pass flag).
          let changed = false;
          for (let i = 0; i < g.length; i++) {
            if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
              g[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            const dR = new Uint8Array(H).fill(1);
            const dC = new Uint8Array(W).fill(1);
            const st = this.propagate(g, dR, dC);
            if (st === 2) return 2;
            if (st === 0) return 0;
          }
        }
      }
      if (!moved) break;
    }
    return 1;
  }
}

// Solve one puzzle. Budgets scale with area so big puzzles get real search time
// while the whole set stays far inside the 60 s wall (measured locally).
function solvePuzzle(p: Puzzle): Int8Array {
  const area = p.w * p.h;
  // Work budget: generous on small/mid puzzles (probing needs it), tight on the
  // 60+ ones (they do not solve within any affordable budget; fail fast so the
  // whole set stays far inside the 60 s wall).
  const workBudget = area <= 2500 ? 150000 + 40 * area : 40000 + 5 * area;
  const nodeBudget = area <= 2500 ? 20000 + area : 800;
  const eng = new Engine(p, workBudget, nodeBudget);
  const g = new Int8Array(area);
  const dR = new Uint8Array(p.h).fill(1);
  const dC = new Uint8Array(p.w).fill(1);
  let st = eng.propagate(g, dR, dC);
  if (st === 2) return g;
  if (st === 1) {
    // Probing at the root only (full passes): trial values that contradict are
    // ruled out, agreement cells are kept. This is what cracks the mid-size
    // puzzles; probing again inside DFS costs more than it gains, and a full
    // probe pass on a 60+ grid determines almost nothing, so it is capped
    // small there. The DFS then finishes the (nearly determined) grid.
    const trialBudget = area <= 2500 ? Infinity : 120;
    const pr = eng.probeRoot(g, trialBudget);
    if (pr === 2) return g;
  }
  const solved = eng.dfs(g);
  if (solved) return solved;
  // Fallback: best partial grid so far (unknowns written as '.'), always valid.
  return g;
}

function gridText(g: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += g[y * w + x] === F ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  const jobs: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
      jobs.push({ id, p: parsePuzzle(text) });
    } catch {
      // not an instance directory; skip
    }
  }
  // Easy-first: smallest puzzles first, so sure points are banked before the
  // hard ones consume the budget.
  jobs.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));
  for (const { id, p } of jobs) {
    let out: string;
    try {
      out = gridText(solvePuzzle(p), p.w, p.h);
    } catch {
      out = Array.from({ length: p.h }, () => '.'.repeat(p.w)).join('\n') + '\n';
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), out);
  }
}

main();
