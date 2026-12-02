// Nonogram solver: exact line solving (dynamic programming over block
// placements) to a fixed point, full probing, and depth-first search for
// the small puzzles; belief propagation with decimation for the large ones,
// where line solving alone settles almost nothing, finished by the same
// exact search from the decimated grid. One file, plain JavaScript, no
// clocks and no randomness: every budget is counted in work (line solves,
// search nodes, propagation rounds and iterations), so two runs write the
// same bytes. Reads /input/<id>/puzzle.txt (or MAKEFUN_INPUT_DIR) and
// writes /output/<id>/solution.txt (or MAKEFUN_OUTPUT_DIR).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle, in line solves, scaled by puzzle size.
const BUDGET = (cells) => Math.min(900000, 40000 + 160 * cells);
// Puzzles above this size go to belief propagation first; the exact search
// alone cannot climb out of a nearly untouched grid there.
const BP_MIN_CELLS = 2500;
// Hand the decimated grid to the exact search once this few cells are left.
const DFS_HANDOFF = 300;

// ---------- line solver ----------
// Reusable scratch, grown on demand. solveLine answers whether `cells`
// (values UNK/FIL/EMP, length L) can satisfy `clue` (block lengths) and, if
// so, writes into `out` the value every consistent placement agrees on
// (UNK where placements disagree). Returns 1 on consistent, 0 on clash.
let SCR = null;
function scratch(L, k) {
  if (!SCR || SCR.L < L || SCR.k < k) {
    SCR = {
      L, k,
      preE: new Int32Array(L + 1),
      preF: new Int32Array(L + 1),
      fwd: new Uint8Array((k + 1) * (L + 1)),
      bwd: new Uint8Array((k + 1) * (L + 2)),
      canE: new Uint8Array(L),
      canF: new Uint8Array(L),
      fillMark: new Int32Array(L + 1),
    };
  }
  return SCR;
}

function solveLine(cells, clue, out) {
  const L = cells.length;
  const k = clue.length;
  const s = scratch(L, k);
  const { preE, preF, fwd, bwd, canE, canF, fillMark } = s;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (cells[i] === EMP ? 1 : 0);
    preF[i + 1] = preF[i] + (cells[i] === FIL ? 1 : 0);
  }
  const hasEmpty = (a, b) => preE[b] - preE[a] > 0;
  const hasFilled = (a, b) => preF[b] - preF[a] > 0;
  // fwd[j][i]: first j blocks fit inside the first i cells.
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = hasFilled(0, i) ? 0 : 1;
  // fwd[j][0] is never written by the loop below (no cells to place j >= 1
  // blocks in); the scratch is reused across calls, so set it explicitly.
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && cells[i - 1] !== FIL) ok = 1;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && !hasEmpty(st, i)) {
          if (j === 1) ok = fwd[st] ? 1 : 0;
          else if (st >= 1 && cells[st - 1] !== FIL && fwd[prev + st - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return 0;
  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  const BW = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * BW + i] = hasFilled(i, L) ? 0 : 1;
  // bwd[j][L] is never written by the loop below (no cells left to place
  // blocks j < k in); set it explicitly for the same reason.
  for (let j = 0; j < k; j++) bwd[j * BW + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * BW;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FIL && bwd[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && !hasEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * BW + e] ? 1 : 0;
          else if (e < L && cells[e] !== FIL && bwd[(j + 1) * BW + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  canE.fill(0);
  canF.fill(0);
  fillMark.fill(0);
  for (let c = 0; c < L; c++) {
    if (cells[c] === FIL) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * BW + c + 1]) { canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (hasEmpty(st, st + len)) continue;
      const left = j === 0
        ? !!fwd[st]
        : (st >= 1 && cells[st - 1] !== FIL && !!fwd[j * W + st - 1]);
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1
        ? !!bwd[k * BW + e]
        : (e < L && cells[e] !== FIL && !!bwd[(j + 1) * BW + e + 1]);
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (run > 0) canF[c] = 1;
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] !== UNK) { out[c] = cells[c]; continue; }
    if (canF[c] && canE[c]) out[c] = UNK;
    else if (canF[c]) out[c] = FIL;
    else if (canE[c]) out[c] = EMP;
    else return 0;
  }
  return 1;
}

// ---------- puzzle helpers ----------
// The block lengths of one solved line.
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FIL) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Whether a fully known line matches its clue.
function lineMatches(cells, clue) {
  return sameClue(lineClue(cells), clue);
}

function verify(p, grid) {
  const { W, H, rows, cols } = p;
  for (let y = 0; y < H; y++) {
    if (!lineMatches(grid.subarray(y * W, (y + 1) * W), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!lineMatches(col, cols[x])) return false;
  }
  return true;
}

// ---------- propagation ----------
// Line solving to a fixed point, in place. Only lines flagged dirty are
// solved; a solved line flags the crossing lines dirty. Counts line solves
// as work and stops at the budget. Returns {status, work} with status one
// of 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(p, grid, budget, dirtyR, dirtyC) {
  const { W, H, rows, cols } = p;
  const rD = dirtyR ?? new Uint8Array(H).fill(1);
  const cD = dirtyC ?? new Uint8Array(W).fill(1);
  const rBuf = new Int8Array(W);
  const rOut = new Int8Array(W);
  const cBuf = new Int8Array(H);
  const cOut = new Int8Array(H);
  let work = 0;
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rBuf[x] = grid[y * W + x];
        if (!rBuf[x]) unk++;
      }
      if (!unk) {
        if (!lineMatches(rBuf, rows[y])) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'budget', work };
      if (!solveLine(rBuf, rows[y], rOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rOut[x] !== rBuf[x]) {
          grid[y * W + x] = rOut[x];
          cD[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        cBuf[y] = grid[y * W + x];
        if (!cBuf[y]) unk++;
      }
      if (!unk) {
        if (!lineMatches(cBuf, cols[x])) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'budget', work };
      if (!solveLine(cBuf, cols[x], cOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (cOut[y] !== cBuf[y]) {
          grid[y * W + x] = cOut[y];
          rD[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (!grid[i]) return { status: 'stuck', work };
  }
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

// ---------- probing ----------
// Try every unknown cell both ways: a value that contradicts is ruled out,
// cells both trials agree on are forced. Repeats until a full pass moves
// nothing. A trial that ends solved settles the puzzle at once.
function probe(p, grid, budget) {
  let work = 0;
  for (;;) {
    const r = propagate(p, grid, budget - work);
    work += r.work;
    if (r.status !== 'stuck') return { status: r.status, work };
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNK) continue;
      const y = (cell / p.W) | 0;
      const x = cell % p.W;
      const trials = [];
      for (const v of [FIL, EMP]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(p.H);
        const dc = new Uint8Array(p.W);
        dr[y] = 1;
        dc[x] = 1;
        const rr = propagate(p, g, budget - work, dr, dc);
        work += rr.work;
        if (rr.status === 'solved') {
          grid.set(g);
          return { status: 'solved', work };
        }
        if (rr.status === 'budget') return { status: 'budget', work };
        trials.push({ status: rr.status, grid: g });
      }
      const [a, b] = trials;
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        let ch = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNK && a.grid[i] !== UNK && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            ch = true;
          }
        }
        if (ch) moved = true;
      }
      if (work > budget) return { status: 'budget', work };
    }
    if (!moved) return { status: 'stuck', work };
  }
}

// ---------- search ----------
// Branch on the first unknown cell of the line (row or column) with the
// fewest unknown cells. Filled is tried first: planted densities are near
// one half, so neither value deserves a strong prior.
function branchCell(p, grid) {
  const { W, H } = p;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (!grid[y * W + x]) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (!grid[y * W + x]) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// Depth-first search from `start` (or an empty grid): full probing at the
// root, a one-cell lookahead at shallow nodes, plain propagation deeper.
// {solution, work, nodes, exhausted}.
function search(p, budget, nodeCap, start) {
  const grid = start ? start.slice() : new Int8Array(p.W * p.H);
  const state = { work: 0, nodes: 0, out: false };
  const rec = (g, depth) => {
    if (state.out) return null;
    if (state.nodes >= nodeCap) { state.out = true; return null; }
    state.nodes++;
    let r;
    if (depth === 0) {
      // Full probing at the root: it settles most of what line solving
      // leaves open, so the tree below stays small.
      r = probe(p, g, budget - state.work);
    } else if (depth <= 2) {
      // One cheap lookahead at shallow nodes: try the branch cell both
      // ways on copies; a contradicting value is ruled out at once.
      r = propagate(p, g, budget - state.work);
      if (r.status === 'stuck') {
        const cell = branchCell(p, g);
        if (cell >= 0) {
          const y = (cell / p.W) | 0;
          const x = cell % p.W;
          for (const v of [FIL, EMP]) {
            const t = g.slice();
            t[cell] = v;
            const dr = new Uint8Array(p.H);
            const dc = new Uint8Array(p.W);
            dr[y] = 1;
            dc[x] = 1;
            const tr = propagate(p, t, budget - state.work, dr, dc);
            state.work += tr.work;
            if (tr.status === 'solved') return t;
            if (tr.status === 'contradiction') {
              g[cell] = v === FIL ? EMP : FIL;
              const rr = propagate(p, g, budget - state.work);
              state.work += rr.work;
              r = rr;
              break;
            }
            if (tr.status === 'budget') { state.out = true; return null; }
          }
        }
      }
    } else {
      r = propagate(p, g, budget - state.work);
    }
    state.work += r.work;
    if (state.work >= budget) state.out = true;
    if (r.status === 'solved') return g;
    if (r.status !== 'stuck' || state.out) return null;
    const cell = branchCell(p, g);
    if (cell < 0) return null;
    for (const v of [FIL, EMP]) {
      const g2 = g.slice();
      g2[cell] = v;
      const s = rec(g2, depth + 1);
      if (s) return s;
      if (state.out) return null;
    }
    return null;
  };
  const solution = rec(grid, 0);
  return { solution, work: state.work, nodes: state.nodes, exhausted: state.out };
}

// ---------- belief propagation ----------
// Sum-product over a line's placements. a[c] is the incoming probability
// that cell c is filled (from the other factor); b[c] = 1 - a[c]. A cell
// fixed by decimation is passed as a[c] === 0 (fixed empty) or b[c] === 0
// (fixed filled), which conditions the placements on it. Writes the
// factor's belief about each cell into msgFIL/msgEMP (normalized) and
// returns 1, or 0 when no placement has positive weight (contradiction).
let BP = null;
function bpScratch(L, k, maxLen) {
  if (!BP || BP.L < L || BP.k < k || BP.maxLen < maxLen) {
    BP = {
      L, k, maxLen,
      prodA: new Float64Array((L + 1) * (maxLen + 1)),
      F: new Float64Array((k + 1) * (L + 1)),
      B: new Float64Array((k + 1) * (L + 2)),
      diff: new Float64Array(L + 1),
    };
  }
  return BP;
}

function factorMessages(clue, a, b, msgFIL, msgEMP) {
  const L = a.length;
  const k = clue.length;
  let maxLen = 0;
  for (const v of clue) if (v > maxLen) maxLen = v;
  const s = bpScratch(L, k, maxLen);
  const { prodA, F, B, diff } = s;
  const ML = maxLen + 1;
  for (let st = 0; st < L; st++) {
    let pr = 1;
    for (let len = 1; len <= maxLen && st + len <= L; len++) {
      pr *= a[st + len - 1];
      prodA[st * ML + len] = pr;
    }
  }
  const W = L + 1;
  const BW = L + 2;
  let pr = 1;
  for (let i = 0; i <= L; i++) { F[i] = pr; if (i < L) pr *= b[i]; }
  for (let j = 1; j <= k; j++) F[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = F[base + i - 1] * b[i - 1];
      const st = i - len;
      if (st >= 0) {
        let add = 0;
        if (j === 1) add = F[st] * prodA[st * ML + len];
        else if (st >= 1) add = F[prev + st - 1] * b[st - 1] * prodA[st * ML + len];
        v += add;
      }
      F[base + i] = v;
    }
    let mx = 0;
    for (let jj = 0; jj <= j; jj++) {
      for (let i = 0; i <= L; i++) {
        const v = F[jj * W + i];
        if (v > mx) mx = v;
      }
    }
    if (mx > 0 && (mx > 1e100 || mx < 1e-100)) {
      for (let jj = 0; jj <= j; jj++) {
        for (let i = 0; i <= L; i++) F[jj * W + i] /= mx;
      }
    }
  }
  if (F[k * W + L] === 0) return 0;
  pr = 1;
  for (let i = L; i >= 0; i--) { B[k * BW + i] = pr; if (i > 0) pr *= b[i - 1]; }
  for (let j = 0; j < k; j++) B[j * BW + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * BW;
    for (let i = L - 1; i >= 0; i--) {
      let v = B[base + i + 1] * b[i];
      const e = i + len;
      if (e <= L) {
        let add = 0;
        if (j === k - 1) add = B[k * BW + e] * prodA[i * ML + len];
        else if (e < L) add = B[(j + 1) * BW + e + 1] * b[e] * prodA[i * ML + len];
        v += add;
      }
      B[base + i] = v;
    }
    let mx = 0;
    for (let jj = j; jj <= k; jj++) {
      for (let i = 0; i <= L; i++) {
        const v = B[jj * BW + i];
        if (v > mx) mx = v;
      }
    }
    if (mx > 0 && (mx > 1e100 || mx < 1e-100)) {
      for (let jj = j; jj <= k; jj++) {
        for (let i = 0; i <= L; i++) B[jj * BW + i] /= mx;
      }
    }
  }
  diff.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      let left;
      if (j === 0) left = F[st];
      else if (st >= 1) left = F[j * W + st - 1] * b[st - 1];
      else continue;
      const e = st + len;
      let right;
      if (j === k - 1) right = B[k * BW + e];
      else if (e < L) right = B[(j + 1) * BW + e + 1] * b[e];
      else continue;
      const v = left * right * prodA[st * ML + len];
      diff[st] += v;
      diff[e] -= v;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    let mf;
    let me;
    if (a[c] === 0) { mf = 0; me = 1; }
    else if (b[c] === 0) { mf = 1; me = 0; }
    else {
      mf = run / a[c];
      me = 0;
      for (let j = 0; j <= k; j++) me += F[j * W + c] * B[j * BW + c + 1];
    }
    const tot = mf + me;
    if (tot === 0) { msgFIL[c] = 0.5; msgEMP[c] = 0.5; }
    else { msgFIL[c] = mf / tot; msgEMP[c] = me / tot; }
  }
  return 1;
}

// Belief propagation with decimation for the large puzzles. Each round:
// line-solve the fixed cells, run message passing (warm-started, damped),
// then fix the most confident cells (marginal beyond 0.99, at most 500 a
// round). Once few cells are left, the exact search finishes. A batch that
// turns out wrong is undone from the snapshot taken before it. Returns a
// solved grid, or null.
function bpSolve(p, dfsBudget) {
  const { W, H, rows, cols } = p;
  const fixed = new Int8Array(W * H);
  const grid = new Int8Array(W * H);
  const rMsg = new Float64Array(W * H).fill(0.5);
  const cMsg = new Float64Array(W * H).fill(0.5);
  const a = new Float64Array(Math.max(W, H));
  const b = new Float64Array(Math.max(W, H));
  const mF = new Float64Array(Math.max(W, H));
  const mE = new Float64Array(Math.max(W, H));
  const clamp = (v) => (v < 1e-9 ? 1e-9 : v > 1 - 1e-9 ? 1 - 1e-9 : v);
  // Try the exact search from a stack of grids, most fixed first. A grid
  // that contradicts (a wrong decimation) is skipped fast; a grid the
  // search exhausts on is the deepest one worth trying, so stop there.
  const finishStack = (grids) => {
    for (const g of grids) {
      const r = search(p, dfsBudget, 600, g);
      if (r.solution) return r.solution;
      if (r.exhausted) break;
    }
    return null;
  };
  const runBP = (iters) => {
    for (let it = 0; it < iters; it++) {
      let maxCh = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const f = fixed[y * W + x];
          if (f === FIL) { a[x] = 1; b[x] = 0; }
          else if (f === EMP) { a[x] = 0; b[x] = 1; }
          else { a[x] = clamp(cMsg[y * W + x]); b[x] = 1 - a[x]; }
        }
        if (!factorMessages(rows[y], a.subarray(0, W), b.subarray(0, W), mF.subarray(0, W), mE.subarray(0, W))) return 0;
        for (let x = 0; x < W; x++) {
          if (fixed[y * W + x]) continue;
          const nv = 0.5 * rMsg[y * W + x] + 0.5 * clamp(mF[x]);
          const ch = Math.abs(nv - rMsg[y * W + x]);
          if (ch > maxCh) maxCh = ch;
          rMsg[y * W + x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const f = fixed[y * W + x];
          if (f === FIL) { a[y] = 1; b[y] = 0; }
          else if (f === EMP) { a[y] = 0; b[y] = 1; }
          else { a[y] = clamp(rMsg[y * W + x]); b[y] = 1 - a[y]; }
        }
        if (!factorMessages(cols[x], a.subarray(0, H), b.subarray(0, H), mF.subarray(0, H), mE.subarray(0, H))) return 0;
        for (let y = 0; y < H; y++) {
          if (fixed[y * W + x]) continue;
          const nv = 0.5 * cMsg[y * W + x] + 0.5 * clamp(mF[y]);
          const ch = Math.abs(nv - cMsg[y * W + x]);
          if (ch > maxCh) maxCh = ch;
          cMsg[y * W + x] = nv;
        }
      }
      if (maxCh < 1e-4) return 1;
    }
    return 1;
  };
  let snapshot = fixed.slice();
  const snaps = [];
  for (let round = 0; round < 15; round++) {
    grid.set(fixed);
    const pr = propagate(p, grid, 1000000000);
    if (pr.status === 'solved') return grid;
    if (pr.status === 'contradiction') return finishStack([snapshot, ...snaps.slice().reverse()]);
    for (let i = 0; i < grid.length; i++) if (grid[i]) fixed[i] = grid[i];
    let unk = 0;
    for (let i = 0; i < fixed.length; i++) if (!fixed[i]) unk++;
    if (unk <= DFS_HANDOFF) return finishStack([fixed, ...snaps.slice().reverse()]);
    snapshot = fixed.slice();
    snaps.push(snapshot);
    if (!runBP(30)) return finishStack([snapshot, ...snaps.slice().reverse()]);
    const toFix = [];
    for (let i = 0; i < fixed.length; i++) {
      if (fixed[i]) continue;
      const r = rMsg[i];
      const c = cMsg[i];
      const marg = (r * c) / (r * c + (1 - r) * (1 - c));
      toFix.push([Math.abs(marg - 0.5), i, marg]);
    }
    toFix.sort((u, v) => v[0] - u[0] || u[1] - v[1]);
    // Fix the most confident cells. A batch can hold a cell belief
    // propagation got wrong; a contradiction is caught by the next round's
    // propagation and the search then retries from the saved snapshots.
    let nFix = 0;
    for (const [d, i, marg] of toFix) {
      if (d < 0.4999 || nFix >= 200) break;
      fixed[i] = marg > 0.5 ? FIL : EMP;
      nFix++;
    }
    if (nFix === 0) {
      // Tail: nothing is near-certain; fix a few of the most confident
      // cells anyway so the next propagation has something to work with.
      const n = Math.min(5, toFix.length);
      for (let t = 0; t < n; t++) {
        const [d, i, marg] = toFix[t];
        if (d < 0.30) break;
        fixed[i] = marg > 0.5 ? FIL : EMP;
        nFix++;
      }
      if (nFix === 0) return finishStack([fixed, ...snaps.slice().reverse()]);
    }
  }
  grid.set(fixed);
  const pr = propagate(p, grid, 1000000000);
  if (pr.status === 'solved') return grid;
  return finishStack([(pr.status === 'contradiction' ? snapshot : fixed), ...snaps.slice().reverse()]);
}

// ---------- driver ----------
// puzzle.txt: "<width> <height>", then one clue line a row, then one a
// column; an empty line's clue is "0". A clue line holds block lengths
// separated by single spaces.
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function render(p, grid) {
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === FIL ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function solveInstance(id) {
  const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const cells = p.W * p.H;
  const budget = BUDGET(cells);
  let solution = null;
  if (cells <= BP_MIN_CELLS) {
    solution = search(p, budget, 600, null).solution;
    if (!solution) solution = bpSolve(p, budget);
  } else {
    solution = bpSolve(p, budget);
    if (!solution) solution = search(p, budget, 600, null).solution;
  }
  const grid = solution ?? new Int8Array(cells);
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), render(p, grid));
}

function main() {
  const ids = readdirSync(IN_DIR).sort((a, b) => {
    const pa = parsePuzzle(readFileSync(join(IN_DIR, a, 'puzzle.txt'), 'utf8'));
    const pb = parsePuzzle(readFileSync(join(IN_DIR, b, 'puzzle.txt'), 'utf8'));
    return pa.W * pa.H - pb.W * pb.H || (a < b ? -1 : 1);
  });
  for (const id of ids) {
    try {
      solveInstance(id);
    } catch {
      // Never let one bad instance stop the rest: write a format-valid
      // all-empty grid for it instead.
      try {
        const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
        const p = parsePuzzle(text);
        mkdirSync(join(OUT_DIR, id), { recursive: true });
        writeFileSync(join(OUT_DIR, id, 'solution.txt'), render(p, new Int8Array(p.W * p.H)));
      } catch { /* nothing more can be done for this instance */ }
    }
  }
}

main();
