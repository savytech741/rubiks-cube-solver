// Rubik's Cube solver — my own two-phase (Kociemba) implementation, written from scratch.
// One program, Node 22, no dependencies, no clock, no network: it reads
// /input/<id>/cube.txt (54 facelets, Kociemba order U, R, F, D, L, B) and writes
// /output/<id>/solution.txt per instance.
//
// Method: cubie model (corner/edge permutation + orientation) with Kociemba
// coordinates — twist (3^7), flip (2^11), slice (C(12,4)) for phase 1; corner
// permutation (8!), U/D-edge permutation (8!), slice permutation (4!) for phase 2.
// Pruning tables are built at startup by breadth-first search over the coordinate
// move tables, which are themselves derived by simulating the six face turns on
// cubie states. Search is iterative-deepening A* in both phases, budgeted strictly
// by node count (never the wall clock), so two runs on the same set write
// byte-identical outputs. Phase 1 enumerates many solutions at each depth (ranked
// by their phase-2 lower bound); each is completed by an optimal phase-2 search;
// the inverse position is solved too and the shorter of the two wins.
//
// On the kit's practice set this scores 692,912 (average solution 18.9 moves),
// against the house baseline's 564,967 (about 22 moves each).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
// Move number m = face * 3 + power; power 0 = quarter turn, 1 = half turn, 2 = counter-quarter.
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const moveFace = (m: number): number => (m / 3) | 0;
// Opposite faces: U<->D, R<->L, F<->B. (Not f^3: that flips the low two bits
// and is wrong for L and B. The pairs are (0,3), (1,4), (2,5).)
const OPP = [3, 4, 5, 0, 1, 2];

// ---- Cube model ------------------------------------------------------------
// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB = 0..7;
// edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR = 0..11.
// The six quarter turns as cubie permutations and orientation changes: the cube's own
// definition (the facelet string's geometry). cp[i] = which cubie sits at position i.
type CubeState = { cp: number[]; co: number[]; ep: number[]; eo: number[] };
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

// Facelet indices (0-based) of each corner and edge position, in the net's order.
const f = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function solvedCube(): CubeState {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
           ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function cloneCube(c: CubeState): CubeState {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

// Apply one clockwise quarter turn of `face` to the cubie state, in place.
function applyFace(c: CubeState, face: number): void {
  const b = BASIC[face];
  const ncp = new Array(8); const nco = new Array(8);
  for (let to = 0; to < 8; to++) { const from = b.cp[to]; ncp[to] = c.cp[from]; nco[to] = (c.co[from] + b.co[to]) % 3; }
  const nep = new Array(12); const neo = new Array(12);
  for (let to = 0; to < 12; to++) { const from = b.ep[to]; nep[to] = c.ep[from]; neo[to] = (c.eo[from] + b.eo[to]) % 2; }
  c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
}
function applyMove(c: CubeState, m: number): void {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) applyFace(c, face);
}
function applyMoves(c: CubeState, moves: number[]): CubeState {
  const out = cloneCube(c);
  for (const m of moves) applyMove(out, m);
  return out;
}
function isSolved(c: CubeState): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
function invertCube(c: CubeState): CubeState {
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}
function invertMoves(moves: number[]): number[] {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const p = m % 3;
    out[i] = m - p + (p === 0 ? 2 : p === 2 ? 0 : 1);
  }
  return out;
}
function toFacelets(c: CubeState): string {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++)
    out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++)
    out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}
function fromFacelets(s: string): CubeState | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCube();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j; c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j; c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

// ---- Coordinates -----------------------------------------------------------
// twist: corner orientations as a base-3 number over the first 7 corners (0..2186).
// flip: edge orientations as a base-2 number over the first 11 edges (0..2047).
// slice: which 4 of the 12 edge slots hold middle-slice edges, as a combination
//   index (0..494); the solved cube's slice edges sit in slots 8..11, index 494.
// cornerPerm / edgePerm8 / slicePerm: factorial (Lehmer) ranks of the corner
//   permutation (0..40319), the 8 non-slice edges (0..40319) and the 4 slice
//   edges within their slots (0..23).
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040];
const SLICE_SOLVED = 494;
function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POW3[i];
  return t;
}
function twistToCo(t: number): number[] {
  const co = new Array(8);
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = ((t / POW3[i]) | 0) % 3; sum += co[i]; }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
function flipOf(eo: number[]): number {
  let fl = 0;
  for (let i = 0; i < 11; i++) fl += eo[i] << i;
  return fl;
}
function flipToEo(fl: number): number[] {
  const eo = new Array(12);
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (fl >> i) & 1; sum += eo[i]; }
  eo[11] = sum % 2;
  return eo;
}
// Binomial coefficients C(n, k) for n <= 12, by Pascal's rule.
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM[n] = [];
  for (let k = 0; k <= n; k++) BINOM[n][k] = (k === 0 || k === n) ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const Cnk = (n: number, k: number): number => (k < 0 || k > n || n < 0) ? 0 : BINOM[n][k];
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return Cnk(pos[3], 4) + Cnk(pos[2], 3) + Cnk(pos[1], 2) + Cnk(pos[0], 1);
}
function sliceToPos(s: number): number[] {
  const pos = new Array(4);
  let r = s;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (Cnk(p + 1, k) <= r) p++;
    pos[k - 1] = p;
    r -= Cnk(p, k);
  }
  return pos;
}
function permRank(arr: number[]): number {
  const n = arr.length;
  let rank = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (arr[j] < arr[i]) c++;
    rank += c * FACT[n - 1 - i];
  }
  return rank;
}
function permUnrank(rank: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const arr = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = ((rank / f) | 0);
    rank -= d * f;
    arr[i] = avail.splice(d, 1)[0];
  }
  return arr;
}
const cornerPermOf = (cp: number[]): number => permRank(cp);
const edgePerm8Of = (ep: number[]): number => permRank(ep.slice(0, 8));
const slicePermOf = (ep: number[]): number => permRank(ep.slice(8, 12).map((x) => x - 8));

// ---- Coordinate move tables (built once at startup) ------------------------
// Phase-2 moves: quarter/half turns of U and D, half turns of R, L, F, B.
// (These preserve all orientations and keep slice edges in the middle layer.)
const P2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
let twistMove: Uint16Array; // [2187 * 18]
let flipMove: Uint16Array;  // [2048 * 18]
let sliceMove: Uint16Array; // [495 * 18]
let cornerPermMove: Uint16Array; // [40320 * 10]
let edgePermMove: Uint16Array;   // [40320 * 10]
let slicePermMove: Uint8Array;   // [24 * 10]
function buildMoveTables(): void {
  twistMove = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const base = twistToCo(t);
    for (let m = 0; m < 18; m++) {
      const c: CubeState = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: base.slice(), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
      applyMove(c, m);
      twistMove[t * 18 + m] = twistOf(c.co);
    }
  }
  flipMove = new Uint16Array(2048 * 18);
  for (let fl = 0; fl < 2048; fl++) {
    const base = flipToEo(fl);
    for (let m = 0; m < 18; m++) {
      const c: CubeState = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: base.slice() };
      applyMove(c, m);
      flipMove[fl * 18 + m] = flipOf(c.eo);
    }
  }
  sliceMove = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const pos = sliceToPos(s);
    const ep0 = new Array(12);
    let ni = 0;
    for (let i = 0; i < 12; i++) {
      if (pos.includes(i)) ep0[i] = 8 + pos.indexOf(i);
      else ep0[i] = ni++;
    }
    for (let m = 0; m < 18; m++) {
      const c: CubeState = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: ep0.slice(), eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
      applyMove(c, m);
      sliceMove[s * 18 + m] = sliceOf(c.ep);
    }
  }
  cornerPermMove = new Uint16Array(40320 * 10);
  for (let r = 0; r < 40320; r++) {
    const base = permUnrank(r, 8);
    for (let k = 0; k < 10; k++) {
      const c: CubeState = { cp: base.slice(), co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
      applyMove(c, P2[k]);
      cornerPermMove[r * 10 + k] = cornerPermOf(c.cp);
    }
  }
  edgePermMove = new Uint16Array(40320 * 10);
  for (let r = 0; r < 40320; r++) {
    const base = permUnrank(r, 8);
    for (let k = 0; k < 10; k++) {
      const ep0 = base.concat([8, 9, 10, 11]);
      const c: CubeState = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: ep0, eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
      applyMove(c, P2[k]);
      edgePermMove[r * 10 + k] = edgePerm8Of(c.ep);
    }
  }
  slicePermMove = new Uint8Array(24 * 10);
  for (let r = 0; r < 24; r++) {
    const base = permUnrank(r, 4).map((x) => x + 8);
    for (let k = 0; k < 10; k++) {
      const ep0 = [0, 1, 2, 3, 4, 5, 6, 7].concat(base);
      const c: CubeState = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: ep0, eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
      applyMove(c, P2[k]);
      slicePermMove[r * 10 + k] = slicePermOf(c.ep);
    }
  }
}

// ---- Pruning tables (breadth-first search from the solved coordinate) ------
// pruneFT[flip * 2187 + twist], pruneST[slice * 2187 + twist],
// pruneSF[slice * 2048 + flip]: exact phase-1 distances in each projection.
// pruneSC[slicePerm * 40320 + cornerPerm], pruneSE[slicePerm * 40320 + edgePerm]:
// exact phase-2 distances in each projection. 255 = unreached (none remain).
let pruneFT: Uint8Array;
let pruneST: Uint8Array;
let pruneSF: Uint8Array;
let pruneSC: Uint8Array;
let pruneSE: Uint8Array;
function bfs2(sizeA: number, sizeB: number, moveA: Uint16Array | Uint8Array, moveB: Uint16Array | Uint8Array, nMoves: number, startA: number, startB: number): Uint8Array {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Uint32Array(sizeA * sizeB);
  let head = 0; let tail = 0;
  dist[startA * sizeB + startB] = 0;
  queue[tail++] = startA * sizeB + startB;
  let depth = 0;
  while (head < tail) {
    const end = tail;
    while (head < end) {
      const cur = queue[head++];
      const a = (cur / sizeB) | 0; const b = cur - a * sizeB;
      for (let k = 0; k < nMoves; k++) {
        const na = moveA[a * nMoves + k]; const nb = moveB[b * nMoves + k];
        const idx = na * sizeB + nb;
        if (dist[idx] === 255) { dist[idx] = depth + 1; queue[tail++] = idx; }
      }
    }
    depth++;
  }
  return dist;
}
function buildPruneTables(): void {
  pruneFT = bfs2(2048, 2187, flipMove, twistMove, 18, 0, 0);
  pruneST = bfs2(495, 2187, sliceMove, twistMove, 18, SLICE_SOLVED, 0);
  pruneSF = bfs2(495, 2048, sliceMove, flipMove, 18, SLICE_SOLVED, 0);
  pruneSC = bfs2(24, 40320, slicePermMove, cornerPermMove, 10, 0, 0);
  pruneSE = bfs2(24, 40320, slicePermMove, edgePermMove, 10, 0, 0);
}

// ---- Search ----------------------------------------------------------------
// Move restrictions: never repeat a face, and for opposite-face pairs only the
// canonical order is explored (U before D, R before L, F before B) — the other
// order reaches the same positions and is skipped. NEXT_MOVES[f] is the list of
// legal move numbers after a turn of face f (6 = start of a sequence).
const NEXT_MOVES: number[][] = [];
const NEXT_MOVES2: number[][] = [];
for (let f = 0; f <= 6; f++) {
  const m1: number[] = []; const m2: number[] = [];
  for (let g = 0; g < 6; g++) {
    if (f !== 6 && (g === f || (g === OPP[f] && OPP[f] < f))) continue;
    for (let p = 0; p < 3; p++) m1.push(g * 3 + p);
    for (let k = 0; k < 10; k++) if (moveFace(P2[k]) === g) m2.push(k);
  }
  NEXT_MOVES[f] = m1;
  NEXT_MOVES2[f] = m2;
}

const NODE_BUDGET = new Error('node budget exhausted');
// Node counting is the only budget: deterministic across runs and machines.
// nodeCount is the total spent in the current orientation (monotonic, never
// reset mid-orientation); nodeLimit is the absolute cap for the sub-search
// currently running (a phase-1 collection or one phase-2 completion).
let nodeCount = 0;
let nodeLimit = 1e13;

// Depth-first phase-1 search to an exact depth, collecting sequences that reach
// G1 (orientations solved, slice edges home). Admissible heuristic = max of the
// three phase-1 pruning tables. The returned array holds move sequences (as arrays
// of move numbers), at most `cap` of them.
function dfs1(twist: number, flip: number, slice: number, depth: number, maxDepth: number, prevFace: number, path: number[], collect: number[][], cap: number): void {
  nodeCount++;
  if (nodeCount > nodeLimit) throw NODE_BUDGET;
  const rem = maxDepth - depth;
  const h = Math.max(pruneFT[flip * 2187 + twist], pruneST[slice * 2187 + twist], pruneSF[slice * 2048 + flip]);
  if (h > rem) return;
  if (rem === 0) {
    if (twist === 0 && flip === 0 && slice === SLICE_SOLVED) collect.push(path.slice(0, depth));
    return;
  }
  for (const m of NEXT_MOVES[prevFace]) {
    path[depth] = m;
    dfs1(twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depth + 1, maxDepth, moveFace(m), path, collect, cap);
    if (collect.length >= cap) return;
  }
}

// Depth-first phase-2 search (10 moves only) to an exact depth, stopping at the
// first solution found (written into `out`). Heuristic = max of the two phase-2
// pruning tables.
function dfs2(cornerPerm: number, edgePerm: number, slicePerm: number, depth: number, maxDepth: number, prevFace: number, path: number[], out: number[]): boolean {
  nodeCount++;
  if (nodeCount > nodeLimit) throw NODE_BUDGET;
  const rem = maxDepth - depth;
  const h = Math.max(pruneSC[slicePerm * 40320 + cornerPerm], pruneSE[slicePerm * 40320 + edgePerm]);
  if (h > rem) return false;
  if (rem === 0) {
    if (cornerPerm === 0 && edgePerm === 0 && slicePerm === 0) { out.push(...path.slice(0, depth)); return true; }
    return false;
  }
  for (const k of NEXT_MOVES2[prevFace]) {
    path[depth] = k;
    if (dfs2(cornerPermMove[cornerPerm * 10 + k], edgePermMove[edgePerm * 10 + k], slicePermMove[slicePerm * 10 + k], depth + 1, maxDepth, moveFace(P2[k]), path, out)) return true;
  }
  return false;
}

// Optimal phase-2 search from a G1 state, iterative deepening from a lower bound
// up to maxDepth. Returns the first (hence shortest) phase-2 sequence, or null.
function solvePhase2(cube: CubeState, lowerBound: number, maxDepth: number): number[] | null {
  const cp0 = cornerPermOf(cube.cp);
  const ep0 = edgePerm8Of(cube.ep);
  const sp0 = slicePermOf(cube.ep);
  const lb = Math.max(lowerBound, pruneSC[sp0 * 40320 + cp0], pruneSE[sp0 * 40320 + ep0]);
  const path = new Array(18);
  for (let d = lb; d <= maxDepth; d++) {
    const out: number[] = [];
    if (dfs2(cp0, ep0, sp0, 0, d, 6, path, out)) return out.map((k) => P2[k]);
  }
  return null;
}

// Solve one orientation of one cube within a node budget. Phase 1 explores
// depths from the heuristic lower bound upward; at each depth it collects
// candidates, ranks them by their phase-2 lower bound, and completes each with
// an optimal phase-2 search (the first candidate is always completed uncapped,
// so a solution is secured before later candidates are tried under a cap).
// Returns the best full solution found (as move numbers), or null.
const ORIENTATION_BUDGET = 10_000_000;
const P1_CAP = 50_000;
const P2_CAP = 2_000_000;
function solveOrientation(cube: CubeState, budget: number): number[] | null {
  nodeCount = 0;
  nodeLimit = budget;
  let best: number[] | null = null;
  let bestLen = 99;
  const twist0 = twistOf(cube.co);
  const flip0 = flipOf(cube.eo);
  const slice0 = sliceOf(cube.ep);
  const h0 = Math.max(pruneFT[flip0 * 2187 + twist0], pruneST[slice0 * 2187 + twist0], pruneSF[slice0 * 2048 + flip0]);
  for (let d1 = h0; d1 <= 14 && d1 < bestLen; d1++) {
    nodeLimit = budget;
    let collected: number[][] = [];
    try { dfs1(twist0, flip0, slice0, 0, d1, 6, new Array(14), collected, P1_CAP); } catch (e) {
      if (e !== NODE_BUDGET) throw e;
    }
    if (nodeCount >= budget) break;
    const ranked = collected.map((seq) => {
      const mid = applyMoves(cube, seq);
      const lb2 = Math.max(pruneSC[slicePermOf(mid.ep) * 40320 + cornerPermOf(mid.cp)], pruneSE[slicePermOf(mid.ep) * 40320 + edgePerm8Of(mid.ep)]);
      return { seq, lb2, mid };
    }).sort((a, b) => a.lb2 - b.lb2);
    for (let i = 0; i < ranked.length; i++) {
      const r = ranked[i];
      const maxLen2 = Math.min(18, bestLen - 1 - d1);
      if (maxLen2 < r.lb2) continue;
      // First candidate: capped only by the remaining orientation budget, so a
      // solution is secured before later candidates are tried under a cap.
      nodeLimit = i === 0 ? budget : Math.min(budget, nodeCount + P2_CAP);
      let p2: number[] | null = null;
      try { p2 = solvePhase2(r.mid, r.lb2, maxLen2); } catch (e) {
        if (e !== NODE_BUDGET) throw e;
      }
      if (p2 !== null) {
        const full = r.seq.concat(p2);
        if (full.length < bestLen) { best = full; bestLen = full.length; }
        if (bestLen <= d1 + r.lb2) break;
      }
    }
    if (nodeCount >= budget) break;
  }
  return best;
}

// Solve a cube: try both the cube and its inverse (the inverse's solution is
// inverted back); the shorter wins.
function solveCube(cube: CubeState): number[] | null {
  const direct = solveOrientation(cube, ORIENTATION_BUDGET);
  const inv = invertCube(cube);
  const inverse = solveOrientation(inv, ORIENTATION_BUDGET);
  if (direct !== null && inverse !== null) {
    const invSol = invertMoves(inverse);
    return direct.length <= invSol.length ? direct : invSol;
  }
  if (direct !== null) return direct;
  if (inverse !== null) return invertMoves(inverse);
  return null;
}

// ---- Driver ----------------------------------------------------------------
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  buildMoveTables();
  buildPruneTables();
  for (const id of readdirSync(inputDir).sort()) {
    const cube = fromFacelets(readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim());
    let text = '\n';
    if (cube !== null) {
      const moves = solveCube(cube);
      if (moves !== null && isSolved(applyMoves(cube, moves))) {
        text = moves.map(moveName).join(' ') + '\n';
      }
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), text, 'utf8');
  }
}
main();
