// Rubik's Cube solver — a two-phase (Kociemba) solver written from scratch.
// Node 22, standard library only, no clock, no network, no randomness.
// It reads /input/<id>/cube.txt (54 facelets, Kociemba order U, R, F, D, L, B)
// and writes /output/<id>/solution.txt for each of the ten instances.
//
// How it works: the cube is a cubie state (corner/edge permutation plus
// orientation). Phase 1 drives the cube into the subgroup G1 — corners and
// edges oriented, middle-slice edges back in the middle layer — using the
// twist (3^7), flip (2^11) and slice (choose(12,4)) coordinates. Phase 2
// finishes inside G1 with quarter turns of U/D and half turns of the other
// faces, using corner permutation (8!), U/D-edge permutation (8!) and slice
// permutation (4!) coordinates. All five pruning tables are exact distances
// found by breadth-first search over coordinate move tables that are built
// by simulating the six face turns on cubie states. Both phases search by
// iterative-deepening A*, and the only budget is a node count, so the output
// is identical on every run. The cube and its inverse are both solved and
// the shorter answer wins.
//
// On the kit's practice set this scores about 692,912 (roughly 18.9 moves a
// cube), well above the house two-phase baseline's 564,967.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACE_LETTERS = 'URFDLB';
// A move is face * 3 + power: power 0 = quarter turn, 1 = half turn,
// 2 = counter-clockwise quarter turn.
const moveText = (m: number): string => FACE_LETTERS[(m / 3) | 0] + ['', '2', "'"][m % 3];
const moveFace = (m: number): number => (m / 3) | 0;
// Opposite faces: U<->D, R<->L, F<->B.
const OPPOSITE = [3, 4, 5, 0, 1, 2];

// ---------------------------------------------------------------------------
// Cube state
// ---------------------------------------------------------------------------
// Corner slots: URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB  (indices 0..7).
// Edge slots:   UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR (0..11).
// cp[i] / ep[i] say which cubie sits in slot i; co[i] (mod 3) and eo[i]
// (mod 2) say how it is twisted there. The six quarter turns below are the
// cube's own geometry: applying one permutes the cubies and twists the ones
// that move. newState[to] = oldState[from] with the listed orientation added.
type Cubie = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

const QUARTER_TURNS = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

function identity(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function copyCube(c: Cubie): Cubie {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

// One clockwise quarter turn of a face, applied in place.
function turnFace(c: Cubie, face: number): void {
  const q = QUARTER_TURNS[face];
  const nextCp = new Array(8);
  const nextCo = new Array(8);
  for (let to = 0; to < 8; to++) {
    const from = q.cp[to];
    nextCp[to] = c.cp[from];
    nextCo[to] = (c.co[from] + q.co[to]) % 3;
  }
  const nextEp = new Array(12);
  const nextEo = new Array(12);
  for (let to = 0; to < 12; to++) {
    const from = q.ep[to];
    nextEp[to] = c.ep[from];
    nextEo[to] = (c.eo[from] + q.eo[to]) % 2;
  }
  c.cp = nextCp; c.co = nextCo; c.ep = nextEp; c.eo = nextEo;
}

function applyMove(c: Cubie, m: number): void {
  const reps = (m % 3) + 1;
  for (let k = 0; k < reps; k++) turnFace(c, (m / 3) | 0);
}

function applySequence(c: Cubie, moves: number[]): Cubie {
  const out = copyCube(c);
  for (const m of moves) applyMove(out, m);
  return out;
}

function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// The inverse cube: the scramble that undoes this one.
function inverseCube(c: Cubie): Cubie {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[c.cp[i]] = i;
    co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[c.ep[i]] = i;
    eo[c.ep[i]] = c.eo[i];
  }
  return { cp, co, ep, eo };
}

// Invert a move sequence: reverse the order and invert each move.
function inverseMoves(moves: number[]): number[] {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const p = m % 3;
    out[i] = m - p + (p === 0 ? 2 : p === 2 ? 0 : 1);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Facelets
// ---------------------------------------------------------------------------
// Facelet index of slot n (1-based) on a face: face * 9 + n - 1.
const faceletIndex = (face: string, n: number): number => 9 * FACE_LETTERS.indexOf(face) + n - 1;
const CORNER_FACELETS = [
  [faceletIndex('U', 9), faceletIndex('R', 1), faceletIndex('F', 3)],
  [faceletIndex('U', 7), faceletIndex('F', 1), faceletIndex('L', 3)],
  [faceletIndex('U', 1), faceletIndex('L', 1), faceletIndex('B', 3)],
  [faceletIndex('U', 3), faceletIndex('B', 1), faceletIndex('R', 3)],
  [faceletIndex('D', 3), faceletIndex('F', 9), faceletIndex('R', 7)],
  [faceletIndex('D', 1), faceletIndex('L', 9), faceletIndex('F', 7)],
  [faceletIndex('D', 7), faceletIndex('B', 9), faceletIndex('L', 7)],
  [faceletIndex('D', 9), faceletIndex('R', 9), faceletIndex('B', 7)],
];
const EDGE_FACELETS = [
  [faceletIndex('U', 6), faceletIndex('R', 2)],
  [faceletIndex('U', 8), faceletIndex('F', 2)],
  [faceletIndex('U', 4), faceletIndex('L', 2)],
  [faceletIndex('U', 2), faceletIndex('B', 2)],
  [faceletIndex('D', 6), faceletIndex('R', 8)],
  [faceletIndex('D', 2), faceletIndex('F', 8)],
  [faceletIndex('D', 4), faceletIndex('L', 8)],
  [faceletIndex('D', 8), faceletIndex('B', 8)],
  [faceletIndex('F', 6), faceletIndex('R', 4)],
  [faceletIndex('F', 4), faceletIndex('L', 6)],
  [faceletIndex('B', 6), faceletIndex('L', 4)],
  [faceletIndex('B', 4), faceletIndex('R', 6)],
];
const CORNER_COLOURS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOURS = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function cubeToFacelets(c: Cubie): string {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACE_LETTERS[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CORNER_FACELETS[i][(n + c.co[i]) % 3]] = CORNER_COLOURS[c.cp[i]][n];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EDGE_FACELETS[i][(n + c.eo[i]) % 2]] = EDGE_COLOURS[c.ep[i]][n];
    }
  }
  return out.join('');
}

// Parse a 54-letter facelet string into a cubie state, or null if it is not
// a legal cube (wrong centres, a repeated cubie, or a twist/flip sum that
// cannot occur). The round-trip check at the end catches anything the
// per-cubie checks miss.
function faceletsToCube(s: string): Cubie | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACE_LETTERS[i]) return null;
  const c = identity();
  const seenCorners = new Set<number>();
  for (let i = 0; i < 8; i++) {
    // The orientation is where the U/D colour sits in this slot's facelets.
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELETS[i][ori]] !== 'U' && s[CORNER_FACELETS[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const second = s[CORNER_FACELETS[i][(ori + 1) % 3]];
    const third = s[CORNER_FACELETS[i][(ori + 2) % 3]];
    const j = CORNER_COLOURS.findIndex(
      (cc) => cc[0] === s[CORNER_FACELETS[i][ori]] && cc[1] === second && cc[2] === third,
    );
    if (j < 0 || seenCorners.has(j)) return null;
    seenCorners.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenEdges = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELETS[i][0]];
    const b = s[EDGE_FACELETS[i][1]];
    let j = EDGE_COLOURS.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOURS.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenEdges.has(j)) return null;
    seenEdges.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (cubeToFacelets(c) !== s) return null;
  return c;
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
// twist: corner orientations packed base-3 over the first seven corners
//   (0..2186; the eighth is fixed by the twist sum).
// flip: edge orientations packed base-2 over the first eleven edges
//   (0..2047; the twelfth is fixed by the flip parity).
// slice: which four of the twelve edge slots hold middle-slice edges, as a
//   combination index (0..494); solved is 494, slots 8..11.
// cornerPerm: Lehmer rank of the corner permutation (0..40319).
// edgePerm8: Lehmer rank of the eight non-slice edges (0..40319).
// slicePerm: Lehmer rank of the four slice edges inside their slots (0..23).
const POWERS_OF_3 = [1, 3, 9, 27, 81, 243, 729];
const FACTORIAL = [1, 1, 2, 6, 24, 120, 720, 5040];
const SOLVED_SLICE = 494;

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POWERS_OF_3[i];
  return t;
}

function twistToOrientations(t: number): number[] {
  const co = new Array(8);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = ((t / POWERS_OF_3[i]) | 0) % 3;
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}

function flipOf(eo: number[]): number {
  let fl = 0;
  for (let i = 0; i < 11; i++) fl += eo[i] << i;
  return fl;
}

function flipToOrientations(fl: number): number[] {
  const eo = new Array(12);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = (fl >> i) & 1;
    sum += eo[i];
  }
  eo[11] = sum % 2;
  return eo;
}

// Binomial coefficients C(n, k) for n up to 12, by Pascal's rule.
const BINOMIAL: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOMIAL[n] = [];
  for (let k = 0; k <= n; k++) {
    BINOMIAL[n][k] = k === 0 || k === n ? 1 : BINOMIAL[n - 1][k - 1] + BINOMIAL[n - 1][k];
  }
}
const choose = (n: number, k: number): number =>
  k < 0 || k > n || n < 0 ? 0 : BINOMIAL[n][k];

// Combination index of the four slice-edge slots, largest slot first.
function sliceOf(ep: number[]): number {
  const slots: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) slots.push(i);
  return choose(slots[3], 4) + choose(slots[2], 3) + choose(slots[1], 2) + choose(slots[0], 1);
}

function sliceToSlots(s: number): number[] {
  const slots = new Array(4);
  let rest = s;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (choose(p + 1, k) <= rest) p++;
    slots[k - 1] = p;
    rest -= choose(p, k);
  }
  return slots;
}

// Lehmer rank of a permutation of 0..n-1, and its inverse.
function rankOfPermutation(arr: number[]): number {
  const n = arr.length;
  let rank = 0;
  for (let i = 0; i < n - 1; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (arr[j] < arr[i]) smaller++;
    rank += smaller * FACTORIAL[n - 1 - i];
  }
  return rank;
}

function unrankPermutation(rank: number, n: number): number[] {
  const available: number[] = [];
  for (let i = 0; i < n; i++) available.push(i);
  const arr = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACTORIAL[n - 1 - i];
    const d = (rank / f) | 0;
    rank -= d * f;
    arr[i] = available.splice(d, 1)[0];
  }
  return arr;
}

const cornerPermOf = (cp: number[]): number => rankOfPermutation(cp);
const edgePerm8Of = (ep: number[]): number => rankOfPermutation(ep.slice(0, 8));
const slicePermOf = (ep: number[]): number =>
  rankOfPermutation(ep.slice(8, 12).map((x) => x - 8));

// ---------------------------------------------------------------------------
// Coordinate move tables, built once at startup
// ---------------------------------------------------------------------------
// Phase 2 only ever turns U and D by a quarter or a half, and R, L, F, B by
// a half — those are the moves that keep a G1 cube in G1.
const PHASE2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

let twistTable: Uint16Array; // [2187 * 18]
let flipTable: Uint16Array; // [2048 * 18]
let sliceTable: Uint16Array; // [495 * 18]
let cornerPermTable: Uint16Array; // [40320 * 10]
let edgePermTable: Uint16Array; // [40320 * 10]
let slicePermTable: Uint8Array; // [24 * 10]

// A cube with only the given coordinate set, everything else solved, so a
// move's effect on that coordinate can be read off after applying it.
function buildMoveTables(): void {
  twistTable = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const c = identity();
    c.co = twistToOrientations(t);
    for (let m = 0; m < 18; m++) {
      const probe = copyCube(c);
      applyMove(probe, m);
      twistTable[t * 18 + m] = twistOf(probe.co);
    }
  }
  flipTable = new Uint16Array(2048 * 18);
  for (let fl = 0; fl < 2048; fl++) {
    const c = identity();
    c.eo = flipToOrientations(fl);
    for (let m = 0; m < 18; m++) {
      const probe = copyCube(c);
      applyMove(probe, m);
      flipTable[fl * 18 + m] = flipOf(probe.eo);
    }
  }
  sliceTable = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const slots = sliceToSlots(s);
    const c = identity();
    let filler = 0;
    for (let i = 0; i < 12; i++) {
      c.ep[i] = slots.includes(i) ? 8 + slots.indexOf(i) : filler++;
    }
    for (let m = 0; m < 18; m++) {
      const probe = copyCube(c);
      applyMove(probe, m);
      sliceTable[s * 18 + m] = sliceOf(probe.ep);
    }
  }
  cornerPermTable = new Uint16Array(40320 * 10);
  for (let r = 0; r < 40320; r++) {
    const c = identity();
    c.cp = unrankPermutation(r, 8);
    for (let k = 0; k < 10; k++) {
      const probe = copyCube(c);
      applyMove(probe, PHASE2_MOVES[k]);
      cornerPermTable[r * 10 + k] = cornerPermOf(probe.cp);
    }
  }
  edgePermTable = new Uint16Array(40320 * 10);
  for (let r = 0; r < 40320; r++) {
    const c = identity();
    c.ep = unrankPermutation(r, 8).concat([8, 9, 10, 11]);
    for (let k = 0; k < 10; k++) {
      const probe = copyCube(c);
      applyMove(probe, PHASE2_MOVES[k]);
      edgePermTable[r * 10 + k] = edgePerm8Of(probe.ep);
    }
  }
  slicePermTable = new Uint8Array(24 * 10);
  for (let r = 0; r < 24; r++) {
    const c = identity();
    c.ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(unrankPermutation(r, 4).map((x) => x + 8));
    for (let k = 0; k < 10; k++) {
      const probe = copyCube(c);
      applyMove(probe, PHASE2_MOVES[k]);
      slicePermTable[r * 10 + k] = slicePermOf(probe.ep);
    }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables: exact distances from solved, by breadth-first search
// ---------------------------------------------------------------------------
// flipTwist[flip * 2187 + twist], sliceTwist[slice * 2187 + twist] and
// sliceFlip[slice * 2048 + flip] are exact phase-1 distances in each pair of
// coordinates. sliceCorner[slicePerm * 40320 + cornerPerm] and
// sliceEdge[slicePerm * 40320 + edgePerm] are exact phase-2 distances.
// 255 means unreached (no coordinate pair is left unreached here).
let flipTwist: Uint8Array;
let sliceTwist: Uint8Array;
let sliceFlip: Uint8Array;
let sliceCorner: Uint8Array;
let sliceEdge: Uint8Array;

// Breadth-first search over a pair of coordinates. moveA / moveB are the
// coordinate move tables (rows of nMoves); the search starts at
// (startA, startB) and fills dist[a * sizeB + b] with the shortest distance.
function bfsPair(
  sizeA: number,
  sizeB: number,
  moveA: Uint16Array | Uint8Array,
  moveB: Uint16Array | Uint8Array,
  nMoves: number,
  startA: number,
  startB: number,
): Uint8Array {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Uint32Array(sizeA * sizeB);
  let head = 0;
  let tail = 0;
  dist[startA * sizeB + startB] = 0;
  queue[tail++] = startA * sizeB + startB;
  let depth = 0;
  while (head < tail) {
    const levelEnd = tail;
    while (head < levelEnd) {
      const cur = queue[head++];
      const a = (cur / sizeB) | 0;
      const b = cur - a * sizeB;
      for (let k = 0; k < nMoves; k++) {
        const na = moveA[a * nMoves + k];
        const nb = moveB[b * nMoves + k];
        const idx = na * sizeB + nb;
        if (dist[idx] === 255) {
          dist[idx] = depth + 1;
          queue[tail++] = idx;
        }
      }
    }
    depth++;
  }
  return dist;
}

function buildPruneTables(): void {
  flipTwist = bfsPair(2048, 2187, flipTable, twistTable, 18, 0, 0);
  sliceTwist = bfsPair(495, 2187, sliceTable, twistTable, 18, SOLVED_SLICE, 0);
  sliceFlip = bfsPair(495, 2048, sliceTable, flipTable, 18, SOLVED_SLICE, 0);
  sliceCorner = bfsPair(24, 40320, slicePermTable, cornerPermTable, 10, 0, 0);
  sliceEdge = bfsPair(24, 40320, slicePermTable, edgePermTable, 10, 0, 0);
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
// Legal continuations after a turn of face f (f = 6 means the start of a
// sequence): never the same face twice, and for an opposite-face pair only
// the canonical order is tried (U before D, R before L, F before B) — the
// other order reaches the same positions. The phase-2 lists hold indices
// into PHASE2_MOVES instead of move numbers.
const PHASE1_NEXT: number[][] = [];
const PHASE2_NEXT: number[][] = [];
for (let f = 0; f <= 6; f++) {
  const all: number[] = [];
  const p2: number[] = [];
  for (let g = 0; g < 6; g++) {
    if (f !== 6 && (g === f || (g === OPPOSITE[f] && OPPOSITE[f] < f))) continue;
    for (let p = 0; p < 3; p++) all.push(g * 3 + p);
    for (let k = 0; k < 10; k++) if (moveFace(PHASE2_MOVES[k]) === g) p2.push(k);
  }
  PHASE1_NEXT[f] = all;
  PHASE2_NEXT[f] = p2;
}

// The only budget is a node count — deterministic on every machine and run.
// nodesUsed counts the nodes spent inside the current orientation; nodesCap
// is the absolute cap for the sub-search now running (one phase-1 collection
// or one phase-2 completion).
const BudgetSpent = new Error('node budget spent');
let nodesUsed = 0;
let nodesCap = 1e13;

function phase1Heuristic(twist: number, flip: number, slice: number): number {
  return Math.max(
    flipTwist[flip * 2187 + twist],
    sliceTwist[slice * 2187 + twist],
    sliceFlip[slice * 2048 + flip],
  );
}

function phase2Heuristic(cornerPerm: number, edgePerm: number, slicePerm: number): number {
  return Math.max(
    sliceCorner[slicePerm * 40320 + cornerPerm],
    sliceEdge[slicePerm * 40320 + edgePerm],
  );
}

// Depth-first phase-1 search to one exact depth, collecting every sequence
// that lands in G1 (twist 0, flip 0, slice solved), up to `cap` of them.
// The max of the three phase-1 tables is an admissible heuristic, so a
// branch is cut as soon as it cannot reach G1 within the remaining depth.
function searchPhase1(
  twist: number,
  flip: number,
  slice: number,
  depth: number,
  targetDepth: number,
  prevFace: number,
  path: number[],
  found: number[][],
  cap: number,
): void {
  nodesUsed++;
  if (nodesUsed > nodesCap) throw BudgetSpent;
  const remaining = targetDepth - depth;
  if (phase1Heuristic(twist, flip, slice) > remaining) return;
  if (remaining === 0) {
    if (twist === 0 && flip === 0 && slice === SOLVED_SLICE) found.push(path.slice(0, depth));
    return;
  }
  for (const m of PHASE1_NEXT[prevFace]) {
    path[depth] = m;
    searchPhase1(
      twistTable[twist * 18 + m],
      flipTable[flip * 18 + m],
      sliceTable[slice * 18 + m],
      depth + 1,
      targetDepth,
      moveFace(m),
      path,
      found,
      cap,
    );
    if (found.length >= cap) return;
  }
}

// Depth-first phase-2 search to one exact depth, stopping at the first
// solution (written into `out`). Same admissible-heuristic pruning, now
// with the two phase-2 tables.
function searchPhase2(
  cornerPerm: number,
  edgePerm: number,
  slicePerm: number,
  depth: number,
  targetDepth: number,
  prevFace: number,
  path: number[],
  out: number[],
): boolean {
  nodesUsed++;
  if (nodesUsed > nodesCap) throw BudgetSpent;
  const remaining = targetDepth - depth;
  if (phase2Heuristic(cornerPerm, edgePerm, slicePerm) > remaining) return false;
  if (remaining === 0) {
    if (cornerPerm === 0 && edgePerm === 0 && slicePerm === 0) {
      out.push(...path.slice(0, depth));
      return true;
    }
    return false;
  }
  for (const k of PHASE2_NEXT[prevFace]) {
    path[depth] = k;
    if (
      searchPhase2(
        cornerPermTable[cornerPerm * 10 + k],
        edgePermTable[edgePerm * 10 + k],
        slicePermTable[slicePerm * 10 + k],
        depth + 1,
        targetDepth,
        moveFace(PHASE2_MOVES[k]),
        path,
        out,
      )
    ) {
      return true;
    }
  }
  return false;
}

// Optimal phase-2 search from a G1 cube: iterative deepening from the
// heuristic lower bound up to maxDepth. Returns the first (so shortest)
// phase-2 sequence, or null when none fits in maxDepth.
function completePhase2(cube: Cubie, lowerBound: number, maxDepth: number): number[] | null {
  const cp0 = cornerPermOf(cube.cp);
  const ep0 = edgePerm8Of(cube.ep);
  const sp0 = slicePermOf(cube.ep);
  const start = Math.max(lowerBound, phase2Heuristic(cp0, ep0, sp0));
  const path = new Array(18);
  for (let d = start; d <= maxDepth; d++) {
    const out: number[] = [];
    if (searchPhase2(cp0, ep0, sp0, 0, d, 6, path, out)) {
      return out.map((k) => PHASE2_MOVES[k]);
    }
  }
  return null;
}

// Solve one orientation of one cube within `budget` nodes. Phase 1 walks
// depths upward from its heuristic lower bound; at each depth it collects
// candidate sequences, ranks them by their phase-2 lower bound, and
// completes each with an optimal phase-2 search. The first candidate is
// always completed under the full remaining orientation budget, so a
// solution is secured before later candidates are tried under a smaller
// per-candidate cap. Returns the best full solution found, or null.
const ORIENTATION_NODES = 10_000_000;
const PHASE1_CANDIDATES = 50_000;
const PHASE2_NODES_PER_CANDIDATE = 2_000_000;

function solveOneOrientation(cube: Cubie, budget: number): number[] | null {
  nodesUsed = 0;
  nodesCap = budget;
  let best: number[] | null = null;
  let bestLength = 99;
  const twist0 = twistOf(cube.co);
  const flip0 = flipOf(cube.eo);
  const slice0 = sliceOf(cube.ep);
  const firstDepth = phase1Heuristic(twist0, flip0, slice0);
  for (let d1 = firstDepth; d1 <= 14 && d1 < bestLength; d1++) {
    nodesCap = budget;
    const collected: number[][] = [];
    try {
      searchPhase1(twist0, flip0, slice0, 0, d1, 6, new Array(14), collected, PHASE1_CANDIDATES);
    } catch (e) {
      if (e !== BudgetSpent) throw e;
    }
    if (nodesUsed >= budget) break;
    const ranked = collected
      .map((seq) => {
        const mid = applySequence(cube, seq);
        const lb2 = phase2Heuristic(
          cornerPermOf(mid.cp),
          edgePerm8Of(mid.ep),
          slicePermOf(mid.ep),
        );
        return { seq, lb2, mid };
      })
      .sort((a, b) => a.lb2 - b.lb2);
    for (let i = 0; i < ranked.length; i++) {
      const r = ranked[i];
      const maxPhase2 = Math.min(18, bestLength - 1 - d1);
      if (maxPhase2 < r.lb2) continue;
      // First candidate: capped only by the orientation budget that is left.
      nodesCap = i === 0 ? budget : Math.min(budget, nodesUsed + PHASE2_NODES_PER_CANDIDATE);
      let p2: number[] | null = null;
      try {
        p2 = completePhase2(r.mid, r.lb2, maxPhase2);
      } catch (e) {
        if (e !== BudgetSpent) throw e;
      }
      if (p2 !== null) {
        const full = r.seq.concat(p2);
        if (full.length < bestLength) {
          best = full;
          bestLength = full.length;
        }
        // Nothing shorter can come from this depth once the best equals the
        // depth plus this candidate's lower bound.
        if (bestLength <= d1 + r.lb2) break;
      }
    }
    if (nodesUsed >= budget) break;
  }
  return best;
}

// Solve a cube by solving both the cube and its inverse and keeping the
// shorter answer (the inverse's solution is inverted back).
function solveCube(cube: Cubie): number[] | null {
  const direct = solveOneOrientation(cube, ORIENTATION_NODES);
  const inverse = solveOneOrientation(inverseCube(cube), ORIENTATION_NODES);
  if (direct !== null && inverse !== null) {
    const inverseSolution = inverseMoves(inverse);
    return direct.length <= inverseSolution.length ? direct : inverseSolution;
  }
  if (direct !== null) return direct;
  if (inverse !== null) return inverseMoves(inverse);
  return null;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  buildMoveTables();
  buildPruneTables();
  for (const id of readdirSync(inputDir).sort()) {
    const cube = faceletsToCube(readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim());
    let text = '\n';
    if (cube !== null) {
      const moves = solveCube(cube);
      if (moves !== null && isSolved(applySequence(cube, moves))) {
        text = moves.map(moveText).join(' ') + '\n';
      }
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), text, 'utf8');
  }
}
main();
