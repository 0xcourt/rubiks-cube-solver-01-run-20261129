// Rubik's cube solver — Kociemba two-phase IDA* implemented from scratch.
// Single file, Node 22 native type stripping (erasable TS only), no network,
// no clock, no randomness: every search is bounded by NODE counts only, so
// two executions produce byte-identical output.
//
// Coordinates (standard Kociemba two-phase):
//   Phase 1 -> subgroup <U,D,R2,L2,F2,B2>: twist (3^7), flip (2^11), slice (11880)
//   Phase 2 inside the subgroup: corner perm (8!), U/D-edge perm (8!), slice perm (4!)
// Pruning tables are built at startup by BFS over each coordinate's move graph,
// plus combined tables (twist x flip, corner x slicePerm, edge x slicePerm)
// whose distances dominate the single-coordinate ones.
// Search: iterative deepening on TOTAL length (20, then 19, 18, ...), each
// attempt node-capped; the best solution found is kept.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- constants
const FACES = 'URFDLB';
const POW = ['', '2', "'"];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
// C[n][k] for n<=12
const CNK: number[][] = [];
for (let n = 0; n <= 12; n++) {
  CNK.push([]);
  for (let k = 0; k <= 12; k++) CNK[n][k] = k === 0 || k === n ? 1 : k > n ? 0 : CNK[n - 1][k - 1] + CNK[n - 1][k];
}
const opp = (f: number): number => (f < 3 ? f + 3 : f - 3);

// ------------------------------------------------------- cubie move tables
// Corner order: URF UFL ULB UBR DFR DLF DBL DRB
// Edge order:   UR UF UL UB DR DF DL DB FR FL BL BR
// A move is {cp,co,ep,eo}: applying it to state S gives
//   cp'[i] = S.cp[cp[i]], co'[i] = (S.co[cp[i]] + co[i]) % 3, etc.
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], [4, 1, 2, 0, 7, 5, 6, 3], [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4], [0, 2, 6, 3, 4, 1, 5, 7], [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 1, 1, 0, 0, 2], [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 0, 0, 2, 1, 0], [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];
type CubieMove = { cp: number[]; co: number[]; ep: number[]; eo: number[] };
function composeMove(a: CubieMove, b: CubieMove): CubieMove {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = a.cp[b.cp[i]]; co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
const MOVES: CubieMove[] = [];
for (let f = 0; f < 6; f++) {
  const base: CubieMove = { cp: BASIC_CP[f], co: BASIC_CO[f], ep: BASIC_EP[f], eo: BASIC_EO[f] };
  MOVES.push(base);
  MOVES.push(composeMove(base, base));
  MOVES.push(composeMove(MOVES[MOVES.length - 1], base));
}
// Flat move arrays (fast apply): move index = face*3 + power (0=quarter, 1=half, 2=counter)
const MCP = new Uint8Array(18 * 8);
const MCO = new Uint8Array(18 * 8);
const MEP = new Uint8Array(18 * 12);
const MEO = new Uint8Array(18 * 12);
for (let m = 0; m < 18; m++) {
  for (let i = 0; i < 8; i++) { MCP[m * 8 + i] = MOVES[m].cp[i]; MCO[m * 8 + i] = MOVES[m].co[i]; }
  for (let i = 0; i < 12; i++) { MEP[m * 12 + i] = MOVES[m].ep[i]; MEO[m * 12 + i] = MOVES[m].eo[i]; }
}
const INV = new Array(18);
for (let m = 0; m < 18; m++) { const f = (m / 3) | 0; const p = m % 3; INV[m] = f * 3 + (p === 0 ? 2 : p === 2 ? 0 : 1); }
const moveName = (m: number): string => FACES[(m / 3) | 0] + POW[m % 3];
// Phase-2 moves (subgroup generators): U,U2,U',D,D2,D',R2,L2,F2,B2
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// ------------------------------------------------- whole-cube rotations
// Multi-axis search: the same cube is solved three times, each time with a
// different pair of faces as the solver's UD axis. The two extra axes are
// reached by conjugating the cubie state by a whole-cube rotation
// (g' = R g R^-1, which preserves cube-group validity), solving g' with the
// standard UD solver, and conjugating the solution moves back by R^-1.
//   RotA: quarter turn about the R axis; the solver's UD axis becomes FB.
//   RotB: quarter turn about the F axis; the solver's UD axis becomes RL.
// Rotation maps were built from a verified 3D facelet model (order 4,
// conjugation maps every one of the 18 moves to a move, conjugation is
// invertible); the move tables below are the R^-1 conjugations, verified
// 10/10 against the kit checker on the practice cubes.
const ROT_A: CubieMove = {
  cp: [3, 2, 6, 7, 0, 1, 5, 4], co: [2, 1, 2, 1, 1, 2, 1, 2],
  ep: [11, 3, 10, 7, 8, 1, 9, 5, 0, 2, 6, 4], eo: [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
};
const ROT_B: CubieMove = {
  cp: [1, 5, 6, 2, 0, 4, 7, 3], co: [1, 2, 1, 2, 2, 1, 2, 1],
  ep: [2, 9, 6, 10, 0, 8, 4, 11, 1, 5, 7, 3], eo: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
};
const CONJ_A_INV = [6, 7, 8, 3, 4, 5, 9, 10, 11, 15, 16, 17, 12, 13, 14, 0, 1, 2];
const CONJ_B_INV = [3, 4, 5, 9, 10, 11, 6, 7, 8, 12, 13, 14, 0, 1, 2, 15, 16, 17];
function invertCubie(m: CubieMove): CubieMove {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = m.cp[i]; cp[j] = i; co[j] = (3 - m.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = m.ep[i]; ep[j] = i; eo[j] = m.eo[i]; }
  return { cp, co, ep, eo };
}
function conjState(g: CubieMove, r: CubieMove): CubieMove {
  return composeMove(composeMove(r, g), invertCubie(r));
}

// ------------------------------------------------------------ Lehmer coding
function lehmerEncode(a: number[]): number {
  let v = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    v += c * FACT[n - 1 - i];
  }
  return v;
}
function lehmerDecode(v: number, n: number): number[] {
  const pool = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].slice(0, n);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (v / f) | 0;
    v -= q * f;
    out[i] = pool.splice(q, 1)[0];
  }
  return out;
}

// ------------------------------------------------------- coordinate codecs
// twist: co[0..6] base-3 (co[7] is forced by the orientation sum)
function twistEncode(co: number[]): number {
  let v = 0;
  for (let i = 6; i >= 0; i--) v = v * 3 + co[i];
  return v;
}
function twistDecode(v: number): number[] {
  const co = new Array(8);
  let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = v % 3; s += co[i]; v = (v / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
  return co;
}
// flip: eo[0..10] bits (eo[11] forced by even parity)
function flipEncode(eo: number[]): number {
  let v = 0;
  for (let i = 10; i >= 0; i--) v = v * 2 + eo[i];
  return v;
}
function flipDecode(v: number): number[] {
  const eo = new Array(12);
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = v % 2; s += eo[i]; v = (v / 2) | 0; }
  eo[11] = s % 2;
  return eo;
}
// slice: positions of the 4 middle edges (FR,FL,BL,BR = ep 8..11) + their order.
// slice = (494 - combIndex) * 24 + permIndex, combIndex = sum C(pos[k], k+1),
// so the solved positions [8,9,10,11] (combIndex 494) map to slice 0.
function sliceEncode(ep: number[]): number {
  const pos: number[] = [];
  const val: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { pos.push(i); val.push(ep[i] - 8); }
  let comb = 0;
  for (let k = 0; k < 4; k++) comb += CNK[pos[k]][k + 1];
  return (494 - comb) * 24 + lehmerEncode(val);
}
function sliceDecode(v: number): number[] {
  const perm = lehmerDecode(v % 24, 4);
  let comb = 494 - ((v / 24) | 0);
  const pos = new Array(4);
  for (let k = 3; k >= 0; k--) {
    let p = k;
    while (CNK[p + 1][k + 1] <= comb) p++;
    pos[k] = p;
    comb -= CNK[p][k + 1];
  }
  const ep = new Array(12);
  let u = 0;
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 4; k++) ep[pos[k]] = 8 + perm[k];
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = u++;
  return ep;
}
function cornerPermEncode(cp: number[]): number { return lehmerEncode(cp); }
function edgePermEncode(ep: number[]): number { return lehmerEncode(ep.slice(0, 8)); }
function slicePermEncode(ep: number[]): number {
  const val: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) val.push(ep[i] - 8);
  return lehmerEncode(val);
}

// ------------------------------------------------------- coordinate moves
function buildCoordMoves(): {
  twist: Uint16Array; flip: Uint16Array; slice: Uint16Array;
  corner: Uint16Array; edge: Uint16Array; slicePerm: Uint16Array;
} {
  const twist = new Uint16Array(2187 * 18);
  for (let v = 0; v < 2187; v++) {
    const co = twistDecode(v);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const nc = new Array(8);
      for (let i = 0; i < 8; i++) nc[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
      twist[v * 18 + m] = twistEncode(nc);
    }
  }
  const flip = new Uint16Array(2048 * 18);
  for (let v = 0; v < 2048; v++) {
    const eo = flipDecode(v);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const ne = new Array(12);
      for (let i = 0; i < 12; i++) ne[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2;
      flip[v * 18 + m] = flipEncode(ne);
    }
  }
  const slice = new Uint16Array(11880 * 18);
  for (let v = 0; v < 11880; v++) {
    const ep = sliceDecode(v);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const ne = new Array(12);
      for (let i = 0; i < 12; i++) ne[i] = ep[mv.ep[i]];
      slice[v * 18 + m] = sliceEncode(ne);
    }
  }
  const corner = new Uint16Array(40320 * 10);
  for (let v = 0; v < 40320; v++) {
    const cp = lehmerDecode(v, 8);
    for (let pi = 0; pi < 10; pi++) {
      const mv = MOVES[P2MOVES[pi]];
      const nc = new Array(8);
      for (let i = 0; i < 8; i++) nc[i] = cp[mv.cp[i]];
      corner[v * 10 + pi] = lehmerEncode(nc);
    }
  }
  const edge = new Uint16Array(40320 * 10);
  for (let v = 0; v < 40320; v++) {
    const ep8 = lehmerDecode(v, 8);
    for (let pi = 0; pi < 10; pi++) {
      const mv = MOVES[P2MOVES[pi]];
      const ne = new Array(8);
      for (let i = 0; i < 8; i++) ne[i] = ep8[mv.ep[i]];
      edge[v * 10 + pi] = lehmerEncode(ne);
    }
  }
  const slicePerm = new Uint16Array(24 * 10);
  for (let v = 0; v < 24; v++) {
    const perm = lehmerDecode(v, 4);
    const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8 + perm[0], 8 + perm[1], 8 + perm[2], 8 + perm[3]];
    for (let pi = 0; pi < 10; pi++) {
      const mv = MOVES[P2MOVES[pi]];
      const ne = new Array(12);
      for (let i = 0; i < 12; i++) ne[i] = ep[mv.ep[i]];
      slicePerm[v * 10 + pi] = slicePermEncode(ne);
    }
  }
  return { twist, flip, slice, corner, edge, slicePerm };
}

// ------------------------------------------------------------ pruning BFS
function bfs(size: number, nMoves: number, table: Uint16Array): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  dist[0] = 0;
  q[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const base = s * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = table[base + m];
      if (dist[t] === 255) { dist[t] = d; q[tail++] = t; }
    }
  }
  return dist;
}
// BFS over a pair of coordinates: state index = a * sizeB + b.
function bfsPair(sizeA: number, sizeB: number, nMoves: number, tabA: Uint16Array, tabB: Uint16Array): Uint8Array {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  dist[0] = 0;
  q[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const st = q[head++];
    const d = dist[st] + 1;
    const a = (st / sizeB) | 0;
    const b = st - a * sizeB;
    const ba = a * nMoves;
    const bb = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = tabA[ba + m] * sizeB + tabB[bb + m];
      if (dist[t] === 255) { dist[t] = d; q[tail++] = t; }
    }
  }
  return dist;
}

const CM = buildCoordMoves();
// Slice pruning: distance to the subgroup's slice states (sl < 24, any
// permutation of the slice edges), not to the single state sl = 0.
function bfsSlice(): Uint8Array {
  const dist = new Uint8Array(11880).fill(255);
  const q = new Int32Array(11880);
  let head = 0;
  let tail = 0;
  for (let p = 0; p < 24; p++) { dist[p] = 0; q[tail++] = p; }
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const base = s * 18;
    for (let m = 0; m < 18; m++) {
      const t = CM.slice[base + m];
      if (dist[t] === 255) { dist[t] = d; q[tail++] = t; }
    }
  }
  return dist;
}
const sliceP = bfsSlice();
const twistFlipP = bfsPair(2187, 2048, 18, CM.twist, CM.flip);
// Pair tables for phase 1, MULTI-SOURCE: distance to the subgroup states
// of the pair (slice<24, twist=0) / (slice<24, flip=0). Single-source
// (slice=0) would overestimate and prune optimal paths.
function bfsPairH(sizeA: number, sizeB: number, nMoves: number, tabA: Uint16Array, tabB: Uint16Array): Uint8Array {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  let head = 0;
  let tail = 0;
  for (let p = 0; p < 24; p++) { const s = p * sizeB; dist[s] = 0; q[tail++] = s; }
  while (head < tail) {
    const st = q[head++];
    const d = dist[st] + 1;
    const a = (st / sizeB) | 0;
    const b = st - a * sizeB;
    const ba = a * nMoves;
    const bb = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = tabA[ba + m] * sizeB + tabB[bb + m];
      if (dist[t] === 255) { dist[t] = d; q[tail++] = t; }
    }
  }
  return dist;
}
const sliceTwistP = bfsPairH(11880, 2187, 18, CM.slice, CM.twist);
const sliceFlipP = bfsPairH(11880, 2048, 18, CM.slice, CM.flip);
const cornerSliceP = bfsPair(40320, 24, 10, CM.corner, CM.slicePerm);
const edgeSliceP = bfsPair(40320, 24, 10, CM.edge, CM.slicePerm);

// ------------------------------------------- pattern databases (exact short
// distances). Built at startup by BFS; stored as sorted key arrays so
// lookups are binary searches (small memory, deterministic).
//   P2DB: phase-2 states (corner, edge, slicePerm) within 6 moves of solved.
//         key = (c*40320 + e)*24 + s; value = depth*1000000 + code, code the
//         base-10 digits of the phase-2 move indices (0..9) of the BFS path.
//   P1DB: phase-1 joint states (twist, flip, slice) within 4 moves of the
//         subgroup (any of its 24 slice permutations). key = (tw*2048 + fl)*11880 + sl;
//         value = depth*2000000 + code, code the base-18 digits of the
//         18-move indices of the BFS path.
// A shortest path never repeats a face consecutively (U U = U2, U U' = id)
// and never uses both orders of commuting opposite faces, so the face-pruned
// BFS still finds exact shortest distances.
// Open-addressing hash table over numeric keys (key+1 stored, 0 = empty).
// Lookup is a couple of probes instead of a binary search.
type HashDB = { keys: Float64Array; vals: Uint32Array; mask: number };
function hashDB(map: Map<number, number>): HashDB {
  let size = 1;
  while (size < map.size * 3) size *= 2;
  const keys = new Float64Array(size);
  const vals = new Uint32Array(size);
  const mask = size - 1;
  for (const [k, v] of map) {
    let h = (k ^ (k / 65536)) & mask;
    while (keys[h] !== 0) h = (h + 1) & mask;
    keys[h] = k + 1;
    vals[h] = v;
  }
  return { keys, vals, mask };
}
function dbLookup(db: HashDB, key: number): number {
  const keys = db.keys;
  const mask = db.mask;
  let h = (key ^ (key / 65536)) & mask;
  for (;;) {
    const k = keys[h];
    if (k === 0) return -1;
    if (k === key + 1) return db.vals[h];
    h = (h + 1) & mask;
  }
}
function buildP2DB(): HashDB {
  const map = new Map<number, number>();
  const qc: number[] = [0];
  const qe: number[] = [0];
  const qs: number[] = [0];
  const qf: number[] = [-1];
  const qcode: number[] = [0];
  const qd: number[] = [0];
  map.set(0, 0);
  let head = 0;
  while (head < qc.length) {
    const c = qc[head];
    const e = qe[head];
    const s = qs[head];
    const lf = qf[head];
    const code = qcode[head];
    const dep = qd[head];
    head++;
    if (dep === 6) continue;
    for (let pi = 0; pi < 10; pi++) {
      const m = P2MOVES[pi];
      const f = (m / 3) | 0;
      if (f === lf) continue;
      if (lf >= 0 && f === opp(lf) && f < lf) continue;
      const nc = CORNER_M[c * 10 + pi];
      const ne = EDGE_M[e * 10 + pi];
      const ns = SLICEP_M[s * 10 + pi];
      const key = (nc * 40320 + ne) * 24 + ns;
      if (!map.has(key)) {
        const ncode = code * 10 + pi;
        map.set(key, (dep + 1) * 1000000 + ncode);
        qc.push(nc); qe.push(ne); qs.push(ns); qf.push(f); qcode.push(ncode); qd.push(dep + 1);
      }
    }
  }
  return hashDB(map);
}
function buildP1DB(): HashDB {
  const map = new Map<number, number>();
  const qtw: number[] = [];
  const qfl: number[] = [];
  const qsl: number[] = [];
  const qf: number[] = [];
  const qcode: number[] = [];
  const qd: number[] = [];
  for (let p = 0; p < 24; p++) {
    map.set(p, 0);
    qtw.push(0); qfl.push(0); qsl.push(p); qf.push(-1); qcode.push(0); qd.push(0);
  }
  let head = 0;
  while (head < qtw.length) {
    const tw = qtw[head];
    const fl = qfl[head];
    const sl = qsl[head];
    const lf = qf[head];
    const code = qcode[head];
    const dep = qd[head];
    head++;
    if (dep === 4) continue;
    for (let m = 0; m < 18; m++) {
      const f = (m / 3) | 0;
      if (f === lf) continue;
      if (lf >= 0 && f === opp(lf) && f < lf) continue;
      const ntw = TWIST_M[tw * 18 + m];
      const nfl = FLIP_M[fl * 18 + m];
      const nsl = SLICE_M[sl * 18 + m];
      const key = (ntw * 2048 + nfl) * 11880 + nsl;
      if (!map.has(key)) {
        const ncode = code * 18 + m;
        map.set(key, (dep + 1) * 2000000 + ncode);
        qtw.push(ntw); qfl.push(nfl); qsl.push(nsl); qf.push(f); qcode.push(ncode); qd.push(dep + 1);
      }
    }
  }
  return hashDB(map);
}

// ------------------------------------------------------- facelet -> cubie
// Facelet indices (0-based, faces U,R,F,D,L,B, 9 each, row-major as seen outside):
//   corners URF UFL ULB UBR DFR DLF DBL DRB, edges UR UF UL UB DR DF DL DB FR FL BL BR
const CORNER_FL = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const CORNER_COL = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_FL = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const EDGE_COL = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function fromFacelets(s: string): { cp: number[]; co: number[]; ep: number[]; eo: number[] } {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FL[i];
    let ori = 0;
    while (ori < 3 && s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    const c0 = s[fl[ori]];
    const c1 = s[fl[(ori + 1) % 3]];
    const c2 = s[fl[(ori + 2) % 3]];
    cp[i] = CORNER_COL.indexOf(c0 + c1 + c2);
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FL[i];
    const a = s[fl[0]];
    const b = s[fl[1]];
    let j = EDGE_COL.indexOf(a + b);
    let o = 0;
    if (j < 0) { j = EDGE_COL.indexOf(b + a); o = 1; }
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

const CORNER_M = CM.corner;
const EDGE_M = CM.edge;
const SLICEP_M = CM.slicePerm;
const TWIST_M = CM.twist;
const FLIP_M = CM.flip;
const SLICE_M = CM.slice;

const P2DB = buildP2DB();
const P1DB = buildP1DB();

// ------------------------------------------------------------- two-phase
// Search state (module-level). Phase 1 walks coordinates only; at a subgroup
// leaf the cubie state is rebuilt by replaying the phase-1 path from the
// start cube (cheap: depth <= ~12) to get phase-2 coordinates.
//
// Structure (Kociemba): iterate the phase-1 depth limit d1 upward. For each
// d1, phase-1 DFS is pruned by depth + h > d1 (tight from the start), and
// subgroup states found are finished by phase 2 with the remaining length.
// One pass per cube: d1 increases monotonically while the total-length limit
// tightens whenever a shorter solution is found, so each d1 is visited once.
let nodes = 0;
let nodeLimit = 0;
let aborted = false;
let p2nodes = 0;
let p2limit = 100000;
let p2abort = false;
// Best solution found so far for the current cube (module-level so the
// search can tighten its limit live as better solutions appear).
let curBest: number[] | null = null;
let curBestLen = 23;
const p1Path = new Array(24);
const p2Path = new Array(24);
let startCp = [0, 1, 2, 3, 4, 5, 6, 7];
let startCo = [0, 0, 0, 0, 0, 0, 0, 0];
let startEp = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
let startEo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
// Scratch cubie state for leaf replays.
const cp = [0, 1, 2, 3, 4, 5, 6, 7];
const co = [0, 0, 0, 0, 0, 0, 0, 0];
const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const scp = new Array(8);
const sco = new Array(8);
const sep = new Array(12);
const seo = new Array(12);

function applyMove(m: number): void {
  const b8 = m * 8;
  const b12 = m * 12;
  for (let i = 0; i < 8; i++) { scp[i] = cp[MCP[b8 + i]]; sco[i] = (co[MCP[b8 + i]] + MCO[b8 + i]) % 3; }
  for (let i = 0; i < 12; i++) { sep[i] = ep[MEP[b12 + i]]; seo[i] = (eo[MEP[b12 + i]] + MEO[b12 + i]) % 2; }
  for (let i = 0; i < 8; i++) { cp[i] = scp[i]; co[i] = sco[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = sep[i]; eo[i] = seo[i]; }
}

// Inverse phase-2 move index: U<->U', U2, D<->D', D2, R2, L2, F2, B2.
const INV_PI = [2, 1, 0, 5, 4, 3, 6, 7, 8, 9];
let p1Depth = 0;
const order1: number[][] = [];
const order2: number[][] = [];
for (let i = 0; i < 25; i++) { order1.push(new Array(18)); order2.push(new Array(10)); }
// Scratch for child coordinates, filled by the ordering pass and reused
// by the recursion (avoids recomputing the three coordinate transitions).
const childTw = new Array(25);
const childFl = new Array(25);
const childSl = new Array(25);
for (let i = 0; i < 25; i++) { childTw[i] = new Array(18); childFl[i] = new Array(18); childSl[i] = new Array(18); }
const cntScratch = new Int32Array(13);
const ordS = new Array(18);
const cTwS = new Array(18);
const cFlS = new Array(18);
const cSlS = new Array(18);

// Record a solution if it beats the current best, tightening the limit.
// Returns nothing; the search continues (record-and-continue) so that the
// best solution at this phase-1 depth is found, not merely the first.
function record(p1Len: number, p2Len: number): void {
  const total = p1Len + p2Len;
  if (total >= curBestLen) return;
  curBest = p1Path.slice(0, p1Len).concat(p2Path.slice(0, p2Len));
  curBestLen = total;
}

// Phase 2. Returns true only when the global node cap fired (unwind all).
// p1Len is the phase-1 length already used; the phase-2 budget is
// curBestLen - 1 - p1Len, recomputed live as better solutions appear.
function phase2(depth: number, p1Len: number, c: number, e: number, s: number, prevFace: number): boolean {
  if (++nodes > nodeLimit) { aborted = true; return true; }
  if (++p2nodes > p2limit) { p2abort = true; return false; }
  const maxD = curBestLen - 1 - p1Len;
  if (depth > maxD) return false;
  if (c === 0 && e === 0 && s === 0) { record(p1Len, depth); return false; }
  // Pattern-database lookup: an exact distance <= 6. If the completed
  // solution beats the best, record it; either way this state needs no
  // deeper exploration (its exact distance is known).
  const cs = c * 24 + s;
  const es = e * 24 + s;
  let h = cornerSliceP[cs] > edgeSliceP[es] ? cornerSliceP[cs] : edgeSliceP[es];
  if (h <= 6) {
    const v = dbLookup(P2DB, (c * 40320 + e) * 24 + s);
    if (v >= 0) {
      const db = (v / 1000000) | 0;
      if (depth + db <= maxD) {
        let code = v - db * 1000000;
        for (let k = 0; k < db; k++) {
          const pi = code % 10;
          code = (code / 10) | 0;
          p2Path[depth + k] = P2MOVES[INV_PI[pi]];
        }
        record(p1Len, depth + db);
      }
      return false;
    }
    h = 7; // not in DB: true distance > 6
  }
  if (depth === maxD) return false;
  if (depth + h > maxD) return false;
  // Try the most promising moves first (smallest resulting heuristic).
  const ord = order2[depth];
  let n = 0;
  for (let pi = 0; pi < 10; pi++) {
    const m = P2MOVES[pi];
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && f === opp(prevFace) && f < prevFace) continue;
    const nc = CORNER_M[c * 10 + pi];
    const ne = EDGE_M[e * 10 + pi];
    const ns = SLICEP_M[s * 10 + pi];
    const ch = cornerSliceP[nc * 24 + ns] > edgeSliceP[ne * 24 + ns] ? cornerSliceP[nc * 24 + ns] : edgeSliceP[ne * 24 + ns];
    if (depth + 1 + ch > maxD) continue;
    ord[n++] = ch * 16 + pi;
  }
  for (let k = 0; k < 13; k++) cntScratch[k] = 0;
  for (let i = 0; i < n; i++) cntScratch[ord[i] >> 4]++;
  let acc2 = 0;
  for (let k = 0; k < 13; k++) { const c = cntScratch[k]; cntScratch[k] = acc2; acc2 += c; }
  for (let i = 0; i < n; i++) { const t = ord[i]; ordS[cntScratch[t >> 4]++] = t; }
  for (let i = 0; i < n; i++) ord[i] = ordS[i];
  for (let i = 0; i < n; i++) {
    const pi = ord[i] & 15;
    const m = P2MOVES[pi];
    const f = (m / 3) | 0;
    p2Path[depth] = m;
    if (phase2(depth + 1, p1Len, CORNER_M[c * 10 + pi], EDGE_M[e * 10 + pi], SLICEP_M[s * 10 + pi], f)) return true;
    if (p2abort) return false;
  }
  return false;
}

function phase1(depth: number, d1: number, tw: number, fl: number, sl: number, prevFace: number): boolean {
  if (++nodes > nodeLimit) { aborted = true; return true; }
  // Cheap heuristic first: it is a lower bound, so if it already exceeds
  // the remaining depth the exact database distance cannot save the node.
  const tf0 = tw * 2048 + fl;
  let h0 = twistFlipP[tf0];
  const stw = sliceTwistP[sl * 2187 + tw];
  if (stw > h0) h0 = stw;
  const sfl = sliceFlipP[sl * 2048 + fl];
  if (sfl > h0) h0 = sfl;
  if (depth + h0 > d1) return false;
  // Pattern-database lookup: an exact distance <= 4 to the subgroup (0 when
  // already in it). If the stored path fits within d1 and within the
  // current total limit, jump straight to the subgroup and try phase 2.
  const v1 = h0 > 4 ? -1 : dbLookup(P1DB, (tw * 2048 + fl) * 11880 + sl);
  let h: number;
  if (v1 >= 0) {
    const db = (v1 / 2000000) | 0;
    h = db;
    if (depth + db <= d1 && depth + db <= curBestLen - 1) {
      for (let i = 0; i < 8; i++) { cp[i] = startCp[i]; co[i] = startCo[i]; }
      for (let i = 0; i < 12; i++) { ep[i] = startEp[i]; eo[i] = startEo[i]; }
      for (let i = 0; i < depth; i++) applyMove(p1Path[i]);
      let code = v1 - db * 2000000;
      for (let k = 0; k < db; k++) {
        const mv = code % 18;
        code = (code / 18) | 0;
        const im = INV[mv];
        p1Path[depth + k] = im;
        applyMove(im);
      }
      p1Depth = depth + db;
      const lastFace = depth + db > 0 ? (p1Path[depth + db - 1] / 3) | 0 : -1;
      p2nodes = 0;
      p2abort = false;
      if (phase2(0, depth + db, cornerPermEncode(cp), edgePermEncode(ep), slicePermEncode(ep), lastFace)) return true;
    }
  } else {
    // Not in the database: the true distance to the subgroup is > 4.
    h = h0 < 5 ? 5 : h0;
  }
  if (depth === d1) return false;
  if (depth + h > d1) return false;
  // Try the most promising moves first (smallest resulting heuristic).
  // Child coordinates are computed once here and reused by the recursion.
  const ord = order1[depth];
  const cTw = childTw[depth];
  const cFl = childFl[depth];
  const cSl = childSl[depth];
  let n = 0;
  const thr = d1 - depth - 1;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && f === opp(prevFace) && f < prevFace) continue;
    const ntw = TWIST_M[tw * 18 + m];
    const nfl = FLIP_M[fl * 18 + m];
    const nsl = SLICE_M[sl * 18 + m];
    const tf = ntw * 2048 + nfl;
    // Prune-first: a child is kept only when every pair table is within
    // the remaining depth, so the first table that exceeds the threshold
    // already settles it (no need for the exact max of the other two).
    const a = twistFlipP[tf];
    if (a > thr) continue;
    const b = sliceTwistP[nsl * 2187 + ntw];
    if (b > thr) continue;
    const c = sliceFlipP[nsl * 2048 + nfl];
    if (c > thr) continue;
    const ch = a > b ? (a > c ? a : c) : (b > c ? b : c);
    cTw[n] = ntw; cFl[n] = nfl; cSl[n] = nsl;
    ord[n++] = ch * 32 + m;
  }
  // Counting sort by ch (0..12): linear, no O(n^2) insertion sort.
  const cnt = cntScratch;
  for (let k = 0; k < 13; k++) cnt[k] = 0;
  for (let i = 0; i < n; i++) cnt[ord[i] >> 5]++;
  let acc = 0;
  for (let k = 0; k < 13; k++) { const c = cnt[k]; cnt[k] = acc; acc += c; }
  for (let i = 0; i < n; i++) {
    const t = ord[i];
    const p = cnt[t >> 5]++;
    ordS[p] = t; cTwS[p] = cTw[i]; cFlS[p] = cFl[i]; cSlS[p] = cSl[i];
  }
  for (let i = 0; i < n; i++) { ord[i] = ordS[i]; cTw[i] = cTwS[i]; cFl[i] = cFlS[i]; cSl[i] = cSlS[i]; }
  for (let i = 0; i < n; i++) {
    const m = ord[i] & 31;
    const f = (m / 3) | 0;
    p1Path[depth] = m;
    if (phase1(depth + 1, d1, cTw[i], cFl[i], cSl[i], f)) return true;
  }
  return false;
}

// Total per-cube node budget, SHARED by the three axes (UD, FB, RL): the
// three searches together cost the same as one v1 run. Node counts are
// deterministic, so the budget - and therefore the output - does not depend
// on wall-clock speed. At ~9M nodes/s, 10 cubes cost at most ~22s of search
// plus ~2s of table building, well inside the 60s wall budget.
const PER_CUBE_NODES = 20000000;
// Adaptive d1=13 budget: at most this many extra nodes per cube, and at
// most this many across the whole run (cubes processed in id order).
const D13_PER_CUBE = 12000000;
let d13Remaining = 15000000;

type CubeState = {
  id: string;
  facelets: string;
  start: { cp: number[]; co: number[]; ep: number[]; eo: number[] };
  best: number[] | null;
  bestLen: number;
  nextD1: number;
  d1Max: number;
  tw0: number;
  fl0: number;
  sl0: number;
};

// Solve one axis (one conjugated copy of the cube) with a fixed node budget
// and an initial best length: only strictly shorter solutions are recorded,
// so a later axis only spends its budget trying to beat the earlier axes.
// Returns the nodes actually spent (<= budget).
function solveCube(state: CubeState, budget: number, initBestLen: number): number {
  startCp = state.start.cp;
  startCo = state.start.co;
  startEp = state.start.ep;
  startEo = state.start.eo;
  curBest = null;
  curBestLen = initBestLen;
  let spent = 0;
  let aborts = 0;
  while (state.nextD1 <= state.d1Max && state.nextD1 <= curBestLen - 1 && spent < budget && curBestLen > 15) {
    const d1 = state.nextD1;
    const before = curBestLen;
    nodes = 0;
    nodeLimit = budget - spent;
    aborted = false;
    phase1(0, d1, state.tw0, state.fl0, state.sl0, -1);
    spent += nodes;
    state.nextD1 = d1 + 1;
    if (curBest !== null) {
      state.best = curBest;
      state.bestLen = curBestLen;
    }
    if (curBestLen < before) aborts = 0;
    else if (aborted) { aborts++; } else { aborts = 0; }
  }
  return spent;
}

// ------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const start = fromFacelets(facelets);
  let solved = true;
  for (let i = 0; i < 8; i++) if (start.cp[i] !== i || start.co[i] !== 0) solved = false;
  for (let i = 0; i < 12; i++) if (start.ep[i] !== i || start.eo[i] !== 0) solved = false;
  let globalBest: number[] | null = solved ? [] : null;
  let globalBestLen = solved ? 0 : 23;
  if (!solved) {
    // Three axes, one shared 20M-node budget: UD (identity), FB (RotA),
    // RL (RotB). Each axis gets an equal share of the remaining budget
    // (unspent budget rolls over to the later axes), and each later axis
    // only searches for solutions strictly shorter than the best so far.
    const axes: { rot: CubieMove | null; back: number[] | null }[] = [
      { rot: null, back: null },
      { rot: ROT_A, back: CONJ_A_INV },
      { rot: ROT_B, back: CONJ_B_INV },
    ];
    let remaining = PER_CUBE_NODES;
    let bestAxis = 0;
    for (let a = 0; a < 3; a++) {
      if (remaining <= 0 || globalBestLen <= 15) break;
      const budget = Math.min(remaining, Math.ceil(remaining / (3 - a)));
      const axStart = axes[a].rot === null ? start : conjState(start, axes[a].rot);
      const state: CubeState = {
        id,
        facelets,
        start: axStart,
        best: null,
        bestLen: 23,
        nextD1: 0,
        d1Max: 12,
        tw0: twistEncode(axStart.co),
        fl0: flipEncode(axStart.eo),
        sl0: sliceEncode(axStart.ep),
      };
      remaining -= solveCube(state, budget, globalBestLen);
      if (state.best !== null && state.bestLen < globalBestLen) {
        globalBestLen = state.bestLen;
        bestAxis = a;
        globalBest = axes[a].back === null
          ? state.best
          : state.best.map((m) => (axes[a].back as number[])[m]);
      }
    }
    // Adaptive phase-1 depth 13 for the hardest cubes (best still >= 20):
    // one extra depth level on the axis that produced the best solution so
    // far. The d1=13 tree is ~10x the d1=12 tree, so it is capped by a
    // fixed node budget (deterministic, shared across cubes in id order)
    // to keep the total run inside the wall-clock budget.
    if (globalBestLen >= 20 && d13Remaining > 0) {
      const a = bestAxis;
      const budget = Math.min(d13Remaining, D13_PER_CUBE);
      const axStart = axes[a].rot === null ? start : conjState(start, axes[a].rot);
      const state: CubeState = {
        id,
        facelets,
        start: axStart,
        best: null,
        bestLen: 23,
        nextD1: 13,
        d1Max: 13,
        tw0: twistEncode(axStart.co),
        fl0: flipEncode(axStart.eo),
        sl0: sliceEncode(axStart.ep),
      };
      const spent = solveCube(state, budget, globalBestLen);
      d13Remaining -= spent;
      if (state.best !== null && state.bestLen < globalBestLen) {
        globalBestLen = state.bestLen;
        globalBest = axes[a].back === null
          ? state.best
          : state.best.map((m) => (axes[a].back as number[])[m]);
      }
    }
  }
  const sol = globalBest === null ? [] : globalBest;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
