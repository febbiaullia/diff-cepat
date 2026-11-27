// DiffCepat: a faster drop-in for makefun-diff 1.0.0 (make.fun's own line diff, MIT; itself derived from
// jsdiff 9.0.0's Myers line diff, BSD-3-Clause). run(input) returns byte-for-byte the patch makefun-diff 1.0.0
// returns for input { old, new }, by the same rule, computed faster:
//
// - Lines are interned to small integer ids (one shared table for both texts), so every line comparison in the
//   search is an integer compare, never a string compare.
// - The edit script is Myers's greedy furthest-reaching search exactly as the reference states it: common
//   prefix, then common suffix of what is left, then for d = 0, 1, 2, ... and each diagonal k = x - y from -d
//   to d in steps of 2, the furthest point a path of d edits reaches on k is one old line past the furthest
//   (d-1)-point on k - 1 (a deletion) or one new line past the furthest (d-1)-point on k + 1 (an insertion),
//   whichever lies further into the old text, the deletion when both reach the same point; a move past either
//   text's end is no candidate; no edge diagonal is pruned; from that point the path follows every run of
//   equal lines as far as it goes; the first path to reach both ends is the script.
// - Instead of building a linked list of path components per step (the reference's object churn), the forward
//   pass keeps furthest points in flat Int32Arrays — the live frontier plus one stored band per d. The script
//   is then retraced from the final point with the same predecessor comparison the forward pass made. Same
//   choices, same script, no per-step allocation.
// - The patch is assembled with the reference's own grouping: change runs list deletions before insertions,
//   hunks show up to 3 kept lines before and after each run, and runs at most 6 kept lines apart share a hunk.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
const OP = ['=', '-', '+'];

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const lines = [];
  let start = 0;
  for (;;) {
    const nl = text.indexOf('\n', start);
    if (nl === -1) break;
    lines.push(text.slice(start, nl + 1));
    start = nl + 1;
  }
  if (start < text.length) lines.push(text.slice(start));
  return lines;
}

/** Intern both texts' lines to ids in one shared table; returns [oldIds, newIds] as Int32Arrays. */
function intern(a, b) {
  const table = new Map();
  const toIds = (lines) => {
    const ids = new Int32Array(lines.length);
    for (let i = 0; i < lines.length; i++) {
      let id = table.get(lines[i]);
      if (id === undefined) {
        id = table.size;
        table.set(lines[i], id);
      }
      ids[i] = id;
    }
    return ids;
  };
  return [toIds(a), toIds(b)];
}

/**
 * The edit script between the middle slices A (old) and B (new) as runs [{kind, count}], by the reference's
 * rule (see header). A and B are Int32Arrays of line ids; aOff/bOff are where the middles start in the full
 * id arrays, aLen/bLen their lengths.
 */
function editRuns(A, aOff, aLen, B, bOff, bLen) {
  if (aLen === 0) return bLen === 0 ? [] : [{ kind: INSERT, count: bLen }];
  if (bLen === 0) return [{ kind: DELETE, count: aLen }];

  const maxEdit = aLen + bLen;
  const offset = maxEdit + 1;
  // Furthest x (old lines consumed) per diagonal; -1 marks "no path reaches here".
  const V = new Int32Array(2 * maxEdit + 3).fill(-1);
  // The furthest x of every (d, k), kept for the retrace: entry for (d, k) sits at d*(d+1)/2 + (k + d)/2.
  // Preallocated generously (the edit distance of these texts runs to a few thousand) and grown if d passes it.
  let bands = new Int32Array(Math.min(1 << 24, Math.max(1024, (aLen + bLen) * 128)));
  const bandAt = (d, k) => (d * (d + 1)) / 2 + (k + d) / 2;

  // d = 0: the snake from the start.
  let x = 0;
  while (x < aLen && x < bLen && A[aOff + x] === B[bOff + x]) x++;
  V[offset] = x;
  bands[bandAt(0, 0)] = x;
  let endD = -1;
  let endK = 0;
  if (x >= aLen && x >= bLen) {
    endD = 0;
  } else {
    const aEnd = aOff + aLen;
    const bEnd = bOff + bLen;
    outer: for (let d = 1; d <= maxEdit; d++) {
      const need = ((d + 1) * (d + 2)) / 2;
      if (need > bands.length) {
        const grown = new Int32Array(Math.max(need, bands.length * 2));
        grown.set(bands);
        bands = grown;
      }
      let bandIdx = (d * (d + 1)) / 2; // bandAt(d, -d); each next diagonal is one further
      for (let k = -d; k <= d; k += 2, bandIdx++) {
        const idx = offset + k;
        const xDel = V[idx - 1]; // furthest on k - 1 at d - 1 (deletion candidate reaches xDel + 1)
        const xIns = V[idx + 1]; // furthest on k + 1 at d - 1 (insertion candidate reaches xIns)
        // A move past either text's end is no candidate (the reference's canRemove / canAdd).
        const canDel = xDel >= 0 && xDel < aLen;
        const canIns = xIns >= 0 && xIns - (k + 1) < bLen;
        if (!canDel && !canIns) {
          V[idx] = -1;
          bands[bandIdx] = -1;
          continue;
        }
        // The candidate further into the old text wins; the deletion wins a tie.
        const startX = canDel && (!canIns || xDel + 1 >= xIns) ? xDel + 1 : xIns;
        // Follow the snake: every run of lines equal in both, as far as it goes (absolute indices).
        let ax = aOff + startX;
        let bx = bOff + startX - k;
        while (ax < aEnd && bx < bEnd && A[ax] === B[bx]) {
          ax++;
          bx++;
        }
        const sx = ax - aOff;
        V[idx] = sx;
        bands[bandIdx] = sx;
        if (ax >= aEnd && bx >= bEnd) {
          endD = d;
          endK = k;
          break outer;
        }
      }
    }
  }
  if (endD === -1) throw new Error('diff: the search ended without reaching both ends');

  // Retrace from the final point with the stored bands: at each (d, k) the predecessor is the one the
  // forward pass chose (same comparison, same tie-break); the snake between the edit step's landing point
  // and this point is a run of keeps.
  const steps = []; // reversed edit steps: KEEP / DELETE / INSERT, one per line
  let cx = aLen;
  let cy = bLen;
  let ck = endK;
  for (let d = endD; d >= 1; d--) {
    const xDel = ck - 1 >= -(d - 1) ? bands[bandAt(d - 1, ck - 1)] : -1;
    const xIns = ck + 1 <= d - 1 ? bands[bandAt(d - 1, ck + 1)] : -1;
    const canDel = xDel >= 0 && xDel < aLen;
    const canIns = xIns >= 0 && xIns - (ck + 1) < bLen;
    const byDeletion = canDel && (!canIns || xDel + 1 >= xIns);
    const landX = byDeletion ? xDel + 1 : xIns; // where the edit step landed, before this d's snake
    while (cx > landX) {
      steps.push(KEEP);
      cx--;
      cy--;
    }
    if (byDeletion) {
      steps.push(DELETE);
      cx--;
      ck -= 1;
    } else {
      steps.push(INSERT);
      cy--;
      ck += 1;
    }
  }
  while (cx > 0) {
    steps.push(KEEP);
    cx--;
    cy--;
  }
  // Fold the reversed steps into runs in forward order.
  const runs = [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const kind = steps[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count++;
    else runs.push({ kind, count: 1 });
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.charCodeAt(line.length - 1) === 10 ? op + line : op + line + '\n%\n';
}

/** make.fun's own patch of input.old into input.new, byte for byte as makefun-diff 1.0.0 writes it. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;
  const [aIds, bIds] = intern(a, b);
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  const maxPrefix = Math.min(n, m);
  while (prefix < maxPrefix && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  const maxSuffix = Math.min(n, m) - prefix;
  while (suffix < maxSuffix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  for (const r of editRuns(aIds, prefix, n - prefix - suffix, bIds, prefix, m - prefix - suffix)) runs.push(r);
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h === undefined ? undefined : h[h.length - 1];
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written(OP[KEEP], a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written(OP[DELETE], a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written(OP[INSERT], b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written(OP[KEEP], a[at]));
  }
  return out.join('');
}
