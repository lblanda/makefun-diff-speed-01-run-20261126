// A faster drop-in for make.fun's makefun-diff 1.0.0: run(input) returns
// makefun-diff's own patch of input { old, new }, two texts, as one JSON
// string, exactly as makefun-diff 1.0.0 returns it, and faster.
//
// The rule (makefun-diff's header): a text is cut after every "\n"; the edit
// script keeps the common prefix, then the common suffix, and between them
// runs Myers's greedy search from the first lines (deletion wins ties over
// insertion, never past either text's end, no edge-diagonal pruning, every run
// of equal lines followed as far as it goes; the first path to reach both
// ends is the script). The patch is the "makefun-diff/1" header line, then
// one hunk per change run with up to 3 kept lines before and after, two runs
// at most 6 kept lines apart sharing a hunk; a line ending its text with no
// newline is written with one and followed by a "%" line.
//
// How this is faster than the house baseline (which builds the script out of
// one heap object per path and compares line strings): lines are interned to
// integer ids once, so every comparison is an int comparison; the search
// keeps only the furthest point per diagonal in typed arrays, one row per
// edit distance, and the script is rebuilt by walking that history back
// down (the same furthest-point choices, deletion on a tie, so the script
// is the same one). A row stores each furthest point as X + 1, so 0 means
// "no path" and a fresh row needs no fill. Inside a row, the insertion
// candidate of one diagonal is the deletion candidate of the next, so it is
// carried forward and each diagonal reads its row once.

/** The patch's first word. */
export const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
export const CONTEXT = 3;

/** The op of a kept, a deleted and an inserted line, as the patch writes them. */
const KEEP = '=';
const DELETE = '-';
const INSERT = '+';

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const parts = text.split('\n');
  const lines = [];
  const last = parts.length - 1;
  for (let i = 0; i < last; i++) lines.push(`${parts[i]}\n`);
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

/**
 * The runs of the edit script of ai into bi (Int32Array line ids):
 * [{ kind, count }], in order, the same script makefun-diff's editRuns
 * returns. Coordinates are counts consumed: X old lines, Y new lines, and
 * diagonal k = X - Y. A row of the search history stores, for each diagonal,
 * the furthest X reached on it with that many edits, plus one (0: no path).
 */
function editRuns(ai, bi) {
  const n = ai.length;
  const m = bi.length;
  const n1 = n + 1;
  const m2 = m + 2;
  const trace = [];
  // d = 0: the initial snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < n && y < m && ai[x] === bi[y]) { x++; y++; }
  const v0 = new Int32Array(1);
  v0[0] = x + 1;
  trace.push(v0);
  if (x === n && y === m) return [];
  let V = v0;
  let D = -1;
  let kEnd = 0;
  const maxEdit = n + m;
  outer: for (let d = 1; d <= maxEdit; d++) {
    const cur = new Int32Array(2 * d + 1);
    const base = d - 1;
    // k = -d: only the insertion candidate (diagonal k + 1 = -(d - 1), V index 0) can exist.
    {
      const k = -d;
      const B = V[0];
      if (B !== 0 && B < m2 + k) {
        let xx = B - 1;
        let yy = xx - k;
        while (xx < n && yy < m && ai[xx] === bi[yy]) { xx++; yy++; }
        cur[0] = xx + 1;
        if (xx === n && yy === m) { D = d; kEnd = k; trace.push(cur); break outer; }
      }
    }
    // Interior k = -d + 2 .. d - 2: both candidate indices are in range, and
    // the insertion candidate of one diagonal is the deletion candidate of
    // the next, so it is carried forward in aStored.
    let aStored = V[0];
    for (let k = -d + 2; k <= d - 2; k += 2) {
      const idx = k + d;
      const B = V[(k + 1) + base];
      // Furthest into the old text after one edit, deletion on a tie; -1
      // when the candidate cannot move (no path, or past its text's end).
      const xAfterDel = (aStored !== 0 && aStored !== n1) ? aStored : -1;
      const xAfterIns = (B !== 0 && B < m2 + k) ? B - 1 : -1;
      aStored = B;
      if (xAfterDel < 0 && xAfterIns < 0) continue;
      let xx = xAfterDel >= xAfterIns ? xAfterDel : xAfterIns;
      let yy = xx - k;
      while (xx < n && yy < m && ai[xx] === bi[yy]) { xx++; yy++; }
      cur[idx] = xx + 1;
      if (xx === n && yy === m) { D = d; kEnd = k; trace.push(cur); break outer; }
    }
    // k = d: only the deletion candidate can exist, and aStored already
    // holds it: the interior loop's last read was V[(d - 1) + base], the
    // diagonal k - 1 = d - 1 (for d = 1 the loop is empty and aStored is
    // V[0], the same diagonal).
    {
      const k = d;
      const A = aStored;
      if (A !== 0 && A !== n1) {
        let xx = A;
        let yy = xx - k;
        while (xx < n && yy < m && ai[xx] === bi[yy]) { xx++; yy++; }
        cur[2 * d] = xx + 1;
        if (xx === n && yy === m) { D = d; kEnd = k; trace.push(cur); break outer; }
      }
    }
    trace.push(cur);
    V = cur;
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');
  // Walk the history back down from (D, kEnd): at each step the predecessor
  // is the candidate the forward search chose (same comparison, same tie),
  // the snake is the run of kept lines between the edit and the point.
  const rev = [];
  let d = D;
  let k = kEnd;
  let X = trace[D][k + D] - 1;
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = rev[rev.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else rev.push({ kind, count });
  };
  while (d >= 1) {
    const prev = trace[d - 1];
    const base = d - 1;
    const iDel = (k - 1) + base;
    const iIns = (k + 1) + base;
    const A = (iDel >= 0 && iDel < prev.length) ? prev[iDel] : 0;
    const B = (iIns >= 0 && iIns < prev.length) ? prev[iIns] : 0;
    const xAfterDel = (A !== 0 && A !== n1) ? A : -1;
    const xAfterIns = (B !== 0 && B < m2 + k) ? B - 1 : -1;
    let editX;
    let kind;
    let pk;
    let pX;
    if (xAfterDel >= xAfterIns) {
      editX = xAfterDel; kind = DELETE; pk = k - 1; pX = A - 1;
    } else {
      editX = xAfterIns; kind = INSERT; pk = k + 1; pX = B - 1;
    }
    push(KEEP, X - editX);
    push(kind, 1);
    d--;
    k = pk;
    X = pX;
  }
  push(KEEP, X);
  rev.reverse();
  return rev;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`;
}

/** make.fun's own patch of input.old into input.new, as one JSON string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;
  // Intern lines to integer ids (one shared map: equal lines share an id).
  const ids = new Map();
  let nextId = 0;
  const ai = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let id = ids.get(a[i]);
    if (id === undefined) { id = nextId++; ids.set(a[i], id); }
    ai[i] = id;
  }
  const bi = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    let id = ids.get(b[i]);
    if (id === undefined) { id = nextId++; ids.set(b[i], id); }
    bi[i] = id;
  }
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && ai[prefix] === bi[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && ai[n - 1 - suffix] === bi[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...editRuns(ai.subarray(prefix, n - suffix), bi.subarray(prefix, m - suffix)));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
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
    let c = changes.at(-1);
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
    const h = hunks.at(-1);
    const prev = h?.at(-1);
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h.at(-1);
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written(KEEP, a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written(DELETE, a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written(INSERT, b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written(KEEP, a[at]));
  }
  return out.join('');
}
