import { evalCubicBezierPoint } from '@sakugra/contracts';

type Segment = readonly [ax: number, ay: number, bx: number, by: number];

export interface GlyphPath {
  segments: readonly Segment[];
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

// Original geometric centerlines on a ten-unit cap height, with a seven-unit
// x-height and three units for descenders. M, L and C use SVG path coordinates.
const PATHS: Record<string, string> = {
  A: 'M 0 10 L 3.4 0 L 6.8 10 M 1.2 6.7 L 5.6 6.7',
  B: 'M 0 10 L 0 0 L 3.1 0 C 6.9 0 6.9 4.6 3.1 4.6 L 0 4.6 M 3.1 4.6 C 7.5 4.6 7.5 10 3.1 10 L 0 10',
  C: 'M 6.6 1.4 C 4.4 -1.7 0 0.3 0 5 C 0 9.7 4.4 11.7 6.6 8.6',
  D: 'M 0 10 L 0 0 L 2 0 C 8.1 0 8.1 10 2 10 L 0 10',
  E: 'M 5.9 0 L 0 0 L 0 10 L 5.9 10 M 0 4.7 L 5 4.7',
  F: 'M 0 10 L 0 0 L 5.9 0 M 0 4.7 L 4.8 4.7',
  G: 'M 6.8 1.4 C 4.1 -1.7 0 0.4 0 5 C 0 9.9 4.4 11.4 6.9 8.8 L 6.9 5.4 L 4.2 5.4',
  H: 'M 0 0 L 0 10 M 6.4 0 L 6.4 10 M 0 4.8 L 6.4 4.8',
  I: 'M 0 0 L 3 0 M 1.5 0 L 1.5 10 M 0 10 L 3 10',
  J: 'M 4.7 0 L 4.7 7.6 C 4.7 10.9 0.6 11 0 8.4',
  K: 'M 0 0 L 0 10 M 6 0 L 0 5.8 M 2.3 3.6 L 6.4 10',
  L: 'M 0 0 L 0 10 L 5.7 10',
  M: 'M 0 10 L 0 0 L 3.8 6 L 7.6 0 L 7.6 10',
  N: 'M 0 10 L 0 0 L 6.3 10 L 6.3 0',
  O: 'M 3.5 0 C 8.2 0 8.2 10 3.5 10 C -1.2 10 -1.2 0 3.5 0',
  P: 'M 0 10 L 0 0 L 3.1 0 C 7.1 0 7.1 5.2 3.1 5.2 L 0 5.2',
  Q: 'M 3.5 0 C 8.2 0 8.2 10 3.5 10 C -1.2 10 -1.2 0 3.5 0 M 4.6 7.2 L 7.1 10.8',
  R: 'M 0 10 L 0 0 L 3.1 0 C 7.1 0 7.1 5.1 3.1 5.1 L 0 5.1 M 3 5.1 L 6.4 10',
  S: 'M 5.9 1 C 3.3 -1.2 0 0.1 0 2.7 C 0 5.6 6.2 4.1 6.2 7.4 C 6.2 10.3 2.1 10.9 0 8.8',
  T: 'M 0 0 L 6.8 0 M 3.4 0 L 3.4 10',
  U: 'M 0 0 L 0 6.4 C 0 11.3 6.4 11.3 6.4 6.4 L 6.4 0',
  V: 'M 0 0 L 3.4 10 L 6.8 0',
  W: 'M 0 0 L 2.2 10 L 4.4 3 L 6.6 10 L 8.8 0',
  X: 'M 0 0 L 6.4 10 M 6.4 0 L 0 10',
  Y: 'M 0 0 L 3.3 5.5 L 6.6 0 M 3.3 5.5 L 3.3 10',
  Z: 'M 0 0 L 6.2 0 L 0 10 L 6.2 10',
  a: 'M 0.3 4 C 2 2.3 5.2 2.8 5.2 5.3 L 5.2 10 M 5.2 6.2 L 2.4 6.2 C -0.7 6.2 -0.7 10 2.1 10 C 3.4 10 4.6 9.4 5.2 8.5',
  b: 'M 0 0 L 0 10 M 0 4.7 C 1.4 2.1 5.6 2.1 5.6 6.5 C 5.6 10.9 1.4 10.9 0 8.5',
  c: 'M 4.9 4.1 C 2.9 1.8 0 3.5 0 6.5 C 0 9.5 2.9 11.2 4.9 8.9',
  d: 'M 5.6 0 L 5.6 10 M 5.6 4.7 C 4.2 2.1 0 2.1 0 6.5 C 0 10.9 4.2 10.9 5.6 8.5',
  e: 'M 0 6.3 L 5.5 6.3 C 5.5 1.6 0 2 0 6.4 C 0 10.2 3.4 10.9 5.1 9.1',
  f: 'M 1.5 10 L 1.5 2.3 C 1.5 0.2 2.9 -0.5 4.4 0.3 M 0 3.2 L 3.8 3.2',
  g: 'M 5.5 3 L 5.5 9.9 C 5.5 13.2 2.5 13.7 0.7 12.3 M 5.5 4.5 C 4 2.1 0 2.2 0 6.2 C 0 10.3 4 10.4 5.5 8',
  h: 'M 0 0 L 0 10 M 0 5 C 1.4 2.3 5.3 2.1 5.3 5.8 L 5.3 10',
  i: 'M 0 3.2 L 0 10 M 0 0.5 L 0 0.5',
  j: 'M 1.7 3.2 L 1.7 10.8 C 1.7 12.1 1.2 13 0 13 M 1.7 0.5 L 1.7 0.5',
  k: 'M 0 0 L 0 10 M 4.9 3.2 L 0 7.6 M 2 5.8 L 5.2 10',
  l: 'M 0 0 L 0 8.4 C 0 9.5 0.6 10 1.4 10',
  m: 'M 0 10 L 0 3.2 M 0 4.9 C 1.5 2.1 4 2.4 4 5.6 L 4 10 M 4 4.9 C 5.5 2.1 8 2.4 8 5.6 L 8 10',
  n: 'M 0 10 L 0 3.2 M 0 5 C 1.4 2.3 5.3 2.1 5.3 5.8 L 5.3 10',
  o: 'M 2.8 3 C 6.6 3 6.6 10 2.8 10 C -1 10 -1 3 2.8 3',
  p: 'M 0 13 L 0 3.2 M 0 4.7 C 1.4 2.1 5.6 2.1 5.6 6.5 C 5.6 10.9 1.4 10.9 0 8.5',
  q: 'M 5.6 13 L 5.6 3.2 M 5.6 4.7 C 4.2 2.1 0 2.1 0 6.5 C 0 10.9 4.2 10.9 5.6 8.5',
  r: 'M 0 10 L 0 3.2 M 0 5.8 C 0.6 3.6 2.1 2.7 3.5 3.2',
  s: 'M 4.7 3.8 C 2.8 2.3 0.1 3 0.1 4.8 C 0.1 7 4.9 5.8 4.9 8.2 C 4.9 10.3 1.6 10.5 0 9.1',
  t: 'M 1.4 1 L 1.4 7.8 C 1.4 9.7 2.5 10.3 3.8 9.8 M 0 3.2 L 3.7 3.2',
  u: 'M 0 3.2 L 0 7.4 C 0 11 3.9 10.4 5.2 8 M 5.2 3.2 L 5.2 10',
  v: 'M 0 3.2 L 2.6 10 L 5.2 3.2',
  w: 'M 0 3.2 L 1.8 10 L 3.7 5.1 L 5.6 10 L 7.4 3.2',
  x: 'M 0 3.2 L 5 10 M 5 3.2 L 0 10',
  y: 'M 0 3.2 L 2.6 10 M 5.2 3.2 L 2.2 11.3 C 1.8 12.5 1 13 0 13',
  z: 'M 0 3.2 L 4.9 3.2 L 0 10 L 4.9 10',
  0: 'M 3.1 0 C 7.3 0 7.3 10 3.1 10 C -1.1 10 -1.1 0 3.1 0',
  1: 'M 0 2 L 2.5 0 L 2.5 10 M 0 10 L 5 10',
  2: 'M 0.2 1.9 C 1.2 -1 6.3 -0.6 6.1 2.6 C 6 5 2.2 7.3 0 10 L 6.4 10',
  3: 'M 0.3 1 C 1.9 -0.5 5.9 -0.6 5.9 2.5 C 5.9 4 4.5 4.8 2.6 4.8 C 4.8 4.8 6.3 5.7 6.3 7.4 C 6.3 10.5 1.7 10.7 0 8.9',
  4: 'M 6.6 7 L 0 7 L 4.8 0 L 4.8 10',
  5: 'M 6 0 L 0.9 0 L 0.4 4.7 C 2.5 3.2 6.3 3.6 6.3 7 C 6.3 10.3 2.2 10.9 0 9',
  6: 'M 5.8 0.8 C 2.2 -1.8 0 2.3 0 6.4 C 0 11.4 6.3 11.1 6.3 7.1 C 6.3 3.6 2.2 3.2 0.1 5.8',
  7: 'M 0 0 L 6.4 0 L 2.2 10',
  8: 'M 3.1 0 C 6.9 0 6.9 4.6 3.1 4.6 C -0.7 4.6 -0.7 0 3.1 0 M 3.1 4.6 C 7.3 4.6 7.3 10 3.1 10 C -1.1 10 -1.1 4.6 3.1 4.6',
  9: 'M 0.5 9.2 C 4.1 11.8 6.3 7.7 6.3 3.6 C 6.3 -1.4 0 -1.1 0 2.9 C 0 6.4 4.1 6.8 6.2 4.2',
  '!': 'M 0 0 L 0 6.9 M 0 10 L 0 10',
  '"': 'M 0 0 L 0 2.6 M 2.4 0 L 2.4 2.6',
  '#': 'M 2 0 L 0.8 10 M 5.3 0 L 4.1 10 M 0 3.4 L 6.2 3.4 M 0 6.7 L 6.2 6.7',
  '$': 'M 5.5 2 C 3.2 0.2 0 1 0 3.2 C 0 5.7 5.8 4.4 5.8 7 C 5.8 9.6 2 10 0 8.3 M 2.9 0 L 2.9 10.7',
  '%': 'M 0.4 10 L 7.3 0 M 1.4 0 C 3.4 0 3.4 3.3 1.4 3.3 C -0.6 3.3 -0.6 0 1.4 0 M 6.3 6.7 C 8.3 6.7 8.3 10 6.3 10 C 4.3 10 4.3 6.7 6.3 6.7',
  '&': 'M 7.2 10 L 1.5 3.2 C -1.2 -0.2 6.3 -1.4 5.1 2.2 C 4.7 3.6 0 4.8 0 7.5 C 0 11.3 5.6 10.9 6.9 5.4',
  "'": 'M 0.5 0 L 0 2.6',
  '(': 'M 2.7 0 C -0.7 3.1 -0.7 7.9 2.7 11',
  ')': 'M 0 0 C 3.4 3.1 3.4 7.9 0 11',
  '*': 'M 2.5 0 L 2.5 4.8 M 0.2 1.1 L 4.8 3.7 M 4.8 1.1 L 0.2 3.7',
  '+': 'M 0 5.5 L 5.6 5.5 M 2.8 2.7 L 2.8 8.3',
  ',': 'M 0.9 9.8 C 1 10.7 0.5 11.6 0 12',
  '-': 'M 0 5.9 L 3.4 5.9',
  '.': 'M 0 10 L 0 10',
  '/': 'M 0 10 L 5.4 0',
  ':': 'M 0 4 L 0 4 M 0 9.6 L 0 9.6',
  ';': 'M 0.9 4 L 0.9 4 M 0.9 9.6 C 1 10.7 0.5 11.6 0 12',
  '<': 'M 5.1 2.5 L 0 5.5 L 5.1 8.5',
  '=': 'M 0 4 L 5.6 4 M 0 7 L 5.6 7',
  '>': 'M 0 2.5 L 5.1 5.5 L 0 8.5',
  '?': 'M 0 2 C 0.8 -0.8 5.9 -0.7 5.9 2.1 C 5.9 4.4 2.8 4.2 2.8 6.8 M 2.8 10 L 2.8 10',
  '@': 'M 5.9 8.8 C 2.2 11.6 0 8.5 0 5 C 0 -1.5 8.7 -1.7 8.7 4.4 C 8.7 8.1 5.7 8.1 5.7 6.7 L 6.1 2.9 M 5.8 3.5 C 3 0.9 1.9 6.2 3.4 7 C 4.1 7.6 5.3 7 5.7 5.9',
  '[': 'M 2.5 0 L 0 0 L 0 11 L 2.5 11',
  '\\': 'M 0 0 L 5.4 10',
  ']': 'M 0 0 L 2.5 0 L 2.5 11 L 0 11',
  '^': 'M 0 3.7 L 2.4 0 L 4.8 3.7',
  _: 'M 0 11.5 L 6 11.5',
  '\x60': 'M 0 0 L 1.2 1.6',
  '{': 'M 3.2 0 C -0.5 0 3.2 4.7 0 5.5 C 3.2 6.3 -0.5 11 3.2 11',
  '|': 'M 0 0 L 0 11',
  '}': 'M 0 0 C 3.7 0 0 4.7 3.2 5.5 C 0 6.3 3.7 11 0 11',
  '~': 'M 0 5.6 C 1.4 2.9 3.2 7.6 5.6 5',
  '–': 'M 0 5.9 L 5.4 5.9',
  '—': 'M 0 5.9 L 8.5 5.9',
  '…': 'M 0 10 L 0 10 M 2.4 10 L 2.4 10 M 4.8 10 L 4.8 10',
  '·': 'M 0 5.9 L 0 5.9',
};

function compilePath(path: string): GlyphPath {
  const tokens = path.split(' ');
  const segments: Segment[] = [];
  let point = { x: 0, y: 0 };
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const segmentTo = (next: { x: number; y: number }) => {
    segments.push([point.x, point.y, next.x, next.y]);
    minX = Math.min(minX, point.x, next.x);
    minY = Math.min(minY, point.y, next.y);
    maxX = Math.max(maxX, point.x, next.x);
    maxY = Math.max(maxY, point.y, next.y);
    point = next;
  };

  for (let i = 0; i < tokens.length;) {
    const command = tokens[i++];
    const p1 = { x: Number(tokens[i++]), y: Number(tokens[i++]) };
    if (command === 'M') point = p1;
    if (command === 'L') segmentTo(p1);
    if (command === 'C') {
      const p2 = { x: Number(tokens[i++]), y: Number(tokens[i++]) };
      const p3 = { x: Number(tokens[i++]), y: Number(tokens[i++]) };
      const curve = { p0: point, p1, p2, p3 };
      for (let step = 1; step <= 24; step++) segmentTo(evalCubicBezierPoint(curve, step / 24));
    }
  }
  return { segments, minX, minY, maxX, maxY };
}

const GLYPHS = new Map(Object.entries(PATHS).map(([char, path]) => [char, compilePath(path)]));
const MISSING = GLYPHS.get('?')!;
const ALIASES: Record<string, string> = { '‘': "'", '’': "'", '“': '"', '”': '"', '−': '-' };

export function glyphPath(char: string): GlyphPath | undefined {
  if (char === ' ' || char === '\t' || char === '\u00a0') return undefined;
  return GLYPHS.get(ALIASES[char] ?? char) ?? MISSING;
}
