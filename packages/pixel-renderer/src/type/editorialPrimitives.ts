import { utf8, type EditorialPrimitiveSpec } from '@sakugra/contracts';
import { measureDeterministicText, renderDeterministicText, type DeterministicTextStyle } from './msdfFont.ts';
import { COBALT, fillRect, INK, rgbFromHex, strokeRing, VERMILION, type Rgb, type RgbaSurface } from './raster.ts';

const MONO = { face: 'editorial_mono' } as const;
const POSTER = { face: 'condensed_poster', weight: 'bold' } as const;

// ISO/IEC 15417 Table 1. Each symbol contributes alternating bar and space widths.
const CODE128 = [
  '212222', '222122', '222221', '121223', '121322', '131222', '122213', '122312', '132212', '221213',
  '221312', '231212', '112232', '122132', '122231', '113222', '123122', '123221', '223211', '221132',
  '221231', '213212', '223112', '312131', '311222', '321122', '321221', '312212', '322112', '322211',
  '212123', '212321', '232121', '111323', '131123', '131321', '112313', '132113', '132311', '211313',
  '231113', '231311', '112133', '112331', '132131', '113123', '113321', '133121', '313121', '211331',
  '231131', '213113', '213311', '213131', '311123', '311321', '331121', '312113', '312311', '332111',
  '314111', '221411', '431111', '111224', '111422', '121124', '121421', '141122', '141221', '112214',
  '112412', '122114', '122411', '142112', '142211', '241211', '221114', '413111', '241112', '134111',
  '111242', '121142', '121241', '114212', '124112', '124211', '411212', '421112', '421211', '212141',
  '214121', '412121', '111143', '111341', '131141', '114113', '114311', '411113', '411311', '113141',
  '114131', '311141', '411131', '211412', '211214', '211232', '2331112',
];

/** Set B for printable text, switching to A for controls and using FNC4 for high UTF-8 bytes. */
function code128Symbols(text: string): number[] {
  const symbols = [104];
  const setA = 101;
  const setB = 100;
  let activeSet = setB;
  for (const byte of utf8(text)) {
    const low = byte & 127;
    const requiredSet = low < 32 ? setA : low >= 96 ? setB : activeSet;
    if (activeSet !== requiredSet) {
      symbols.push(requiredSet);
      activeSet = requiredSet;
    }
    if (byte >= 128) symbols.push(activeSet);
    symbols.push(low < 32 ? low + 64 : low - 32);
  }
  let checksum = symbols[0];
  for (let i = 1; i < symbols.length; i++) checksum = (checksum + (i % 103) * symbols[i]) % 103;
  symbols.push(checksum % 103, 106);
  return symbols;
}

function barcode(surface: RgbaSurface, text: string, color: Rgb): void {
  const { width, height } = surface;
  const symbols = code128Symbols(text);
  const quiet = 10;
  const modules = (symbols.length - 1) * 11 + 13 + quiet * 2;
  const available = width * 0.9 / modules;
  const moduleWidth = available >= 1 ? Math.floor(available) : available;
  const left = Math.round((width - modules * moduleWidth) / 2);
  const top = height * 0.24;
  const bottom = Math.max(Math.round(top) + 1, Math.round(height * 0.76));
  let position = quiet;
  for (const symbol of symbols) {
    const runs = CODE128[symbol];
    for (let i = 0; i < runs.length; i++) {
      const next = position + Number(runs[i]);
      if (i % 2 === 0) fillRect(surface, left + position * moduleWidth, top, left + next * moduleWidth, bottom, color);
      position = next;
    }
  }
}

function grid(surface: RgbaSurface, spec: EditorialPrimitiveSpec, rule: Rgb, registration: Rgb): void {
  const { width, height } = surface;
  const left = Math.round(width * 0.09);
  const top = Math.round(height * 0.09);
  const right = Math.max(left, width - left - 1);
  const bottom = Math.max(top, height - top - 1);
  const columns = Math.min(spec.columns ?? 6, Math.max(1, right - left));
  const rows = Math.min(spec.rows ?? 4, Math.max(1, bottom - top));
  const tick = Math.max(2, Math.round(Math.min(width, height) * 0.023));
  for (let column = 0; column <= columns; column++) {
    const x = Math.round(left + (right - left) * column / columns);
    fillRect(surface, x, top, x + 1, bottom + 1, rule, 0.53);
    fillRect(surface, x, top - tick, x + 1, top, registration);
    fillRect(surface, x, bottom + 1, x + 1, bottom + 1 + tick, registration);
  }
  for (let row = 0; row <= rows; row++) {
    const y = Math.round(top + (bottom - top) * row / rows);
    fillRect(surface, left, y, right + 1, y + 1, rule, 0.53);
    fillRect(surface, left - tick, y, left, y + 1, registration);
    fillRect(surface, right + 1, y, right + 1 + tick, y + 1, registration);
  }
}

function reticle(surface: RgbaSurface, color: Rgb, registration: Rgb): void {
  const { width, height } = surface;
  const cx = Math.floor(width / 2);
  const cy = Math.floor(height / 2);
  const arm = Math.max(2, Math.round(Math.min(width, height) * 0.18));
  const gap = Math.max(1, Math.round(arm * 0.34));
  fillRect(surface, cx - arm, cy, cx - gap, cy + 1, color);
  fillRect(surface, cx + gap + 1, cy, cx + arm + 1, cy + 1, color);
  fillRect(surface, cx, cy - arm, cx + 1, cy - gap, color);
  fillRect(surface, cx, cy + gap + 1, cx + 1, cy + arm + 1, color);
  strokeRing(surface, cx + 0.5, cy + 0.5, Math.max(0.7, gap * 0.68), 1, registration);
  fillRect(surface, cx, cy, cx + 1, cy + 1, registration);

  const inset = Math.round(Math.min(width, height) * 0.075);
  const crop = Math.max(2, Math.round(arm * 0.55));
  for (const x of [inset, width - inset - 1]) {
    for (const y of [inset, height - inset - 1]) {
      const endX = x < cx ? x + crop : x - crop;
      const endY = y < cy ? y + crop : y - crop;
      fillRect(surface, Math.min(x, endX), y, Math.max(x, endX) + 1, y + 1, color);
      fillRect(surface, x, Math.min(y, endY), x + 1, Math.max(y, endY) + 1, color);
    }
  }
}

function fitWidth(text: string, style: DeterministicTextStyle, width: number): number {
  const measured = measureDeterministicText(text, style).width;
  return style.sizePx * (measured > width ? width / measured : 1);
}

function serialHeader(surface: RgbaSurface, spec: EditorialPrimitiveSpec, color: Rgb): void {
  const { rgba, width, height } = surface;
  const serial = (spec.serialNo ?? spec.text ?? '000').replace(/[\r\n]+/g, ' ').trim();
  const label = 'No. ' + (serial.replace(/^no\.\s*/i, '') || '000');
  const margin = width * 0.075;
  const style = { ...MONO, sizePx: Math.min(height * 0.16, width * 0.105, 42) };
  const sizePx = fitWidth(label, style, width - margin * 2);
  const top = height * 0.095;
  renderDeterministicText(rgba, width, height, label, {
    ...style, sizePx, x: margin, y: top, colorHex: spec.colorHex,
  });
  const rule = Math.round(top + sizePx * 1.57 + 1);
  fillRect(surface, margin, rule, width - margin, rule + 1, color);
}

function masthead(surface: RgbaSurface, spec: EditorialPrimitiveSpec): void {
  const { rgba, width, height } = surface;
  const text = (spec.text ?? 'SAKUGRA').replace(/\s+/g, ' ').trim() || 'SAKUGRA';
  const style = { ...POSTER, sizePx: Math.min(height * 0.48, 240) };
  const metrics = measureDeterministicText(text, style);
  renderDeterministicText(rgba, width, height, text, {
    ...style, colorHex: spec.colorHex, align: 'center', x: width / 2, y: (height - metrics.height) / 2,
    scaleX: width * 0.96 / metrics.width,
  });
}

const ONSET = /(?:bl|br|ch|cl|cr|dr|fl|fr|gl|gr|ph|pl|pr|sc|sh|sk|sl|sm|sn|sp|st|sw|th|tr|wh)$/i;

/** Break unmarked words at vowel groups; hyphens and line breaks allow authored splits. */
function stackedText(text: string): string {
  const words = text.trim().split(/[\s-]+/).filter(Boolean);
  if (/[-\r\n]/.test(text.trim())) return words.join('\n');
  return words.flatMap(word => {
    const vowels = [...word.matchAll(/[aeiouy]+/gi)];
    const parts: string[] = [];
    let start = 0;
    for (let i = 1; i < vowels.length; i++) {
      const previousEnd = vowels[i - 1].index + vowels[i - 1][0].length;
      const next = vowels[i].index;
      if (next === word.length - 1 && /e$/i.test(word)) break;
      const onset = word.slice(previousEnd, next);
      const cut = next - (ONSET.test(onset) ? 2 : 1);
      parts.push(word.slice(start, cut));
      start = cut;
    }
    return [...parts, word.slice(start)];
  }).join('\n');
}

function verticalStack(surface: RgbaSurface, spec: EditorialPrimitiveSpec): void {
  const { rgba, width, height } = surface;
  const text = stackedText(spec.text ?? 'SA-KU-GRA');
  const style = { ...POSTER, sizePx: Math.min(height * 0.3, 240) };
  const metrics = measureDeterministicText(text, style);
  if (!metrics.height) return;
  const sizePx = Math.min(fitWidth(text, style, width * 0.58), style.sizePx * height * 0.82 / metrics.height);
  renderDeterministicText(rgba, width, height, text, {
    ...style, sizePx, x: width * 0.085, y: height * 0.09, colorHex: spec.colorHex,
  });
}

/** Composite one editorial primitive into a straight-alpha RGBA8 frame. */
export function renderEditorialPrimitive(rgba: Uint8Array, width: number, height: number, spec: EditorialPrimitiveSpec): void {
  if (width <= 0 || height <= 0) return;
  const surface = { rgba, width, height };
  const ink = rgbFromHex(spec.colorHex, INK);
  const gridInk = rgbFromHex(spec.colorHex, COBALT);
  const registration = rgbFromHex(spec.colorHex, VERMILION);
  switch (spec.kind) {
    case 'swiss_grid': grid(surface, spec, gridInk, registration); break;
    case 'serial_header': serialHeader(surface, spec, ink); break;
    case 'barcode': barcode(surface, spec.text ?? spec.serialNo ?? '000', ink); break;
    case 'crosshair_reticle': reticle(surface, gridInk, registration); break;
    case 'stretched_masthead': masthead(surface, spec); break;
    case 'vertical_stack': verticalStack(surface, spec); break;
  }
}
