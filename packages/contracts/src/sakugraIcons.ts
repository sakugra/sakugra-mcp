/**
 * Canonical SAKUGRA Copperplate & Riso SVG Icon System (`sakugraIcons.ts`).
 *
 * Every icon across `sakugra.com`, `/atelier`, `ui://sakugra/atelier.html` (MCP App) and the Studio UI
 * shares the F03 Geometer's Dividers language:
 *  - `32x32` viewBox, `1.8px-2.2px` `#12100E` burin-ink key-plate strokes (`stroke-linecap="round"`)
 *  - `#FBF6EA` rag-plate fills
 *  - `#FF3F2E` vermilion and `#1D3B72` soy-cobalt riso accents, offset `~1px` like a misregistered drum
 *  - Zero OS emojis, zero external icon fonts, zero network requests.
 */

export const SAKUGRA_ICON_IDS = [
  'idea_bulb',
  'palette_swatches',
  'camera_mocap',
  'clapper_shot',
  'film_60fps',
  'spark_director',
  'fude_brush',
  'hand_pinch',
  'katana_slash',
  'starburst_4pt',
  'head_parallax',
  'download_tray',
  'arrow_down',
  'arrow_right',
  'seal_check',
  'seal_warn',
  'copy_sheets',
  'terminal_mcp',
] as const;

export type SakugraIconId = (typeof SAKUGRA_ICON_IDS)[number];

const INK = '#12100E';
const RAG = '#FBF6EA';
const RED = '#FF3F2E';
const COB = '#1D3B72';
/** Key-plate group: burin ink outlines. */
const KEY = `<g stroke="${INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">`;
/** Misregistered riso drum plate (no key line) under the key plate. */
const MIS = 'stroke="none" transform="translate(1.1 .9)"';

/** Inner `<g>` markup per icon in a `0 0 32 32` viewBox. */
export const SAKUGRA_ICON_BODIES: Readonly<Record<SakugraIconId, string>> = {
  idea_bulb:
    KEY +
    `<path d="M16 5.5a8.5 8.5 0 0 0-5.2 15.2l.7 3.5h9l.7-3.5A8.5 8.5 0 0 0 16 5.5Z" fill="${RED}" ${MIS}/>` +
    `<path d="M16 5.5a8.5 8.5 0 0 0-5.2 15.2l.7 3.5h9l.7-3.5A8.5 8.5 0 0 0 16 5.5Z" fill="${RAG}"/>` +
    `<path d="M12.4 27.6h7.2" stroke-width="2.2"/>` +
    `<path d="M16 10.5l1.3 3.2 3.2 1.3-3.2 1.3-1.3 3.2-1.3-3.2-3.2-1.3 3.2-1.3Z" fill="${COB}" stroke-width="1.8"/>` +
    `<path d="M16 1.8v1.8M5.2 7.2l1.5 1.2M26.8 7.2l-1.5 1.2" stroke="${RED}" stroke-width="2.2"/>` +
    `</g>`,

  palette_swatches:
    KEY +
    `<path d="M16 4.5C9.2 4.5 4 9.5 4 15.8 4 22 9.2 27 15.8 27c2.5 0 4.2-1.6 4.2-3.6 0-1.5-.9-2.4-.9-3.5 0-1.3 1.1-2.2 2.6-2.2h2.1c2.6 0 4.4-2 4.4-4.8 0-4.9-5.5-8.4-12.2-8.4Z" fill="${COB}" ${MIS}/>` +
    `<path d="M16 4.5C9.2 4.5 4 9.5 4 15.8 4 22 9.2 27 15.8 27c2.5 0 4.2-1.6 4.2-3.6 0-1.5-.9-2.4-.9-3.5 0-1.3 1.1-2.2 2.6-2.2h2.1c2.6 0 4.4-2 4.4-4.8 0-4.9-5.5-8.4-12.2-8.4Z" fill="${RAG}"/>` +
    `<circle cx="10.2" cy="12.2" r="2.3" fill="${RED}" stroke-width="1.8"/>` +
    `<circle cx="15.8" cy="9.6" r="2.3" fill="${COB}" stroke-width="1.8"/>` +
    `<circle cx="21.6" cy="12" r="2.3" fill="${RAG}" stroke-width="1.8"/>` +
    `<circle cx="10.8" cy="18.6" r="2.3" fill="${INK}" stroke-width="1.8"/>` +
    `</g>`,

  camera_mocap:
    KEY +
    `<path d="M10.5 8.5l1.8-3h7.4l1.8 3h4.5a3 3 0 0 1 3 3v11a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3v-11a3 3 0 0 1 3-3Z" fill="${RED}" ${MIS}/>` +
    `<path d="M10.5 8.5l1.8-3h7.4l1.8 3h4.5a3 3 0 0 1 3 3v11a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3v-11a3 3 0 0 1 3-3Z" fill="${RAG}"/>` +
    `<circle cx="16" cy="17" r="5.4" fill="${COB}"/>` +
    `<circle cx="14.4" cy="15.4" r="1.6" fill="${RAG}" stroke="none"/>` +
    `<circle cx="24.2" cy="12.4" r="1.4" fill="${RED}" stroke-width="1.8"/>` +
    `</g>`,

  clapper_shot:
    KEY +
    `<rect x="4" y="12" width="22.5" height="14" rx="2.6" fill="${COB}" ${MIS}/>` +
    `<rect x="4" y="12" width="22.5" height="14" rx="2.6" fill="${RAG}"/>` +
    `<path d="M4 7.5a2.4 2.4 0 0 1 2.4-2.4h17.7a2.4 2.4 0 0 1 2.4 2.4V12H4Z" fill="${RAG}"/>` +
    `<path d="M9.5 5.2l-3 6.8M16.5 5.2l-3 6.8M23.5 5.2l-3 6.8" stroke-width="2.2"/>` +
    `<polygon points="13,15.5 20,19 13,22.5" fill="${RED}" stroke-width="1.8"/>` +
    `</g>`,

  film_60fps:
    KEY +
    `<rect x="4" y="5.5" width="22.4" height="19.8" rx="3" fill="${RED}" ${MIS}/>` +
    `<rect x="4" y="5.5" width="22.4" height="19.8" rx="3" fill="${COB}"/>` +
    `<rect x="8.8" y="5.5" width="12.8" height="19.8" fill="${RAG}"/>` +
    `<path d="M5.8 10.5h1.2M5.8 15.4h1.2M5.8 20.3h1.2M23.4 10.5h1.2M23.4 15.4h1.2M23.4 20.3h1.2" stroke="${RAG}" stroke-width="2.2"/>` +
    `<polygon points="13.2,11.6 19.2,15.4 13.2,19.2" fill="${RED}" stroke-width="1.8"/>` +
    `</g>`,

  spark_director:
    KEY +
    `<path d="M14 3.5l2.6 6.8 6.8 2.6-6.8 2.6L14 22.3l-2.6-6.8-6.8-2.6 6.8-2.6Z" fill="${RED}" ${MIS}/>` +
    `<path d="M14 3.5l2.6 6.8 6.8 2.6-6.8 2.6L14 22.3l-2.6-6.8-6.8-2.6 6.8-2.6Z" fill="${RAG}"/>` +
    `<path d="M14 8.6v8.6M9.7 12.9h8.6" stroke-width="1.8"/>` +
    `<path d="M24.2 17.2l1.4 3.6 3.6 1.4-3.6 1.4-1.4 3.6-1.4-3.6-3.6-1.4 3.6-1.4Z" fill="${COB}" stroke-width="1.8"/>` +
    `</g>`,

  fude_brush:
    KEY +
    `<path d="M24.5 4.5l3 3-11.2 11.2-3.4-.4-.4-3.4Z" fill="${RAG}"/>` +
    `<path d="M20.2 8.8l3 3" stroke-width="1.8"/>` +
    `<path d="M12.5 14.9l3.8 3.8c-1.5 3.6-4.4 5.8-9.8 5.8 1.8-2.2 2.2-4.2 2.6-6.2.4-1.9 1.6-3 3.4-3.4Z" fill="${RED}"/>` +
    `<path d="M5.5 27.5c4.5.4 9.5-.8 14.5-2.2" stroke="${COB}" stroke-width="2.2"/>` +
    `</g>`,

  hand_pinch:
    KEY +
    `<circle cx="11.5" cy="11.5" r="5" fill="${RAG}" stroke="${RED}" stroke-width="1.8" stroke-dasharray="3 2.5"/>` +
    `<path d="M13 13.5c3.2-1.8 7.5-3.2 11.2-1.2 2.2 1.2 3.3 4.2 2.3 8.2-1 4-4.2 6.5-8.5 6.5-4.4 0-7.6-2.4-8.8-5.8-.7-2 1.2-3.5 3.4-2.4l3.2 1.6" fill="${COB}" ${MIS}/>` +
    `<path d="M13 13.5c3.2-1.8 7.5-3.2 11.2-1.2 2.2 1.2 3.3 4.2 2.3 8.2-1 4-4.2 6.5-8.5 6.5-4.4 0-7.6-2.4-8.8-5.8-.7-2 1.2-3.5 3.4-2.4l3.2 1.6" fill="${RAG}"/>` +
    `<path d="M11.6 11.2l1.2-2.4M8.8 12.2l-2.4-.8" stroke="${RED}" stroke-width="2.2"/>` +
    `</g>`,

  katana_slash:
    KEY +
    `<path d="M6 22C8 10 18 5 28 7c-7 2.2-13.5 7.5-17 16.5Z" fill="${RED}" ${MIS}/>` +
    `<path d="M6 22C8 10 18 5 28 7c-7 2.2-13.5 7.5-17 16.5Z" fill="none" stroke-width="1.8"/>` +
    `<path d="M25.8 5.2L11.2 19.8l2 2L27.8 7.2Z" fill="${RAG}"/>` +
    `<path d="M9.5 18.2l4.3 4.3M6.2 25.8l4.6-4.6" stroke-width="2.2"/>` +
    `</g>`,

  starburst_4pt:
    KEY +
    `<circle cx="16" cy="16" r="11" fill="${COB}"/>` +
    `<path d="M16 4.2l2.8 9 9 2.8-9 2.8-2.8 9-2.8-9-9-2.8 9-2.8Z" fill="${RED}" ${MIS}/>` +
    `<path d="M16 4.2l2.8 9 9 2.8-9 2.8-2.8 9-2.8-9-9-2.8 9-2.8Z" fill="${RAG}"/>` +
    `<circle cx="16" cy="16" r="2" fill="${RED}" stroke="none"/>` +
    `</g>`,

  head_parallax:
    KEY +
    `<rect x="4.5" y="5.5" width="23" height="21" rx="4" fill="${RAG}" stroke="${COB}" stroke-width="1.8" stroke-dasharray="4 3"/>` +
    `<circle cx="16" cy="13" r="4.2" fill="${RED}" ${MIS}/>` +
    `<circle cx="16" cy="13" r="4.2" fill="${RAG}"/>` +
    `<path d="M9.5 24.5c.8-3.8 3.4-5.8 6.5-5.8s5.7 2 6.5 5.8Z" fill="${COB}"/>` +
    `<path d="M3 16h3.5M25.5 16H29" stroke="${RED}" stroke-width="2.2"/>` +
    `</g>`,

  download_tray:
    KEY +
    `<rect x="4.5" y="19" width="22" height="7.5" rx="2.6" fill="${COB}" ${MIS}/>` +
    `<rect x="4.5" y="19" width="22" height="7.5" rx="2.6" fill="${RAG}"/>` +
    `<path d="M8.5 22.8h10.5" stroke-width="1.8"/>` +
    `<circle cx="22.5" cy="22.8" r="1.5" fill="${RED}" stroke="none"/>` +
    `<path d="M13 3.8h5.6v7.4h3.8L15.8 18.6 9.2 11.2H13Z" fill="${RED}"/>` +
    `</g>`,

  arrow_down:
    KEY +
    `<path d="M13 4.2h6v10.2h4.6L16 24 8.4 14.4H13Z" fill="${COB}" ${MIS}/>` +
    `<path d="M13 4.2h6v10.2h4.6L16 24 8.4 14.4H13Z" fill="${RED}"/>` +
    `<circle cx="16" cy="8.2" r="1.5" fill="${RAG}" stroke="none"/>` +
    `</g>`,

  arrow_right:
    KEY +
    `<path d="M4.2 13h10.2V8.4L24 16l-9.6 7.6V19H4.2Z" fill="${COB}" ${MIS}/>` +
    `<path d="M4.2 13h10.2V8.4L24 16l-9.6 7.6V19H4.2Z" fill="${RED}"/>` +
    `<circle cx="8.2" cy="16" r="1.5" fill="${RAG}" stroke="none"/>` +
    `</g>`,

  seal_check:
    KEY +
    `<circle cx="15.6" cy="15.6" r="11" fill="${RED}" ${MIS}/>` +
    `<circle cx="15.6" cy="15.6" r="11" fill="${COB}"/>` +
    `<circle cx="15.6" cy="15.6" r="8.4" fill="none" stroke="${RAG}" stroke-width="1.8" stroke-dasharray="1.2 1.6"/>` +
    `<path d="M11.2 15.8l3.2 3.4 6.2-6.6" fill="none" stroke="${RAG}" stroke-width="2.2"/>` +
    `</g>`,

  seal_warn:
    KEY +
    `<circle cx="15.6" cy="15.6" r="11" fill="${COB}" ${MIS}/>` +
    `<circle cx="15.6" cy="15.6" r="11" fill="${RED}"/>` +
    `<path d="M12 12l7.2 7.2M19.2 12L12 19.2" fill="none" stroke="${RAG}" stroke-width="2.2"/>` +
    `</g>`,

  copy_sheets:
    KEY +
    `<rect x="10.5" y="8.5" width="15" height="18" rx="2.6" fill="${COB}" ${MIS}/>` +
    `<rect x="10.5" y="8.5" width="15" height="18" rx="2.6" fill="${RAG}"/>` +
    `<rect x="6.5" y="4.5" width="15" height="18" rx="2.6" fill="${RAG}"/>` +
    `<path d="M10 10h8M10 14.5h8M10 19h5" stroke-width="1.8"/>` +
    `<path d="M10 19h5" stroke="${RED}" stroke-width="1.8" transform="translate(.9 .7)"/>` +
    `</g>`,

  terminal_mcp:
    KEY +
    `<rect x="4" y="5.5" width="22.4" height="19.5" rx="3.2" fill="${RED}" ${MIS}/>` +
    `<rect x="4" y="5.5" width="22.4" height="19.5" rx="3.2" fill="${RAG}"/>` +
    `<path d="M7.2 5.5h16a3.2 3.2 0 0 1 3.2 3.2V11H4V8.7a3.2 3.2 0 0 1 3.2-3.2Z" fill="${COB}"/>` +
    `<path d="M9.2 15.2l3.8 3.2-3.8 3.2M15.4 21.6h5.4" fill="none" stroke="${RED}" stroke-width="2.2"/>` +
    `</g>`,
};

export function renderSakugraIconSvg(
  id: SakugraIconId,
  opts: { size?: number; className?: string } = {},
): string {
  const body = SAKUGRA_ICON_BODIES[id];
  if (!body) throw new Error(`Unknown Sakugra icon: ${String(id)}`);
  const size = opts.size ?? 20;
  const cls = opts.className ? ` class="${opts.className}"` : ' class="sk-ico"';
  return `<svg${cls} width="${size}" height="${size}" viewBox="0 0 32 32" aria-hidden="true" focusable="false">${body}</svg>`;
}

export function renderSakugraIconSpriteSymbolsSvg(): string {
  return SAKUGRA_ICON_IDS.map((id) => `<symbol id="ico-${id}" viewBox="0 0 32 32">${SAKUGRA_ICON_BODIES[id]}</symbol>`).join('\n    ');
}
