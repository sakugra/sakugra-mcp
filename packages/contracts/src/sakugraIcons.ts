/**
 * Canonical SAKUGRA Hand-Inked Genga-Zine SVG Icon System (`sakugraIcons.ts`).
 *
 * Every icon across `sakugra.com`, `/atelier` (Phone-in-Bed), `ui://sakugra/atelier.html` (MCP App),
 * and Studio UI shares the exact same visual language as the Kitsune-Fude Brush-Spirit mark:
 *  - `32x32` viewBox, `2.5px` `#26170A` sumi-chocolate hand-inked outlines (`stroke-linecap="round"`)
 *  - Hard offset `[1.8px, 2.2px]` `#26170A` sticker drop-shadows
 *  - Cel fills strictly from the locked Sunshine Genga Zine palette (`#FFE845`, `#FFFDF9`,
 *    `#F14E38`, `#2558FF`, `#FF7AB8`, `#2CBA66`)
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

const INK = '#26170A';
const SUN = '#FFE845';
const CARD = '#FFFDF9';
const RED = '#F14E38';
const BLUE = '#2558FF';
const PINK = '#FF7AB8';
const MINT = '#2CBA66';

/** Inner `<g>` markup per icon in a `0 0 32 32` viewBox. */
export const SAKUGRA_ICON_BODIES: Readonly<Record<SakugraIconId, string>> = {
  idea_bulb:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M17.8 6.2a8.5 8.5 0 0 0-5.3 15.1l.6 3.5h8.2l.6-3.5A8.5 8.5 0 0 0 17.8 6.2Z" fill="${INK}" stroke="none" transform="translate(1.8 2.2)"/>` +
    `<path d="M16 5.5a8.5 8.5 0 0 0-5.2 15.2l.7 3.5h9l.7-3.5A8.5 8.5 0 0 0 16 5.5Z" fill="${SUN}"/>` +
    `<rect x="12" y="24" width="8" height="4" rx="1.6" fill="${CARD}"/>` +
    `<path d="M16 10.5l1.3 3.2 3.2 1.3-3.2 1.3-1.3 3.2-1.3-3.2-3.2-1.3 3.2-1.3Z" fill="${RED}" stroke-width="1.8"/>` +
    `<path d="M16 1.8v1.8M5.2 7.2l1.5 1.2M26.8 7.2l-1.5 1.2" stroke="${RED}" stroke-width="2.4"/>` +
    `</g>`,

  palette_swatches:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M16.5 5C9.6 5 4.5 10 4.5 16.2c0 6.3 5.2 11.3 11.8 11.3 2.5 0 4.2-1.6 4.2-3.6 0-1.5-.9-2.4-.9-3.5 0-1.3 1.1-2.2 2.6-2.2h2.1c2.6 0 4.4-2 4.4-4.8C28.7 8.5 23.2 5 16.5 5Z" fill="${INK}" stroke="none" transform="translate(1.8 2.2)"/>` +
    `<path d="M16 4.5C9.2 4.5 4 9.5 4 15.8 4 22 9.2 27 15.8 27c2.5 0 4.2-1.6 4.2-3.6 0-1.5-.9-2.4-.9-3.5 0-1.3 1.1-2.2 2.6-2.2h2.1c2.6 0 4.4-2 4.4-4.8 0-4.9-5.5-8.4-12.2-8.4Z" fill="${CARD}"/>` +
    `<circle cx="10.2" cy="12.2" r="2.3" fill="${RED}" stroke-width="2"/>` +
    `<circle cx="15.8" cy="9.6" r="2.3" fill="${BLUE}" stroke-width="2"/>` +
    `<circle cx="21.6" cy="12" r="2.3" fill="${SUN}" stroke-width="2"/>` +
    `<circle cx="10.8" cy="18.6" r="2.3" fill="${MINT}" stroke-width="2"/>` +
    `<circle cx="15.5" cy="22" r="1.8" fill="${PINK}" stroke-width="1.8"/>` +
    `</g>`,

  camera_mocap:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="5.5" y="10.2" width="23" height="16.5" rx="4" fill="${INK}" stroke="none"/>` +
    `<path d="M10.5 8.5l1.8-3h7.4l1.8 3h4.5a3 3 0 0 1 3 3v11a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3v-11a3 3 0 0 1 3-3Z" fill="${SUN}"/>` +
    `<circle cx="16" cy="17" r="5.4" fill="${BLUE}"/>` +
    `<circle cx="14.4" cy="15.4" r="1.7" fill="${CARD}" stroke="none"/>` +
    `<circle cx="24.2" cy="12.4" r="1.6" fill="${RED}" stroke-width="1.8"/>` +
    `</g>`,

  clapper_shot:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="5.8" y="8.2" width="22.4" height="19.5" rx="3" fill="${INK}" stroke="none"/>` +
    `<rect x="4" y="12" width="22.5" height="14" rx="2.6" fill="${CARD}"/>` +
    `<path d="M4 7.5a2.4 2.4 0 0 1 2.4-2.4h17.7a2.4 2.4 0 0 1 2.4 2.4V12H4Z" fill="${SUN}"/>` +
    `<path d="M9.5 5.2l-3 6.8M16.5 5.2l-3 6.8M23.5 5.2l-3 6.8"/>` +
    `<polygon points="13,15.5 20,19 13,22.5" fill="${RED}" stroke-width="2"/>` +
    `</g>`,

  film_60fps:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="5.8" y="7.2" width="22.4" height="19.8" rx="3" fill="${INK}" stroke="none"/>` +
    `<rect x="4" y="5.5" width="22.4" height="19.8" rx="3" fill="${PINK}"/>` +
    `<rect x="8.8" y="5.5" width="12.8" height="19.8" fill="${CARD}"/>` +
    `<path d="M4 10.5h4.8M4 15.4h4.8M4 20.3h4.8M21.6 10.5h4.8M21.6 15.4h4.8M21.6 20.3h4.8"/>` +
    `<polygon points="13.2,11.6 19.2,15.4 13.2,19.2" fill="${SUN}" stroke-width="2"/>` +
    `</g>`,

  spark_director:
    `<g stroke="${INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M15.8 5.2l2.6 6.8 6.8 2.6-6.8 2.6-2.6 6.8-2.6-6.8-6.8-2.6 6.8-2.6Z" fill="${INK}" stroke="none"/>` +
    `<path d="M14 3.5l2.6 6.8 6.8 2.6-6.8 2.6L14 22.3l-2.6-6.8-6.8-2.6 6.8-2.6Z" fill="${SUN}"/>` +
    `<path d="M24.2 17.2l1.4 3.6 3.6 1.4-3.6 1.4-1.4 3.6-1.4-3.6-3.6-1.4 3.6-1.4Z" fill="${RED}" stroke-width="2"/>` +
    `</g>`,

  fude_brush:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M24.5 4.5l3 3-11.2 11.2-3.4-.4-.4-3.4Z" fill="${SUN}"/>` +
    `<path d="M12.5 14.9l3.8 3.8c-1.5 3.6-4.4 5.8-9.8 5.8 1.8-2.2 2.2-4.2 2.6-6.2.4-1.9 1.6-3 3.4-3.4Z" fill="${RED}"/>` +
    `<path d="M5.5 27.5c4.5.4 9.5-.8 14.5-2.2" stroke="${BLUE}" stroke-width="2.6"/>` +
    `</g>`,

  hand_pinch:
    `<g stroke="${INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">` +
    `<circle cx="11.5" cy="11.5" r="5" fill="${SUN}" stroke="${RED}" stroke-dasharray="3 2.5"/>` +
    `<path d="M13 13.5c3.2-1.8 7.5-3.2 11.2-1.2 2.2 1.2 3.3 4.2 2.3 8.2-1 4-4.2 6.5-8.5 6.5-4.4 0-7.6-2.4-8.8-5.8-.7-2 1.2-3.5 3.4-2.4l3.2 1.6" fill="${CARD}"/>` +
    `<path d="M11.6 11.2l1.2-2.4M8.8 12.2l-2.4-.8" stroke="${RED}"/>` +
    `</g>`,

  katana_slash:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M6 22C8 10 18 5 28 7c-7 2.2-13.5 7.5-17 16.5Z" fill="${SUN}" stroke="${RED}" stroke-width="2.2"/>` +
    `<path d="M25.8 5.2L11.2 19.8l2 2L27.8 7.2Z" fill="${CARD}"/>` +
    `<path d="M9.5 18.2l4.3 4.3M6.2 25.8l4.6-4.6" stroke-width="3"/>` +
    `</g>`,

  starburst_4pt:
    `<g stroke="${INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">` +
    `<circle cx="16" cy="16" r="11" fill="${BLUE}"/>` +
    `<path d="M16 4.2l2.8 9 9 2.8-9 2.8-2.8 9-2.8-9-9-2.8 9-2.8Z" fill="${SUN}"/>` +
    `<circle cx="16" cy="16" r="2.2" fill="${CARD}" stroke="none"/>` +
    `</g>`,

  head_parallax:
    `<g stroke="${INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="4.5" y="5.5" width="23" height="21" rx="4" fill="${CARD}" stroke="${BLUE}" stroke-dasharray="4 3"/>` +
    `<circle cx="16" cy="13" r="4.2" fill="${SUN}"/>` +
    `<path d="M9.5 24.5c.8-3.8 3.4-5.8 6.5-5.8s5.7 2 6.5 5.8Z" fill="${PINK}"/>` +
    `<path d="M3 16h3.5M25.5 16H29" stroke="${RED}" stroke-width="2.6"/>` +
    `</g>`,

  download_tray:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="6.2" y="20.6" width="22" height="7.5" rx="2.6" fill="${INK}" stroke="none"/>` +
    `<rect x="4.5" y="19" width="22" height="7.5" rx="2.6" fill="${CARD}"/>` +
    `<path d="M8.5 22.8h10.5" stroke-width="2.2"/>` +
    `<circle cx="22.5" cy="22.8" r="1.5" fill="${MINT}" stroke="none"/>` +
    `<path d="M14.6 5.4h5.6v7.4h3.8l-6.6 7.4-6.6-7.4h3.8Z" fill="${INK}" stroke="none"/>` +
    `<path d="M13 3.8h5.6v7.4h3.8L15.8 18.6 9.2 11.2H13Z" fill="${SUN}"/>` +
    `</g>`,

  arrow_down:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M14.6 6h6v10.2h4.6L17.6 25.8 10 16.2h4.6Z" fill="${INK}" stroke="none"/>` +
    `<path d="M13 4.2h6v10.2h4.6L16 24 8.4 14.4H13Z" fill="${RED}"/>` +
    `<circle cx="16" cy="8.2" r="1.6" fill="${CARD}" stroke="none"/>` +
    `</g>`,

  arrow_right:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="M6 14.6h10.2V10l9.6 7.6-9.6 7.6v-4.6H6Z" fill="${INK}" stroke="none"/>` +
    `<path d="M4.2 13h10.2V8.4L24 16l-9.6 7.6V19H4.2Z" fill="${RED}"/>` +
    `<circle cx="8.2" cy="16" r="1.6" fill="${CARD}" stroke="none"/>` +
    `</g>`,

  seal_check:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<circle cx="17.2" cy="17.4" r="11" fill="${INK}" stroke="none"/>` +
    `<circle cx="15.6" cy="15.6" r="11" fill="${MINT}"/>` +
    `<path d="M10.4 15.8l3.6 3.8 7.2-7.6" fill="none" stroke="${CARD}" stroke-width="3.2"/>` +
    `</g>`,

  seal_warn:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<circle cx="17.2" cy="17.4" r="11" fill="${INK}" stroke="none"/>` +
    `<circle cx="15.6" cy="15.6" r="11" fill="${RED}"/>` +
    `<path d="M11.5 11.5l8.2 8.2M19.7 11.5l-8.2 8.2" fill="none" stroke="${CARD}" stroke-width="3"/>` +
    `</g>`,

  copy_sheets:
    `<g stroke="${INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="10.5" y="8.5" width="15" height="18" rx="2.6" fill="${SUN}"/>` +
    `<rect x="6.5" y="4.5" width="15" height="18" rx="2.6" fill="${CARD}"/>` +
    `<path d="M10 10h8M10 14.5h8M10 19h5" stroke-width="2.2"/>` +
    `</g>`,

  terminal_mcp:
    `<g stroke="${INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">` +
    `<rect x="5.8" y="7.2" width="22.4" height="19.5" rx="3.2" fill="${INK}" stroke="none"/>` +
    `<rect x="4" y="5.5" width="22.4" height="19.5" rx="3.2" fill="${CARD}"/>` +
    `<path d="M4 11h22.4" fill="none"/>` +
    `<rect x="4" y="5.5" width="22.4" height="5.5" rx="2.6" fill="${SUN}"/>` +
    `<path d="M9.2 15.2l3.8 3.2-3.8 3.2M15.4 21.6h5.4" fill="none" stroke="${BLUE}" stroke-width="2.6"/>` +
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
