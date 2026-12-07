# sakugra-mcp

> *What if instead of generating... you taught AI to draw?*

The MIT open core of **Sakugra™**: a local-first, fully deterministic creative engine with zero
diffusion weights. Every pixel comes from code you can read.

| Layer | Package | What it does |
| :-- | :-- | :-- |
| L0 | `@sakugra/contracts` | IEEE-754 `detMath`, schemas, PNG/GIF codecs, SHA-256 provenance, 3 starter style cartridges |
| L1 | `@sakugra/rig-core` | Superellipse loft rigs (starter: `capsule_man`), poses, clips |
| L3 | `@sakugra/pixel-renderer` | Fixed-point CPU rasterizer, cel / hatch looks, texel explain traces |
| L4 | `@sakugra/gate` | Proof gates incl. pure-TypeScript stripcheck, host doctor, stdio MCP server |

Starter content: palettes `sakugra_ink` and `sakugra_cel`, the `capsule_man` rig, and the
`dore_engraving`, `maritime_1bit_stipple` and `sobel_ascii` style cartridges.

The commercial **Sakugra™ Pro Studio** carries the rest: Verlet cloth, MediaPipe mocap, S0–S5 foley,
the Vulkan cinema pass, 3D `.obj` / `.glb` mesh import with Multi-Pass Portals and two-sided X-ray,
the 30 Pro cartridges, the Studio UI, the Brand Kit and the Asset Vault.

```bash
pnpm install
pnpm typecheck
node tools/sakugra-gate/src/doctorCli.ts     # host readiness + MCP configs
pnpm mcp                                     # stdio MCP server: list/preview/bake/explain/verify
```

Code: MIT License (see `LICENSE`), which covers copyright in these source files only.
Brand: `Sakugra™`, `Sakugra Atelier™` and the Dividers Seal are trademarks, not licensed by MIT; forks
must rebrand (see `TRADEMARK.md`). Third-party notices: `THIRD_PARTY_NOTICES.md`.
