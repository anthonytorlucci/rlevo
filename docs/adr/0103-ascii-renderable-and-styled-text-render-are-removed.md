---
project: rlevo
status: active
type: decision
date: 2026-12-05
tags: [adr, decision, architecture, visualisation, rlevo-core, rlevo-environments, public-surface, breaking-change]
---

# ADR 0103: `AsciiRenderable` and styled text rendering are removed

## Status

**Accepted (2026-12-05).**

Supersedes ADR [0013](0013-metrics-only-live-tui.md)'s part 4 (the demotion of
`AsciiRenderable` to an optional debug helper) and ADR
[0009](0009-move-styled-render-into-rlevo-core.md) (placing `AsciiRenderable`,
`StyledFrame`, `palette`, and the `rlevo_environments::render` re-export shim
in `rlevo-core` / `rlevo-environments`).

## Context

ADR 0009 hoisted `AsciiRenderable` and the terminal-shaped styled-text types
(`StyledFrame`, `StyledLine`, `StyledSpan`, `SpanStyle`, `Color`, `Modifier`,
`palette`) into `rlevo-core::render` so the live TUI and the static-HTML report
client could render text fallbacks without creating a crate cycle. ADR 0013
demoted `AsciiRenderable` to an optional debug helper once structured payloads
became the report tier's primary seam, and ADR [0096](0096-the-live-metrics-tui-is-deleted.md)
deleted the live TUI.

With the static-HTML report client and the `.rec` recording pipeline replaced
by `rlevo-rerun` consuming `rlevo_core::render::{Scene, SceneSource}`, neither
`AsciiRenderable` nor the styled-text vocabulary has a consumer:

- **Every drawn environment implements `SceneSource`.** The grid, toy-text,
  classic control, bandit, Box2D, and locomotion environments all draw
  pure-data 2-D `Scene` geometry (points, line strips, boxes, images, and
  named scalars). Even the environments that previously rendered only as text
  now draw structured scenes; for five of those six, the ASCII output had been
  a one-line status string, and logging text frames to a modern viewer would
  have revived what ADR 0013 rejected.
- **Surface area without a consumer.** `rlevo-core::render` carried 529 lines
  of `styled.rs` and `palette.rs` plus `ascii.rs`, and `rlevo-environments`
  carried 56 `AsciiRenderable` implementations and 57 `render_styled` methods
  with no remaining caller outside tests and one example (`pixel_grid`). Per
  ADR [0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md), public
  items without a consumer should be removed rather than carried indefinitely.

## Decision

1. **Remove `AsciiRenderable`, `styled`, and `palette` from `rlevo-core::render`.**
   `rlevo-core::render` exports only `scene` (`Scene`, `SceneSource`, `Point2`,
   `Rect`, `Image`, `Primitive`). No alias or deprecation shim is kept.
2. **Delete `rlevo_environments::render`.** That module existed solely to
   re-export `AsciiRenderable`, `styled`, and `palette` for backward
   compatibility after ADR 0009. Callers import `Scene` and `SceneSource`
   directly from `rlevo_core::render` (or `rlevo::core::render`).
3. **Remove all public `AsciiRenderable` implementations and `render_styled`
   methods across `rlevo-environments`.** Where in-crate layout tests read a
   plain ASCII representation of a grid or environment, keep the helper as
   `pub(crate)` rather than a public trait implementation.
4. **Rewrite the `pixel_grid` umbrella example.** Remove its `render_ascii()`
   calls and print the latent coordinates and projected image shape/pixel
   summary directly.

## Consequences

- **Lost:** An out-of-the-box terminal text picture of an environment with no
  viewer installed, and a 2-D text picture of optimization landscapes until a
  `SceneSource` landscape view is added.
- **Gained:** `rlevo-core::render` shrinks to a single pure-data geometry
  contract (`Scene` / `SceneSource`), removing over 50 redundant rendering
  implementations and all terminal colour/modifier types from the core crate.

## Alternatives considered

- **Deprecate `AsciiRenderable` in 0.7.0 and remove it in 0.8.0.** Rejected:
  0.7.0 already removes the static-HTML report and `.rec` recording layer in
  one release; keeping 56 dead implementations and `styled.rs`/`palette.rs` for
  an extra release cycle buys no migration path because `SceneSource` is
  already implemented on the environments and is not a drop-in signature for
  string rendering.
- **Keep `rlevo_environments::render` as a re-export of `rlevo_core::render::scene`.**
  Rejected: outside consumers already import `SceneSource` from
  `rlevo::core::render` (or `rlevo_core::render`), so a second re-export path
  in `rlevo-environments` duplicates the public surface without adding value.
