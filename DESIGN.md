---
name: xValue
description: A stop on the portfolio's Machine learning line.
colors:
  line-ml: "#7b3fe4"
  on-ml: "#ffffff"
  line-tint: "#ece4fc"
  line-deep: "#6a30d0"
  line-on-night: "#a98cf5"
  line-second-model: "#b397f3"
  night: "#0b0e13"
  on-night: "#eef0f2"
  on-night-muted: "#b3bac4"
  map-paper: "#fbfbf8"
  map-paper-shade: "#f1f1ec"
  ink: "#111111"
  ink-secondary: "#3c3c3a"
  ink-muted: "#61615e"
  rule: "#d9d9d4"
  open-market: "#8d939c"
typography:
  sign:
    fontFamily: "Overpass, Segoe UI, system-ui, sans-serif"
    fontSize: "clamp(2.6rem, 6.5vw, 5.75rem)"
    fontWeight: 900
    lineHeight: 0.92
    letterSpacing: "-0.04em"
  headline:
    fontFamily: "Overpass, Segoe UI, system-ui, sans-serif"
    fontSize: "clamp(2.4rem, 5vw, 4.25rem)"
    fontWeight: 900
    lineHeight: 0.95
    letterSpacing: "-0.035em"
  title:
    fontFamily: "Overpass, Segoe UI, system-ui, sans-serif"
    fontSize: "1.375rem"
    fontWeight: 900
    lineHeight: 1.2
  body:
    fontFamily: "Overpass, Segoe UI, system-ui, sans-serif"
    fontSize: "1.0625rem"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: "Overpass, Segoe UI, system-ui, sans-serif"
    fontSize: "0.9rem"
    fontWeight: 700
  code:
    fontFamily: "Overpass Mono, ui-monospace, Cascadia Mono, monospace"
    fontSize: "0.8rem"
    fontWeight: 600
rounded:
  sm: "4px"
  md: "10px"
  pill: "999px"
components:
  button-solid:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.map-paper}"
    rounded: "{rounded.pill}"
    height: "2.75rem"
  chip:
    backgroundColor: "#ffffff"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    height: "2.5rem"
  chip-active:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.map-paper}"
---

# Design System: xValue

## Overview

**North Star: the soccer stadium in the town.** The portfolio (vsntll.github.io) is a town seen from above and xValue is
its soccer ground. It has its own name and top bar, and loads the portfolio's stylesheets, fonts and top-bar script live. `site/template.html` holds only what
is particular to xValue. Night top bar, a pitch in its town on the first screen, paper under all data, night band for the proof, night footer.

## Colors

**The One Line Rule.** The only saturated colour is the line's purple. It means the model: its values, its wins, its rail.

**The Filled And Hollow Rule.** Purple and filled is the model, a bargain or a hit; ink is the market, the overprice or
the miss, drawn hollow where it is a small mark. Grey is a draw or neutral. Colour is never the only signal.

On night, marks and emphasis use `line-on-night`; small purple text on `line-tint` uses `line-deep`.

## Typography

Overpass for everything, heavy and tight at display sizes. Overpass Mono only for dates, ranks, xG, minutes, Elo badges
and code. Tabular figures everywhere. Sizes come from the portfolio's `--fs-*` steps.

## Layout

78rem wrap and the portfolio's `--s*` spacing. Heads pair a big title with a short intro in two columns, stacking at
900px. Tables reflow at 700px. The top bar scrolls away; the line strip is what sticks.

## Elevation & Depth

Flat. No box shadows, no glows. Separation is a 2px ink rule above a module and 1px rules between rows.

## Shapes

Pills for controls, circles for stops, 10px corners on the few framed panels. Rails turn in sharp 45 and 90 degree bends.

## Components

- **Pitch (signature):** the pages stand on the pitch as purple players joined by passing lines; Track record is the large white one.
- **Line strip (signature):** the tabs are stops on a purple rail and an ink train rides to the open page.
- **Price line:** a hollow ink stop for the price tag, a filled purple stop for the model, the gap drawn between them.
- **Modules:** ruled on paper, not boxed. Fixture cards, worked examples, the club header and the score are framed.
- **Startup board:** "Now approaching xValue" with a train crossing, then the doors open onto the pitch; skippable. Coming
  from the portfolio's map it is replaced by a zoom out from the turf (`sessionStorage.zoom`).
- **Motion:** lines draw, trains glide. It obeys the shared pause button and is off under reduced motion.

## Do's and Don'ts

- Do change shared looks (bar, buttons, tokens, sign, footer) in the portfolio, not here.
- Do keep a way back to the portfolio at the top and in the footer.
- Don't add another hue, a gradient or a shadow outside the first screen's town.
- Don't put figures on the first screen, or anything that reads as a betting site.
- Don't box modules into card grids.
