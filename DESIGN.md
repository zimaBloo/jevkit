---
name: Jev
description: A one-screen glass workbench that shows Jev's decision, how sure it is, and the page it came from.
colors:
  accent: "#0a66d8"
  accent-hover: "#0858bd"
  accent-dark: "#4c9dff"
  accent-fill-dark: "#1f6fe0"
  accent-soft: "rgba(10, 102, 216, 0.12)"
  accent-ring: "rgba(10, 102, 216, 0.38)"
  yes: "#11733a"
  yes-fill: "#2fb45f"
  yes-soft: "rgba(47, 180, 95, 0.16)"
  no: "#c4122a"
  no-fill: "#ec3b4f"
  no-soft: "rgba(236, 59, 79, 0.14)"
  warn: "#8a4b00"
  warn-soft: "rgba(255, 159, 10, 0.20)"
  ground: "#e8ecf4"
  ground-dark: "#0b0e16"
  ink: "#101521"
  ink-2: "#4a5263"
  ink-3: "#5f6778"
  ink-dark: "#f2f4f8"
  line: "rgba(16, 21, 33, 0.10)"
  track: "rgba(96, 108, 132, 0.16)"
  neutral-soft: "rgba(96, 108, 132, 0.14)"
  glass: "rgba(255, 255, 255, 0.56)"
  glass-heavy: "rgba(244, 247, 252, 0.70)"
  glass-light: "rgba(255, 255, 255, 0.74)"
  glass-edge: "rgba(255, 255, 255, 0.70)"
  glass-rim: "rgba(255, 255, 255, 0.85)"
  lens-body: "rgba(253, 254, 255, 0.95)"
  field-blue: "rgba(74, 146, 255, 0.62)"
  field-violet: "rgba(168, 120, 255, 0.50)"
  field-mint: "rgba(72, 206, 180, 0.50)"
  field-peach: "rgba(255, 170, 120, 0.46)"
typography:
  display:
    fontFamily: "-apple-system, BlinkMacSystemFont, SF Pro Display, system-ui, Segoe UI, Roboto, sans-serif"
    fontSize: "30px"
    fontWeight: 600
    lineHeight: 1.12
    letterSpacing: "-0.024em"
  headline:
    fontFamily: "-apple-system, BlinkMacSystemFont, SF Pro Display, system-ui, Segoe UI, Roboto, sans-serif"
    fontSize: "clamp(26px, 3.2vw, 32px)"
    fontWeight: 600
    lineHeight: 1.15
    letterSpacing: "-0.025em"
  title:
    fontFamily: "-apple-system, BlinkMacSystemFont, SF Pro Display, system-ui, Segoe UI, Roboto, sans-serif"
    fontSize: "16px"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-0.01em"
  body-large:
    fontFamily: "-apple-system, BlinkMacSystemFont, SF Pro Text, SF Pro, system-ui, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "19px"
    fontWeight: 400
    lineHeight: 1.42
    letterSpacing: "-0.012em"
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, SF Pro Text, SF Pro, system-ui, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "-0.006em"
  label:
    fontFamily: "-apple-system, BlinkMacSystemFont, SF Pro Text, SF Pro, system-ui, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "12.5px"
    fontWeight: 590
    lineHeight: 1.5
  mono:
    fontFamily: "ui-monospace, SF Mono, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "0em"
rounded:
  sm: "10px"
  md: "14px"
  lg: "22px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "8px"
  md: "14px"
  lg: "20px"
  xl: "28px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "#ffffff"
    rounded: "{rounded.pill}"
    padding: "0 18px"
    height: "40px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
  button-glass:
    backgroundColor: "{colors.glass-light}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "0 18px"
    height: "40px"
  button-glass-hover:
    backgroundColor: "{colors.glass-rim}"
  button-quiet:
    backgroundColor: "transparent"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.pill}"
    padding: "0 18px"
    height: "40px"
  button-quiet-hover:
    backgroundColor: "{colors.neutral-soft}"
    textColor: "{colors.ink}"
  glass-panel:
    backgroundColor: "{colors.glass}"
    rounded: "{rounded.lg}"
  glass-panel-heavy:
    backgroundColor: "{colors.glass-heavy}"
    rounded: "{rounded.lg}"
  segmented-control:
    backgroundColor: "{colors.track}"
    rounded: "13px"
    padding: "3px"
  segmented-thumb:
    backgroundColor: "{colors.lens-body}"
    rounded: "{rounded.sm}"
  segment:
    textColor: "{colors.ink-2}"
    typography: "{typography.label}"
    height: "36px"
    padding: "0 10px"
  segment-selected:
    textColor: "{colors.ink}"
  picker:
    backgroundColor: "{colors.neutral-soft}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "0 30px 0 12px"
    height: "34px"
  path-field:
    backgroundColor: "{colors.neutral-soft}"
    typography: "{typography.mono}"
    rounded: "{rounded.pill}"
    padding: "5px 5px 5px 14px"
  chip:
    backgroundColor: "{colors.glass-light}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "4px 4px 4px 12px"
  badge-sure:
    backgroundColor: "{colors.yes-soft}"
    textColor: "{colors.yes}"
    rounded: "{rounded.pill}"
    padding: "3px 10px 3px 8px"
  badge-review:
    backgroundColor: "{colors.warn-soft}"
    textColor: "{colors.warn}"
    rounded: "{rounded.pill}"
    padding: "3px 10px 3px 8px"
  certainty-gauge:
    backgroundColor: "{colors.track}"
    rounded: "{rounded.pill}"
    height: "16px"
---

# Design System: Jev

## Overview

**Creative North Star: "The Glass Instrument"**

Jev is a measuring instrument rendered in Apple-style liquid glass. Translucent white panels float over a soft, out-of-focus colour field of blue, violet, mint and peach; each panel blurs and saturates what lies behind it and catches light on a bright top-left rim. Everything on screen serves one reading: the decision, how sure Jev is, and the page it came from. The answer is a typed verdict, set large and coloured by its meaning, beside a liquid-filled gauge with a tick at the sure threshold. It is never a prose bubble.

Density is low and deliberate: a heavier glass library on the left, a single composer, and answers stacked newest first, with older answers collapsing to a quieter, thinner glass. Controls are capsules. The system type stack carries the Apple voice. Light is the default and dark follows the operating system; reduced transparency, increased contrast and forced colours each have their own fallback, so the glass is a layer that can be removed without breaking the reading.

**Key Characteristics:**
- Translucent glass panels (blur 30px, 44px for the heavy tier, saturate 180%) with inset rims over a five-blob radial colour field.
- One blue accent for action and focus; green, red and amber carry meaning only (Yes, No, Check this).
- Capsule geometry for every interactive control; 22px panels; 10px inner surfaces.
- Signature instruments: the glass-lens segmented thumb and the liquid certainty gauge.
- Every glass effect has a reduced-transparency, high-contrast and forced-colors fallback.

## Colors

A cool, nearly colourless glass world where hue appears only as action blue and as the three verdict signals.

### Primary
- **Instrument Blue** (accent): the only action and focus colour. Fills the Ask and Open buttons, colours the selected segment's icon, the library and dropzone icons, the top probability bar, the scale dot and the "How Jev got here" link. Its soft tint backs focus halos and document icons; its ring tint is the global 3px focus outline. In dark mode the text accent lifts to accent-dark and button fills use accent-fill-dark so white labels keep contrast.

### Secondary
- **Verdict Green** (yes / yes-fill / yes-soft): Yes verdicts, the "Sure" badge, the key-OK status dot and the checked switch track. Never decorative.
- **Verdict Red** (no / no-fill / no-soft): No verdicts, error rows and the key-failure dot.
- **Check-This Amber** (warn / warn-soft): the "Check this" badge, library warnings and answer notes; the gauge liquid turns amber below the sure threshold.

### Neutral
- **Cool Mist Ground** (ground): the page base under the colour field; deep night navy (ground-dark) in dark mode.
- **Ink, Slate, Pewter** (ink, ink-2, ink-3): primary text, secondary text, and tertiary labels/placeholders. Dark mode inverts to ink-dark with lifted greys.
- **Hairline** (line) and **Track** (track, neutral-soft): dividers, gauge and segmented tracks, picker and quiet-button fills.
- **Glass tiers** (glass, glass-heavy, glass-light, glass-edge, glass-rim): standard panels, the library and viewer sheet, raised controls on glass, panel borders, and the top-left rim highlight.
- **Lens** (lens-body and its edge/cap/rim/shade companions in the stylesheet): the segmented thumb's magnifying glass body, nearly opaque so the real label beneath does not show twice.
- **Colour field** (field-blue, field-violet, field-mint, field-peach, plus a faint second blue): radial blobs behind everything, dimmed in dark mode. They exist only to give the glass something to refract.

### Named Rules
**The Meaning-Only Colour Rule.** Green, red and amber appear only where they state a verdict or a check. Blue is the single action colour. No other hues are introduced on glass.

**The Gauge Agrees With The Badge Rule.** The certainty liquid is blue at or above the sure threshold and amber below it, matching the badge; the verdict's own green or red stays on the verdict word and icon, never in the gauge.

## Typography

**Display Font:** SF Pro Display via the system stack (-apple-system, BlinkMacSystemFont, falling back to system-ui, Segoe UI, Roboto)
**Body Font:** SF Pro Text via the system stack (same fallbacks plus Helvetica Neue, Arial)
**Label/Mono Font:** ui-monospace / SF Mono, used only for file paths and extracted page text

**Character:** The native Apple voice, chosen by the user's brief: tight negative tracking on large sizes, SF's intermediate weights (510 and 590) for labels and emphasis, and tabular figures wherever a number is read.

### Hierarchy
- **Display** (600, 30px, 1.12, -0.024em): the verdict word ("Yes", "No", the chosen option, "Found on page 2"). Coloured by tone; 24px when the answer is unknown, 22px on collapsed older answers, 26px under 520px.
- **Headline** (600, clamp(26px, 3.2vw, 32px), 1.15, -0.025em): the welcome card's single question, balanced wrap.
- **Title** (600, 16px, 1.3): library name; the brand name uses the display face at 19px.
- **Body large** (400, 19px, 1.42): the question field, the user's own words; 17px on small screens.
- **Body** (400, 15px, 1.5, -0.006em): default text; lede at 16px/1.55 capped at 54ch.
- **Label** (590, 12.5-13px): section labels ("Evidence", "Odds per option"), badges, options label. Sentence case, no tracking, no uppercase.
- **Mono** (400, 15px path field; 12.5px page text in the viewer).

### Named Rules
**The Tabular Numbers Rule.** Certainty values, page counts, costs, probabilities and trace tables use `font-variant-numeric: tabular-nums`.

## Layout

A two-column operating grid capped at 1440px: a 250-300px library column and a main column whose workspace is centred and capped at 840px. Grid gap is 20px vertical by 28px horizontal; page padding is 18px top and clamp(16px, 3vw, 32px) at the sides. The empty state collapses to a single column with one centred 640px welcome card, pushed down by clamp(24px, 9vh, 96px). The library is sticky at 18px.

Inside an answer, the verdict and the certainty column sit side by side (1fr and 200-280px, gaps 18px by 28px). Answers stack with 16px gaps, newest first; once a newer answer arrives an older one compacts and hides odds, scale, evidence, notes and trace until expanded.

Under 860px the library becomes a single horizontal glass strip above the workspace (document list and warnings hidden) and the answer stacks verdict above certainty. Under 520px the segments stack icon over label at 48px tall, pickers share a full row, Ask fills its row and the keyboard hint disappears. Spacing runs on a loose 2px grid; the recurring steps are 6, 8, 14, 20 and 28px.

## Elevation & Depth

Depth comes from translucency first and shadow second. Each glass panel combines a backdrop blur with saturation, a 1px edge, an inset top-left rim and an inset bottom-right low rim, and a soft two-layer ambient shadow. The heavy tier (library, viewer) is more opaque and more blurred; collapsed answers drop to 20px blur. Shadows are always cool, diffuse and low-opacity; they never have hard offsets.

### Shadow Vocabulary
- **Ambient** (`box-shadow: 0 1px 2px rgba(22, 32, 58, 0.06), 0 12px 32px rgba(22, 32, 58, 0.10)`): every resting glass panel and the status pill.
- **Lift** (`box-shadow: 0 2px 4px rgba(22, 32, 58, 0.08), 0 20px 48px rgba(22, 32, 58, 0.16)`): the composer while focused.
- **Glass rim** (`box-shadow: inset 1px 1px 0 var(--glass-rim), inset -1px -1px 0 var(--glass-rim-low)`): the light catch on every panel, layered before the ambient shadow.
- **Primary button** (`box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 1px 2px rgba(16, 24, 40, 0.14), 0 6px 14px rgba(16, 24, 40, 0.14)`): the one solid control.
- **Page card** (`box-shadow: 0 1px 2px rgba(22, 32, 58, 0.08), 0 6px 16px rgba(22, 32, 58, 0.10)`): evidence thumbnails, rising 2px with a deeper shadow on hover.

### Named Rules
**The Removable Glass Rule.** Glass is a layer, not a dependency. Under reduced transparency the panels become near-opaque and blur is removed; under increased contrast blur is removed and edges take ink; under forced colours panels and controls get a CanvasText border and the fills use Highlight.

## Shapes

Three corner tiers plus the capsule: 22px panels, 14px inline notices, 10px inner surfaces (segments, document rows, page thumbnails), and 999px capsules for every button, picker, chip, badge, field, gauge and the status pill. The segmented track is 13px so its 10px thumb sits concentric at 3px inset. Borders are 1px translucent white on glass; dashed outlines mark only places that accept input (the dropzone and the add-option field) or the fixed "Not stated" chip. Icons are inline SVG line drawings, 1.8px stroke with round caps and joins, 18px by default.

## Components

### Buttons
Soft capsules that press in.
- **Shape:** full capsule (999px), 40px tall, 18px side padding, 590 weight.
- **Primary:** solid Instrument Blue with white text and a faint inner top highlight; Ask carries a translucent return-key hint and swaps it for a spinner while busy.
- **Glass:** raised glass-light fill, glass edge and rim; brightens to the rim colour on hover. Used for secondary actions on glass (Choose files, Change material).
- **Quiet:** transparent with slate text; takes the neutral-soft fill on hover. Icon variant is 36px square.
- **Hover / Focus / Active:** 160ms colour transitions; press scales to 0.97 in 60ms; focus is the global 3px accent-ring outline at 2px offset. Disabled is 50% opacity.

### Chips
- **Style:** glass-light capsules with a rim and an index number, 14px text, and a 24px round remove button. New chips scale in from 0.85 over 260ms.
- **State:** the fixed "Not stated" chip is transparent with a dashed outline.

### Cards / Containers
- **Corner Style:** 22px.
- **Background:** glass (standard) or glass-heavy (library, viewer sheet).
- **Shadow Strategy:** glass rim plus Ambient; Lift while the composer has focus.
- **Border:** 1px glass edge.
- **Internal Padding:** answers 18px by 20px; composer 14px; library 18px by 16px; welcome card clamp(24px, 4vw, 44px). Answers materialise over 520ms, rising 10px and sharpening their blur from zero.

### Inputs / Fields
- **Path field:** a capsule with a neutral-soft fill holding a folder icon, a monospace input and the Open button. On focus it turns glass-light with an accent border and a 4px accent-soft halo.
- **Question field:** borderless 19px text directly on the composer glass, growing up to 40vh.
- **Pickers:** neutral-soft capsules, a tertiary label ("Reads", "Scope") beside the bold current value and a chevron; 3px accent-ring halo on focus.
- **Switch:** 34 by 20px track, white knob, green when on, spring travel over 280ms.
- **Dropzone:** dashed 18px-radius well; on drag-over it takes the accent border and soft tint and scales to 1.01.
- **Error:** a 14px-radius red-soft notice with red text.

### Navigation
There is no navigation bar. The top bar holds the brand (a 30px blue sphere with a white check, beside "Jev" at 600/19px) and a glass status capsule with a coloured dot (green ok, red bad, amber warning) reporting key status and credit in tabular figures.

### Segmented Control (signature)
The question-type picker: four equal segments (icon plus label) on a 3px-inset track tint, with a glass lens as the thumb.
- **Thumb as built:** a magnifying glass lens. It carries an aria-hidden copy of the label row (`.lens-row`, built from the buttons' nodes by `buildLens()` in app.js), magnified ×1.12 (×1.08 in the small variant) about the lens centre and clipped to the lens. One `--index` variable drives both the lens and the copy on the same 460ms spring, so whatever passes under the lens is enlarged at rest and throughout the slide (measured drift 0px per frame). The lens body (`--lens-body`, 95% white / 96% slate in dark) hides the real label beneath; it has a rim tint toward the edges, a specular cap across its upper part, a faint shade along the bottom, inset rims, a 0.5px outline and a small lifted shadow. No stretch while travelling.
- **Selected segment:** ink text at 590 weight, icon in accent; shown magnified through the lens. Keyboard focus (roving tabindex, so the focused segment is the selected one) draws a 3px accent ring on the lens itself.
- **Fallbacks:** forced colors hide the copy and clear the lens; reduced transparency makes the lens solid (white, or #3c4254 in dark); reduced motion jumps without animation.
- **Small variant:** two segments, 30px tall, 13px text (the viewer's Page/Text switch).

### Certainty Gauge (signature)
A 16px glass tube (track tint with an inner top shadow) filled with liquid to Jev's certainty: a vertical light-to-deep gradient of the liquid colour, a highlight streak along the top and a bright meniscus at the leading edge, filling over 1100ms. A 2px tick marks the sure threshold (90%). Blue liquid at or above the threshold, amber below. The value and the Sure or Check this badge sit beneath; the tube is 12px on collapsed answers.

### Evidence Pages
156px page thumbnails at a 0.72 aspect ratio on white with a 10px radius and the Page card shadow, captioned "Page N · file". Located answers draw an amber box over the page with a dimmed surround. Clicking opens a heavy-glass viewer sheet over a blurred, dimmed backdrop.

## Do's and Don'ts

### Do:
- **Do** build every new panel from the glass recipe: glass fill, blur(30px) saturate(180%), 1px glass edge, inset rims, Ambient shadow, 22px corners.
- **Do** keep blue the only action colour and reserve green, red and amber for verdicts and checks.
- **Do** shape every interactive control as a capsule (999px).
- **Do** show certainty as the liquid gauge with the threshold tick, paired with a Sure or Check this badge.
- **Do** give every new glass effect a reduced-transparency, high-contrast and forced-colors fallback.
- **Do** use tabular figures for any number the user compares.

### Don't:
- **Don't** render answers as prose chat bubbles; an answer is a typed verdict, a certainty and an evidence page.
- **Don't** colour the gauge liquid with the verdict's green or red.
- **Don't** use hard-offset or coloured shadows; depth is translucency plus soft cool ambient shadow.
- **Don't** set labels in uppercase or with wide tracking; labels are sentence case at 590 weight.
- **Don't** use icon fonts or emoji glyphs; icons are inline SVG line drawings at 1.8px stroke.
