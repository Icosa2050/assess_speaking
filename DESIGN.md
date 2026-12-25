---
version: alpha
name: Vostavo Learner Coach
description: A calm, motivating speaking-practice interface for adult language learners.
colors:
  ink: "#192039"
  muted: "#4B5672"
  surface: "#F6F7FB"
  surface-soft: "#EEF1F9"
  surface-raised: "#FFFFFF"
  primary: "#394B91"
  primary-hover: "#2B3978"
  progress: "#155C45"
  focus: "#7A3394"
  caution: "#7A4B00"
  border-soft: "#CDD3E4"
  border-control: "#636F8C"
typography:
  display:
    fontFamily: Inter
    fontSize: 40px
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: 0
  headline:
    fontFamily: Inter
    fontSize: 28px
    fontWeight: 650
    lineHeight: 1.2
    letterSpacing: 0
  title:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: 650
    lineHeight: 1.35
    letterSpacing: 0
  body:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: 400
    lineHeight: 1.55
    letterSpacing: 0
  label:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: 650
    lineHeight: 1.2
    letterSpacing: 0
rounded:
  sm: 4px
  md: 8px
  full: 999px
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  xxl: 48px
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.surface-raised}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: 12px
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
    textColor: "{colors.surface-raised}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: 12px
  card:
    backgroundColor: "{colors.surface-raised}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: 24px
  system-status:
    backgroundColor: "{colors.surface-soft}"
    textColor: "{colors.muted}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: 16px
  field-frame:
    backgroundColor: "{colors.surface-raised}"
    borderColor: "{colors.border-control}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: 16px
  progress-pill:
    backgroundColor: "{colors.progress}"
    textColor: "{colors.surface-raised}"
    typography: "{typography.label}"
    rounded: "{rounded.full}"
    padding: 8px
  focus-chip:
    backgroundColor: "{colors.focus}"
    textColor: "{colors.surface-raised}"
    typography: "{typography.label}"
    rounded: "{rounded.full}"
    padding: 8px
  warning-inline:
    backgroundColor: "{colors.surface-soft}"
    textColor: "{colors.caution}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: 16px
---

## Overview

Vostavo should feel like a calm speaking coach: focused, steady, and encouraging. The product is a practice companion first and a local-AI control panel second. The interface should reduce performance anxiety by making the next practice action obvious and keeping technical setup out of the main learning loop.

## Colors

The values above describe **Indigo in light mode**, the default colour theme. Deep ink-blue actions on pale slate give learners a clear next step without competing with long feedback. In dark mode, navy surfaces and pale periwinkle actions preserve that hierarchy. **System** follows the device by default. Switching Light, Dark or System keeps the same colour theme.

Settings offers five named swatches. Plum uses soft violet, Clay uses warm terracotta, Evergreen retains the previous green, and High contrast pairs black with white by day and yellow with black at night. Native radio controls mark the choice and support arrow keys. Back to default restores Indigo. Changes appear immediately and stay on this device.

The Home practice panel uses the deep tint of the selected theme at night. Reserve the bright fill for the primary action. A disabled Resume draft uses the panel background with a dashed outline and readable muted text. Selected recording controls always pair the selected surface with the regular text colour.

### Colour implementation

- Define a palette once in `frontend/public/palettes.css`, with both modes together. The same selectors style the document and its preview swatches. Add its translated name in each locale under `settings.palette_names`. The English keys supply the picker order and the list of accepted IDs.
- The loading window and the main document load this stylesheet before `theme-init.js` resolves the stored palette and appearance. Unknown IDs fall back to Indigo. Keep practice topics separate from this preference.
- Use semantic variables in components and SVGs. Shared roles and status colours live in `src/styles/tokens.css`, with compatibility aliases in `base.css`. Reserve green for success outside Evergreen, amber for warnings and red for errors and recording. Always pair status with text or a recognizable symbol. Keep chart values available as text.
- Test each mode with `tokens.contrast.test.ts`. Normal text, including disabled labels, must reach 4.5:1. Meaningful control boundaries, charts and keyboard focus must reach 3:1 against adjacent surfaces. Check both edges of translucent controls.
- Preserve the existing navy icon and logo with their small turquoise accents. The desktop loading window uses the same canvas and text tokens as the main window.

## Typography

Use Inter for all UI text. Avoid viewport-scaled type. Prompts and scores may use `display` or `headline`, but dense tool panels, settings, and setup forms should use compact `title`, `body`, and `label` levels.

## Layout

Lead every screen with the learner's next action. Home should prioritize starting practice. Speak should prioritize prompt and recording. Review and History should prioritize feedback, next focus, and retry/new-session actions. Runtime setup is reachable but secondary.

## Elevation & Depth

Use soft surfaces and thin borders. Avoid nested cards, decorative orbs, bokeh, and broad gradients. Use stable dimensions for toolbars, status rows, recording controls, and route navigation so text and state changes do not shift layout.

## Shapes

Use 8px radius or less for cards and controls, except pills/chips where `full` is appropriate. Keep icon buttons square enough to read as controls.

## Components

Primary buttons start or continue practice. Secondary buttons navigate or reveal setup details. Empty states always provide a next step. System status should be a compact row, not a primary screen destination when everything is healthy.

## Do's and Don'ts

Do preserve localization, semantic IDs, route guards, and existing app architecture. Do make setup progressive and learner-friendly. Do keep technical labels available in advanced sections. Do not hide runtime errors. Do not make Runtime Setup a peer of Speak/Review once configured. Do not use landing-page hero composition inside the application shell.
