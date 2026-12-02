---
version: 1
slug: "src-jevkit-server-static-index-html"
primary_target: "src/jevkit/server/static/index.html"
related_targets: ["src/jevkit/server/static/styles.css","src/jevkit/server/static/app.js"]
---

## Scope

The jevkit web app (served at `/`): one screen, Operate mode. Teammates point Jev at material (a folder path or uploaded files), pick a question type, ask, and read a typed answer with its certainty and evidence page. Constraints: plain HTML/CSS/JS with no build step and no CDN (works offline); the API key is never shown. Direction pinned by the user's brief ("liquid glass, like Apple design", minimal); no concept roll was run. Recorded after the first build pass.

## Direction contract

THESIS: Show the decision, how sure Jev is, and the page it came from, and nothing more. Refuses the chat-transcript layout where answers arrive as prose bubbles.

OWN-WORLD: Apple liquid glass. System SF stack; translucent white glass panels (blur 30-44px, saturate 180%) with bright top-left rims over a soft blue/violet/mint/peach colour field; accent #0a66d8 (dark #4c9dff, fill #1f6fe0); green Yes, red No, amber "Check this"; capsule controls; light by default, dark follows the system.

STORY: Load material once; ask in one field with a visual type picker; see Yes/No or the chosen option large; trust it at a glance by the certainty gauge; open the evidence page to verify.

FIRST VIEWPORT: Empty state: a centred glass card "What should Jev read?" with a path field and a drop zone. Working state: a heavier glass library sidebar on the left; on the right the composer (segmented type control, question field, Reads/Scope pickers, Ask at the bottom right) with answers stacked below, newest first. Signature: the certainty gauge fills like liquid to Jev's certainty with a tick at the 0.9 sure threshold; the segmented thumb slides as a glass lens.

FORM: Operate working screen. The world is pinned by the user's brief (liquid glass, Apple-like); a direction roll was run for the record but its assignment was not adopted, because a user-pinned direction beats the roll. seed:68211f8c1727aa67

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
