"use strict";
// Drives the browser UI (src/jevkit/server/static/app.js) through its flows in a fake DOM,
// with a fake server, so the UI's logic is checked without a browser or the Jev API.
// Run: node tests/ui/flows.cjs [static dir]   (tests/test_ui_static.py runs it under pytest)
const assert = require("assert");
const path = require("path");
const { boot, makeEvent } = require("./fakedom.cjs");

const STATIC = process.argv[2] || path.resolve(__dirname, "../../src/jevkit/server/static");
const flush = async (n = 20) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const deferred = () => { let resolve; const p = new Promise((r) => { resolve = r; }); return { p, resolve }; };

function summary(id, name, pages = 1, canRender = true) {
  return {
    id, name, document_count: 1, page_count: pages, warnings: [],
    documents: [{ name: `${name}.pdf`, kind: canRender ? "pdf" : "text", pages: Array.from({ length: pages }, (_, i) => ({ id: `${id}-p${i + 1}`, number: i + 1, can_render: canRender })) }],
  };
}
function result(cid, answer, extra = {}) {
  return {
    collection_id: cid, question: { kind: answer.kind, text: "Q?", options: extra.options || [] },
    answer: { certainty: 0.95, label: "Yes", p_yes: 0.95, box: null, not_stated: false, ...answer },
    needs_review: false, evidence: [{ page_id: `${cid}-p1`, doc_name: "doc.pdf", page_number: 1, page_count: 1 }],
    scope: "page", read_as: "text", seconds: 1.2, usage: { cost: 0.001, requests: 1, input_tokens: 100 },
    attempts: [], candidates: [], notes: [], ...extra,
  };
}

function setup(initial = {}) {
  const state = { asks: [], collections: {}, paths: [], list: [], ...initial };
  const router = async (path, init) => {
    if (path === "/api/status") return { status: 200, body: { sure_threshold: 0.9, model: "m", key: { found: true, valid: true, remaining: 3 }, allow_local_paths: true } };
    if (path === "/api/collections") return { status: 200, body: state.list };
    if (path === "/api/collections/path") {
      const d = deferred(); state.paths.push({ body: JSON.parse(init.body), d }); return d.p;
    }
    if (path === "/api/ask") {
      const d = deferred(); state.asks.push({ body: JSON.parse(init.body), d }); return d.p;
    }
    if (path.startsWith("/api/collections/")) return { status: 200, body: state.collections[decodeURIComponent(path.split("/")[3])] };
    return { status: 404, body: { error: { message: "nope" } } };
  };
  const env = boot(`${STATIC}/app.js`, `${STATIC}/index.html`, { fetchRouter: router });
  const $ = (s) => env.doc.querySelector(s);
  const $$ = (s) => env.doc.querySelectorAll(s);
  return { ...env, state, $, $$ };
}

async function openPath(t, cid, name, pages = 1, canRender = true) {
  t.$("#path-input").value = `/x/${name}`;
  t.$("#path-form").dispatchEvent(makeEvent("submit"));
  await flush();
  const req = t.state.paths[t.state.paths.length - 1];
  req.d.resolve({ status: 200, body: summary(cid, name, pages, canRender) });
  await flush();
}
function ask(t, text = "Is it?") {
  t.$("#question").value = text;
  t.$("#composer").dispatchEvent(makeEvent("submit"));
}
const kindButton = (t, kind) => t.$$("#kind .segment").find((b) => b.getAttribute("data-kind") === kind);

const tests = {
  async init_and_open() {
    const t = setup(); await flush();
    assert.equal(t.$("#workspace").hidden, true);
    await openPath(t, "A", "alpha");
    assert.equal(t.$("#workspace").hidden, false);
    assert.equal(t.$("#library-title").textContent, "alpha");
    assert.equal(t.$("#status").getAttribute("aria-live"), null);
    assert.equal(t.$("#answers").getAttribute("aria-live"), null);
  },

  async change_material_while_asking() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    ask(t); await flush();
    assert.equal(t.$("#ask").disabled, true);
    assert.equal(t.state.asks.length, 1);
    t.$("#change-source").click();
    assert.equal(t.$("#back-to-library").textContent, "Keep using alpha");
    await openPath(t, "B", "beta");
    assert.equal(t.$("#ask").disabled, false, "busy reset on new collection");
    assert.equal(t.$(".btn-ask-label").textContent, "Ask");
    assert.equal(t.$("#back-to-library"), null, "stale keep-using removed");
    // a new ask works while the old one is still running
    ask(t, "New?"); await flush();
    assert.equal(t.state.asks.length, 2);
    assert.equal(t.state.asks[1].body.collection_id, "B");
    // the old answer lands: dropped, and it does not end the new ask's busy state
    t.state.asks[0].d.resolve({ status: 200, body: result("A", { kind: "yesno" }) });
    await flush();
    assert.equal(t.$$("#answers .answer").filter((a) => !a.classList.contains("answer-pending")).length, 0);
    assert.equal(t.$("#ask").disabled, true, "still busy with the new ask");
    t.state.asks[1].d.resolve({ status: 200, body: result("B", { kind: "yesno" }) });
    await flush();
    assert.equal(t.$("#ask").disabled, false);
    const cards = t.$$("#answers .answer");
    assert.equal(cards.length, 1);
    assert.equal(t.$("#announcer").textContent, "Yes. 95% certain, sure. Page 1 of doc.pdf.");
  },

  async stale_keep_using_label() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    t.$("#change-source").click();
    assert.equal(t.$("#back-to-library").textContent, "Keep using alpha");
    await openPath(t, "B", "beta");
    t.$("#change-source").click();
    assert.equal(t.$$("#back-to-library").length, 1);
    assert.equal(t.$("#back-to-library").textContent, "Keep using beta");
    t.$("#back-to-library").click();
    assert.equal(t.$("#workspace").hidden, false);
    // collection evicted: ask fails with "no longer loaded"
    ask(t); await flush();
    t.state.asks[0].d.resolve({ status: 404, body: { error: { message: "That material is no longer loaded. Load it again." } } });
    await flush();
    assert.equal(t.$("#welcome").hidden, false);
    assert.equal(t.$("#back-to-library"), null);
    assert.match(t.$("#load-error").textContent, /no longer loaded/);
    assert.equal(t.$("#load-error").hidden, false);
    // submitting with no collection says so instead of doing nothing
    t.$("#composer").dispatchEvent(makeEvent("submit"));
    await flush();
    assert.equal(t.state.asks.length, 1);
    assert.match(t.$("#load-error").textContent, /Choose the material/);
  },

  async locate_mode_restored() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    t.$("#mode").value = "text";
    kindButton(t, "locate").click();
    assert.equal(t.$("#mode").value, "image");
    assert.equal(t.$("#mode").disabled, true);
    kindButton(t, "locate").click();
    kindButton(t, "yesno").click();
    assert.equal(t.$("#mode").value, "text");
    assert.equal(t.$("#mode").disabled, false);
  },

  async option_limit_and_leftovers() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    kindButton(t, "choice").click();
    const input = t.$("#option-input");
    const text = Array.from({ length: 25 }, (_, i) => `Option ${i + 1}`).join(" | ");
    input.dispatchEvent(makeEvent("paste", { clipboardData: { getData: () => text } }));
    const chips = t.$$("#chips .chip").filter((c) => !c.classList.contains("chip-fixed"));
    assert.equal(chips.length, 20);
    assert.equal(t.$("#ask-error").hidden, false);
    assert.equal(t.$("#ask-error").textContent, "Use at most 20 options; 5 options not added.");
    assert.equal(input.value, "Option 21 | Option 22 | Option 23 | Option 24 | Option 25");
    // Enter with a full list keeps the typed text
    input.value = "Option 26";
    input.dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    assert.equal(input.value, "Option 26");
    assert.equal(t.$("#ask-error").textContent, "Use at most 20 options; 1 option not added.");
    // a duplicate is simply consumed
    input.value = "option 3";
    input.dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    assert.equal(input.value, "");
    // submitting with leftover text in the field stops the ask
    input.value = "Option 27";
    ask(t); await flush();
    assert.equal(t.state.asks.length, 0);
    assert.equal(input.value, "Option 27");
  },

  async hidden_option_input_does_not_leak() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    kindButton(t, "choice").click();
    const input = t.$("#option-input");
    input.value = "Finish/Alpha"; input.dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    input.value = "Finish/Beta"; input.dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    input.value = "C40/50 half typed";
    kindButton(t, "scale").click();
    assert.equal(input.value, "", "scale has its own draft");
    kindButton(t, "yesno").click();
    ask(t); await flush();
    assert.equal(t.state.asks.length, 1);
    assert.deepEqual(t.state.asks[0].body.question.options, []);
    assert.equal(t.state.asks[0].body.question.kind, "yesno");
    t.state.asks[0].d.resolve({ status: 200, body: result("A", { kind: "yesno" }) }); await flush();
    kindButton(t, "choice").click();
    assert.equal(input.value, "C40/50 half typed");
    const chips = t.$$("#chips .chip").filter((c) => !c.classList.contains("chip-fixed")).map((c) => c.textContent);
    assert.deepEqual(chips, ["Finish/Alpha", "Finish/Beta"]);
  },

  async not_stated_chip_rule() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    kindButton(t, "choice").click();
    const input = t.$("#option-input");
    const fixed = () => t.$$("#chips .chip-fixed").length;
    input.value = "Finish/Alpha | Not stated on the drawing"; input.dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    assert.equal(fixed(), 1, "server adds its own option for 'Not stated on the drawing'");
    input.value = "Not  stated."; input.dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    assert.equal(fixed(), 0, "'Not  stated.' is the not-stated option");
  },

  async locate_boxes() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    kindButton(t, "locate").click();
    // no usable box
    ask(t); await flush();
    t.state.asks[0].d.resolve({ status: 200, body: result("A", { kind: "locate", certainty: 0, label: "Not found clearly", box: { left: 0, top: 0, right: 0, bottom: 0 } }) });
    await flush();
    let card = t.$("#answers .answer");
    assert.equal(t.$(".verdict-label", card)?.textContent ?? card.querySelector(".verdict-label").textContent, "Not found clearly");
    assert.equal(card.querySelectorAll(".locate-box").length, 0);
    assert.equal(card.querySelectorAll(".page-thumb-fit").length, 0);
    // null box with confidence (server sends null for unusable boxes)
    ask(t); await flush();
    t.state.asks[1].d.resolve({ status: 200, body: result("A", { kind: "locate", certainty: 0.8, box: null }) });
    await flush();
    card = t.$("#answers .answer");
    assert.equal(card.querySelector(".verdict-label").textContent, "Not found clearly");
    assert.equal(card.querySelectorAll(".locate-box").length, 0);
    // a real box: drawn inside a fit span sized once the image loads
    ask(t); await flush();
    t.state.asks[2].d.resolve({ status: 200, body: result("A", { kind: "locate", certainty: 0.9, label: "Found", box: { left: 0.85, top: 0.4, right: 0.95, bottom: 0.6 } }) });
    await flush();
    card = t.$("#answers .answer");
    assert.equal(card.querySelector(".verdict-label").textContent, "Found on page 1");
    const fit = card.querySelector(".page-thumb-fit");
    assert.ok(fit);
    assert.ok(fit.querySelector(".locate-box"));
    assert.equal(fit.classList.contains("is-sized"), false);
    const img = fit.querySelector("img");
    img.naturalWidth = 1400; img.naturalHeight = 700; img.complete = true;
    img.dispatchEvent(makeEvent("load", { bubbles: false }));
    assert.equal(fit.classList.contains("is-sized"), true);
    assert.equal(fit.style.getPropertyValue("--ratio"), "2");
    assert.match(fit.querySelector(".locate-box").style.cssText, /--l: 85/);
    // viewer gets the box too
    card.querySelector(".page-thumb").click();
    assert.equal(t.$("#viewer").open, true);
    assert.equal(t.$("#viewer-box").hidden, false);
    assert.match(t.$("#announcer").textContent, /^Found on page 1\. 90% certain, sure\./);
  },

  async viewer_skips_disabled_segment() {
    const t = setup(); await flush();
    await openPath(t, "A", "notes", 1, false);
    ask(t); await flush();
    t.state.asks[0].d.resolve({ status: 200, body: result("A", { kind: "yesno" }) });
    await flush();
    t.$("#answers .page-thumb").click();
    const [page, text] = t.$$("#viewer-view .segment");
    assert.equal(page.disabled, true);
    assert.equal(text.getAttribute("aria-checked"), "true");
    for (const key of ["ArrowLeft", "ArrowRight", "Home", "End", "ArrowUp"]) {
      text.dispatchEvent(makeEvent("keydown", { key }));
      assert.equal(page.getAttribute("aria-checked"), "false", key);
      assert.equal(text.getAttribute("aria-checked"), "true", key);
      assert.equal(text.tabIndex, 0, key);
      assert.equal(t.$("#viewer-text").hidden, false, key);
      assert.equal(t.$("#viewer-figure").hidden, true, key);
    }
    // the kind group still moves normally
    const yes = kindButton(t, "yesno");
    yes.dispatchEvent(makeEvent("keydown", { key: "ArrowRight" }));
    assert.equal(kindButton(t, "choice").getAttribute("aria-checked"), "true");
    kindButton(t, "choice").dispatchEvent(makeEvent("keydown", { key: "End" }));
    assert.equal(kindButton(t, "locate").getAttribute("aria-checked"), "true");
    kindButton(t, "locate").dispatchEvent(makeEvent("keydown", { key: "ArrowRight" }));
    assert.equal(kindButton(t, "yesno").getAttribute("aria-checked"), "true");
  },

  async upload_filters_and_limits() {
    const t = setup(); await flush();
    const file = (name, size = 10) => ({ name, size, webkitRelativePath: "" });
    const pick = (files) => { t.$("#file-input").files = files; t.$("#file-input").dispatchEvent(makeEvent("change")); };
    // 501 unsupported + 1 text: only the text file is sent
    pick([...Array.from({ length: 501 }, (_, i) => file(`d${i}.dwg`)), file("notes.TXT"), file(".DS_Store")]);
    await flush();
    assert.equal(t.xhrs.length, 1);
    assert.deepEqual(t.xhrs[0].form.entries.filter((e) => e[0] === "files").map((e) => e[2]), ["notes.TXT"]);
    assert.equal(t.$("#load-progress").hidden, false);
    // a second pick while loading is ignored
    pick([file("other.pdf")]); await flush();
    assert.equal(t.xhrs.length, 1);
    t.xhrs[0].respond(200, summary("U", "notes.TXT")); await flush();
    assert.equal(t.$("#workspace").hidden, false);
    assert.equal(t.$("#load-progress").hidden, true);
    t.$("#change-source").click();
    // too many supported files: error, nothing sent
    pick(Array.from({ length: 501 }, (_, i) => file(`p${i}.pdf`))); await flush();
    assert.equal(t.xhrs.length, 1);
    assert.equal(t.$("#load-error").textContent, "Too many files (501); the limit is 500.");
    // too big in total
    pick(Array.from({ length: 5 }, (_, i) => file(`big${i}.pdf`, 130 * 2 ** 20))); await flush();
    assert.equal(t.xhrs.length, 1);
    assert.equal(t.$("#load-error").textContent, "The files add up to more than 600 MB.");
    // only unsupported
    pick([file("a.dwg"), file("b.zip")]); await flush();
    assert.equal(t.$("#load-error").textContent, "None of these files can be read. Use PDF, images or text files.");
    // one oversize file is skipped with a note, the rest uploads
    pick([file("huge.pdf", 151 * 2 ** 20), file("ok.png")]); await flush();
    assert.equal(t.xhrs.length, 2);
    assert.equal(t.$("#load-error").hidden, true);
    t.xhrs[1].respond(200, summary("V", "2 files")); await flush();
    assert.match(t.$("#library-warnings").textContent, /huge\.pdf: larger than 150 MB, skipped\./);
  },

  async drop_while_loading_ignored() {
    const t = setup(); await flush();
    const file = (name) => ({ name, size: 10 });
    const drop = (files) => t.$("#dropzone").dispatchEvent(makeEvent("drop", { dataTransfer: { items: [], files } }));
    drop([file("A-big.txt")]); await flush();
    drop([file("B-small.txt")]); await flush();
    assert.equal(t.xhrs.length, 1);
    // keyboard and click on the zone do nothing while loading
    let opened = 0; t.$("#file-input").addEventListener("click", () => { opened += 1; });
    t.$("#dropzone").dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    t.$("#dropzone").dispatchEvent(makeEvent("click"));
    assert.equal(opened, 0);
    assert.equal(t.$("#dropzone").getAttribute("aria-disabled"), "true");
    t.xhrs[0].respond(200, summary("A", "A-big.txt")); await flush();
    assert.equal(t.$("#library-title").textContent, "A-big.txt");
    assert.equal(t.$("#dropzone").getAttribute("aria-disabled"), null);
    t.$("#change-source").click();
    t.$("#dropzone").dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    assert.equal(opened, 1);
  },

  async keep_using_disabled_while_loading() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    t.$("#change-source").click();
    t.$("#path-input").value = "/x/beta";
    t.$("#path-form").dispatchEvent(makeEvent("submit")); await flush();
    assert.equal(t.$("#back-to-library").disabled, true);
    t.state.paths[1].d.resolve({ status: 400, body: { error: { message: "nope" } } }); await flush();
    assert.equal(t.$("#back-to-library").disabled, false);
    assert.equal(t.$("#load-error").textContent, "nope");
  },

  async startup_reopens_last_material() {
    const t = setup({ list: [{ id: "OLD" }], collections: { OLD: summary("OLD", "old") } });
    await flush();
    assert.equal(t.$("#workspace").hidden, false);
    assert.equal(t.$("#library-title").textContent, "old");
  },

  async startup_reopen_does_not_override_user_load() {
    const t = setup({ list: [{ id: "OLD" }], collections: { OLD: summary("OLD", "old") } });
    // the user starts a load before the startup reopen has resolved: the reopen is dropped
    t.$("#path-input").value = "/x/new";
    t.$("#path-form").dispatchEvent(makeEvent("submit"));
    await flush();
    assert.equal(t.$("#workspace").hidden, true);
    t.state.paths[0].d.resolve({ status: 200, body: summary("NEW", "new") }); await flush();
    assert.equal(t.$("#library-title").textContent, "new");
  },

  async scale_ticks() {
    const t = setup(); await flush();
    await openPath(t, "A", "alpha");
    kindButton(t, "scale").click();
    const levels = Array.from({ length: 20 }, (_, i) => `Level ${i + 1}`);
    t.$("#option-input").value = levels.join(" | ");
    t.$("#option-input").dispatchEvent(makeEvent("keydown", { key: "Enter" }));
    ask(t); await flush();
    assert.deepEqual(t.state.asks[0].body.question.options, levels);
    const probs = Object.fromEntries(levels.map((l, i) => [l, i === 4 ? 0.9 : 0.1 / 19]));
    t.state.asks[0].d.resolve({ status: 200, body: result("A", { kind: "scale", label: "Level 5", level: "Level 5", score: 4, probabilities: probs }, { options: levels }) });
    await flush();
    const track = t.$("#answers .scale-track");
    assert.equal(track.hidden, false);
    assert.equal(track.style.getPropertyValue("--span"), "19");
    const ticks = track.querySelectorAll(".scale-tick");
    assert.equal(ticks.length, 20);
    assert.ok(ticks[0].classList.contains("is-first"));
    assert.ok(ticks[19].classList.contains("is-last"));
    assert.ok(ticks[4].classList.contains("is-on"));
    const ro = t.observers[0];
    assert.ok(ro.targets.has(track));
    track._clientWidth = 784; ro.fire();
    assert.ok(track.classList.contains("is-dense"));
    track._clientWidth = 2000 * 19; ro.fire();
    assert.ok(!track.classList.contains("is-dense"));
    await openPath(t, "B", "beta");
    assert.equal(ro.targets.size, 0, "observer cleared on new material");
  },
};

(async () => {
  let failed = 0;
  for (const [name, fn] of Object.entries(tests)) {
    try { await fn(); console.log(`ok   ${name}`); }
    catch (e) { failed += 1; console.log(`FAIL ${name}\n${e.stack}`); }
  }
  process.exitCode = failed ? 1 : 0;
})();
