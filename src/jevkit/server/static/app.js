"use strict";

(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const KINDS = {
    yesno: { icon: "i-yesno", placeholder: "Is the F1 wall load-bearing?" },
    choice: { icon: "i-choice", placeholder: "Which concrete class is used in the K3 floor?" },
    scale: { icon: "i-scale", placeholder: "How warm is the climate described?" },
    locate: { icon: "i-locate", placeholder: "Find the drawing code K1a" },
  };
  const MAX_OPTIONS = 20;
  const MAX_ANSWERS = 30;
  // The server's upload limits (documents.Limits); checked here so nothing is sent in vain.
  const MAX_UPLOAD_FILES = 500;
  const MAX_UPLOAD_BYTES = 600 * 1024 * 1024;
  const MAX_FILE_BYTES = 150 * 1024 * 1024;
  // Same rule as the server's questions._means_not_stated: an option means "not stated" only
  // when, lower-cased with everything but a-z turned into single spaces, it is one of these.
  const NOT_STATED_FORMS = new Set(["not stated", "not stated on the sheet", "not stated in the material", "not stated in the document", "not mentioned", "not given", "not specified"]);
  const isNotStated = (label) => NOT_STATED_FORMS.has(label.toLowerCase().replace(/[^a-z]+/g, " ").trim());
  // A locate answer counts as found from this certainty (the server's label uses the same cut).
  const FOUND_CERTAINTY = 0.3;

  const state = {
    collection: null,
    pages: new Map(),
    kind: "yesno",
    options: [],
    optionsByKind: { choice: [], scale: [] },
    optionDrafts: { choice: "", scale: "" },
    freshOptions: new Set(),
    threshold: 0.9,
    busy: false,
    loading: false,
    modeBeforeLocate: null,
  };
  // Each load and each ask takes a new token; a result whose token is no longer current is stale.
  let loadToken = 0;
  let askToken = 0;

  const el = {
    app: $("#app"),
    status: $("#status"),
    welcome: $("#welcome"),
    pathForm: $("#path-form"),
    pathInput: $("#path-input"),
    pathSubmit: $("#path-submit"),
    dropzone: $("#dropzone"),
    fileInput: $("#file-input"),
    folderInput: $("#folder-input"),
    loadError: $("#load-error"),
    loadProgress: $("#load-progress"),
    loadProgressText: $("#load-progress-text"),
    library: $("#library"),
    libraryTitle: $("#library-title"),
    libraryMeta: $("#library-meta"),
    docList: $("#doc-list"),
    libraryWarnings: $("#library-warnings"),
    workspace: $("#workspace"),
    composer: $("#composer"),
    kind: $("#kind"),
    question: $("#question"),
    options: $("#options"),
    optionsLabel: $("#options-label"),
    notStatedWrap: $("#not-stated-wrap"),
    notStated: $("#not-stated"),
    chips: $("#chips"),
    optionInput: $("#option-input"),
    optionAdd: $("#option-add"),
    mode: $("#mode"),
    scope: $("#scope"),
    ask: $("#ask"),
    askLabel: $(".btn-ask-label"),
    askError: $("#ask-error"),
    answers: $("#answers"),
    announcer: $("#announcer"),
    viewer: $("#viewer"),
    viewerTitle: $("#viewer-title"),
    viewerView: $("#viewer-view"),
    viewerClose: $("#viewer-close"),
    viewerFigure: $("#viewer-figure"),
    viewerBox: $("#viewer-box"),
    viewerText: $("#viewer-text"),
    template: $("#answer-template"),
  };

  /* ---------------- helpers ---------------- */

  const storage = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, value); } catch { /* private mode */ } },
  };

  function icon(id, cls = "") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    if (cls) svg.setAttribute("class", cls);
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#${id}`);
    svg.append(use);
    return svg;
  }

  function h(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value == null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "style") node.style.cssText = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child == null || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  async function api(path, options = {}) {
    const init = { ...options, headers: { ...(options.headers || {}) } };
    if (init.body && !(init.body instanceof FormData)) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(init.body);
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch {
      throw new Error("Can’t reach the jevkit server. Is it still running?");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(data?.error?.message || `The server answered ${response.status}.`);
    }
    return data;
  }

  const pct = (x) => `${Math.round(Math.max(0, Math.min(1, x)) * 100)}%`;
  const money = (usd) => (usd >= 0.1 ? `$${usd.toFixed(2)}` : usd >= 0.01 ? `$${usd.toFixed(3)}` : `$${usd.toFixed(4)}`);
  const seconds = (s) => `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  function showError(node, message) {
    node.textContent = message;
    node.hidden = !message;
  }

  /* ---------------- status ---------------- */

  async function loadStatus() {
    try {
      const status = await api("/api/status");
      state.threshold = status.sure_threshold ?? 0.9;
      const key = status.key || {};
      let tone = "warn";
      let text = "Key status unknown";
      if (!key.found) { tone = "bad"; text = "No API key"; }
      else if (key.valid === false) { tone = "bad"; text = "Key rejected"; }
      else if (key.error) { tone = "warn"; text = "Can’t reach OpenRouter"; }
      else if (key.valid) {
        if (typeof key.remaining === "number") {
          tone = key.remaining < 0.05 ? "warn" : "ok";
          text = `${money(key.remaining)} credit left`;
        } else { tone = "ok"; text = "Key ready"; }
      }
      el.status.dataset.tone = tone;
      $(".status-text", el.status).textContent = text;
      el.status.setAttribute("aria-label", `API key: ${text}. Activate to refresh.`);
      el.status.title = [
        `Model: ${status.model}`,
        key.found ? `Key from ${key.source} (${key.hint})` : "Put an OpenRouter key in k.txt next to the project, or set OPENROUTER_API_KEY.",
        key.error || "",
        `Spent while this server ran: ${money(status.spent_this_session || 0)}`,
      ].filter(Boolean).join("\n");
      if (!status.allow_local_paths) {
        el.pathForm.hidden = true;
        $("#path-hint").hidden = true;
        $(".divider").hidden = true;
      }
    } catch (error) {
      el.status.dataset.tone = "bad";
      $(".status-text", el.status).textContent = "Server unreachable";
      el.status.title = error.message;
    }
  }
  el.status.addEventListener("click", loadStatus);

  /* ---------------- loading material ---------------- */

  function setLoading(on, text = "Reading files…") {
    el.loadProgress.hidden = !on;
    el.loadProgressText.textContent = text;
    el.pathSubmit.disabled = on;
    $$(".dropzone .btn").forEach((b) => { b.disabled = on; });
    const back = $("#back-to-library");
    if (back) back.disabled = on;
    el.dropzone.setAttribute("aria-busy", on ? "true" : "false");
    if (on) el.dropzone.setAttribute("aria-disabled", "true");
    else el.dropzone.removeAttribute("aria-disabled");
  }

  /**
   * Runs one load at a time: while it runs, new drops, picks and paths are ignored. `work`
   * resolves to a collection summary; only the latest load may open it or end the progress line.
   */
  async function runLoad(text, work) {
    if (state.loading) return;
    const token = ++loadToken;
    state.loading = true;
    showError(el.loadError, "");
    setLoading(true, text);
    try {
      const summary = await work();
      if (summary && token === loadToken) openCollection(summary);
    } catch (error) {
      if (token === loadToken) showError(el.loadError, error.message);
    } finally {
      if (token === loadToken) {
        state.loading = false;
        setLoading(false);
      }
    }
  }

  el.pathForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.loading) return;
    const path = el.pathInput.value.trim();
    if (!path) { showError(el.loadError, "Type the path of a folder or file first."); el.pathInput.focus(); return; }
    runLoad("Reading the folder…", async () => {
      const summary = await api("/api/collections/path", { method: "POST", body: { path } });
      storage.set("jevkit.lastPath", path);
      return summary;
    });
  });

  function upload(files, name) {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      for (const { file, path } of files) form.append("files", file, path || file.name);
      form.append("name", name);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/collections/upload");
      xhr.responseType = "json";
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const done = e.loaded / e.total;
          setLoading(true, done < 1 ? `Uploading… ${pct(done)}` : "Reading files…");
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
        else reject(new Error(xhr.response?.error?.message || `Upload failed (${xhr.status}).`));
      };
      xhr.onerror = () => reject(new Error("The upload failed. Is the server still running?"));
      xhr.send(form);
    });
  }

  // The extensions the server reads: the same list as the file picker's accept attribute.
  const SUPPORTED_EXTENSIONS = new Set(el.fileInput.accept.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean));
  const extensionOf = (name) => (/\.[^./]+$/.exec(name)?.[0] || "").toLowerCase();
  const megabytes = (bytes) => `${Math.floor(bytes / 2 ** 20)} MB`;

  /**
   * The files worth sending, checked against the server's limits the way loading by path does:
   * hidden and unsupported files are left out before counting, files over the per-file limit
   * are skipped with a note, and the count and total size are checked before anything is sent.
   */
  function planUpload(files) {
    const visible = files.filter(({ path, file }) => !(path || file.name).split("/").some((part) => part.startsWith(".")));
    if (!visible.length) return { error: "No files to read there." };
    const supported = visible.filter(({ path, file }) => SUPPORTED_EXTENSIONS.has(extensionOf(path || file.name)));
    if (!supported.length) return { error: "None of these files can be read. Use PDF, images or text files." };
    if (supported.length > MAX_UPLOAD_FILES) {
      return { error: `Too many files (${supported.length}); the limit is ${MAX_UPLOAD_FILES}.` };
    }
    const usable = [];
    const skipped = [];
    let total = 0;
    for (const item of supported) {
      if (item.file.size > MAX_FILE_BYTES) {
        skipped.push(`${item.path || item.file.name}: larger than ${megabytes(MAX_FILE_BYTES)}, skipped.`);
        continue;
      }
      total += item.file.size;
      if (total > MAX_UPLOAD_BYTES) return { error: `The files add up to more than ${megabytes(MAX_UPLOAD_BYTES)}.` };
      usable.push(item);
    }
    if (!usable.length) return { error: `None of the files could be read. ${skipped.slice(0, 3).join(" ")}` };
    return { usable, skipped };
  }

  /** Uploads files as one collection. `getFiles` may be async (walking a dropped folder). */
  function loadFiles(getFiles, nameFor) {
    runLoad("Reading files…", async () => {
      const plan = planUpload(await getFiles());
      if (plan.error) throw new Error(plan.error);
      setLoading(true, "Uploading…");
      const summary = await upload(plan.usable, nameFor(plan.usable));
      if (summary && plan.skipped.length) summary.warnings = [...plan.skipped, ...(summary.warnings || [])];
      return summary;
    });
  }
  const countName = (files) => (files.length === 1 ? files[0].file.name : `${files.length} files`);

  function filesFromInput(input) {
    return Array.from(input.files || []).map((file) => ({ file, path: file.webkitRelativePath || file.name }));
  }

  el.fileInput.addEventListener("change", () => {
    const files = filesFromInput(el.fileInput);
    el.fileInput.value = "";
    if (files.length) loadFiles(() => files, countName);
  });
  el.folderInput.addEventListener("change", () => {
    const files = filesFromInput(el.folderInput);
    el.folderInput.value = "";
    if (files.length) loadFiles(() => files, (usable) => usable[0].path.split("/")[0] || "Folder");
  });
  $("#choose-files").addEventListener("click", (e) => { e.stopPropagation(); if (!state.loading) el.fileInput.click(); });
  $("#choose-folder").addEventListener("click", (e) => { e.stopPropagation(); if (!state.loading) el.folderInput.click(); });
  el.dropzone.addEventListener("click", (e) => {
    if (state.loading) return;
    if (e.target === el.dropzone || e.target.closest(".dropzone-title, .dropzone-sub, .dropzone-icon")) el.fileInput.click();
  });
  el.dropzone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.target === el.dropzone) {
      e.preventDefault();
      if (!state.loading) el.fileInput.click();
    }
  });

  let dragDepth = 0;
  el.dropzone.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth += 1;
    if (!state.loading) el.dropzone.classList.add("is-over");
  });
  el.dropzone.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = state.loading ? "none" : "copy"; });
  el.dropzone.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) el.dropzone.classList.remove("is-over"); });
  el.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    el.dropzone.classList.remove("is-over");
    if (state.loading) return;
    // Read the drop now: the browser empties dataTransfer once this handler returns.
    const items = Array.from(e.dataTransfer.items || []);
    const entries = items.map((item) => (item.webkitGetAsEntry ? item.webkitGetAsEntry() : null)).filter(Boolean);
    const dropped = Array.from(e.dataTransfer.files || []).map((file) => ({ file, path: file.name }));
    const folder = entries.length === 1 && entries[0].isDirectory ? entries[0].name : null;
    loadFiles(
      async () => (entries.length ? (await Promise.all(entries.map((entry) => walkEntry(entry, "")))).flat() : dropped),
      (usable) => folder || countName(usable),
    );
  });
  // Keep a drop outside the zone from opening the file in the tab.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { if (!el.dropzone.contains(e.target)) e.preventDefault(); });

  function walkEntry(entry, prefix) {
    return new Promise((resolve) => {
      if (entry.isFile) {
        entry.file((file) => resolve([{ file, path: prefix + file.name }]), () => resolve([]));
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        const all = [];
        const readBatch = () => reader.readEntries(async (batch) => {
          if (!batch.length) {
            const nested = await Promise.all(all.map((child) => walkEntry(child, `${prefix}${entry.name}/`)));
            resolve(nested.flat());
          } else { all.push(...batch); readBatch(); }
        }, () => resolve([]));
        readBatch();
      } else resolve([]);
    });
  }

  /* ---------------- collection ---------------- */

  function openCollection(summary) {
    // An ask still running belongs to the material being replaced: its result is dropped.
    askToken += 1;
    setBusy(false);
    $("#back-to-library")?.remove();
    scaleObserver?.disconnect();
    state.collection = summary;
    state.pages = new Map();
    for (const doc of summary.documents) {
      for (const page of doc.pages) state.pages.set(page.id, { ...page, doc_name: doc.name, kind: doc.kind, page_count: doc.pages.length });
    }
    const single = summary.documents.length === 1 && summary.documents[0].name === summary.name;
    el.libraryTitle.replaceChildren(...breakable(single ? stripExtension(summary.name) : summary.name));
    el.libraryTitle.title = summary.name;
    const kindLabel = { pdf: "PDF", image: "Image", text: "Text" };
    el.libraryMeta.textContent = single
      ? `${kindLabel[summary.documents[0].kind] || "File"} · ${plural(summary.page_count, "page")}`
      : `${plural(summary.document_count, "document")} · ${plural(summary.page_count, "page")}`;
    el.docList.hidden = single;
    el.docList.replaceChildren(...summary.documents.map((doc) => h("li", { class: "doc", title: doc.name },
      h("span", { class: "doc-icon" }, icon(doc.kind === "image" ? "i-image" : doc.kind === "text" ? "i-text" : "i-doc")),
      h("span", { class: "doc-name", text: doc.name }),
      h("span", { class: "doc-pages", text: doc.pages.length === 1 ? "1 page" : `${doc.pages.length} pages` }),
    )));
    const warnings = summary.warnings || [];
    el.libraryWarnings.hidden = !warnings.length;
    el.libraryWarnings.textContent = warnings.slice(0, 4).join(" ");
    el.answers.replaceChildren(emptyAnswers());
    showWorkspace();
    el.question.focus();
  }

  /** Text split into nodes with break opportunities after _ - / and before dots. */
  function breakable(text) {
    const nodes = [];
    for (const part of text.split(/(?<=[_\-/])|(?=\.)/)) {
      if (nodes.length) nodes.push(document.createElement("wbr"));
      nodes.push(document.createTextNode(part));
    }
    return nodes;
  }
  const stripExtension = (name) => name.replace(/\.(pdf|png|jpe?g|webp|gif|bmp|tiff?|txt|md|markdown|csv|json|log|rst)$/i, "");

  function emptyAnswers() {
    return h("p", { class: "empty-answers" },
      "Answers appear here with how sure Jev is and the page they came from. Press ",
      h("kbd", { text: "Return" }), " to ask.");
  }

  function showWorkspace() {
    el.app.dataset.state = "ready";
    el.welcome.hidden = true;
    el.library.hidden = false;
    el.workspace.hidden = false;
  }

  function showWelcome() {
    el.app.dataset.state = "empty";
    el.welcome.hidden = false;
    el.library.hidden = true;
    el.workspace.hidden = true;
    // Rebuilt each time, so it names the material open now, and is gone when none is.
    $("#back-to-library")?.remove();
    if (state.collection) {
      const back = h("button", {
        class: "btn btn-quiet", type: "button", id: "back-to-library", style: "margin-top:20px", disabled: state.loading,
      }, icon("i-swap"), `Keep using ${state.collection.name}`);
      back.addEventListener("click", () => { back.remove(); showWorkspace(); el.question.focus(); });
      $(".welcome-card").append(back);
    }
    el.pathInput.focus();
  }
  $("#change-source").addEventListener("click", showWelcome);

  /* ---------------- composer ---------------- */

  function setupSegmented(group, onChange) {
    const buttons = $$(".segment", group);
    buildLens(group, buttons);
    const select = (index, focus) => {
      if (!buttons[index] || buttons[index].disabled) return;
      buttons.forEach((b, i) => {
        b.setAttribute("aria-checked", String(i === index));
        b.tabIndex = i === index ? 0 : -1;
      });
      // One variable drives both the lens and its magnified copy, on the same transition,
      // so the copy stays aligned with the labels under the lens throughout the slide.
      group.style.setProperty("--index", index);
      if (focus) buttons[index].focus();
      onChange(buttons[index]);
    };
    buttons.forEach((button, index) => button.addEventListener("click", () => select(index, false)));
    group.addEventListener("keydown", (e) => {
      // Arrow keys, Home and End move between the segments that are not disabled.
      const usable = buttons.filter((b) => !b.disabled);
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      let next = null;
      if (step) {
        const current = usable.findIndex((b) => b.getAttribute("aria-checked") === "true");
        next = current < 0
          ? usable[step > 0 ? 0 : usable.length - 1]
          : usable[(current + step + usable.length) % usable.length];
      } else if (e.key === "Home") next = usable[0];
      else if (e.key === "End") next = usable[usable.length - 1];
      else return;
      e.preventDefault();
      if (next) select(buttons.indexOf(next), true);
    });
    return select;
  }

  /** Give the control's lens a copy of the label row, which CSS magnifies under the lens. */
  function buildLens(group, buttons) {
    const thumb = $(".segmented-thumb", group);
    if (!thumb || $(".lens-row", thumb)) return;
    const row = document.createElement("span");
    row.className = "lens-row";
    row.setAttribute("aria-hidden", "true");
    for (const button of buttons) {
      const copy = document.createElement("span");
      copy.className = "lens-label";
      for (const child of button.childNodes) copy.append(child.cloneNode(true));
      row.append(copy);
    }
    thumb.append(row);
  }

  setupSegmented(el.kind, (button) => setKind(button.dataset.kind));

  function setKind(kind) {
    const previous = state.kind;
    state.kind = kind;
    const withOptions = kind === "choice" || kind === "scale";
    // Choice and Scale each keep their own half-typed option, so it never lands in the other list.
    if (previous === "choice" || previous === "scale") state.optionDrafts[previous] = el.optionInput.value;
    if (withOptions) {
      state.options = state.optionsByKind[kind];
      el.optionInput.value = state.optionDrafts[kind];
    }
    el.question.placeholder = KINDS[kind].placeholder;
    el.options.hidden = !withOptions;
    el.notStatedWrap.hidden = kind !== "choice";
    el.optionsLabel.textContent = kind === "scale" ? "Levels, lowest first" : "Options";
    el.optionInput.placeholder = kind === "scale" ? "Add a level and press Return" : "Add an option and press Return";
    if (kind === "locate") {
      // Clicking Locate again must not record the forced "image" as the user's choice.
      if (previous !== "locate") state.modeBeforeLocate = el.mode.value;
      el.mode.value = "image";
      el.mode.disabled = true;
      el.mode.closest(".picker").title = "Locating always reads the page image";
    } else if (previous === "locate") {
      el.mode.value = state.modeBeforeLocate || "auto";
      el.mode.disabled = false;
      el.mode.closest(".picker").title = "What Jev reads on each page";
    }
    renderChips();
    showError(el.askError, "");
    autosize();
  }

  /**
   * Adds the options in `raw` (split on | and new lines) and returns the ones that did not fit
   * under the limit, joined again, so the caller can leave them in the field instead of losing them.
   */
  function addOptions(raw) {
    const parts = raw.split(/\s*\|\s*|\n/).map((s) => s.trim()).filter(Boolean);
    let added = 0;
    const left = [];
    for (const part of parts) {
      if ([...state.options, ...left].some((o) => o.toLowerCase() === part.toLowerCase())) continue;
      if (state.options.length >= MAX_OPTIONS) { left.push(part); continue; }
      state.options.push(part);
      state.freshOptions.add(part);
      added += 1;
    }
    if (added) renderChips();
    if (left.length) {
      const noun = state.kind === "scale" ? "level" : "option";
      showError(el.askError, `Use at most ${MAX_OPTIONS} ${noun}s; ${plural(left.length, noun)} not added.`);
    } else if (added) showError(el.askError, "");
    return left.join(" | ");
  }

  function renderChips() {
    const fresh = state.freshOptions;
    state.freshOptions = new Set();
    const items = state.options.map((option, index) => h("li", { class: `chip${fresh.has(option) ? " is-new" : ""}` },
      state.kind === "scale" ? h("span", { class: "chip-index", text: index + 1 }) : null,
      h("span", { class: "chip-text", text: option, title: option }),
      h("button", { type: "button", "aria-label": `Remove ${option}`, onclick: () => {
        state.options.splice(index, 1);
        renderChips();
        el.optionInput.focus();
      } }, icon("i-close")),
    ));
    if (state.kind === "choice" && el.notStated.checked && !state.options.some(isNotStated)) {
      items.push(h("li", { class: "chip chip-fixed", title: "Added because “Allow Not stated” is on" },
        h("span", { class: "chip-text", text: "Not stated" })));
    }
    el.chips.replaceChildren(...items);
  }
  el.notStated.addEventListener("change", renderChips);

  el.optionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (el.optionInput.value.trim()) el.optionInput.value = addOptions(el.optionInput.value);
      else if (state.options.length >= 2 && (e.metaKey || e.ctrlKey)) el.composer.requestSubmit();
    } else if (e.key === "Backspace" && !el.optionInput.value && state.options.length) {
      state.options.pop();
      renderChips();
    }
  });
  el.optionInput.addEventListener("paste", (e) => {
    const text = e.clipboardData?.getData("text") || "";
    if (/[|\n]/.test(text)) {
      e.preventDefault();
      const left = addOptions(text);
      if (left && !el.optionInput.value.trim()) el.optionInput.value = left;
    }
  });
  el.optionAdd.addEventListener("click", () => {
    if (el.optionInput.value.trim()) el.optionInput.value = addOptions(el.optionInput.value);
    el.optionInput.focus();
  });

  function autosize() {
    el.question.style.height = "auto";
    el.question.style.height = `${el.question.scrollHeight}px`;
  }
  el.question.addEventListener("input", () => { autosize(); if (!el.askError.hidden) showError(el.askError, ""); });
  el.question.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); el.composer.requestSubmit(); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !el.workspace.hidden && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName) && !el.viewer.open) {
      e.preventDefault();
      el.question.focus();
    }
  });

  el.composer.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.busy) return;
    if (!state.collection) {
      showWelcome();
      showError(el.loadError, "Choose the material for Jev to read first.");
      return;
    }
    const withOptions = state.kind === "choice" || state.kind === "scale";
    // Text still in the option field is added first; a part that does not fit stays there and
    // stops the ask, so nothing the user typed is dropped or sent without being seen.
    if (withOptions && el.optionInput.value.trim()) {
      el.optionInput.value = addOptions(el.optionInput.value);
      if (el.optionInput.value) { el.optionInput.focus(); return; }
    }
    const text = el.question.value.trim();
    if (!text) { showError(el.askError, "Type a question first."); el.question.focus(); return; }
    if (withOptions && state.options.length < 2) {
      showError(el.askError, state.kind === "scale" ? "Add at least two levels, lowest first." : "Add at least two options to choose from.");
      el.optionInput.focus();
      return;
    }
    showError(el.askError, "");
    const body = {
      collection_id: state.collection.id,
      question: {
        kind: state.kind,
        text,
        options: withOptions ? [...state.options] : [],
        allow_not_stated: el.notStated.checked,
      },
      mode: el.mode.value,
      scope: el.scope.value,
    };
    const token = ++askToken;
    const collectionId = state.collection.id;
    setBusy(true);
    announce("");
    const pending = h("article", { class: "answer answer-pending glass", "aria-busy": "true" },
      h("span", { class: "spinner", "aria-hidden": "true" }),
      h("p", { text: state.collection.page_count > 1 ? "Finding the right page and reading it…" : "Reading…" }));
    $(".empty-answers", el.answers)?.remove();
    $$(".answer", el.answers).forEach((a) => {
      if (a.classList.contains("is-old")) return;
      a.classList.add("is-old");
      a.classList.remove("is-expanded");
      const expand = $(".answer-expand", a);
      if (expand) { expand.hidden = false; expand.setAttribute("aria-expanded", "false"); }
    });
    el.answers.prepend(pending);
    try {
      const result = await api("/api/ask", { method: "POST", body });
      loadStatus();
      // Other material was opened while Jev read: this answer belongs to the old one.
      if (token !== askToken || (result.collection_id ?? collectionId) !== state.collection?.id) {
        pending.remove();
        return;
      }
      pending.replaceWith(renderAnswer(result));
      while (el.answers.children.length > MAX_ANSWERS) removeAnswer(el.answers.lastElementChild);
      announce(answerSummary(result));
    } catch (error) {
      if (token !== askToken) return;
      pending.replaceWith(h("article", { class: "answer answer-error glass", role: "alert" },
        icon("i-alert"), h("p", { text: error.message })));
      if (/no longer loaded/i.test(error.message)) {
        state.collection = null;
        showWelcome();
        showError(el.loadError, error.message);
      }
    } finally {
      if (token === askToken) setBusy(false);
    }
  });

  /** Writes a short summary into the one polite live region (#announcer). */
  function announce(text) {
    el.announcer.textContent = text;
  }

  function answerSummary(result) {
    const { answer } = result;
    const parts = [`${verdictLabel(result)}.`, `${pct(answer.certainty)} certain, ${result.needs_review ? "check this" : "sure"}.`];
    const ev = result.evidence?.[0];
    if (result.scope === "all") parts.push(`Read all ${plural(result.evidence.length, "page")} at once.`);
    else if (ev) parts.push(`Page ${ev.page_number} of ${ev.doc_name}.`);
    return parts.join(" ");
  }

  function setBusy(on) {
    state.busy = on;
    el.ask.disabled = on;
    el.ask.classList.toggle("is-busy", on);
    el.askLabel.textContent = on ? "Asking" : "Ask";
  }

  /* ---------------- answers ---------------- */

  function toneOf(answer) {
    if (answer.kind === "yesno") return answer.p_yes >= 0.5 ? "yes" : "no";
    if (answer.not_stated) return "unknown";
    return "neutral";
  }

  /** The box of a locate answer that found something, or null: no box, too unsure, or no area. */
  function foundBox(answer) {
    const box = answer.kind === "locate" ? answer.box : null;
    if (!box || !(answer.certainty >= FOUND_CERTAINTY)) return null;
    return box.right > box.left && box.bottom > box.top ? box : null;
  }

  function verdictLabel(result) {
    const { answer } = result;
    if (answer.kind !== "locate") return answer.label;
    const ev = result.evidence?.[0];
    return foundBox(answer) && ev ? `Found on page ${ev.page_number}` : "Not found clearly";
  }

  // Scale labels need room: below about 100 px per level only the two end labels stay
  // (the verdict above names the chosen level). Toggled as the card's width changes.
  const scaleObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver((entries) => {
      for (const { target } of entries) {
        const width = target.clientWidth;
        if (width > 0) target.classList.toggle("is-dense", width / (Number(target.dataset.span) || 1) < 100);
      }
    })
    : null;

  function removeAnswer(node) {
    const track = $(".scale-track", node);
    if (track) scaleObserver?.unobserve(track);
    node.remove();
  }

  function renderAnswer(result) {
    const node = el.template.content.firstElementChild.cloneNode(true);
    const { answer } = result;
    const tone = toneOf(answer);
    node.dataset.tone = tone;
    node.dataset.review = String(result.needs_review);

    $(".answer-kind use", node).setAttribute("href", `#${KINDS[answer.kind].icon}`);
    $(".answer-question", node).textContent = result.question.text;
    const expand = $(".answer-expand", node);
    expand.addEventListener("click", () => {
      const open = node.classList.toggle("is-expanded");
      expand.setAttribute("aria-expanded", String(open));
      expand.setAttribute("aria-label", open ? "Hide details" : "Show details");
    });

    const verdictIcon = { yes: "i-check", no: "i-x", unknown: "i-minus" }[tone] || KINDS[answer.kind].icon;
    $(".verdict-icon use", node).setAttribute("href", `#${verdictIcon}`);
    $(".verdict-label", node).textContent = verdictLabel(result);

    const value = Math.round(answer.certainty * 100);
    const gauge = $(".gauge", node);
    gauge.style.setProperty("--threshold", Math.round(state.threshold * 100));
    gauge.setAttribute("aria-valuenow", String(value));
    gauge.setAttribute("aria-valuetext", `${value}% certain`);
    $(".gauge-mark", node).title = `Answers at ${pct(state.threshold)} or more count as sure`;
    requestAnimationFrame(() => requestAnimationFrame(() => gauge.style.setProperty("--value", value)));
    $(".certainty-value", node).textContent = `${value}% certain`;
    const badge = $(".badge", node);
    badge.dataset.tone = result.needs_review ? "review" : "sure";
    badge.replaceChildren(icon(result.needs_review ? "i-alert" : "i-check"), result.needs_review ? "Check this" : "Sure");
    badge.title = result.needs_review
      ? `Review required: confidence is low or source coverage is incomplete`
      : `At or above ${pct(state.threshold)}: model confidence is not proof of correctness`;

    if ((answer.kind === "choice" || answer.kind === "scale") && answer.probabilities) {
      const entries = Object.entries(answer.probabilities);
      if (answer.kind === "choice") entries.sort((a, b) => b[1] - a[1]);
      const top = answer.kind === "choice" ? answer.choice : answer.level;
      const list = $(".probs", node);
      $(".odds", node).hidden = false;
      list.replaceChildren(...entries.map(([name, p]) => h("li", { class: `prob${name === top ? " is-top" : ""}` },
        h("span", { class: "prob-label", text: name, title: name }),
        h("span", { class: "prob-bar", "aria-hidden": "true" }, h("span", { style: `--p:${Math.round(p * 100)}` })),
        h("span", { class: "prob-pct", text: pct(p) }))));
    }
    if (answer.kind === "scale" && result.question.options.length > 1) {
      const levels = result.question.options;
      const track = $(".scale-track", node);
      track.hidden = false;
      const span = levels.length - 1;
      track.style.setProperty("--pos", ((Math.max(0, Math.min(span, answer.score)) / span) * 100).toFixed(1));
      track.style.setProperty("--span", String(span));
      track.dataset.span = String(span);
      levels.forEach((level, i) => track.append(h("span", {
        class: ["scale-tick", level === answer.level && "is-on", i === 0 && "is-first", i === span && "is-last"].filter(Boolean).join(" "),
        style: `left:${(i / span) * 100}%`, text: level, title: level,
      })));
      scaleObserver?.observe(track);
      $(".odds", node).hidden = true;
    }

    renderEvidence($(".evidence-pages", node), result);
    const notes = $(".notes", node);
    if (result.notes?.length) {
      notes.hidden = false;
      notes.replaceChildren(...result.notes.map((n) => h("li", {}, icon("i-alert"), h("span", { text: n }))));
    }
    const readAs = result.read_as.replace("+", " + ");
    $(".meta", node).textContent = `${seconds(result.seconds)} · ${money(result.usage.cost)} · read ${readAs}`;
    $(".trace-body", node).append(...renderTrace(result));
    return node;
  }

  function renderEvidence(container, result) {
    const box = foundBox(result.answer);
    if (result.scope === "all") {
      container.append(h("span", { class: "page-chip" }, icon("i-pages"),
        `Read all ${plural(result.evidence.length, "page")} at once`));
      return;
    }
    for (const ref of result.evidence.slice(0, 4)) {
      const info = state.pages.get(ref.page_id) || {};
      const frame = h("span", { class: `page-thumb-img${info.can_render === false ? " page-thumb-text" : ""}` });
      if (info.can_render === false) frame.append(icon("i-text"));
      else {
        const img = h("img", { src: pageImageUrl(ref.page_id, "thumb"), alt: "", loading: "lazy", decoding: "async" });
        frame.append(box ? fittedPage(img, box) : img);
      }
      container.append(h("button", {
        class: "page-thumb", type: "button",
        "aria-label": `Open ${ref.doc_name}, page ${ref.page_number}`,
        onclick: () => openViewer(ref, box),
      }, frame, h("span", { class: "page-thumb-cap", title: ref.doc_name },
        h("b", { text: `Page ${ref.page_number}` }), ` · ${ref.doc_name}`)));
    }
  }

  /**
   * A thumbnail with a locate box shows the whole page (contain, not the cropped cover view) in a
   * span sized to the image's own aspect ratio, so the box's fractions land on the image. The box
   * stays hidden until the image's size is known.
   */
  function fittedPage(img, box) {
    const fit = h("span", { class: "page-thumb-fit" }, img, locateBox(box));
    const size = () => {
      const ratio = img.naturalWidth / img.naturalHeight;
      if (!(ratio > 0) || !Number.isFinite(ratio)) return;
      fit.style.setProperty("--ratio", String(ratio));
      fit.classList.add("is-sized");
    };
    img.addEventListener("load", size);
    if (img.complete) size();
    return fit;
  }

  function locateBox(box) {
    const l = box.left * 100, t = box.top * 100;
    const w = Math.max(1.5, (box.right - box.left) * 100), hgt = Math.max(1.5, (box.bottom - box.top) * 100);
    return h("span", { class: "locate-box", style: `--l:${l};--t:${t};--w:${w};--h:${hgt}` });
  }

  function renderTrace(result) {
    const parts = [];
    const fmtPage = (ref) => `${ref.doc_name} · p. ${ref.page_number}`;
    if (result.attempts?.length && result.scope !== "all") {
      parts.push(h("div", {}, h("h3", { text: "Pages Jev answered from" }),
        h("table", { class: "trace-table" },
          h("thead", {}, h("tr", {}, h("th", { text: "Page" }), h("th", { text: "Read" }), h("th", { text: "Answer" }), h("th", { class: "num", text: "Certain" }))),
          h("tbody", {}, result.attempts.map((a) => h("tr", {},
            h("td", { text: fmtPage(a.pages[0]) }), h("td", { text: a.read_as }),
            h("td", { text: a.answer.label }), h("td", { class: "num", text: pct(a.answer.certainty) })))))));
    }
    if (result.candidates?.length > 1) {
      parts.push(h("div", {}, h("h3", { text: "Pages considered, best first" }),
        h("table", { class: "trace-table" },
          h("thead", {}, h("tr", {}, h("th", { text: "Page" }), h("th", { class: "num", text: "Relevance" }), h("th", { class: "num", text: "Keywords" }), h("th", { class: "num", text: "Code match" }))),
          h("tbody", {}, result.candidates.map((c) => h("tr", {},
            h("td", { text: fmtPage(c) }),
            h("td", { class: "num", text: c.relevance == null ? "–" : pct(c.relevance) }),
            h("td", { class: "num", text: c.keyword_score.toFixed(1) }),
            h("td", { class: "num", text: c.identifier_match ? "yes" : "–" })))))));
    }
    const u = result.usage;
    parts.push(h("p", { class: "meta", text: `${plural(u.requests, "Jev request")} · ${u.input_tokens.toLocaleString()} tokens in · scope ${result.scope}` }));
    return parts;
  }

  const pageImageUrl = (pageId, size) =>
    `/api/collections/${encodeURIComponent(state.collection.id)}/pages/${encodeURIComponent(pageId)}/image?size=${size}`;

  /* ---------------- viewer ---------------- */

  let viewerRef = null;
  const selectViewerView = setupSegmented(el.viewerView, (button) => showViewerView(button.dataset.view));

  async function showViewerView(view) {
    const showImage = view === "image";
    el.viewerFigure.hidden = !showImage;
    el.viewerText.hidden = showImage;
    if (!showImage && viewerRef && !el.viewerText.dataset.loaded) {
      el.viewerText.textContent = "Loading text…";
      try {
        const data = await api(`/api/collections/${encodeURIComponent(state.collection.id)}/pages/${encodeURIComponent(viewerRef.page_id)}/text`);
        el.viewerText.textContent = data.text.trim() || "This page has no text layer.";
        el.viewerText.dataset.loaded = "1";
      } catch (error) {
        el.viewerText.textContent = error.message;
      }
    }
  }

  function openViewer(ref, box) {
    viewerRef = ref;
    const info = state.pages.get(ref.page_id) || {};
    el.viewerTitle.textContent = `${ref.doc_name} · page ${ref.page_number} of ${ref.page_count}`;
    delete el.viewerText.dataset.loaded;
    $("img", el.viewerFigure)?.remove();
    const canRender = info.can_render !== false;
    $$(".segment", el.viewerView)[0].disabled = !canRender;
    if (canRender) {
      const img = h("img", { src: pageImageUrl(ref.page_id, "large"), alt: `${ref.doc_name}, page ${ref.page_number}` });
      el.viewerFigure.prepend(img);
    }
    if (box) {
      const b = locateBox(box);
      el.viewerBox.style.cssText = b.style.cssText;
      el.viewerBox.hidden = false;
    } else el.viewerBox.hidden = true;
    selectViewerView(canRender ? 0 : 1, false);
    el.viewer.showModal();
  }

  el.viewerClose.addEventListener("click", () => el.viewer.close());
  el.viewer.addEventListener("click", (e) => { if (e.target === el.viewer) el.viewer.close(); });

  /* ---------------- grading pipeline answers against golden answers ---------------- */

  const evalEl = {
    mode: $("#app-mode"),
    goldenDrop: $("#golden-drop"), goldenChoose: $("#golden-choose"), goldenInput: $("#golden-input"),
    goldenName: $("#golden-name"),
    outputsDrop: $("#outputs-drop"), outputsChoose: $("#outputs-choose"), outputsInput: $("#outputs-input"),
    outputsName: $("#outputs-name"),
    judgeDrop: $("#judge-drop"), judgeChoose: $("#judge-choose"), judgeInput: $("#judge-input"),
    judgeName: $("#judge-name"), judges: $("#eval-judges"),
    run: $("#eval-run"), choose: $("#eval-choose"), input: $("#eval-input"), hint: $("#eval-hint"),
    error: $("#eval-error"), progress: $("#eval-progress"), progressBar: $("#eval-progress-bar"),
    progressText: $("#eval-progress-text"),
    results: $("#eval-results"), summary: $("#eval-summary"), systems: $("#eval-systems"),
    filter: $("#eval-filter"), stats: $("#eval-stats"), tip: $("#chart-tip"),
    rows: $("#eval-rows"), head: $("#eval-head"), xlsx: $("#eval-xlsx"), csv: $("#eval-csv"),
  };
  const evalFiles = { golden: null, outputs: null, single: null, judge: null };
  let evalData = null;
  let evalFilter = "all";
  let evalRunning = false;
  let evalRenderQueued = false;
  const freshRows = new Set();

  let evalH2H = "any";  // head-to-head filter when several pipelines are compared

  const prettySystem = (name) => String(name).replace(/_/g, " ").replace(/\brag\b/gi, "RAG").replace(/^\w/, (c) => c.toUpperCase());
  const systemNames = () => [...new Set((evalData?.rows || []).map((r) => r.system).filter(Boolean))];

  function questionGroups() {
    const groups = new Map();
    for (const r of evalData.rows) {
      if (!groups.has(r.question)) groups.set(r.question, { question: r.question, golden: r.golden, by: {} });
      groups.get(r.question).by[r.system] = r;
    }
    return [...groups.values()];
  }

  /** "all", "none", "only:<pipeline>", "some" (several but not all pass) or "pending". */
  function headToHead(group, names) {
    if (names.some((n) => !group.by[n] || group.by[n].verdict === "pending")) return "pending";
    const passed = names.filter((n) => group.by[n].verdict === "pass");
    if (passed.length === names.length) return "all";
    if (!passed.length) return "none";
    return passed.length === 1 ? `only:${passed[0]}` : "some";
  }

  function judgeLine(r) {
    if (!r.judge_verdict) return null;
    const model = (r.judge_model || "LLM judge").split("/").pop();
    return h("div", { class: "judge-line", title: r.judge_note || "" },
      h("span", { text: `${model}:` }),
      h("span", { class: `judge-chip ${r.judge_verdict}`, text: r.judge_verdict }),
      r.judge_reasons ? h("span", { text: r.judge_reasons }) : null);
  }

  function renderJudges() {
    const o = evalData?.summary?.other_judge;
    evalEl.judges.hidden = !o;
    if (!o) return;
    const model = (o.model || "Other judge").split("/").pop();
    const cost = (x) => (x == null ? "–" : `$${x < 0.001 ? x.toFixed(6) : x.toFixed(4)}`);
    const secs = (x) => (x == null ? "–" : `${x.toFixed(1)} s`);
    const ratio = o.mean_cost_usd && o.jev_mean_cost_usd ? Math.round(o.mean_cost_usd / o.jev_mean_cost_usd) : null;
    const header = ["Judge", "Checks the answer against", "Flagged", "Cost per answer", "Time per answer"];
    evalEl.judges.replaceChildren(
      h("h3", { text: `Jev and ${model} on the same ${o.compared} answers${o.pipeline ? ` (${prettySystem(o.pipeline)})` : ""}` }),
      h("table", {},
        h("thead", {}, h("tr", {}, ...header.map((t, i) => h("th", { class: i > 1 ? "num" : "", text: t })))),
        h("tbody", {},
          h("tr", {}, h("td", { text: "Jev" }), h("td", { text: "the golden answer" }),
            h("td", { class: "num", text: `${o.both_flag + o.only_jev_flags} of ${o.compared}` }),
            h("td", { class: "num", text: cost(o.jev_mean_cost_usd) }),
            h("td", { class: "num", text: secs(o.jev_mean_seconds) })),
          h("tr", {}, h("td", { text: model }), h("td", { text: "the retrieved chunks (no golden answer)" }),
            h("td", { class: "num", text: `${o.both_flag + o.only_other_flags} of ${o.compared}` }),
            h("td", { class: "num", text: cost(o.mean_cost_usd) }),
            h("td", { class: "num", text: secs(o.mean_seconds) })))),
      h("p", { class: "judge-note", text: `Both accept ${o.both_accept} · both flag ${o.both_flag} · only Jev flags ${o.only_jev_flags} (review, incomplete or fail) · only ${model} escalates ${o.only_other_flags}.${ratio ? ` ${model} costs about ${ratio}× as much per answer.` : ""}` }));
  }

  function resultLabel(cat, names) {
    if (cat === "pending") return "grading…";
    if (cat === "all") return names.length === 2 ? "Both pass" : "All pass";
    if (cat === "none") return names.length === 2 ? "Neither passes" : "None passes";
    if (cat.startsWith("only:")) return `Only ${prettySystem(cat.slice(5))} passes`;
    return "Some pass";
  }

  function setMode(mode) {
    el.app.dataset.mode = mode;
    storage.set("jevkit.mode", mode);
  }
  const selectMode = setupSegmented(evalEl.mode, (button) => setMode(button.dataset.mode));

  function evalSummary() {
    const rows = evalData?.rows || [];
    const graded = rows.filter((r) => r.p_truthful != null);
    const count = (v) => rows.filter((r) => r.verdict === v).length;
    const mean = (key) => (graded.length ? graded.reduce((s, r) => s + (r[key] || 0), 0) / graded.length : null);
    return { graded: graded.length, total: rows.length, pass: count("pass"), review: count("review"),
      incomplete: count("incomplete"), fail: count("fail"), skipped: count("skipped"),
      mean_t: mean("p_truthful"), mean_c: mean("p_complete") };
  }

  function renderSystems() {
    const names = [...new Set((evalData?.rows || []).map((r) => r.system).filter(Boolean))];
    evalEl.systems.hidden = names.length < 2;
    if (names.length < 2) return;
    const row = (name) => {
      const rows = evalData.rows.filter((r) => r.system === name);
      const graded = rows.filter((r) => r.p_truthful != null);
      const count = (v) => rows.filter((r) => r.verdict === v).length;
      const mean = (key) => (graded.length ? graded.reduce((s, r) => s + (r[key] || 0), 0) / graded.length : null);
      const costs = rows.map((r) => r.pipeline_cost).filter((c) => typeof c === "number");
      const cost = costs.length ? costs.reduce((a, b) => a + b, 0) : null;
      const missed = count("error") + count("skipped");
      return h("tr", {},
        h("td", {}, h("span", { class: "system-tag", text: prettySystem(name) })),
        h("td", {
          class: "num",
          title: missed ? `${plural(missed, "answer")} could not be graded (error or skipped)` : "",
          text: graded.length === rows.length ? String(rows.length) : `${graded.length} of ${rows.length}`,
        }),
        h("td", { class: "num", text: graded.length ? pct(count("pass") / graded.length) : "–" }),
        h("td", { class: "num", text: String(count("pass")) }),
        h("td", { class: "num", text: String(count("review")) }),
        h("td", { class: "num", text: String(count("incomplete")) }),
        h("td", { class: "num", text: String(count("fail")) }),
        h("td", { class: "num", text: mean("p_truthful") == null ? "–" : pct(mean("p_truthful")) }),
        h("td", { class: "num", text: mean("p_complete") == null ? "–" : pct(mean("p_complete")) }),
        h("td", { class: "num", text: cost == null ? "–" : money(cost) }));
    };
    const sizes = names.map((name) => evalData.rows.filter((r) => r.system === name).length);
    const pending = evalData.rows.some((r) => r.verdict === "pending");
    const missed = evalData.rows.filter((r) => r.verdict === "error" || r.verdict === "skipped").length;
    const same = sizes.every((n) => n === sizes[0]);
    const notes = [same
      ? `Each pipeline answered the same ${sizes[0]} questions, so each row's Pass, Review, Incomplete and Fail add up to ${sizes[0]}.`
      : "The pipelines answered different numbers of questions; see Answers."];
    notes.push("Pass rate = pass ÷ graded answers.");
    if (pending) notes.push("Still grading: the counts grow as answers come in.");
    else if (missed) notes.push(`${plural(missed, "answer")} could not be graded (error or skipped), so the shorter row shows “graded of total”.`);
    evalEl.systems.replaceChildren(
      h("h3", { text: "Pipelines compared" }),
      h("table", {},
        h("thead", {}, h("tr", {}, ...["Pipeline", "Answers", "Pass rate", "Pass", "Review", "Incomplete", "Fail", "Truthful", "Complete", "Pipeline cost"]
          .map((t, i) => h("th", { class: i ? "num" : "", text: t })))),
        h("tbody", {}, ...names.map(row))),
      h("p", { class: "systems-note", text: notes.join(" ") }));
  }

  /* ---------------- charts below the answers: the current run and earlier runs ---------------- */

  const VERDICT_ORDER = ["pass", "review", "incomplete", "fail"];
  const VERDICT_NAME = { pass: "Pass", review: "Review", incomplete: "Incomplete", fail: "Fail" };
  let evalRuns = [];

  const usd = (x) => (x == null ? "–" : x < 0.001 ? `$${x.toFixed(6)}` : money(x));
  const statsPanel = (title, sub, ...body) => h("section", { class: "glass stats-panel" },
    h("h3", { text: title }), sub ? h("p", { class: "stats-sub", text: sub }) : null, ...body);

  /** One series per pipeline, or a single series when the file has one answer per question. */
  function statsSeries() {
    const names = systemNames();
    if (names.length) {
      return names.map((n) => ({ key: n, name: prettySystem(n), rows: evalData.rows.filter((r) => r.system === n) }));
    }
    return [{ key: "", name: "All answers", rows: evalData.rows }];
  }

  function renderStats() {
    if (!evalData) return;
    const series = statsSeries();
    evalEl.stats.replaceChildren(...[verdictPanel(series), certaintyPanel(series), runsPanel(series), judgesPanel()]
      .filter(Boolean));
  }

  /** Stacked bar per pipeline: its answers split by verdict, on one shared scale. */
  function verdictPanel(series) {
    const max = Math.max(1, ...series.map((s) => s.rows.length));
    const rows = series.map((s) => {
      const total = s.rows.length;
      const counts = Object.fromEntries(VERDICT_ORDER.map((v) => [v, s.rows.filter((r) => r.verdict === v).length]));
      const graded = s.rows.filter((r) => r.p_truthful != null).length;
      const pending = s.rows.filter((r) => r.verdict === "pending").length;
      const summary = `${s.name}: ${VERDICT_ORDER.map((v) => `${counts[v]} ${VERDICT_NAME[v].toLowerCase()}`).join(", ")}, of ${total} answers`;
      const seg = (cls, n, tip, value, label) => h("span", {
        class: `vbar-seg ${cls}`, style: `flex-grow:${n}`, tabindex: "0", role: "img",
        "aria-label": `${tip}: ${value}`, "data-tip": tip, "data-value": value,
      }, label ? h("b", { text: String(n) }) : null);
      return h("div", { class: "vbar-row" },
        h("span", { class: "vbar-name", text: s.name }),
        h("div", { class: "vbar-track" },
          h("div", { class: "vbar", role: "group", "aria-label": summary, style: `width:${(total / max) * 100}%` },
            ...VERDICT_ORDER.filter((v) => counts[v]).map((v) => seg(`v-${v}`, counts[v], `${VERDICT_NAME[v]} · ${s.name}`,
              `${counts[v]} of ${total} (${pct(counts[v] / total)})`, counts[v] / max >= 0.06)),
            pending ? seg("v-pending", pending, `Still grading · ${s.name}`, plural(pending, "answer"), false) : null)),
        h("span", { class: "vbar-figure", text: graded ? `${pct(counts.pass / graded)} pass` : "–" }));
    });
    const legend = h("div", { class: "chart-legend", "aria-hidden": "true" },
      ...VERDICT_ORDER.map((v) => h("span", {}, h("i", { class: `swatch v-${v}` }), VERDICT_NAME[v])));
    const same = series.every((s) => s.rows.length === series[0].rows.length);
    const sub = series.length > 1
      ? `Each bar is one pipeline's ${same ? series[0].rows.length : ""} answers, split by Jev's verdict. Pass rate = pass ÷ graded answers.`.replace("  ", " ")
      : "The answers, split by Jev's verdict. Pass rate = pass ÷ graded answers.";
    return statsPanel(series.length > 1 ? "Verdicts per pipeline" : "Verdicts", sub, legend, h("div", { class: "vbars" }, ...rows));
  }

  /** Histogram of Jev's probability that each answer is truthful, one small chart per pipeline. */
  function certaintyPanel(series) {
    const BINS = 10;
    const hists = series.map((s) => {
      const bins = Array(BINS).fill(0);
      for (const r of s.rows) if (r.p_truthful != null) bins[Math.min(BINS - 1, Math.floor(r.p_truthful * BINS + 1e-9))]++;
      return bins;
    });
    const top = Math.max(1, ...hists.flat());
    const charts = series.map((s, i) => {
      const bins = hists[i];
      const graded = bins.reduce((a, b) => a + b, 0);
      const sure = bins[BINS - 1];
      return h("figure", { class: "hist" },
        h("figcaption", { class: "hist-name", text: s.name }),
        h("div", {
          class: "hist-plot", role: "img",
          "aria-label": `${s.name}: ${bins.map((n, b) => `${n} between ${(b / BINS).toFixed(1)} and ${((b + 1) / BINS).toFixed(1)}`).join(", ")}`,
        }, ...bins.map((n, b) => h("span", {
          class: `hist-col${b === BINS - 1 ? " is-sure" : ""}`,
          "data-tip": `${s.name} · truthful ${(b / BINS).toFixed(1)}–${((b + 1) / BINS).toFixed(1)}`,
          "data-value": plural(n, "answer"),
          style: `--h:${n ? Math.max(2, (n / top) * 100) : 0}%`,
        }, b === BINS - 1 && n ? h("b", { text: String(n) }) : null, h("i")))),
        h("div", { class: "hist-axis", "aria-hidden": "true" }, h("span", { text: "0" }), h("span", { text: "0.5" }), h("span", { text: "1" })),
        h("p", { class: "hist-note", text: graded ? `${sure} of ${graded} at 0.9 or above (sure)` : "Not graded yet" }));
    });
    return statsPanel("How sure Jev is that each answer is truthful",
      "Answers by Jev's probability that the answer agrees with the golden answer. Blue: at or above the 0.9 sure threshold.",
      h("div", { class: "hists" }, ...charts));
  }

  /** Pass rate of each pipeline in every run of the same files: how much the numbers move. */
  function runsPanel(series) {
    const runs = evalRuns.filter((r) => r.fingerprint === evalData.fingerprint);
    const title = "Across runs of the same files";
    if (!runs.length) {
      return statsPanel(title, evalRunning ? "Shown when this run finishes." : "No finished run of these files yet.");
    }
    const rateOf = (run, key) => {
      const s = key ? run.summary.by_system?.[key] : run.summary;
      return s && s.graded ? (s.pass / s.graded) * 100 : null;
    };
    const values = series.flatMap((s) => runs.map((run) => rateOf(run, s.key))).filter((v) => v != null);
    if (!values.length) return statsPanel(title, "None of these runs graded any answers.");
    let lo = Math.max(0, Math.floor((Math.min(...values) - 3) / 5) * 5);
    let hi = Math.min(100, Math.ceil((Math.max(...values) + 3) / 5) * 5);
    while (hi - lo < 20) { if (lo > 0) lo -= 5; if (hi - lo < 20 && hi < 100) hi += 5; }
    const step = hi - lo <= 30 ? 5 : 10;
    const ticks = [];
    for (let v = lo; v <= hi; v += step) ticks.push(v);
    const at = (v) => `${((v - lo) / (hi - lo)) * 100}%`;
    const latest = runs[runs.length - 1].id;
    let spread = 0;
    const rows = series.map((s) => {
      const points = runs.map((run, i) => ({ run, n: i + 1, v: rateOf(run, s.key) })).filter((p) => p.v != null);
      if (!points.length) return null;
      const vs = points.map((p) => p.v);
      const min = Math.min(...vs), max = Math.max(...vs);
      spread = Math.max(spread, Math.round(max) - Math.round(min));
      const groups = new Map();  // runs with the same rounded pass rate share one dot
      for (const p of points) {
        const key = Math.round(p.v);
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(p);
      }
      const figure = Math.round(min) === Math.round(max) ? `${Math.round(min)}%` : `${Math.round(min)}–${Math.round(max)}%`;
      return h("div", { class: "dot-row" },
        h("span", { class: "vbar-name", text: s.name }),
        h("div", { class: "dot-track", role: "group", "aria-label": `${s.name}: pass rate ${figure} over ${plural(points.length, "run")}` },
          ...ticks.map((v) => h("i", { class: "dot-grid", style: `left:${at(v)}`, "aria-hidden": "true" })),
          points.length > 1 ? h("i", { class: "dot-range", style: `left:${at(min)};width:calc(${at(max)} - ${at(min)})`, "aria-hidden": "true" }) : null,
          ...[...groups.entries()].map(([value, ps]) => h("span", {
            class: `run-dot${ps.some((p) => p.run.id === latest) ? " is-latest" : ""}`, style: `left:${at(value)}`,
            tabindex: "0", role: "img",
            "aria-label": `${s.name}, ${ps.length === 1 ? `run ${ps[0].n}` : `runs ${ps.map((p) => p.n).join(", ")}`}: ${value}% pass`,
            "data-tip": `${s.name} · ${ps.length === 1 ? `run ${ps[0].n}` : `runs ${ps.map((p) => p.n).join(", ")}`}${ps.some((p) => p.run.id === latest) ? " (latest)" : ""}`,
            "data-value": `${value}% pass`,
          }, ps.length > 1 ? h("b", { text: `×${ps.length}` }) : null))),
        h("span", { class: "vbar-figure", text: figure }));
    }).filter(Boolean);
    const axis = h("div", { class: "dot-row dot-axis", "aria-hidden": "true" }, h("span"),
      h("div", { class: "dot-track" }, ...ticks.map((v) => h("span", { style: `left:${at(v)}`, text: `${v}%` }))), h("span"));
    const time = (sec) => new Date(sec * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const shown = runs.slice(-10);
    const table = h("table", { class: "runs-table" },
      h("thead", {}, h("tr", {}, h("th", { class: "num", text: "Run" }), h("th", { text: "Finished" }),
        ...series.map((s) => h("th", { class: "num", text: s.name })), h("th", { class: "num", text: "Jev cost" }))),
      h("tbody", {}, ...shown.slice().reverse().map((run) => h("tr", { class: run.id === latest ? "is-latest" : "" },
        h("td", { class: "num", text: String(runs.indexOf(run) + 1) }),
        h("td", { text: time(run.finished) }),
        ...series.map((s) => { const v = rateOf(run, s.key); return h("td", { class: "num", text: v == null ? "–" : `${Math.round(v)}%` }); }),
        h("td", { class: "num", text: usd(run.summary.cost_usd) })))));
    const sub = runs.length === 1
      ? "One run so far. Click Grade again to see how much the pass rates move between runs."
      : `${runs.length} runs. The pass rates moved by up to ${spread} points: Jev's probabilities vary slightly between calls, so answers near the 0.9 and 0.5 cut-offs can change verdict. Blue: the latest run.`;
    return statsPanel(title, sub, h("div", { class: "dots" }, ...rows, axis),
      h("div", { class: "runs-table-wrap" }, table),
      runs.length > shown.length ? h("p", { class: "stats-sub", text: `Showing the last ${shown.length} of ${runs.length} runs.` }) : null);
  }

  /** Jev next to another judge (e.g. an LLM judge) on the same answers: flags, cost and time. */
  function judgesPanel() {
    const o = evalData?.summary?.other_judge;
    if (!o || !o.compared) return null;
    const model = (o.model || "Other judge").split("/").pop();
    const judges = [
      { name: "Jev", me: true, flagged: o.both_flag + o.only_jev_flags, cost: o.jev_mean_cost_usd, secs: o.jev_mean_seconds },
      { name: model, flagged: o.both_flag + o.only_other_flags, cost: o.mean_cost_usd, secs: o.mean_seconds },
    ];
    const meters = (title, key, fmt) => {
      const top = Math.max(0, ...judges.map((j) => j[key] ?? 0));
      return h("figure", { class: "meters" }, h("figcaption", { text: title }),
        ...judges.map((j) => h("div", { class: "meter-row" },
          h("span", { class: "meter-name", text: j.name }),
          h("span", { class: "meter-track", "aria-hidden": "true" },
            h("i", { class: j.me ? "is-me" : "", style: `width:${top && j[key] != null ? Math.max(0.6, (j[key] / top) * 100) : 0}%` })),
          h("span", { class: "meter-figure", text: j[key] == null ? "–" : fmt(j[key]) }))));
    };
    const ratio = o.mean_cost_usd && o.jev_mean_cost_usd ? Math.round(o.mean_cost_usd / o.jev_mean_cost_usd) : null;
    return statsPanel(`Jev and ${model} judging the same ${o.compared} answers`,
      `Jev checks each answer against the golden answer; ${model} checks it against the retrieved chunks.${ratio ? ` ${model} costs about ${ratio}× as much per answer.` : ""}`,
      h("div", { class: "meter-grid" },
        meters("Flagged for a person to check", "flagged", (n) => `${n} of ${o.compared}`),
        meters("Cost per answer", "cost", usd),
        meters("Time per answer", "secs", (x) => `${x.toFixed(1)} s`)));
  }

  /* One tooltip for every chart mark; marks keep their values in aria-labels and the tables too. */
  function showTip(target) {
    const tip = evalEl.tip;
    tip.replaceChildren(h("b", { text: target.dataset.value || "" }), h("span", { text: target.dataset.tip || "" }));
    tip.hidden = false;
    const box = target.getBoundingClientRect();
    const host = evalEl.results.getBoundingClientRect();
    const half = tip.offsetWidth / 2;
    const x = Math.min(Math.max(box.left + box.width / 2 - host.left, half + 4), host.width - half - 4);
    tip.style.left = `${x}px`;
    tip.style.top = `${box.top - host.top}px`;
  }
  function hideTip() { evalEl.tip.hidden = true; }
  evalEl.stats.addEventListener("pointerover", (e) => {
    const target = e.target.closest?.("[data-tip]");
    if (target) showTip(target); else hideTip();
  });
  evalEl.stats.addEventListener("pointerleave", hideTip);
  evalEl.stats.addEventListener("focusin", (e) => {
    const target = e.target.closest?.("[data-tip]");
    if (target) showTip(target);
  });
  evalEl.stats.addEventListener("focusout", hideTip);

  async function loadRuns() {
    if (!evalData?.fingerprint) return;
    try {
      const res = await api(`/api/evaluate/runs?fingerprint=${encodeURIComponent(evalData.fingerprint)}`);
      evalRuns = res?.runs || [];
    } catch {
      evalRuns = [];
    }
    renderStats();
  }

  function renderEval() {
    evalRenderQueued = false;
    if (!evalData) return;
    const s = evalSummary();
    const final = evalData.summary;
    const stat = (value, label, cls = "") => h("div", { class: `eval-stat ${cls}` }, h("b", { text: value }), h("span", { text: label }));
    const names = systemNames();
    const multi = names.length >= 2;
    let stats;
    if (multi) {
      // Several pipelines answered the same questions: compare them question by question.
      const groups = questionGroups();
      const cats = groups.map((g) => headToHead(g, names));
      const count = (c) => cats.filter((x) => x === c).length;
      const tile = (key, value, label, cls) => h("button", {
        type: "button", class: `eval-stat h2h ${cls}${evalH2H === key ? " is-active" : ""}`,
        "aria-pressed": String(evalH2H === key),
        onclick: () => {
          evalH2H = evalH2H === key ? "any" : key;
          renderEval();
        },
      }, h("b", { text: value }), h("span", { text: label }));
      stats = [
        stat(String(groups.length), `questions, each answered by ${names.length} pipelines`),
        tile("all", String(count("all")), names.length === 2 ? "both pipelines pass" : "every pipeline passes", "pass"),
        ...names.map((n) => tile(`only:${n}`, String(count(`only:${n}`)), `only ${prettySystem(n)} passes`, "review")),
        tile("none", String(count("none")), names.length === 2 ? "neither pipeline passes" : "no pipeline passes", "fail"),
      ];
    } else {
      stats = [
        stat(String(s.pass), "pass: Jev is sure the answer is truthful", "pass"),
        stat(String(s.review), "review: Jev is unsure", "review"),
        stat(String(s.incomplete), "incomplete: no answer, or main facts missing", "incomplete"),
        stat(String(s.fail), "fail: contradicts the golden answer", "fail"),
        stat(s.mean_t == null ? "–" : pct(s.mean_t), "average probability truthful"),
        stat(s.mean_c == null ? "–" : pct(s.mean_c), "average probability complete"),
      ];
    }
    const match = evalData.match;
    if (match && Object.keys(match).length) {
      stats.push(stat(`${match.matched_outputs}/${match.outputs}`, `outputs matched to a golden question (by ${match.matched_on})`));
    }
    if (final?.agreement_with_label != null) stats.push(stat(pct(final.agreement_with_label), `agrees with binary_label (${final.labelled} rows)`));
    if (final) stats.push(stat(money(final.cost_usd || 0), `Jev's cost for ${plural(final.graded, "answer")}`));
    evalEl.summary.replaceChildren(...stats);
    renderSystems();
    renderJudges();

    const bar = (p) => p == null
      ? h("span", { class: "muted", text: "–" })
      : h("span", { class: "eval-bar" }, h("i", { style: `--p:${Math.round(p * 100)}%` }), pct(p));
    const chip = (verdict) => h("span", { class: `verdict-chip ${verdict}`, text: verdict === "pending" ? "grading…" : verdict });
    const answerText = (r) => (r.generated || "No answer for this question").replace(/\*\*|__/g, "");

    if (multi) {
      evalEl.head.replaceChildren(h("tr", {},
        h("th", { class: "num", text: "#" }), h("th", { text: "Question and golden answer" }),
        ...names.map((n) => h("th", { text: prettySystem(n) })), h("th", { text: "Result" })));
      const groups = questionGroups().filter((g) => {
        const cat = headToHead(g, names);
        if (evalH2H !== "any" && cat !== evalH2H) return false;
        return evalFilter === "all" || names.some((n) => g.by[n]?.verdict === evalFilter);
      });
      evalEl.rows.replaceChildren(...groups.map((g, index) => {
        const cat = headToHead(g, names);
        const fresh = names.some((n) => g.by[n] && freshRows.has(g.by[n].row));
        return h("tr", { class: fresh ? "is-new" : "", onclick: (e) => e.currentTarget.classList.toggle("open") },
          h("td", { class: "num", text: String(index + 1) }),
          h("td", { class: "text" }, h("div", { class: "clamp q-text", text: g.question }),
            h("div", { class: "clamp golden-text", text: `Golden: ${g.golden}` })),
          ...names.map((n) => {
            const r = g.by[n];
            if (!r) return h("td", { class: "muted", text: "–" });
            return h("td", { class: "text pipe-cell", title: r.reason || "" },
              h("div", { class: "pipe-head" }, chip(r.verdict),
                r.p_truthful == null ? null : h("span", { class: "pipe-scores", text: `truthful ${pct(r.p_truthful)} · complete ${pct(r.p_complete ?? 0)}` })),
              h("div", { class: "clamp", text: answerText(r) }),
              r.outcome && r.outcome !== "answer" ? h("span", { class: "outcome-tag", text: `pipeline: ${r.outcome.replace(/_/g, " ")}` }) : null,
              r.sources ? h("div", { class: "eval-sources clamp", text: `Sources: ${r.sources}` }) : null,
              judgeLine(r));
          }),
          h("td", {}, h("span", { class: `result-tag ${cat.startsWith("only:") ? "only" : cat}`, text: resultLabel(cat, names) })));
      }));
      if (!groups.length) {
        evalEl.rows.replaceChildren(h("tr", {}, h("td", { colspan: String(names.length + 3), class: "muted", text: "No questions match this filter." })));
      }
    } else {
      evalEl.head.replaceChildren(h("tr", {}, ...["#", "Question", "Golden answer", "Pipeline answer and sources", "Truthful", "Complete", "Verdict"]
        .map((t, i) => h("th", { class: i === 0 || i === 5 ? "num" : "", text: t }))));
      const rows = evalData.rows.filter((r) => evalFilter === "all" || r.verdict === evalFilter);
      evalEl.rows.replaceChildren(...rows.map((r) => h("tr", {
        class: freshRows.has(r.row) ? "is-new" : "",
        title: r.reason || "",
        onclick: (e) => e.currentTarget.classList.toggle("open"),
      },
        h("td", { class: "num", text: String(r.row) }),
        h("td", { class: "text" }, h("div", { class: "clamp", text: r.question }),
          r.outcome ? h("span", { class: "outcome-tag", text: `pipeline: ${r.outcome.replace(/_/g, " ")}` }) : null),
        h("td", { class: "text" }, h("div", { class: "clamp", text: r.golden })),
        h("td", { class: "text" },
          h("div", { class: "clamp", text: answerText(r) }),
          r.sources ? h("div", { class: "eval-sources clamp", text: `Sources: ${r.sources}` }) : null,
          judgeLine(r)),
        h("td", {}, bar(r.p_truthful)),
        h("td", { class: "num", text: r.p_complete == null ? "–" : pct(r.p_complete) }),
        h("td", {}, chip(r.verdict)),
      )));
      if (!rows.length) {
        evalEl.rows.replaceChildren(h("tr", {}, h("td", { colspan: "7", class: "muted", text: "No rows with this verdict." })));
      }
    }
    freshRows.clear();
    renderStats();
    const done = s.graded + s.skipped + evalData.rows.filter((r) => r.verdict === "error").length;
    evalEl.progressBar.style.width = `${s.total ? (done / s.total) * 100 : 0}%`;
    evalEl.progressText.textContent = evalRunning
      ? `Graded ${done} of ${s.total}`
      : `Done: ${s.graded} graded${s.skipped ? `, ${s.skipped} without an answer` : ""}`;
  }

  function queueRender() {
    if (evalRenderQueued) return;
    evalRenderQueued = true;
    requestAnimationFrame(renderEval);
  }

  function updateSlots() {
    const name = (file, fallback) => (file ? `${file.name} · ${Math.max(1, Math.round(file.size / 1024))} KB` : fallback);
    evalEl.goldenName.textContent = name(evalFiles.golden, "Columns question and answer · .xlsx or .csv");
    evalEl.outputsName.textContent = name(evalFiles.outputs, "The RAG pipeline's report with its answers (question, answer, sources) · grading starts when dropped");
    evalEl.judgeName.textContent = name(evalFiles.judge, "e.g. an LLM judge run (.jsonl) · shown next to Jev's grades");
    evalEl.judgeDrop.classList.toggle("is-loaded", !!evalFiles.judge);
    evalEl.goldenDrop.classList.toggle("is-loaded", !!evalFiles.golden);
    evalEl.outputsDrop.classList.toggle("is-loaded", !!evalFiles.outputs);
    evalEl.run.disabled = evalRunning || !(evalFiles.golden && evalFiles.outputs);
    evalEl.run.textContent = evalData && !evalFiles.single ? "Grade again" : "Grade with Jev";
  }

  async function runGrading(form, label) {
    if (evalRunning) return;
    showError(evalEl.error, "");
    evalRunning = true;
    updateSlots();
    evalEl.progress.hidden = false;
    evalEl.progressBar.style.width = "0%";
    evalEl.progressText.textContent = `Reading ${label}…`;
    form.append("stream", "true");
    try {
      let response;
      try {
        response = await fetch("/api/evaluate", { method: "POST", body: form });
      } catch {
        throw new Error("Can’t reach the jevkit server. Is it still running?");
      }
      if (!response.ok) {
        const data = await response.json().catch(() => null);
        throw new Error(data?.error?.message || `The server answered ${response.status}.`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      const handle = (message) => {
        if (message.type === "start") {
          evalH2H = "any";
          evalData = { id: message.id, filename: message.filename, fingerprint: message.fingerprint,
            match: message.match, summary: null,
            rows: message.rows.map((r) => ({ ...r, verdict: "pending", p_truthful: null, p_complete: null })) };
          evalEl.results.hidden = false;
          const m = message.match || {};
          if (m.outputs && m.matched_outputs === 0) {
            const examples = m.golden_example && m.output_example
              ? ` The golden dataset asks e.g. “${m.golden_example}”; the outputs ask e.g. “${m.output_example}”.` : "";
            showError(evalEl.error, `None of the ${m.outputs} pipeline outputs match a question in the golden dataset (${evalFiles.golden?.name || "slot 1"}), so nothing can be graded. Are both files for the same question set?${examples}`);
          } else if (m.outputs && m.matched_outputs < m.outputs / 2) {
            const example = m.output_example ? ` An unmatched one: “${m.output_example}”.` : "";
            showError(evalEl.error, `Only ${m.matched_outputs} of ${m.outputs} pipeline outputs match a golden question; the rest are left out.${example}`);
          }
          queueRender();
        } else if (message.type === "row") {
          const index = message.row - 1;
          evalData.rows[index] = { ...evalData.rows[index], ...message };
          freshRows.add(message.row);
          queueRender();
        } else if (message.type === "done") {
          evalData.summary = message.summary;
          loadRuns();
          const base = (evalData.filename || "answers").replace(/\.[^.]+$/, "");
          evalEl.xlsx.href = `/api/evaluate/${encodeURIComponent(message.id)}/download?format=xlsx`;
          evalEl.csv.href = `/api/evaluate/${encodeURIComponent(message.id)}/download?format=csv`;
          evalEl.xlsx.setAttribute("download", `${base}_graded.xlsx`);
          evalEl.csv.setAttribute("download", `${base}_graded.csv`);
          const s = message.summary;
          announce(`Jev graded ${plural(s.graded, "answer")}: ${s.pass} pass, ${s.review} to review, ${s.fail} fail.`);
        } else if (message.type === "error") {
          throw new Error(message.message);
        }
      };
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (line) handle(JSON.parse(line));
        }
      }
      if (buffer.trim()) handle(JSON.parse(buffer));
    } catch (error) {
      showError(evalEl.error, error.message);
    } finally {
      evalRunning = false;
      updateSlots();
      renderEval();
      loadStatus();  // grading spent credit: show what is left
    }
  }

  function gradePair() {
    if (!evalFiles.golden || !evalFiles.outputs) return;
    evalFiles.single = null;
    const form = new FormData();
    form.append("golden", evalFiles.golden, evalFiles.golden.name);
    form.append("outputs", evalFiles.outputs, evalFiles.outputs.name);
    if (evalFiles.judge) form.append("judge", evalFiles.judge, evalFiles.judge.name);
    runGrading(form, evalFiles.outputs.name);
  }

  function acceptSheet(file) {
    if (!/\.(xlsx|csv)$/i.test(file.name)) {
      showError(evalEl.error, "Choose an .xlsx or .csv file.");
      return false;
    }
    return true;
  }

  function wireSlot(drop, choose, input, onFile, pattern = null) {
    const accept = (file) => {
      if (!pattern) return acceptSheet(file);
      if (pattern.test(file.name)) return true;
      showError(evalEl.error, "Choose a .jsonl or .json file.");
      return false;
    };
    choose.addEventListener("click", (e) => { e.stopPropagation(); input.click(); });
    drop.addEventListener("click", () => input.click());
    drop.addEventListener("keydown", (e) => {
      if (e.target !== drop) return;
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
    });
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      input.value = "";
      if (file && accept(file)) onFile(file);
    });
    for (const type of ["dragenter", "dragover"]) {
      drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("is-over"); });
    }
    for (const type of ["dragleave", "drop"]) {
      drop.addEventListener(type, () => drop.classList.remove("is-over"));
    }
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      const file = e.dataTransfer?.files?.[0];
      if (file && accept(file)) onFile(file);
    });
  }

  wireSlot(evalEl.goldenDrop, evalEl.goldenChoose, evalEl.goldenInput, (file) => {
    evalFiles.golden = file;
    showError(evalEl.error, "");
    updateSlots();
    if (evalFiles.outputs) gradePair();
  });
  wireSlot(evalEl.outputsDrop, evalEl.outputsChoose, evalEl.outputsInput, (file) => {
    evalFiles.outputs = file;
    showError(evalEl.error, "");
    updateSlots();
    if (evalFiles.golden) gradePair();
    else showError(evalEl.error, "Load the golden dataset too; grading starts as soon as both are in.");
  });
  wireSlot(evalEl.judgeDrop, evalEl.judgeChoose, evalEl.judgeInput, (file) => {
    evalFiles.judge = file;
    showError(evalEl.error, "");
    updateSlots();
    if (evalFiles.golden && evalFiles.outputs) gradePair();
  }, /\.(jsonl|json)$/i);
  evalEl.run.addEventListener("click", gradePair);
  evalEl.choose.addEventListener("click", () => evalEl.input.click());
  evalEl.input.addEventListener("change", () => {
    const file = evalEl.input.files?.[0];
    evalEl.input.value = "";
    if (!file || !acceptSheet(file)) return;
    evalFiles.single = file;
    const form = new FormData();
    form.append("file", file, file.name);
    runGrading(form, file.name);
  });
  setupSegmented(evalEl.filter, (button) => { evalFilter = button.dataset.filter; renderEval(); });
  updateSlots();

  /* ---------------- start ---------------- */

  if (storage.get("jevkit.mode") === "evaluate") selectMode(1, false);
  el.pathInput.value = storage.get("jevkit.lastPath") || "";
  setKind("yesno");
  loadStatus();
  // Keep the credit badge current: the key file is re-read on every request, so a new key
  // or credit spent elsewhere shows up within a minute, and as soon as the tab is visible again.
  globalThis.setInterval?.(() => { if (document.visibilityState !== "hidden") loadStatus(); }, 60000);
  document.addEventListener?.("visibilitychange", () => {
    if (document.visibilityState !== "hidden") loadStatus();
  });
  // Reopen the material loaded last, unless the user has started loading other material meanwhile.
  const startToken = loadToken;
  api("/api/collections").then((list) => {
    if (list?.length) {
      const latest = list[list.length - 1];
      return api(`/api/collections/${encodeURIComponent(latest.id)}`).then((summary) => {
        if (loadToken === startToken && !state.loading && !state.collection) openCollection(summary);
      });
    }
    return null;
  }).catch(() => {});
})();
