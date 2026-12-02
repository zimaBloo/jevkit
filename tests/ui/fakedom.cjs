"use strict";
// A small fake DOM, enough to run jevkit's app.js in node and drive its flows.
const fs = require("fs");
const vm = require("vm");

class FNode {
  constructor() { this.parentNode = null; this.childNodes = []; }
  get ownerDocument() { return FDOC; }
  remove() { if (this.parentNode) { const p = this.parentNode; p.childNodes.splice(p.childNodes.indexOf(this), 1); this.parentNode = null; } }
  replaceWith(...nodes) {
    const p = this.parentNode; if (!p) return;
    const i = p.childNodes.indexOf(this);
    const ns = nodes.map(toNode);
    ns.forEach((n) => n.remove());
    p.childNodes.splice(i, 1, ...ns); ns.forEach((n) => { n.parentNode = p; }); this.parentNode = null;
  }
}
class FText extends FNode {
  constructor(t) { super(); this.nodeType = 3; this.data = String(t); }
  get textContent() { return this.data; } set textContent(v) { this.data = String(v); }
  cloneNode() { return new FText(this.data); }
}
const toNode = (c) => (c instanceof FNode ? c : new FText(String(c)));

let FDOC = null;
const VOID = new Set(["meta", "link", "input", "br", "img", "hr", "source"]);

class FStyle {
  constructor() { this.props = new Map(); }
  setProperty(k, v) { this.props.set(k, String(v)); }
  getPropertyValue(k) { return this.props.get(k) || ""; }
  removeProperty(k) { this.props.delete(k); }
  get cssText() { return [...this.props].map(([k, v]) => `${k}: ${v};`).join(" "); }
  set cssText(t) { this.props = new Map(); for (const decl of String(t).split(";")) { const i = decl.indexOf(":"); if (i > 0) this.props.set(decl.slice(0, i).trim(), decl.slice(i + 1).trim()); } }
  set height(v) { this.props.set("height", v); } get height() { return this.props.get("height") || ""; }
}

class FElement extends FNode {
  constructor(tag) {
    super(); this.nodeType = 1; this.localName = tag.toLowerCase(); this.tagName = tag.toUpperCase();
    this.attrs = new Map(); this.listeners = {}; this.style = new FStyle();
    if (this.localName === "template") this.content = new FElement("#fragment");
    this._value = null; this._checked = null; this.open = false; this.files = [];
    this.naturalWidth = 0; this.naturalHeight = 0; this.complete = false; this._clientWidth = 0;
  }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { const c = this.children; return c[c.length - 1] || null; }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  setAttribute(k, v) { if (k === "style") this.style.cssText = v; else this.attrs.set(k, String(v)); }
  removeAttribute(k) { this.attrs.delete(k); }
  hasAttribute(k) { return this.attrs.has(k); }
  get id() { return this.getAttribute("id") || ""; }
  get className() { return this.getAttribute("class") || ""; } set className(v) { this.setAttribute("class", v); }
  get classList() {
    const self = this;
    const list = () => self.className.split(/\s+/).filter(Boolean);
    return {
      add: (...c) => { self.className = [...new Set([...list(), ...c])].join(" "); },
      remove: (...c) => { self.className = list().filter((x) => !c.includes(x)).join(" "); },
      contains: (c) => list().includes(c),
      toggle: (c, force) => { const on = force === undefined ? !list().includes(c) : !!force; if (on) self.classList.add(c); else self.classList.remove(c); return on; },
    };
  }
  get dataset() {
    const self = this;
    const attr = (k) => `data-${String(k).replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`)}`;
    return new Proxy({}, {
      get: (_, k) => (typeof k === "string" ? (self.getAttribute(attr(k)) ?? undefined) : undefined),
      set: (_, k, v) => { self.setAttribute(attr(k), v); return true; },
      deleteProperty: (_, k) => { self.removeAttribute(attr(k)); return true; },
    });
  }
  get hidden() { return this.hasAttribute("hidden"); } set hidden(v) { if (v) this.setAttribute("hidden", ""); else this.removeAttribute("hidden"); }
  get disabled() { return this.hasAttribute("disabled"); } set disabled(v) { if (v) this.setAttribute("disabled", ""); else this.removeAttribute("disabled"); }
  get tabIndex() { return Number(this.getAttribute("tabindex") ?? 0); } set tabIndex(v) { this.setAttribute("tabindex", v); }
  get title() { return this.getAttribute("title") || ""; } set title(v) { this.setAttribute("title", v); }
  get placeholder() { return this.getAttribute("placeholder") || ""; } set placeholder(v) { this.setAttribute("placeholder", v); }
  get accept() { return this.getAttribute("accept") || ""; }
  get src() { return this.getAttribute("src") || ""; }
  get value() {
    if (this._value !== null) return this._value;
    if (this.localName === "select") { const o = this.querySelector("option"); return o ? o.getAttribute("value") : ""; }
    if (this.localName === "textarea") return this.textContent;
    return this.getAttribute("value") || "";
  }
  set value(v) { this._value = String(v); }
  get checked() { return this._checked !== null ? this._checked : this.hasAttribute("checked"); } set checked(v) { this._checked = !!v; }
  get scrollHeight() { return 40; }
  get clientWidth() { return this._clientWidth; }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(v) { this.childNodes.forEach((n) => { n.parentNode = null; }); this.childNodes = []; if (v !== "" && v != null) this.append(String(v)); }
  get innerText() { return this.textContent; }
  append(...nodes) { for (const n of nodes.map(toNode)) { n.remove(); n.parentNode = this; this.childNodes.push(n); } }
  prepend(...nodes) { const ns = nodes.map(toNode); ns.forEach((n) => n.remove()); ns.forEach((n) => { n.parentNode = this; }); this.childNodes.unshift(...ns); }
  replaceChildren(...nodes) { this.childNodes.forEach((n) => { n.parentNode = null; }); this.childNodes = []; this.append(...nodes); }
  contains(n) { for (let x = n; x; x = x.parentNode) if (x === this) return true; return false; }
  cloneNode(deep) {
    const c = new FElement(this.localName); for (const [k, v] of this.attrs) c.attrs.set(k, v);
    c.style.cssText = this.style.cssText;
    if (deep) for (const ch of this.childNodes) c.append(ch.cloneNode(true));
    return c;
  }
  *descendants() { for (const c of this.children) { yield c; yield* c.descendants(); } }
  matches(sel) { return parseList(sel).some((chain) => matchChain(this, chain)); }
  closest(sel) { for (let x = this; x && x.nodeType === 1; x = x.parentNode) if (x.matches && x.matches(sel)) return x; return null; }
  querySelectorAll(sel) { const list = parseList(sel); return [...this.descendants()].filter((e) => list.some((chain) => matchChain(e, chain))); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  addEventListener(type, fn, opts) { (this.listeners[type] ||= []).push({ fn, once: !!(opts && opts.once) }); }
  removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter((l) => l.fn !== fn); }
  dispatchEvent(evt) {
    evt.target ||= this;
    const path = []; for (let x = this; x; x = x.parentNode) path.push(x);
    if (path[path.length - 1] === FDOC) path.push(WINDOW);
    for (const node of path) {
      if (evt._stopped) break;
      evt.currentTarget = node;
      for (const l of [...(node.listeners[evt.type] || [])]) { l.fn.call(node, evt); if (l.once) node.removeEventListener(evt.type, l.fn); }
      if (evt.bubbles === false) break;
    }
    return !evt.defaultPrevented;
  }
  focus() { FDOC.activeElement = this; }
  click() { if (this.disabled) return; this.dispatchEvent(makeEvent("click")); }
  requestSubmit() { this.dispatchEvent(makeEvent("submit")); }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

function makeEvent(type, extra = {}) {
  return { type, bubbles: true, defaultPrevented: false, _stopped: false, target: null, currentTarget: null,
    preventDefault() { this.defaultPrevented = true; }, stopPropagation() { this._stopped = true; }, ...extra };
}

function parseCompound(s) {
  const m = { tag: null, id: null, classes: [] };
  for (const tok of s.match(/[#.]?[^#.]+/g) || []) {
    if (tok[0] === "#") m.id = tok.slice(1); else if (tok[0] === ".") m.classes.push(tok.slice(1)); else m.tag = tok.toLowerCase();
  }
  return m;
}
const parseList = (sel) => sel.split(",").map((s) => s.trim().split(/\s+/).map(parseCompound));
function matchCompound(e, c) {
  if (!e || e.nodeType !== 1 || !e.getAttribute) return false;
  if (c.tag && e.localName !== c.tag) return false;
  if (c.id && e.id !== c.id) return false;
  return c.classes.every((k) => e.classList.contains(k));
}
function matchChain(e, chain) {
  if (!matchCompound(e, chain[chain.length - 1])) return false;
  let i = chain.length - 2; let x = e.parentNode;
  while (i >= 0 && x) { if (matchCompound(x, chain[i])) i -= 1; x = x.parentNode; }
  return i < 0;
}

function parseHTML(html, root) {
  const stack = [root];
  const top = () => { const t = stack[stack.length - 1]; return t.localName === "template" ? t.content : t; };
  const re = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z][a-zA-Z0-9-]*)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>|([^<]+)/gi;
  let m;
  while ((m = re.exec(html))) {
    if (m[1]) { // close
      const name = m[1].toLowerCase();
      for (let i = stack.length - 1; i > 0; i--) if (stack[i].localName === name) { stack.length = i; break; }
    } else if (m[2]) {
      const e = new FElement(m[2]);
      const ar = /([^\s=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g; let a;
      while ((a = ar.exec(m[3] || ""))) e.setAttribute(a[1], a[2] ?? a[3] ?? a[4] ?? "");
      top().append(e);
      if (!m[4] && !VOID.has(e.localName)) stack.push(e);
    } else if (m[5]) {
      top().append(new FText(m[5].replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")));
    }
  }
}

let WINDOW = null;

function boot(appPath, indexPath, { fetchRouter }) {
  FDOC = new FElement("#document");
  FDOC.activeElement = null;
  FDOC.createElement = (t) => new FElement(t);
  FDOC.createElementNS = (_, t) => new FElement(t);
  FDOC.createTextNode = (t) => new FText(t);
  parseHTML(fs.readFileSync(indexPath, "utf8"), FDOC);
  const xhrs = [];
  const observers = [];
  const store = new Map();
  class FakeXHR {
    constructor() { this.upload = {}; this.status = 0; this.response = null; xhrs.push(this); }
    open(method, url) { this.method = method; this.url = url; }
    send(form) { this.form = form; }
    respond(status, response) { this.status = status; this.response = response; this.onload && this.onload(); }
  }
  class FakeFormData { constructor() { this.entries = []; } append(k, v, name) { this.entries.push([k, v, name]); } }
  class FakeRO {
    constructor(cb) { this.cb = cb; this.targets = new Set(); observers.push(this); }
    observe(t) { this.targets.add(t); } unobserve(t) { this.targets.delete(t); } disconnect() { this.targets.clear(); }
    fire() { this.cb([...this.targets].map((target) => ({ target })), this); }
  }
  WINDOW = { listeners: {}, addEventListener(t, fn) { (this.listeners[t] ||= []).push({ fn }); } };
  const ctx = {
    document: FDOC, window: WINDOW, Node: FNode, console,
    localStorage: { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)) },
    fetch: async (path, init = {}) => {
      const r = await fetchRouter(path, init);
      return { ok: r.status >= 200 && r.status < 300, status: r.status, json: async () => r.body };
    },
    XMLHttpRequest: FakeXHR, FormData: FakeFormData, ResizeObserver: FakeRO,
    requestAnimationFrame: (cb) => setTimeout(cb, 0), setTimeout, clearTimeout,
  };
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(appPath, "utf8"), ctx, { filename: "app.js" });
  return { doc: FDOC, win: WINDOW, xhrs, observers, ctx, makeEvent, FElement };
}

module.exports = { boot, makeEvent };
