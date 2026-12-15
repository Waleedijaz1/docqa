/* DocQA web UI.
 * Plain JavaScript, no build step. Talks to the FastAPI service on the same origin.
 * Security: text from documents and answers is only ever inserted with textContent /
 * text nodes, never as HTML, so a PDF cannot inject markup or scripts into the page.
 */
"use strict";

const $ = (sel) => document.querySelector(sel);

const PALETTE = ["#7c3aed", "#db2777", "#ea580c", "#0d9488", "#2563eb", "#16a34a", "#c026d3", "#d97706", "#e11d48", "#0891b2", "#4f46e5", "#65a30d"];

const EXAMPLES = [
  { icon: "👶", label: "Paternity leave", q: "How many days of paternity leave do I get, and by when must I take it?", c: "#db2777" },
  { icon: "✈️", label: "Working from Dubai", q: "Can I work from Dubai for a month?", c: "#2563eb" },
  { icon: "🩺", label: "OPD insurance limit", q: "What is the OPD limit on medical insurance?", c: "#16a34a" },
  { icon: "💰", label: "Provident fund vesting", q: "When does the company's provident fund contribution vest?", c: "#d97706" },
  { icon: "📅", label: "Notice period", q: "What is the notice period for a G5 employee?", c: "#7c3aed" },
  { icon: "🚀", label: "Promotion rules", q: "Am I eligible for promotion after 14 months if I was rated 4 twice?", c: "#0d9488" },
];

const MODES = [
  { id: "hybrid_rerank", label: "Hybrid + rerank", hint: "Keyword and meaning search combined, then re-scored by a cross-encoder. Most accurate." },
  { id: "hybrid", label: "Hybrid", hint: "Keyword (BM25) and embedding search, fused with reciprocal rank fusion." },
  { id: "dense_rerank", label: "Meaning + rerank", hint: "Embedding search, then re-scored by a cross-encoder." },
  { id: "dense", label: "Meaning", hint: "Embedding (semantic) search only." },
  { id: "bm25", label: "Keyword", hint: "Classic keyword search (BM25) only." },
];

const STORE_KEY = "docqa.chat.v1";
const state = {
  health: null,
  docs: [],
  docById: {},
  messages: [],
  busy: false,
  mode: "hybrid_rerank",
  topK: 5,
  retrievalOnly: false,
  file: null,
  viewer: null,
};

/* ---------------------------------------------------------------- helpers */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "doc") node.style.setProperty("--doc", v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function docColor(docId) {
  return state.docById[docId]?.color || PALETTE[0];
}

function pagesLabel(pages) {
  if (!pages?.length) return "";
  return (pages.length > 1 ? "pages " : "page ") + pages.join(", ");
}

function fmtMs(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

function toast(message, kind = "") {
  const t = el("div", { class: `toast ${kind}`, text: message });
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 5000);
}

async function api(path, options = {}) {
  let r;
  try {
    r = await fetch(path, options);
  } catch {
    throw new Error("Can't reach the DocQA server. Is it running?");
  }
  if (!r.ok) {
    let detail = `Request failed (${r.status})`;
    try {
      const body = await r.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg).join("; ");
    } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return r;
}

/* Find a quote inside a passage, tolerant to whitespace and case. */
function findSpan(passage, quote) {
  const tokens = (quote || "").trim().split(/\s+/).filter(Boolean);
  if (!tokens.length) return null;
  const pattern = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
  const m = new RegExp(pattern, "i").exec(passage);
  return m ? [m.index, m.index + m[0].length] : null;
}

/* Passage as DOM nodes with every quote wrapped in <mark>. */
function highlighted(passage, quotes) {
  const spans = quotes.map((q) => findSpan(passage, q)).filter(Boolean).sort((a, b) => a[0] - b[0]);
  const frag = document.createDocumentFragment();
  let cursor = 0;
  for (const [s, e] of spans) {
    if (s < cursor) continue;
    frag.append(passage.slice(cursor, s), el("mark", { text: passage.slice(s, e) }));
    cursor = e;
  }
  frag.append(passage.slice(cursor));
  return frag;
}

function groupCitations(citations) {
  const groups = new Map();
  for (const c of citations) {
    if (!groups.has(c.chunk_id)) groups.set(c.chunk_id, { ...c, numbers: [], quotes: [], pages: [], verified: true });
    const g = groups.get(c.chunk_id);
    if (!g.numbers.includes(c.number)) g.numbers.push(c.number);
    g.quotes.push(c.quote);
    g.pages = [...new Set([...g.pages, ...c.pages])].sort((a, b) => a - b);
    g.verified = g.verified && c.verified;
  }
  return [...groups.values()];
}

/* ------------------------------------------------------------ rendering */
function renderAnswerText(text, numberToSource) {
  const box = el("div", { class: "answer" });
  const re = /\[(\d+)\]/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    box.append(text.slice(last, m.index));
    const n = Number(m[1]);
    const src = numberToSource.get(n);
    box.append(
      el("button", {
        class: "cite",
        type: "button",
        doc: src ? docColor(src.group.doc_id) : null,
        title: src ? `${src.group.title} · ${pagesLabel(src.group.pages)}` : `Source ${n}`,
        "aria-label": `Show source ${n}`,
        onclick: () => src && focusSource(src.node),
        text: String(n),
      }),
    );
    last = re.lastIndex;
  }
  box.append(text.slice(last));
  return box;
}

function focusSource(node) {
  node.classList.add("open");
  node.querySelector(".source-head").setAttribute("aria-expanded", "true");
  node.scrollIntoView({ behavior: "smooth", block: "nearest" });
  node.classList.remove("flash");
  void node.offsetWidth; // restart the animation
  node.classList.add("flash");
}

function sourceCard(g) {
  const color = docColor(g.doc_id);
  const card = el("div", { class: "source", doc: color });
  const head = el(
    "button",
    { class: "source-head", type: "button", "aria-expanded": "false" },
    el("span", { class: "source-num", text: g.numbers.join(", ") }),
    el(
      "span",
      { class: "source-titles" },
      el("div", { class: "source-title", text: g.title }),
      el("div", { class: "source-sub", text: `${g.section} · ${pagesLabel(g.pages)}` }),
    ),
    g.verified
      ? el("span", { class: "pill ok", title: "The quoted text was found word-for-word in the document", text: "✓ verified" })
      : el("span", { class: "pill warn", title: "The quote could not be found word-for-word", text: "⚠ check" }),
    el("span", { class: "chev", "aria-hidden": "true", text: "▾" }),
  );
  head.addEventListener("click", () => {
    const open = card.classList.toggle("open");
    head.setAttribute("aria-expanded", String(open));
  });
  const body = el(
    "div",
    { class: "source-body" },
    el("div", { class: "passage" }, highlighted(g.passage, g.quotes)),
    el(
      "div",
      { class: "source-actions" },
      el("span", { class: "file", text: `📄 ${g.source}` }),
      g.pages.length
        ? el("button", { class: "btn btn-sm", type: "button", onclick: () => openViewer(g.doc_id, g.pages[0]), text: `View page ${g.pages[0]}` })
        : null,
      el("button", { class: "btn btn-sm", type: "button", onclick: () => copy(g.quotes.join("\n"), "Quote copied"), text: "Copy quote" }),
    ),
  );
  card.append(head, body);
  return card;
}

function passagesList(contexts) {
  const scores = contexts.map((c) => c.score);
  const lo = Math.min(...scores);
  const hi = Math.max(...scores);
  const list = el("div", { class: "passages" });
  contexts.forEach((c) => {
    const rel = hi === lo ? 1 : 0.1 + (0.9 * (c.score - lo)) / (hi - lo);
    const fill = el("span");
    const text = el("div", { class: "ctx-text", title: "Click to expand", text: c.text });
    text.addEventListener("click", () => text.classList.toggle("full"));
    list.append(
      el(
        "div",
        { class: "ctx", doc: docColor(c.doc_id) },
        el(
          "div",
          { class: "ctx-head" },
          el("span", { class: "ctx-rank", text: `#${c.rank}` }),
          el("span", { class: "ctx-title", text: `${c.title} › ${c.section}` }),
          el("button", { class: "link-btn", type: "button", onclick: () => openViewer(c.doc_id, c.pages[0] || 1), text: `p. ${c.pages.join(", ")}` }),
        ),
        el("div", { class: "bar", title: `Relevance compared with the other results (raw score ${c.score.toFixed(3)})` }, fill),
        text,
      ),
    );
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${Math.round(rel * 100)}%`; }));
  });
  return list;
}

function assistantMessage(content) {
  return el("div", { class: "msg bot" }, el("div", { class: "avatar", "aria-hidden": "true", text: "✦" }), content);
}

function renderMessage(msg) {
  if (msg.role === "user") {
    return el("div", { class: "msg user" }, el("div", { class: "bubble-user", text: msg.content }));
  }
  if (msg.error) {
    return assistantMessage(el("div", { class: "card error" }, el("b", { text: "Something went wrong. " }), msg.error));
  }
  if (msg.kind === "retrieval") {
    return assistantMessage(
      el("div", { class: "card" }, el("div", { class: "section-label", text: "Top passages (retrieval only)" }), passagesList(msg.data)),
    );
  }

  const data = msg.data;
  const card = el("div", { class: "card" + (data.abstained ? " abstain" : "") });
  const groups = groupCitations(data.citations);
  const numberToSource = new Map();
  const sourceNodes = groups.map((g) => {
    const node = sourceCard(g);
    g.numbers.forEach((n) => numberToSource.set(n, { group: g, node }));
    return node;
  });

  if (data.abstained) card.append(el("div", { class: "abstain-title", text: "Not in the documents" }));
  card.append(renderAnswerText(data.answer, numberToSource));
  if (sourceNodes.length) {
    card.append(el("div", { class: "section-label", text: `Sources (${sourceNodes.length})` }), el("div", { class: "sources" }, sourceNodes));
  }

  const passagesBox = el("div", { hidden: true }, el("div", { class: "section-label", text: "All retrieved passages" }), passagesList(data.contexts));
  const toggle = el("button", {
    class: "link-btn",
    type: "button",
    text: "Show passages",
    onclick: () => {
      passagesBox.hidden = !passagesBox.hidden;
      toggle.textContent = passagesBox.hidden ? "Show passages" : "Hide passages";
    },
  });
  const lat = data.latency_ms || {};
  card.append(
    el(
      "div",
      { class: "meta" },
      el("span", { class: "chip", text: data.model.startsWith("extractive") ? "📝 quoted from documents" : `✨ ${data.model}` }),
      lat.retrieval != null ? el("span", { class: "chip", text: `🔎 search ${fmtMs(lat.retrieval)}` }) : null,
      lat.generation != null ? el("span", { class: "chip", text: `✍️ answer ${fmtMs(lat.generation)}` }) : null,
      el("span", { class: "spacer" }),
      data.contexts?.length ? toggle : null,
      el("button", { class: "link-btn", type: "button", onclick: () => copy(data.answer, "Answer copied"), text: "Copy" }),
    ),
    passagesBox,
  );
  return assistantMessage(card);
}

function renderAll() {
  const box = $("#messages");
  box.replaceChildren(...state.messages.map(renderMessage));
  $("#hero").hidden = state.messages.length > 0;
  $("#newChat").disabled = state.messages.length === 0;
}

function scrollToBottom() {
  const chat = $("#chat");
  chat.scrollTop = chat.scrollHeight;
}

function save() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(state.messages.slice(-40)));
  } catch { /* storage full or disabled */ }
}

async function copy(text, done) {
  try {
    await navigator.clipboard.writeText(text);
    toast(done, "ok");
  } catch {
    toast("Couldn't copy to the clipboard.", "err");
  }
}

/* --------------------------------------------------------------- asking */
async function ask(question) {
  question = question.trim().slice(0, 1000);
  if (!question || state.busy) return;
  if (question.length < 3) {
    toast("Please type a slightly longer question.", "err");
    return;
  }
  state.busy = true;
  updateComposer();
  state.messages.push({ role: "user", content: question });
  renderAll();

  const thinking = assistantMessage(
    el(
      "div",
      { class: "card" },
      el("div", { class: "thinking" }, el("span", { class: "dots" }, el("i"), el("i"), el("i")), "Searching the policies…"),
      el("div", { class: "skeleton w80" }),
      el("div", { class: "skeleton w60" }),
    ),
  );
  $("#messages").append(thinking);
  scrollToBottom();

  const endpoint = state.retrievalOnly ? "/retrieve" : "/query";
  try {
    const r = await api(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode: state.mode, top_k: state.topK }),
    });
    const data = await r.json();
    state.messages.push({ role: "assistant", kind: state.retrievalOnly ? "retrieval" : "answer", data });
  } catch (e) {
    state.messages.push({ role: "assistant", error: e.message });
  }
  state.busy = false;
  renderAll();
  save();
  updateComposer();
  // Scroll so the start of the new answer is visible.
  const last = $("#messages").lastElementChild;
  last?.scrollIntoView({ behavior: "smooth", block: "start" });
  $("#question").focus();
}

function updateComposer() {
  const q = $("#question");
  $("#send").disabled = state.busy || !q.value.trim() || !state.health;
  q.disabled = state.busy;
}

/* ---------------------------------------------------------- page viewer */
async function openViewer(docId, page) {
  const doc = state.docById[docId];
  state.viewer = { docId, page, total: doc?.pages || page };
  $("#viewer").hidden = false;
  $("#viewerDot").style.setProperty("--doc", docColor(docId));
  $("#viewerTitle").textContent = doc?.title || "Document";
  $("#viewerSub").textContent = doc?.source || "";
  await loadViewerPage();
  $("#viewerClose").focus();
}

async function loadViewerPage() {
  const v = state.viewer;
  const img = $("#viewerImg");
  $("#viewerPage").textContent = `Page ${v.page} of ${v.total}`;
  $("#viewerPrev").disabled = v.page <= 1;
  $("#viewerNext").disabled = v.page >= v.total;
  $("#viewerSpin").hidden = false;
  img.hidden = true;
  try {
    const r = await api(`/documents/${encodeURIComponent(v.docId)}/pages/${v.page}.png`);
    const blob = await r.blob();
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = URL.createObjectURL(blob);
    img.src = img.dataset.url;
    img.alt = `${$("#viewerTitle").textContent}, page ${v.page}`;
    img.hidden = false;
  } catch (e) {
    toast(e.message, "err");
  } finally {
    $("#viewerSpin").hidden = true;
  }
}

function closeViewer() {
  $("#viewer").hidden = true;
  state.viewer = null;
}

/* --------------------------------------------------------------- upload */
function setFile(file) {
  if (file && !/\.pdf$/i.test(file.name)) {
    toast("Please choose a PDF file.", "err");
    file = null;
  }
  state.file = file;
  $("#dropText").textContent = file ? `${file.name} (${(file.size / 1048576).toFixed(1)} MB)` : "";
  if (!file) $("#dropText").replaceChildren("Drop a PDF here or ", el("u", { text: "browse" }));
  $("#uploadBtn").disabled = !(state.file && $("#adminKey").value.trim());
}

async function upload() {
  const btn = $("#uploadBtn");
  btn.disabled = true;
  btn.textContent = "Checking and indexing…";
  const form = new FormData();
  form.append("file", state.file, state.file.name);
  try {
    const r = await api("/ingest", { method: "POST", headers: { "X-API-Key": $("#adminKey").value.trim() }, body: form });
    const data = await r.json();
    toast(`Added ${data.added} (${data.pages} pages) to the library.`, "ok");
    setFile(null);
    $("#fileInput").value = "";
    await loadHealthAndDocs();
  } catch (e) {
    toast(e.message, "err");
  } finally {
    btn.textContent = "Upload and index";
    btn.disabled = !(state.file && $("#adminKey").value.trim());
  }
}

/* ------------------------------------------------------- health & docs */
async function loadHealthAndDocs() {
  try {
    const [health, docs] = await Promise.all([
      api("/health").then((r) => r.json()),
      api("/documents").then((r) => r.json()),
    ]);
    state.health = health;
    state.docs = docs.sort((a, b) => a.source.localeCompare(b.source));
    state.docById = {};
    state.docs.forEach((d, i) => { state.docById[d.doc_id] = { ...d, color: PALETTE[i % PALETTE.length] }; });
  } catch {
    state.health = null;
  }
  renderStatus();
  renderDocs();
  updateComposer();
  if (state.messages.length) renderAll(); // recolour citations once document colours are known
}

function renderStatus() {
  const s = $("#status");
  const h = state.health;
  s.classList.toggle("ok", !!h);
  s.classList.toggle("err", !h);
  $("#statusText").textContent = h ? `Online · ${h.documents} documents · ${h.chunks} passages` : "Server offline, retrying…";
  const badge = $("#genBadge");
  badge.hidden = !h;
  if (h) {
    const claude = h.generation === "claude";
    badge.textContent = claude ? `✨ Claude answers` : "📝 Quote mode (no API key)";
    badge.title = claude
      ? `Answers are written by ${h.llm_model} from the retrieved passages.`
      : "No ANTHROPIC_API_KEY on the server, so answers are quoted word-for-word from the documents.";
  }
  const uploadsOn = !!h?.uploads_enabled;
  $("#uploadForm").hidden = !uploadsOn;
  $("#uploadNote").textContent = uploadsOn
    ? "Admins can add PDFs to the library."
    : "Uploads are turned off on this server (no DOCQA_ADMIN_API_KEY set).";
  $("#heroStats").replaceChildren(
    ...(h
      ? [
          el("span", { class: "stat" }, el("b", { text: String(h.documents) }), " policy documents"),
          el("span", { class: "stat" }, el("b", { text: String(h.chunks) }), " searchable passages"),
          el("span", { class: "stat" }, el("b", { text: "Hybrid" }), " keyword + meaning search"),
        ]
      : []),
  );
}

function renderDocs() {
  $("#docCount").textContent = state.docs.length ? String(state.docs.length) : "";
  $("#docList").replaceChildren(
    ...state.docs.map((d) =>
      el(
        "li",
        {},
        el(
          "button",
          { class: "doc-item", type: "button", title: `Open ${d.source}`, onclick: () => { closeSidebar(); openViewer(d.doc_id, 1); } },
          el("span", { class: "doc-dot", doc: state.docById[d.doc_id].color }),
          el("span", { class: "doc-name", text: d.title }),
          el("span", { class: "doc-pages", text: `${d.pages} p` }),
        ),
      ),
    ),
  );
}

/* ------------------------------------------------------------- settings */
function renderModes() {
  const picker = $("#modePicker");
  picker.replaceChildren(
    ...MODES.map((m) =>
      el("button", {
        type: "button",
        role: "radio",
        "aria-checked": String(m.id === state.mode),
        title: m.hint,
        text: m.label,
        onclick: () => { state.mode = m.id; renderModes(); },
      }),
    ),
  );
  $("#modeHint").textContent = MODES.find((m) => m.id === state.mode).hint;
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("#themeToggle").textContent = theme === "dark" ? "☀️" : "🌙";
  try { localStorage.setItem("docqa.theme", theme); } catch { /* ignore */ }
}

function openSidebar() { $("#sidebar").classList.add("open"); $("#scrim").hidden = false; }
function closeSidebar() { $("#sidebar").classList.remove("open"); $("#scrim").hidden = true; }

/* ----------------------------------------------------------------- init */
function init() {
  let theme = null;
  try { theme = localStorage.getItem("docqa.theme"); } catch { /* ignore */ }
  setTheme(theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("#themeToggle").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  $("#examples").replaceChildren(
    ...EXAMPLES.map((ex) => {
      const b = el(
        "button",
        { class: "example", type: "button", onclick: () => ask(ex.q) },
        el("span", { class: "example-icon", "aria-hidden": "true", text: ex.icon }),
        el("span", {}, el("div", { class: "example-label", text: ex.label }), el("div", { class: "example-q", text: ex.q })),
      );
      b.style.setProperty("--c", ex.c);
      return b;
    }),
  );

  // Composer
  const q = $("#question");
  const grow = () => { q.style.height = "auto"; q.style.height = `${Math.min(q.scrollHeight, 180)}px`; };
  q.addEventListener("input", () => { grow(); updateComposer(); });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("#composer").requestSubmit();
    }
  });
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = q.value;
    q.value = "";
    grow();
    ask(text);
  });

  $("#newChat").addEventListener("click", () => {
    state.messages = [];
    save();
    renderAll();
    closeSidebar();
    q.focus();
  });

  // Settings
  renderModes();
  $("#topK").addEventListener("input", (e) => { state.topK = Number(e.target.value); $("#topKOut").textContent = e.target.value; });
  $("#retrievalOnly").addEventListener("change", (e) => { state.retrievalOnly = e.target.checked; });

  // Upload
  const drop = $("#drop");
  $("#fileInput").addEventListener("change", (e) => setFile(e.target.files[0] || null));
  $("#adminKey").addEventListener("input", () => setFile(state.file));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); setFile(e.dataTransfer.files[0] || null); });
  $("#uploadBtn").addEventListener("click", upload);

  // Viewer
  $("#viewerClose").addEventListener("click", closeViewer);
  $("#viewer").addEventListener("click", (e) => { if (e.target.id === "viewer") closeViewer(); });
  $("#viewerPrev").addEventListener("click", () => { state.viewer.page -= 1; loadViewerPage(); });
  $("#viewerNext").addEventListener("click", () => { state.viewer.page += 1; loadViewerPage(); });
  document.addEventListener("keydown", (e) => {
    if (!state.viewer) return;
    if (e.key === "Escape") closeViewer();
    if (e.key === "ArrowLeft" && state.viewer.page > 1) { state.viewer.page -= 1; loadViewerPage(); }
    if (e.key === "ArrowRight" && state.viewer.page < state.viewer.total) { state.viewer.page += 1; loadViewerPage(); }
  });

  // Mobile sidebar
  $("#openSidebar").addEventListener("click", openSidebar);
  $("#closeSidebar").addEventListener("click", closeSidebar);
  $("#scrim").addEventListener("click", closeSidebar);

  // Restore the previous conversation from this browser.
  try { state.messages = JSON.parse(localStorage.getItem(STORE_KEY) || "[]"); } catch { state.messages = []; }
  renderAll();
  if (state.messages.length) scrollToBottom();

  loadHealthAndDocs();
  setInterval(() => { if (!state.health) loadHealthAndDocs(); }, 8000);
  q.focus();
}

document.addEventListener("DOMContentLoaded", init);
