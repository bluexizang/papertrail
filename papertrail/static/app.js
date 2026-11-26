"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = { papers: [], folders: [], knowledgeBases: [], knowledgeBaseId: localStorage.getItem("papertrail-knowledge-base") || "default", sessions: [], thinkingDisplay: localStorage.getItem("papertrail-thinking-display-v2") || "summary", folder_id: "", jobs: [], health: {}, selected: new Set(), view: "workspace", thread: null, activeResearch: null, activeResearchJob: null, activeDiscover: null, activeEvaluation: null, streams: new Map(), logs: new Map(), historyKind: "all" };
const labels = { workspace: "研究工作台", library: "我的论文库", discover: "发现文献", evaluation: "检索评测", history: "任务记录", settings: "设置与诊断" };
const statuses = { queued: "排队中", running: "进行中", completed: "已完成", failed: "未完成", interrupted: "已中断", cancelled: "已取消", cited: "引用已匹配", partial: "部分结论已过滤", insufficient_evidence: "证据不足" };
const nodeNames = { researcher: "研究对话", folder: "同步文件夹知识库", ingest: "解析与建立索引", download: "下载公开 PDF", discover: "检索在线文献", evaluate: "运行检索评测" };
const kindNames = { research: "研究", folder: "文件夹同步", collection: "引用库导入", ingest: "论文入库", import: "在线导入", discover: "文献检索", embed: "补建向量", evaluate: "检索评测" };

function el(tag, className, text) { const element = document.createElement(tag); if (className) element.className = className; if (text !== undefined) element.textContent = text; return element; }
function icon(name) { const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); const use = document.createElementNS("http://www.w3.org/2000/svg", "use"); use.setAttribute("href", "#i-" + name); svg.setAttribute("aria-hidden", "true"); svg.append(use); return svg; }
function button(text, handler, className = "button secondary") { const item = el("button", className, text); item.type = "button"; item.addEventListener("click", handler); return item; }
function badge(status) { return el("span", "status-label " + status, statuses[status] || status); }
function empty(title, text) { const item = el("div", "empty-state"); item.append(icon("book"), el("h2", "", title), el("p", "", text)); return item; }
function externalLink(url, text, className = "") { const item = el("a", className, text); if (/^https:\/\/(arxiv\.org|doi\.org)\//.test(url)) { item.href = url; item.target = "_blank"; item.rel = "noopener noreferrer"; } return item; }
let toastTimer;
function toast(message) { const box = $("#toast"); box.textContent = message; box.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { box.hidden = true; }, 5500); }
async function api(path, body, method) { const options = { headers: { "X-PaperTrail-Client": "1" } }; if (method) options.method = method; if (body !== undefined) { if (!options.method) options.method = "POST"; if (body instanceof FormData) options.body = body; else { options.body = JSON.stringify(body); options.headers["Content-Type"] = "application/json"; } } const response = await fetch("/api" + path, options); const data = await response.json(); if (!response.ok) throw new Error(data.error || "操作未完成，请稍后重试。"); return data; }
function guarded(handler) { return async (...args) => { try { await handler(...args); } catch (error) { toast(error.message); } }; }
function showView(view, updateHash = true) { if (!labels[view]) view = "workspace"; state.view = view; $$(".view").forEach(item => { item.hidden = item.id !== "view-" + view; }); $$("[data-view]").forEach(item => { const active = item.dataset.view === view; item.classList.toggle("active", active); item.setAttribute("aria-current", active ? "page" : "false"); }); $("#view-name").textContent = labels[view]; if (updateHash && location.hash !== "#" + view) history.replaceState(null, "", "#" + view); if (view === "history") renderHistory(); }

function renderHealth() { const health = state.health; const chunkCount = state.papers.reduce((sum, paper) => sum + paper.chunk_count, 0); $("#connection-label").textContent = health.chat_configured && health.embedding_configured ? "云端服务已配置" : "需要配置云端服务"; $("#footer-status").textContent = "本地服务已连接"; $("#nav-paper-count").textContent = state.papers.length; $("#corpus-summary").textContent = `${state.papers.length} 份资料 · ${chunkCount} 个原文片段`; $("#semantic-upload").checked = Boolean(health.embedding_configured); renderSettings(); }
function scopeSummary() { const knowledgeBase = state.knowledgeBases.find(item => item.id === state.knowledgeBaseId); const folder = state.folders.find(item => item.id === state.folder_id); return `${knowledgeBase?.name || "默认知识库"} · ${folder?.name || "全部 RAG 库"} · ${state.selected.size ? `已选 ${state.selected.size} 篇` : "全部论文"}`; }
function renderScope() { const filter = $("#scope-filter").value.toLowerCase(); const container = $("#scope-papers"); const papers = state.papers.filter(paper => paper.title.toLowerCase().includes(filter) && inCurrentFolder(paper)); container.replaceChildren(); for (const paper of papers) { const label = el("label", "paper-choice" + (state.selected.has(paper.paper_id) ? " selected" : "")); const input = el("input"); input.type = "checkbox"; input.checked = state.selected.has(paper.paper_id); input.addEventListener("change", () => { if (input.checked && state.selected.size >= 500) { input.checked = false; toast("一个研究任务最多选择 500 篇论文。"); return; } if (input.checked) state.selected.add(paper.paper_id); else state.selected.delete(paper.paper_id); renderScope(); }); const content = el("span", "", paper.title); content.append(el("small", "", sourceDescription(paper))); label.append(input, content); container.append(label); } if (!papers.length) container.append(el("p", "helper", "暂无匹配论文，可以先导入 PDF。")); $("#selection-count").textContent = state.selected.size ? `已选 ${state.selected.size} 篇` : "全部资料"; const description = scopeSummary(); const emptyScope = $("#empty-scope-toggle"); emptyScope.title = description; emptyScope.setAttribute("aria-label", `选择资料范围。${description}`); const contextSummary = $(".context-summary", $("#conversation-history")); if (contextSummary) { contextSummary.textContent = description; const toggle = $(".context-toggle", $("#conversation-history")); toggle.title = description; toggle.setAttribute("aria-label", `切换资料范围。${description}`); } }
function renderLibrary() { const filter = $("#library-filter").value.toLowerCase(); const list = $("#library-list"); const scoped = state.papers.filter(inCurrentFolder); list.replaceChildren(); for (const paper of scoped.filter(item => item.title.toLowerCase().includes(filter))) { const row = el("article", "library-row"); const symbol = el("div", "file-symbol"); symbol.append(icon("file")); const info = el("div", "library-info"); info.append(el("h2", "", paper.title), el("p", "", sourceDescription(paper))); const actions = el("div", "row-actions"); const pdf = el("a", "button secondary", paper.page_count ? "打开 PDF" : "打开原文"); pdf.href = `/api/papers/${paper.paper_id}/source`; pdf.target = "_blank"; pdf.rel = "noopener"; actions.append(pdf, button("以此研究", () => { state.selected = new Set([paper.paper_id]); renderScope(); newResearch(false); showView("workspace"); $("#question").focus(); })); row.append(symbol, info, actions); list.append(row); } if (!list.children.length) list.append(empty("当前引用库没有匹配的资料", "可以导入文件，或切换到另一个 RAG 引用库。")); $("#library-stats").replaceChildren(...[[scoped.length, state.folder_id ? "份当前库资料" : "份已入库资料"], [scoped.reduce((sum, paper) => sum + paper.chunk_count, 0), "个可检索片段"], [state.folders.length, "个独立 RAG 引用库"]].map(([value, text]) => { const card = el("div", "stat"); card.append(el("strong", "", String(value)), el("span", "", text)); return card; })); }
function jobTitle(job) { return job.payload.question || job.payload.query || job.payload.filename || job.payload.arxiv_id || job.payload.folder_name || (job.kind === "evaluate" ? "固定语料检索评测" : "为已有论文补建语义索引"); }
function dateText(value) { return new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(new Date(value * 1000)); }
function renderJobs() { const active = state.jobs.filter(job => ["queued", "running"].includes(job.status)); $("#queue-badge").textContent = active.length ? `${active.length} 个任务进行中` : "就绪"; renderHistory(); renderSessions(); }
function renderHistory() { const list = $("#history-list"); list.replaceChildren(); const jobs = state.jobs.filter(job => state.historyKind === "all" || (state.historyKind === "data" ? ["ingest", "import", "embed", "folder", "collection"].includes(job.kind) : job.kind === state.historyKind)); for (const job of jobs) { const row = el("article", "history-row"); const main = el("div", "history-main"); main.append(button(jobTitle(job), guarded(() => openJob(job.id)), ""), el("small", "", `${kindNames[job.kind] || job.kind} · ${dateText(job.updated)}`)); row.append(main, badge(job.status)); if (["failed", "interrupted", "cancelled"].includes(job.status)) row.append(button("恢复 / 重试", guarded(() => retryJob(job.id)), "button secondary")); list.append(row); } if (!jobs.length) list.append(empty("还没有这类任务", "开始研究、导入论文或运行评测后，记录会保存在这里。")); }
async function refreshPapers() { const knowledge = await api("/knowledge-bases"); state.knowledgeBases = knowledge.knowledge_bases; if (!state.knowledgeBases.some(item => item.id === state.knowledgeBaseId)) state.knowledgeBaseId = "default"; localStorage.setItem("papertrail-knowledge-base", state.knowledgeBaseId); const [health, data, folders] = await Promise.all([api("/health"), api(`/papers?knowledge_base_id=${encodeURIComponent(state.knowledgeBaseId)}`), api("/folders")]); state.health = health; state.papers = data.papers; state.folders = folders.folders; renderHealth(); renderKnowledgeBases(); renderFolders(); renderScope(); renderLibrary(); }
async function refreshSessions() { const previous = state.sessions.find(item => item.id === state.thread); state.sessions = (await api("/sessions")).sessions; renderSessions(); const current = state.sessions.find(item => item.id === state.thread); if (previous && current && current.updated > previous.updated && !state.activeResearch && state.view === "workspace") renderConversation(state.thread).catch(() => {}); }
function renderKnowledgeBases() {
  for (const select of [$("#knowledge-base-scope"), $("#knowledge-base-library-scope")]) {
    if (!select) continue;
    select.replaceChildren();
    for (const item of state.knowledgeBases) {
      const option = el("option", "", `${item.name} · ${item.paper_count} 份`);
      option.value = item.id;
      select.append(option);
    }
    select.value = state.knowledgeBaseId;
  }
  const list = $("#knowledge-base-list");
  if (!list) return;
  list.replaceChildren();
  for (const item of state.knowledgeBases) {
    const card = el("article", "knowledge-base-card" + (item.id === state.knowledgeBaseId ? " current" : ""));
    const description = el("div", "knowledge-base-info");
    description.append(el("h3", "", item.name), el("p", "helper", `${item.paper_count} 份资料${item.id === "default" ? " · 系统默认" : ""}`));
    const actions = el("div", "row-actions");
    if (item.id !== state.knowledgeBaseId) actions.append(button("切换", guarded(() => setKnowledgeBase(item.id)), "button secondary"));
    else actions.append(el("span", "small-badge", "当前使用"));
    if (item.id !== "default") actions.append(button("删除", guarded(async () => {
      if (!window.confirm(`删除“${item.name}”知识库？资料会转入默认知识库，索引和文件会保留。`)) return;
      await api(`/knowledge-bases/${item.id}`, undefined, "DELETE");
      if (state.knowledgeBaseId === item.id) state.knowledgeBaseId = "default";
      localStorage.setItem("papertrail-knowledge-base", state.knowledgeBaseId);
      state.selected.clear(); state.folder_id = "";
      await refreshPapers(); await refreshSessions();
      toast("知识库已删除，文献已保留在默认库。");
    }), "button danger"));
    card.append(description, actions); list.append(card);
  }
}
async function setKnowledgeBase(identifier) {
  if (!state.knowledgeBases.some(item => item.id === identifier)) throw new Error("知识库不存在，请刷新后重试。");
  state.knowledgeBaseId = identifier;
  localStorage.setItem("papertrail-knowledge-base", identifier);
  state.folder_id = ""; state.selected.clear();
  await refreshPapers();
}
function renderSessions() {
  const list = $("#recent-research"); if (!list) return;
  list.replaceChildren(...state.sessions.slice(0, 12).map(item => { const entry = button(item.title || "未命名研究", guarded(() => openSession(item.id)), "session-entry" + (state.thread === item.id ? " current" : "")); entry.title = `${item.turns} 轮 · ${item.status || "ready"} · ${item.id}`; entry.setAttribute("aria-current", state.thread === item.id ? "true" : "false"); return entry; }));
  if (!state.sessions.length) list.append(el("p", "helper", "对话会自动保存在这里，可由终端继续。"));
}
function renderMarkdown(target, markdown) {
  const lines = String(markdown || "").split("\n");
  let list = null, listTag = "", code = null;
  const flushList = () => { if (list) target.append(list); list = null; listTag = ""; };
  const inline = (parent, value) => {
    const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
    let cursor = 0, match;
    while ((match = pattern.exec(value))) {
      parent.append(document.createTextNode(value.slice(cursor, match.index)));
      const token = match[0];
      const node = token.startsWith("**") ? el("strong", "", token.slice(2, -2)) : token.startsWith("`") ? el("code", "", token.slice(1, -1)) : el("em", "", token.slice(1, -1));
      parent.append(node); cursor = pattern.lastIndex;
    }
    parent.append(document.createTextNode(value.slice(cursor)));
  };
  const cells = line => line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(value => value.trim());
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    if (line.startsWith("```")) {
      flushList();
      if (code) { const pre = el("pre", "conversation-code"); pre.append(el("code", "", code.join("\n"))); target.append(pre); code = null; }
      else code = [];
      continue;
    }
    if (code) { code.push(line); continue; }
    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) { flushList(); const node = el("h" + Math.min(4, heading[1].length + 1)); inline(node, heading[2]); target.append(node); continue; }
    if (line.trim().startsWith("|") && index + 1 < lines.length && /^\s*\|?[\s:|-]+\|\s*$/.test(lines[index + 1])) {
      flushList();
      const rows = [cells(line)]; index++;
      while (index + 1 < lines.length && lines[index + 1].trim().startsWith("|")) rows.push(cells(lines[++index]));
      const table = document.createElement("table"), head = document.createElement("thead"), body = document.createElement("tbody"), header = document.createElement("tr");
      for (const value of rows[0]) { const cell = document.createElement("th"); inline(cell, value); header.append(cell); }
      head.append(header);
      for (const values of rows.slice(1)) { const row = document.createElement("tr"); for (const value of values) { if (/^:?-{3,}:?$/.test(value)) continue; const cell = document.createElement("td"); inline(cell, value); row.append(cell); } if (row.childElementCount) body.append(row); }
      table.append(head, body); target.append(table); continue;
    }
    const item = line.match(/^\s*((?:[-*])|(?:\d+\.))\s+(.+)$/);
    if (item) { const tag = item[1].endsWith(".") ? "ol" : "ul"; if (list && listTag !== tag) flushList(); if (!list) { list = document.createElement(tag); listTag = tag; } const entry = document.createElement("li"); inline(entry, item[2]); list.append(entry); continue; }
    if (line.startsWith(">")) { flushList(); const quote = document.createElement("blockquote"); const paragraph = el("p"); inline(paragraph, line.replace(/^>\s?/, "")); quote.append(paragraph); target.append(quote); continue; }
    if (/^\s*(---+|___+|\*\*\*+)\s*$/.test(line)) { flushList(); target.append(document.createElement("hr")); continue; }
    flushList();
    if (line.trim()) { const paragraph = document.createElement("p"); inline(paragraph, line); target.append(paragraph); }
  }
  flushList();
  if (code) { const pre = el("pre", "conversation-code"); pre.append(el("code", "", code.join("\n"))); target.append(pre); }
}
function toolCallSummary(name, args = {}) {
  const query = [args.query, args.question, args.title, args.paper_title, args.paper_id, args.chunk_id].find(value => typeof value === "string" && value.trim());
  const detail = query ? String(query).replace(/\s+/g, " ").trim() : "";
  return `${name || "工具"}${detail ? `（${detail.slice(0, 72)}${detail.length > 72 ? "…" : ""}）` : ""}`;
}
function processSummary(events = []) {
  const hasReasoning = events.some(event => event.kind === "reasoning" && event.text);
  const calls = events.filter(event => event.kind === "tool_call");
  const resultCount = events.filter(event => event.kind === "tool_result").length;
  const parts = [];
  if (hasReasoning) parts.push("模型分析文本已记录");
  if (calls.length) {
    const examples = calls.slice(0, 2).map(event => toolCallSummary(event.name, event.arguments));
    parts.push(`${calls.length} 次工具调用：${examples.join("；")}${calls.length > examples.length ? "；…" : ""}`);
  }
  if (resultCount) parts.push(`${resultCount} 条工具结果`);
  return parts.length ? parts.join(" · ") : "本轮没有单独的模型分析或工具调用记录";
}
function processDisclosureState(mode, previousOpen, preservePrevious = true) {
  if (preservePrevious && previousOpen !== undefined) return Boolean(previousOpen);
  return mode === "full";
}
function renderTurnDetails(container, events = []) {
  if (!events.length || state.thinkingDisplay === "hide") return;
  const details = document.createElement("details");
  details.className = "conversation-process";
  details.open = state.thinkingDisplay === "full";
  const summary = document.createElement("summary");
  summary.append(el("strong", "", "研究过程"), el("span", "process-summary", processSummary(events)));
  details.append(summary);
  const body = el("div", "process-details");
  for (const event of events) {
    if (event.kind === "reasoning" && event.text) {
      const section = el("section", "process-event");
      section.append(el("h3", "", "模型服务返回的分析文本"), el("pre", "conversation-pre", event.text));
      body.append(section);
    } else if (event.kind === "tool_call") {
      const item = document.createElement("details"); item.className = "conversation-tool";
      item.append(el("summary", "", `工具调用 · ${event.name || "工具"}`), el("pre", "conversation-pre", JSON.stringify(event.arguments || {}, null, 2)));
      body.append(item);
    } else if (event.kind === "tool_result") {
      const item = document.createElement("details"); item.className = "conversation-tool-result";
      item.append(el("summary", "", `工具结果 · ${event.name || "工具"}`), el("pre", "conversation-pre", event.text || ""));
      body.append(item);
    }
  }
  details.append(body);
  container.append(details);
}
function setConversationMode(active) {
  const view = $("#view-workspace");
  const grid = $(".workspace-grid", view);
  const area = $(".research-area", grid);
  const composer = $(".composer", area);
  const empty = active && !state.thread;
  view.classList.toggle("conversation-mode", active);
  view.classList.toggle("empty-conversation", empty);
  grid.classList.toggle("conversation-mode", active);
  if (active) {
    area.append($("#conversation-history"), $("#research-progress"), $("#answer-panel"), composer, $("#workspace-welcome"));
    $("label[for=question]").textContent = empty ? "从一个问题开始" : "继续这段研究";
    $("#question").placeholder = empty ? "写下你想研究的问题，或直接从下方示例开始…" : "继续追问、补充条件，或让 PaperTrail 回到原文核查…";
    $("#ask-button").childNodes[0].textContent = empty ? "开始研究" : "发送";
    $("#empty-scope-toggle").hidden = !empty;
  } else {
    area.append(composer, $("#research-progress"), $("#conversation-history"), $("#answer-panel"), $("#workspace-welcome"));
    $("label[for=question]").textContent = "你想研究什么？";
    $("#question").placeholder = "例如：这些方法的监督假设有何不同？请分别给出原文依据。";
    $("#ask-button").childNodes[0].textContent = "开始研究";
    $("#empty-scope-toggle").hidden = false;
  }
}
async function openSession(identifier) {
  const detail = await api(`/sessions/${identifier}?limit=30`);
  state.thread = identifier; state.activeResearch = null; state.activeResearchJob = null;
  const scope = detail.scope || {};
  if (scope.knowledge_base_id && state.knowledgeBases.some(item => item.id === scope.knowledge_base_id)) await setKnowledgeBase(scope.knowledge_base_id);
  state.folder_id = state.folders.some(item => item.id === scope.folder_id) ? scope.folder_id : "";
  state.selected = new Set((scope.paper_ids || []).filter(id => state.papers.some(item => item.paper_id === id)));
  if (scope.source_mode) $("#source-mode").value = scope.source_mode;
  $("#question").value = ""; $("#workspace-welcome").hidden = true; $("#research-progress").hidden = true;
  $(".workspace-grid", $("#view-workspace")).classList.remove("scope-open");
  showView("workspace"); setConversationMode(true); $("#answer-panel").hidden = true; $("#answer-panel").replaceChildren(); await renderConversation(identifier);
}
async function renderConversation(identifier, currentJob = null) {
  if (!identifier) return;
  setConversationMode(true);
  const data = await api(`/sessions/${identifier}?limit=30`);
  const panel = $("#conversation-history"); panel.hidden = false; panel.replaceChildren();
  $("#answer-panel").hidden = true; $("#answer-panel").replaceChildren();
  const title = el("div", "conversation-toolbar");
  const heading = el("div", "conversation-title");
  const session = state.sessions.find(item => item.id === identifier);
  heading.append(el("h2", "", session?.title || "持续对话"), el("span", "helper", `${data.status || "ready"} · ${data.history?.length || 0} 轮`));
  title.append(heading);
  const controls = el("div", "conversation-controls");
  const display = document.createElement("select"); display.setAttribute("aria-label", "推理显示方式");
  for (const [value, label] of [["summary", "摘要，可展开详情"], ["full", "默认展开详情"], ["hide", "隐藏过程"]]) { const option = el("option", "", label); option.value = value; display.append(option); }
  display.value = state.thinkingDisplay; display.onchange = () => { state.thinkingDisplay = display.value; localStorage.setItem("papertrail-thinking-display-v2", display.value); renderConversation(identifier, currentJob); if (state.activeResearchJob) renderProgress(state.activeResearchJob, false); };
  controls.append(display);
  const scopeButton = button("资料范围", () => {
    const grid = $(".workspace-grid", $("#view-workspace"));
    const open = grid.classList.toggle("scope-open");
    scopeButton.setAttribute("aria-pressed", String(open));
  }, "button secondary context-toggle");
  const scopeDescription = scopeSummary();
  scopeButton.setAttribute("aria-label", `切换资料范围。${scopeDescription}`);
  scopeButton.setAttribute("aria-pressed", String($(".workspace-grid", $("#view-workspace")).classList.contains("scope-open")));
  scopeButton.title = scopeDescription;
  controls.append(scopeButton, el("span", "context-summary", scopeDescription));
  const settings = document.createElement("details"); settings.className = "conversation-settings";
  settings.append(el("summary", "", "会话设置与额度"));
  const settingsBody = el("div", "conversation-settings-body");
  if (data.preferences?.deepseek_thinking !== undefined) { const thinking = document.createElement("input"); thinking.type = "checkbox"; thinking.checked = data.preferences.deepseek_thinking; thinking.setAttribute("aria-label", "启用模型思考"); thinking.onchange = guarded(async () => { await api(`/sessions/${identifier}/preferences`, {deepseek_thinking: thinking.checked}); toast("思考设置已同步到终端会话。"); }); const thinkingLabel = el("label", "thinking-control", "启用模型思考"); thinkingLabel.prepend(thinking); settingsBody.append(thinkingLabel); }
  const budget = data.budget || {};
  settingsBody.append(el("span", "small-badge", `本轮 ${Number(budget.turn_used || 0).toLocaleString()} / ${Number(budget.turn_limit || 0).toLocaleString()} · 会话 ${Number(budget.session_used || 0).toLocaleString()} / ${Number(budget.session_limit || 0).toLocaleString()}`));
  for (const [label, resource, amount] of [["本轮 +100万", "tokens", 1000000], ["会话 +500万", "session", 5000000]]) settingsBody.append(button(label, guarded(async () => { const result = await api(`/sessions/${identifier}/budget`, {operation: "add", resource, amount}); if (result.job) track(result.job); else await renderConversation(identifier); }), "text-button"));
  settings.append(settingsBody);
  controls.append(settings);
  title.append(controls); panel.append(title);
  const historyById = new Map((data.details || []).map(item => [item.id, item.events]));
  const rows = data.history || [];
  for (let index = 0; index < rows.length; index++) {
    const row = rows[index]; const turn = el("article", "conversation-turn");
    turn.append(el("div", "conversation-user-label", "你"), el("p", "conversation-user", row.question));
    renderTurnDetails(turn, historyById.get(row.id));
    const answer = el("div", "conversation-answer");
    if (currentJob?.status === "completed" && index === rows.length - 1) renderAnswer(currentJob, answer, true);
    else if (row.answer) renderMarkdown(answer, row.answer);
    else if (currentJob && index === rows.length - 1 && ["queued", "running"].includes(currentJob.status)) answer.append(el("p", "conversation-pending", "PaperTrail 正在研究这个问题…"));
    else answer.append(el("p", "helper", "本轮尚未生成最终回答。"));
    turn.append(answer);
    panel.append(turn);
  }
  const hasCurrentQuestion = currentJob && rows.some(row => row.question === currentJob.payload?.question);
  if (currentJob?.status === "completed" && !hasCurrentQuestion) {
    const turn = el("article", "conversation-turn");
    turn.append(el("div", "conversation-user-label", "你"), el("p", "conversation-user", currentJob.payload?.question || "研究问题"));
    const answer = el("div", "conversation-answer");
    renderAnswer(currentJob, answer, true);
    turn.append(answer); panel.append(turn);
  }
  if (currentJob && ["queued", "running"].includes(currentJob.status) && !hasCurrentQuestion) {
    const turn = el("article", "conversation-turn conversation-pending-turn");
    turn.append(el("div", "conversation-user-label", "你"), el("p", "conversation-user", currentJob.payload?.question || "正在处理当前问题"), el("p", "conversation-pending", "PaperTrail 正在研究这个问题…"));
    panel.append(turn);
  }
  if (!rows.length && !currentJob) panel.append(empty("开始这段研究对话", "第一条消息会同时保存在桌面和终端共享的会话记录中。"));
  if (currentJob && ["completed", "failed", "interrupted", "cancelled"].includes(currentJob.status)) state.activeResearch = null;
}
async function refreshJobs() { state.jobs = (await api("/jobs")).jobs; renderJobs(); }

function progressTarget(kind) { return ["folder", "collection"].includes(kind) ? $("#folder-progress") : kind === "research" ? $("#research-progress") : kind === "discover" ? $("#discover-progress") : kind === "evaluate" ? $("#evaluation-progress") : null; }
function renderProgress(job, preserveProcessState = true) {
  const panel = progressTarget(job.kind);
  if (!panel) return;
  const processWasOpen = $(".live-process", panel)?.open;
  panel.hidden = false;
  panel.replaceChildren();
  const top = el("div", "progress-header");
  const title = el("strong", "", statuses[job.status] || "正在处理");
  if (["queued", "running"].includes(job.status)) title.prepend(el("span", "spinner"));
  top.append(title);
  if (["failed", "interrupted", "cancelled"].includes(job.status)) {
    top.append(button("恢复 / 重试", guarded(() => retryJob(job.id)), "text-button"));
  } else if (["queued", "running"].includes(job.status)) {
    top.append(button("暂停任务", guarded(async () => {
      await api(`/jobs/${job.id}/cancel`, {});
      await refreshJobs();
    }), "text-button"));
  }
  panel.append(top);
  const logs = state.logs.get(job.id) || [];
  const last = [...logs].reverse().find(item => item.activity || item.node);
  const activities = {
    model_started: "模型正在处理当前问题",
    model_text_delta: "正在接收模型公开回复",
    model_finished: "模型已返回回复或工具请求",
    tool_started: "正在执行工具",
    tool_finished: "工具已返回结果",
    tool_rejected: "工具请求未通过校验，反馈已交给模型"
  };
  const detail = last?.message || activities[last?.activity] || nodeNames[last?.node];
  const message = job.error || (job.status === "completed"
    ? "本轮已完成，结果与会话已保存。"
    : detail ? `${detail}${last?.tool ? " · " + last.tool : ""}` : "等待本地任务调度");
  panel.append(el("div", "progress-message", message));
  if (job.kind === "research" && logs.length) {
    const reasoning = logs.filter(item => item.activity === "model_reasoning_delta").map(item => item.text || "").join("");
    const toolEvents = logs.filter(item => ["tool_started", "tool_finished", "tool_rejected"].includes(item.activity));
    if ((reasoning || toolEvents.length) && state.thinkingDisplay !== "hide") {
      const details = document.createElement("details"); details.className = "live-process";
      details.open = processDisclosureState(state.thinkingDisplay, processWasOpen, preserveProcessState);
      const started = toolEvents.filter(item => item.activity === "tool_started");
      const toolSummaries = started.slice(0, 2).map(item => toolCallSummary(item.tool, item.arguments));
      const summaryText = [reasoning ? "模型分析文本正在接收" : "", started.length ? `${started.length} 次工具调用：${toolSummaries.join("；")}${started.length > toolSummaries.length ? "；…" : ""}` : ""].filter(Boolean).join("；");
      details.append(el("summary", "", `研究过程 · ${summaryText || "查看执行详情"}`));
      const content = el("div", "process-details");
      if (reasoning) content.append(el("pre", "conversation-pre", reasoning));
      for (const event of toolEvents) {
        const action = event.activity === "tool_started" ? "正在调用" : event.activity === "tool_rejected" ? "校验未通过" : "已完成";
        const row = document.createElement("details"); row.className = "conversation-tool";
        row.append(el("summary", "", `${action} · ${event.tool || "工具"}`));
        if (event.arguments) row.append(el("pre", "conversation-pre", JSON.stringify(event.arguments, null, 2)));
        if (event.observation) row.append(el("pre", "conversation-pre", event.observation.slice(0, 1200)));
        content.append(row);
      }
      details.append(content); panel.append(details);
    }
  }
  const evaluation = [...logs].reverse().find(item => item.total);
  if (evaluation) {
    const bar = el("progress");
    bar.max = evaluation.total;
    bar.value = evaluation.current;
    bar.setAttribute("aria-label", "处理进度");
    panel.append(bar, el("small", "helper", `${evaluation.current} / ${evaluation.total} · ${evaluation.mode || ""}`));
  }
}

function track(job) { if (job.kind === "research") { state.activeResearch = job.id; state.activeResearchJob = job; if (state.thread !== job.payload.thread_id) $(".workspace-grid", $("#view-workspace")).classList.remove("scope-open"); state.thread = job.payload.thread_id; setConversationMode(true); $("#workspace-welcome").hidden = true; renderConversation(state.thread, { ...job }).catch(error => toast(error.message)); } if (job.kind === "discover") state.activeDiscover = job.id; if (job.kind === "evaluate") state.activeEvaluation = job.id; renderProgress(job); refreshJobs().catch(() => {}); if (state.streams.has(job.id)) return; const stream = new EventSource(`/api/jobs/${job.id}/events`); state.streams.set(job.id, stream); stream.onmessage = message => { const value = JSON.parse(message.data); const logs = state.logs.get(job.id) || []; if (!logs.some(item => item.sequence === value.sequence)) logs.push(value); state.logs.set(job.id, logs); if (value.status === "running" && !value.node) job.status = "running"; if (value.error) job.error = value.error; if (["completed", "failed", "interrupted", "cancelled"].includes(value.status) && !value.node) job.status = value.status; renderProgress(job); }; stream.addEventListener("done", () => { stream.close(); state.streams.delete(job.id); finishJob(job.id).catch(error => toast(error.message)); }); stream.onerror = () => { const panel = progressTarget(job.kind); if (panel && !["completed", "failed", "interrupted", "cancelled"].includes(job.status)) { const message = $(".progress-message", panel); if (message) message.textContent = "连接暂时中断，正在自动恢复任务进度…"; } }; }
async function finishJob(id) {
  const job = await api("/jobs/" + id);
  await Promise.all([refreshJobs(), refreshPapers(), refreshSessions()]);
  if (job.kind === "research" && state.activeResearch === id) {
    $("#ask-button").disabled = false;
    renderProgress(job);
    $("#research-progress").hidden = job.status === "completed";
    try {
      await renderConversation(job.payload.thread_id, job);
    } finally {
      state.activeResearch = null;
      state.activeResearchJob = null;
    }
  } else if (job.kind === "discover" && state.activeDiscover === id) {
    renderProgress(job);
    if (job.status === "completed") { $("#discover-progress").hidden = true; renderDiscovery(job); }
  } else if (job.kind === "evaluate" && state.activeEvaluation === id) {
    renderProgress(job);
    if (job.status === "completed") { $("#evaluation-progress").hidden = true; renderEvaluation(job); }
  } else if (["ingest", "import", "embed", "folder", "collection"].includes(job.kind)) {
    renderProgress(job);
    toast(job.status === "completed" ? job.result?.failed ? `导入已结束：${job.result.failed} 份失败，请查看文件状态。` : "知识库与 RAG 索引已更新。" : job.error || "任务未完成，请在任务记录中查看。");
  }
}
async function retryJob(id) { const job = await api(`/jobs/${id}/retry`, {}); if (job.kind === "research") showView("workspace"); if (job.kind === "discover") showView("discover"); if (job.kind === "evaluate") showView("evaluation"); track(job); }
async function openJob(id) { const job = await api("/jobs/" + id); if (job.kind === "research") { state.thread = job.payload.thread_id; if (job.payload.knowledge_base_id) await setKnowledgeBase(job.payload.knowledge_base_id); state.folder_id = job.payload.folder_id || ""; renderFolders(); state.activeResearch = job.id; state.selected = new Set(job.payload.paper_ids || []); renderScope(); $("#question").value = ""; $("#source-mode").value = job.payload.source_mode || "local"; $("#task-type").value = job.payload.task_type || "answer"; $("#workspace-welcome").hidden = true; showView("workspace"); if (["completed", "failed", "interrupted", "cancelled"].includes(job.status)) { await finishJob(job.id); } else track(job); } else if (job.kind === "discover") { state.activeDiscover = id; showView("discover"); if (job.status === "completed") renderDiscovery(job); else track(job); } else if (job.kind === "evaluate") { state.activeEvaluation = id; showView("evaluation"); if (job.status === "completed") renderEvaluation(job); else track(job); } else { showView("history"); if (job.status === "failed") toast(job.error); } }
function newResearch(clearSelection = true) { state.thread = null; state.activeResearch = null; state.activeResearchJob = null; if (clearSelection) state.selected.clear(); $(".workspace-grid", $("#view-workspace")).classList.remove("scope-open"); renderScope(); setConversationMode(true); $("#answer-panel").hidden = true; $("#answer-panel").replaceChildren(); $("#conversation-history").hidden = true; $("#conversation-history").replaceChildren(); $("#research-progress").hidden = true; $("#workspace-welcome").hidden = false; $("#ask-button").disabled = false; $("#question-error").textContent = ""; $("#empty-scope-toggle").setAttribute("aria-pressed", "false"); showView("workspace"); }

function renderAnswer(job, panel = $("#answer-panel"), compact = false) { const result = job.result.result; panel.hidden = false; panel.replaceChildren(); const heading = el("div", "answer-heading"); const title = el("div"); title.append(el("h2", "", compact ? "PaperTrail" : (job.payload.question || job.result.question)), el("div", "answer-meta", `${dateText(job.updated)} · ${job.result.model || state.health.chat_model} · ${job.result.token_usage?.total_tokens ? job.result.token_usage.total_tokens.toLocaleString() + " Tokens" : "研究记录"}`)); const actions = el("div", "answer-actions"); const copy = button("", guarded(async () => { await navigator.clipboard.writeText(result.markdown || ""); toast("回答已复制。"); }), "icon-button"); copy.title = "复制回答"; copy.setAttribute("aria-label", "复制回答"); copy.append(icon("file")); const download = el("a", "icon-button"); download.href = `/api/jobs/${job.id}/report`; download.setAttribute("aria-label", "下载 Markdown 报告"); download.title = "下载 Markdown 报告"; download.append(icon("download")); actions.append(copy, download); heading.append(title, actions); panel.append(heading, badge(result.status));
  if (result.message) panel.append(el("p", "claim", result.message));
  if (result.kind === "question") {
    for (const option of result.question?.options || []) panel.append(button(option, () => { $("#question").value = option; $("#question").focus(); }));
  }
  for (const analysis of result.analyses || []) panel.append(el("h3", "", "分析 · 推论"), el("p", "claim", analysis.text));
  for (const hypothesis of result.hypotheses || []) panel.append(el("h3", "", "研究假设 · 待验证"), el("p", "claim", hypothesis.idea), el("p", "helper", "最小实验：" + hypothesis.experiment), el("p", "helper", "失败判据：" + hypothesis.failure_condition));
  let section = ""; for (const claim of result.claims || []) { if ((claim.section || "研究结论") !== section) { section = claim.section || "研究结论"; panel.append(el("h3", "", section)); } const paragraph = el("p", "claim", claim.text + " "); for (const citation of claim.citations) { const reference = (result.references || []).find(item => item.id === citation.reference_number); if (!reference) continue; const link = button(String(reference.id), () => showEvidence(reference), "citation-button"); link.setAttribute("aria-label", "查看引用 " + reference.id + "：" + reference.title); paragraph.append(link); } panel.append(paragraph); } if (!result.message && !result.analyses?.length && !result.hypotheses?.length && !result.claims?.length) panel.append(el("p", "claim", "当前没有可以通过原文引用检查的结论。请调整问题或补充相关论文。")); const sources = el("section", "answer-sources"); sources.append(el("h3", "", `原文依据 · ${(result.references || []).length} 条`)); for (const reference of result.references || []) { const item = button("", () => showEvidence(reference), "source-card"); const content = el("span"); content.append(el("strong", "", reference.title), el("small", "", reference.page ? `PDF 第 ${reference.page} 页 · 全文片段` : reference.location ? `本地全文 · ${reference.location}` : reference.evidence_level === "abstract" ? "在线摘要 · 尚未导入全文" : "文献元数据")); item.append(el("span", "source-number", String(reference.id)), content); sources.append(item); } panel.append(sources); const limits = el("details", "limitations"); limits.append(el("summary", "", "证据边界与核查说明")); const list = el("ul"); for (const text of result.limitations || []) list.append(el("li", "", text)); limits.append(list); panel.append(limits); }
function showEvidence(reference) { const container = $("#evidence-content"); container.replaceChildren(); container.append(badge(reference.page || reference.source_type === "text" ? "cited" : "partial"), el("h3", "", reference.title), el("div", "meta", reference.page ? `PDF 物理页码：第 ${reference.page} 页` : reference.location ? `本地原文：${reference.location}` : reference.evidence_level === "abstract" ? "证据级别：在线摘要" : "证据级别：文献元数据"), el("blockquote", "", reference.quote)); if (reference.page) { const link = el("a", "button primary", "打开 PDF 对应页"); link.href = `/api/papers/${reference.paper_id}/pdf#page=${reference.page}`; link.target = "_blank"; link.rel = "noopener"; container.append(link); const original = el("details"); original.append(el("summary", "text-button", "展开完整片段"), el("div", "evidence-original", reference.text)); const preview = el("img", "pdf-page-preview"); preview.alt = `论文 PDF 第 ${reference.page} 页原始预览`; preview.src = `/api/papers/${reference.paper_id}/pages/${reference.page}.png`; const fallback = el("p", "helper", "正在生成原始页预览…"); preview.addEventListener("load", () => { fallback.hidden = true; }); preview.addEventListener("error", () => { preview.hidden = true; fallback.textContent = "预览暂不可用，请点击上方按钮打开原始 PDF。"; }); container.append(original, fallback, preview); } else if (reference.source_type === "text") { const original = el("a", "button primary", "打开文本原文"); original.href = `/api/papers/${reference.paper_id}/source`; original.target = "_blank"; container.append(original, el("div", "evidence-original", reference.text)); } else { container.append(externalLink(reference.source_url, "打开文献来源", "button primary"), el("p", "helper", "这是摘要或元数据证据，不能替代全文阅读。")); } $("#evidence-dialog").showModal(); }

function renderDiscovery(job) { const container = $("#discover-results"); container.replaceChildren(); for (const notice of job.result.notices || []) container.append(el("p", "info-note", notice)); for (const paper of job.result.papers || []) { const card = el("article", "discovery-card"); const head = el("div"); head.append(el("span", "small-badge", paper.provider === "arxiv" ? "arXiv" : "Crossref"), el("span", "meta", "  " + (paper.published || "年份未知"))); card.append(head, el("h2", "", paper.title), el("div", "meta", paper.authors.slice(0, 5).join(" · ") + (paper.authors.length > 5 ? " 等" : ""))); if (paper.abstract) { const details = el("details"); details.append(el("summary", "", "展开摘要"), el("p", "", paper.abstract)); card.append(details); } else card.append(el("p", "helper", "此来源仅提供文献元数据，未取得摘要或全文。")); const footer = el("div", "card-footer"); footer.append(externalLink(paper.source_url, "查看原始来源")); if (paper.arxiv_id) { const importButton = button("导入公开 PDF", guarded(async () => { importButton.disabled = true; try { const task = await api("/import", { arxiv_id: paper.arxiv_id, knowledge_base_id: state.knowledgeBaseId }); track(task); toast("已加入导入队列，可在任务记录中查看进度。"); } finally { importButton.disabled = false; } }), "button secondary"); importButton.prepend(icon("plus")); footer.append(importButton); } card.append(footer); container.append(card); } if (!job.result.papers?.length) container.append(empty("没有找到匹配文献", "尝试更短的英文关键词，或切换 arXiv / Crossref。")); }
const modeNames = { keyword: "关键词", dense: "向量", hybrid: "混合" };
function renderEvaluation(job) { const container = $("#evaluation-results"); container.replaceChildren(); const result = job.result; const chart = el("div", "panel evaluation-bars"); chart.append(el("h2", "", "文档召回 Recall@5")); for (const row of result.summaries) { if (row.status !== "completed") continue; const line = el("div", "bar-row"); const track = el("div", "bar-track"); const fill = el("div", "bar-fill"); fill.style.width = Math.max(0, Math.min(100, row.document_recall_at_5 * 100)) + "%"; track.append(fill); line.append(el("span", "", modeNames[row.mode]), track, el("strong", "", (row.document_recall_at_5 * 100).toFixed(0) + "%")); chart.append(line); } const wrap = el("div", "panel metric-table-wrap"); const table = el("table", "metric-table"); const header = el("tr"); for (const label of ["检索方式", "文档 Recall@5", "参考页命中@5", "MRR@5", "负例返回片段"]) header.append(el("th", "", label)); const thead = el("thead"); thead.append(header); const tbody = el("tbody"); for (const row of result.summaries) { const tr = el("tr"); tr.append(el("td", "", modeNames[row.mode])); for (const metric of ["document_recall_at_5", "reference_page_hit_at_5", "mrr_at_5", "negative_query_hit_rate"]) { const value = row.status !== "completed" || row[metric] === null ? "未运行" : metric === "mrr_at_5" ? row[metric].toFixed(3) : (row[metric] * 100).toFixed(0) + "%"; tr.append(el("td", "", value)); } tbody.append(tr); } table.append(thead, tbody); wrap.append(table); const link = el("a", "button secondary", "下载评测报告"); link.href = `/api/jobs/${job.id}/report`; container.append(chart, wrap, el("p", "info-note", result.scope), link); }
function renderSettings() { const health = state.health; const container = $("#settings-content"); container.replaceChildren(); const cards = [["聊天与推理", [["服务", "DeepSeek 云端 API"], ["模型", health.chat_model || "—"], ["密钥状态", health.chat_configured ? "服务端已配置" : "尚未配置"]]], ["语义检索", [["服务", "百炼云端 Embedding"], ["模型", health.embedding_model || "—"], ["向量维度", String(health.embedding_dimensions || "—")], ["密钥状态", health.embedding_configured ? "服务端已配置" : "尚未配置"]]], ["本地应用", [["应用版本", health.version || "—"], ["论文", String(health.paper_count || 0) + " 篇"], ["资料片段", String(health.chunk_count || 0) + " 个"], ["访问范围", "仅本机回环地址"]]], ["运行组件", Object.entries(health.versions || {})]]; for (const [title, rows] of cards) { const card = el("section", "panel setting-card"); card.append(el("h2", "", title)); for (const [name, value] of rows) { const line = el("div", "setting-line"); line.append(el("span", "", name), el("strong", "", value)); card.append(line); } container.append(card); } }

$$("[data-view]").forEach(item => item.addEventListener("click", () => showView(item.dataset.view)));
for (const select of [$("#knowledge-base-scope"), $("#knowledge-base-library-scope")]) select.addEventListener("change", guarded(() => setKnowledgeBase(select.value)));
$("#create-knowledge-base").addEventListener("click", () => { $("#knowledge-base-name").value = ""; $("#knowledge-base-error").textContent = ""; $("#knowledge-base-dialog").showModal(); });
$("#knowledge-base-form").addEventListener("submit", async event => { event.preventDefault(); const submit = $("button[type=submit]", event.currentTarget); submit.disabled = true; $("#knowledge-base-error").textContent = ""; try { const created = await api("/knowledge-bases", {name: $("#knowledge-base-name").value.trim()}); await refreshPapers(); await setKnowledgeBase(created.knowledge_base.id); $("#knowledge-base-dialog").close(); toast("知识库已建立，可以导入或关联文献。"); } catch (error) { $("#knowledge-base-error").textContent = error.message; } finally { submit.disabled = false; } });
$("#new-research").addEventListener("click", () => newResearch());
$("#empty-scope-toggle").addEventListener("click", () => { const grid = $(".workspace-grid", $("#view-workspace")); const open = grid.classList.toggle("scope-open"); $("#empty-scope-toggle").setAttribute("aria-pressed", String(open)); });
$("#scope-filter").addEventListener("input", renderScope); $("#library-filter").addEventListener("input", renderLibrary);
$("#clear-selection").addEventListener("click", () => { state.selected.clear(); renderScope(); });
$$("[data-upload]").forEach(item => item.addEventListener("click", () => hasDesktopFiles() ? openDesktopImport() : $("#upload-dialog").showModal()));
$$("[data-close]").forEach(item => item.addEventListener("click", () => $("#" + item.dataset.close).close()));
$("#pdf-files").addEventListener("change", () => { $("#upload-file-list").textContent = [...$("#pdf-files").files].map(file => file.name).join("、"); });
$("#source-mode").addEventListener("change", () => { $("#source-help").textContent = $("#source-mode").value === "local" ? "回答基于已入库论文；必要片段会发送给已配置的云端模型。" : "在线资料区分网页、摘要和元数据；网页检索需配置 Tavily Key。"; });
$("#research-form").addEventListener("submit", async event => { event.preventDefault(); $("#question-error").textContent = ""; $("#ask-button").disabled = true; try { const question = $("#question").value.trim(); if (!question) throw new Error("请先写下研究问题。"); const job = await api("/research", { question, paper_ids: state.selected.size ? [...state.selected] : null, source_mode: $("#source-mode").value, task_type: $("#task-type").value, thread_id: state.thread, folder_id: state.folder_id || null, knowledge_base_id: state.knowledgeBaseId }); $("#answer-panel").hidden = true; track(job); } catch (error) { $("#question-error").textContent = error.message; $("#ask-button").disabled = false; } });
$("#upload-form").addEventListener("submit", async event => { event.preventDefault(); const files = [...$("#pdf-files").files]; $("#upload-error").textContent = ""; $("#upload-submit").disabled = true; try { if (!files.length || files.length > 50) throw new Error("每次请选择 1 到 50 篇 PDF。"); for (const file of files) { if (file.size > 100 * 1024 * 1024) throw new Error(file.name + " 超过 100 MiB。"); const form = new FormData(); form.append("file", file); form.append("keyword_only", String(!$("#semantic-upload").checked)); form.append("knowledge_base_id", state.knowledgeBaseId); track(await api("/upload", form)); } $("#upload-dialog").close(); $("#upload-form").reset(); $("#upload-file-list").textContent = ""; toast(`${files.length} 篇论文已加入队列。`); } catch (error) { $("#upload-error").textContent = error.message; } finally { $("#upload-submit").disabled = false; } });
$("#discover-form").addEventListener("submit", guarded(async event => { event.preventDefault(); track(await api("/discover", { query: $("#discover-query").value.trim(), provider: $("#discover-provider").value })); }));
$("#run-evaluation").addEventListener("click", guarded(async () => { track(await api("/evaluate", { mode: $("#evaluation-mode").value })); }));
$("#rebuild-vectors").addEventListener("click", guarded(async () => { track(await api("/embed", {})); toast("补建任务已加入队列，重复文本复用缓存。"); }));
$$("#history-filters button").forEach(item => item.addEventListener("click", () => { state.historyKind = item.dataset.kind; $$("#history-filters button").forEach(button => button.classList.toggle("active", button === item)); renderHistory(); }));
$$("[data-prompt]").forEach(item => item.addEventListener("click", () => { const type = item.dataset.prompt; newResearch(); if (type === "compare") { state.selected = new Set(state.papers.filter(paper => /^(Retrieval-Augmented Generation|REALM:)/i.test(paper.title)).map(paper => paper.paper_id)); $("#task-type").value = "compare"; $("#question").value = "比较 RAG 与 REALM：检索是在预训练还是任务微调阶段参与训练？请分别给出原文出处，并说明证据不足的部分。"; } else if (type === "explain") { state.selected = new Set(state.papers.filter(paper => paper.title === "Attention Is All You Need").map(paper => paper.paper_id)); $("#task-type").value = "answer"; $("#question").value = "Transformer 的缩放点积注意力如何工作？为什么要进行缩放？请给出原文出处。"; } else { $("#task-type").value = "review"; $("#question").value = "依据现有论文，围绕检索增强生成梳理研究问题、方法脉络与局限。按主题组织，每个结论给出原文出处。"; } renderScope(); $("#question").focus(); }));
window.addEventListener("hashchange", () => showView(location.hash.slice(1), false));
window.addEventListener("beforeunload", () => { for (const stream of state.streams.values()) stream.close(); });

async function bootstrap() { try { await Promise.all([refreshPapers(), refreshJobs(), refreshSessions()]); const latest = state.jobs.find(job => job.kind === "evaluate" && job.status === "completed"); if (latest) renderEvaluation(latest); for (const job of state.jobs.filter(job => ["queued", "running"].includes(job.status))) track(job); setConversationMode(true); showView(location.hash.slice(1) || "workspace", false); } catch (error) { $("#connection-label").textContent = "本地服务尚未连接"; $("#footer-status").textContent = "请检查应用是否正在运行"; toast(error.message); } }
bootstrap();
setInterval(() => { refreshJobs().catch(() => {}); refreshSessions().catch(() => {}); }, 15000);
function sourceDescription(paper) { return paper.page_count ? `${paper.page_count} 页 · ${paper.chunk_count} 个片段 · PDF 全文` : `${paper.chunk_count} 个片段 · 文本原文 / 行号定位`; }
function inCurrentFolder(paper) { if (!state.folder_id) return true; return (state.folders.find(item => item.id === state.folder_id)?.paper_ids || []).includes(paper.paper_id); }
function hasDesktopFiles() { return Boolean(window.pywebview?.api?.choose_files); }
function folderName(folder) { return folder.name || folder.path.split(/[\\/]/).pop(); }
function selectFolder(identifier, startResearch = false) {
  const previousView = state.view;
  state.folder_id = identifier;
  $("#scope-filter").value = "";
  newResearch();
  $("#source-mode").value = "local";
  $("#source-mode").dispatchEvent(new Event("change"));
  renderFolders(); renderLibrary();
  showView(startResearch ? "workspace" : previousView);
  if (startResearch) $("#question").focus();
}
function renderFolders() {
  if (!$('#folder-scope')) return;
  if (!state.folders.some(item => item.id === state.folder_id)) state.folder_id = '';
  for (const select of $$('#folder-scope, #library-folder-scope')) {
    select.replaceChildren(el('option', '', '全部已入库资料')); select.options[0].value = '';
    for (const folder of state.folders) {
      const option = el('option', '', `${folderName(folder)} · ${folder.paper_ids.length} 份`);
      option.value = folder.id; select.append(option);
    }
    select.value = state.folder_id || '';
  }
  const list = $('#folder-list'); list.replaceChildren();
  for (const folder of state.folders) {
    const card = el('article', 'folder-card' + (state.folder_id === folder.id ? ' current' : ''));
    const failed = folder.files.filter(file => file.status === 'failed').length;
    const missing = folder.files.filter(file => file.status === 'missing').length;
    card.append(el('h3', '', folderName(folder)), el('p', 'folder-path', folder.source_kind === 'managed' ? `独立文件引用库 · ${folder.id.slice(0, 8)}` : `关联本机文件夹 · ${folder.path}`), el('p', 'helper', `${folder.paper_ids.length} 份可检索 · ${failed} 份未完成 · ${missing} 份源文件缺失`));
    const actions = el('div', 'row-actions');
    actions.append(button('查看资料', () => { selectFolder(folder.id); showView('library'); }), button('使用此引用库', () => selectFolder(folder.id, true)));
    if (folder.source_kind === 'managed' && hasDesktopFiles()) actions.append(button('追加文件', () => openDesktopImport(folder.id)));
    actions.append(button('增量同步', guarded(async () => { track(await api('/folders', {folder_id: folder.id, folder_name: folderName(folder), knowledge_base_id: state.knowledgeBaseId, keyword_only: !state.health.embedding_configured})); toast('已加入同步队列，进度见任务记录。'); })));
    actions.append(button('删除 RAG 库', guarded(async () => {
      if (!window.confirm(`删除“${folderName(folder)}”RAG 库？索引文献和原始来源会保留；只移除该库的独立文件副本及引用范围。`)) return;
      await api(`/folders/${folder.id}`, undefined, 'DELETE');
      if (state.folder_id === folder.id) state.folder_id = '';
      await refreshPapers(); await refreshJobs();
      toast('RAG 引用库已删除，文献仍保留在知识库中。');
    }), 'button danger'));
    const details = el('details'); details.append(el('summary', 'text-button', '查看文件状态')); const files = el('ul', 'folder-files'); for (const file of folder.files) files.append(el('li', '', `${file.relative_path} · ${{indexed:'已入库',failed:'未完成',missing:'源文件缺失'}[file.status] || file.status}${file.error ? '：' + file.error : ''}`)); details.append(files); card.append(actions, details); list.append(card);
  }
  if (!state.folders.length) list.append(el('p', 'helper', '可以按研究主题建立多个 RAG 引用库，每个库单独选择资料与检索范围。'));
}
let nativeFiles = [];
function openDesktopImport(folderId) {
  if (!hasDesktopFiles()) { toast('请在桌面版使用原生文件选择器。'); return; }
  nativeFiles = [];
  const target = $('#desktop-import-target');
  target.replaceChildren(el('option', '', '新建 RAG 引用库')); target.options[0].value = '';
  for (const folder of state.folders.filter(item => item.source_kind === 'managed')) {
    const option = el('option', '', folderName(folder)); option.value = folder.id; target.append(option);
  }
  const preferred = folderId || state.folder_id;
  target.value = [...target.options].some(option => option.value === preferred) ? preferred : '';
  $('#desktop-import-name-row').hidden = Boolean(target.value);
  $('#desktop-import-name').required = !target.value;
  $('#desktop-import-name').value = '';
  $('#desktop-import-semantic').checked = Boolean(state.health.embedding_configured);
  $('#desktop-import-files').textContent = '尚未选择文件';
  $('#desktop-import-error').textContent = '';
  $('#desktop-import-submit').disabled = true;
  $('#desktop-import-dialog').showModal();
}
function setupFolderControls() {
  for (const [identifier, destination] of [['folder-scope', '.paper-scope'], ['library-folder-scope', '#view-library .panel-toolbar']]) {
    const scope = el('div', 'folder-scope'); const label = el('label', 'helper', '当前 RAG 引用库'); label.htmlFor = identifier;
    const select = el('select'); select.id = identifier; select.setAttribute('aria-label', identifier === 'folder-scope' ? '研究引用库' : '资料列表引用库');
    select.addEventListener('change', () => selectFolder(select.value)); scope.append(label, select);
    $(destination).prepend(scope);
  }
  const section = el('section', 'panel folder-registry'); const top = el('div', 'panel-heading');
  const controls = el('div', 'row-actions collection-controls');
  const create = button('新建 RAG 库', () => { $('#collection-name').value = ''; $('#collection-error').textContent = ''; $('#collection-dialog').showModal(); });
  const addFiles = button('导入文件 · 最多 50 份', () => openDesktopImport(), 'button primary');
  const addFolder = button('文件夹建库', () => { $('#folder-semantic').checked = Boolean(state.health.embedding_configured); $('#folder-dialog').showModal(); });
  for (const control of [create, addFiles, addFolder]) { control.hidden = true; control.dataset.desktopOnly = '1'; controls.append(control); }
  top.append(el('h2', '', 'RAG 引用库'), controls);
  const list = el('div', 'folder-list'); list.id = 'folder-list';
  section.append(top, el('p', 'helper', '按主题分库管理 PDF / Markdown / TXT。选择当前库后，只检索该库资料；桌面版支持一次导入 50 份文件或单独选择文件夹建库。'), list);
  $('#view-library').insertBefore(section, $('#view-library .stats-strip'));
  const progress = el('div', 'panel progress-panel'); progress.id = 'folder-progress'; progress.hidden = true; section.append(progress);
  const dialog = el('dialog', 'modal'); dialog.id = 'folder-dialog';
  dialog.innerHTML = '<div class="modal-heading"><h2>文件夹建立独立引用库</h2><button type="button" class="text-button" data-dialog-close>关闭</button></div><form><label for="folder-path">本地文件夹路径</label><input id="folder-path" class="folder-path-input" required placeholder="例如 D:\\我的论文"><button class="button secondary" type="button" id="choose-folder">选择本地文件夹</button><label for="folder-library-name" class="field-label">引用库名称（可选，默认文件夹名）</label><input id="folder-library-name" class="folder-path-input" maxlength="100"><label class="checkbox-line"><input id="folder-semantic" type="checkbox"><span>建立云端语义索引</span></label><p class="helper">首次导入最多 50 份 PDF / Markdown / TXT，保留子目录和逐文件状态。源文件保留在原位置，后续点击增量同步更新。</p><p class="inline-error" role="alert" id="folder-import-error"></p><button type="submit" class="button primary full">建立文件夹引用库</button></form>';
  $('[data-dialog-close]', dialog).onclick = () => dialog.close();
  $('#choose-folder', dialog).onclick = guarded(async () => { const selected = await window.pywebview.api.choose_folder(); if (selected) $('#folder-path').value = selected; });
  $('form', dialog).onsubmit = async event => {
    event.preventDefault(); const submit = $('button[type="submit"]', dialog); submit.disabled = true; $('#folder-import-error').textContent = '';
    try {
      const name = $('#folder-library-name').value.trim();
      const job = await api('/folders', {path: $('#folder-path').value.trim(), desktop_import: true, knowledge_base_id: state.knowledgeBaseId, ...(name ? {collection_name: name} : {}), keyword_only: !$('#folder-semantic').checked});
      track(job); dialog.close(); showView('library'); toast('已开始建立文件夹引用库，完成后可单独选择。');
    } catch (failure) { $('#folder-import-error').textContent = failure.message; }
    finally { submit.disabled = false; }
  };
  document.body.append(dialog);
  const collection = el('dialog', 'modal'); collection.id = 'collection-dialog';
  collection.innerHTML = '<div class="modal-heading"><h2>新建 RAG 引用库</h2><button type="button" class="text-button" data-dialog-close>关闭</button></div><form><label for="collection-name">引用库名称</label><input id="collection-name" class="folder-path-input" required maxlength="100" placeholder="例如：高光谱域适应 / RAG 学习"><p class="helper">每个库保存自己的资料列表与引用范围，建立后可分批追加文件。</p><p id="collection-error" class="inline-error" role="alert"></p><button class="button primary full" type="submit">创建引用库</button></form>';
  $('[data-dialog-close]', collection).onclick = () => collection.close();
  $('form', collection).onsubmit = async event => {
    event.preventDefault(); const submit = $('button[type="submit"]', collection); submit.disabled = true;
    try { const data = await api('/folders', {name: $('#collection-name').value.trim()}); await refreshPapers(); selectFolder(data.folder.id); collection.close(); toast('引用库已建立，可以追加文件。'); }
    catch (failure) { $('#collection-error').textContent = failure.message; }
    finally { submit.disabled = false; }
  };
  document.body.append(collection);
  const native = el('dialog', 'modal'); native.id = 'desktop-import-dialog';
  native.innerHTML = '<div class="modal-heading"><h2>导入文件到 RAG 引用库</h2><button type="button" class="text-button" data-dialog-close>关闭</button></div><form><label for="desktop-import-target">存入引用库</label><select id="desktop-import-target" class="collection-select"></select><div id="desktop-import-name-row"><label for="desktop-import-name" class="field-label">新引用库名称</label><input id="desktop-import-name" class="folder-path-input" maxlength="100" placeholder="例如：检索增强生成论文"></div><button type="button" class="button secondary" id="choose-desktop-files">选择文件（最多 50 份）</button><div id="desktop-import-files" class="helper native-file-list"></div><label class="checkbox-line"><input id="desktop-import-semantic" type="checkbox"><span>建立云端语义索引</span></label><p class="helper">支持 PDF / Markdown / TXT；PDF 每份最多 100 MiB，文本最多 5 MiB。原文件保留，副本存入当前库；同名文件重新导入会更新该库版本。</p><p id="desktop-import-error" class="inline-error" role="alert"></p><button class="button primary full" type="submit" id="desktop-import-submit" disabled>导入当前引用库</button></form>';
  $('[data-dialog-close]', native).onclick = () => native.close();
  $('#desktop-import-target', native).onchange = event => { $('#desktop-import-name-row').hidden = Boolean(event.target.value); $('#desktop-import-name').required = !event.target.value; };
  $('#choose-desktop-files', native).onclick = guarded(async () => {
    const selected = await window.pywebview.api.choose_files();
    if (!selected?.length) return;
    if (selected.length > 50) throw new Error('单次最多导入 50 份文件。');
    nativeFiles = selected;
    $('#desktop-import-files').textContent = `已选择 ${selected.length} / 50 份：` + selected.map(path => path.split(/[\\/]/).pop()).join('、');
    $('#desktop-import-submit').disabled = false;
  });
  $('form', native).onsubmit = async event => {
    event.preventDefault(); const submit = $('#desktop-import-submit'); submit.disabled = true; $('#desktop-import-error').textContent = '';
    try {
      const job = await api('/collections/import', {paths: nativeFiles, folder_id: $('#desktop-import-target').value || null, collection_name: $('#desktop-import-name').value.trim(), knowledge_base_id: state.knowledgeBaseId, keyword_only: !$('#desktop-import-semantic').checked});
      track(job); await refreshPapers(); selectFolder(job.payload.folder_id); native.close(); showView('library'); toast(`${nativeFiles.length} 份文件已加入当前引用库的导入队列。`);
    } catch (failure) { $('#desktop-import-error').textContent = failure.message; }
    finally { submit.disabled = nativeFiles.length === 0; }
  };
  document.body.append(native);
  const enableDesktop = () => {
    $$('[data-desktop-only]').forEach(control => { control.hidden = !hasDesktopFiles(); });
    if (hasDesktopFiles()) {
      $$('[data-upload]').forEach(control => { control.replaceChildren(icon('upload'), document.createTextNode('导入文件 · 50 份')); });
    }
    renderFolders();
  };
  window.addEventListener('pywebviewready', enableDesktop);
  enableDesktop();
}
setupFolderControls();
