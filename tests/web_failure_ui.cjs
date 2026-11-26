// 通过真实页面控制函数检查失败状态；DOM 和 HTTP 为显式替身。
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");
const source = readFileSync(join(__dirname, "../papertrail/static/app.js"), "utf8");

function actualFunction(name) {
  let start = source.indexOf(`async function ${name}(`);
  if (start < 0) start = source.indexOf(`function ${name}(`);
  assert.ok(start >= 0);
  const tail = source.slice(start);
  const next = tail.slice(1).search(/\n(?:async )?function /);
  return next < 0 ? tail : tail.slice(0, next + 1);
}

function fixture(status) {
  const nodes = new Map();
  const job = { id: "job", kind: "research", status, error: "响应超时，可恢复", payload: { thread_id: "thread" } };
  const state = { activeResearch: "job" };
  const calls = [];
  const sandbox = {
    state, api: async () => job,
    $: selector => {
      if (!nodes.has(selector)) nodes.set(selector, { hidden: true, disabled: true });
      return nodes.get(selector);
    },
    refreshJobs: async () => {}, refreshPapers: async () => {}, refreshSessions: async () => {},
    renderProgress: value => { sandbox.$("#research-progress").hidden = false; calls.push(value); },
    renderConversation: async () => {}, renderFolders: () => {}, renderScope: () => {},
    showView: () => {}, track: () => { throw new Error("已结束任务不应重新追踪"); },
  };
  const functions = vm.runInNewContext(`${actualFunction("finishJob")}\n${actualFunction("openJob")}\n({ finishJob, openJob });`, sandbox);
  return { ...functions, nodes, state, calls };
}

class ElementStub {
  constructor(tagName) {
    this.tagName = tagName;
    this.children = [];
    this.className = "";
    this.textContent = "";
    this.open = false;
  }
  append(...children) { this.children.push(...children); }
  get childElementCount() { return this.children.length; }
}

function processRenderer(mode) {
  const sandbox = {
    state: { thinkingDisplay: mode },
    document: { createElement: tagName => new ElementStub(tagName) },
    el: (tagName, className, text) => {
      const element = new ElementStub(tagName);
      element.className = className || "";
      if (text !== undefined) element.textContent = text;
      return element;
    },
  };
  return vm.runInNewContext(
    `${actualFunction("toolCallSummary")}\n${actualFunction("processSummary")}\n${actualFunction("processDisclosureState")}\n${actualFunction("renderTurnDetails")}\n({ processSummary, processDisclosureState, renderTurnDetails });`,
    sandbox,
  );
}

test("失败和中断后保留错误/重试面板，并恢复输入状态", async () => {
  for (const status of ["failed", "interrupted", "cancelled"]) {
    const ui = fixture(status);
    await ui.finishJob("job");
    assert.equal(ui.nodes.get("#research-progress").hidden, false);
    assert.equal(ui.nodes.get("#ask-button").disabled, false);
    assert.equal(ui.state.activeResearch, null);
    assert.equal(ui.calls[0].error, "响应超时，可恢复");
  }
});

test("已完成任务隐藏进度，并清理活动标记", async () => {
  const ui = fixture("completed");
  await ui.finishJob("job");
  assert.equal(ui.nodes.get("#research-progress").hidden, true);
  assert.equal(ui.state.activeResearch, null);
});

test("从历史打开失败任务时也展示失败反馈", async () => {
  const ui = fixture("failed");
  await ui.openJob("job");
  assert.equal(ui.nodes.get("#research-progress").hidden, false);
  assert.equal(ui.state.activeResearch, null);
});

test("研究过程默认呈现记录摘要并折叠原始文本与工具详情", () => {
  const renderer = processRenderer("summary");
  const events = [
    { kind: "reasoning", text: "服务返回的完整分析文本" },
    { kind: "tool_call", name: "search_papers", arguments: { query: "RAG" } },
    { kind: "tool_result", name: "search_papers", text: "找到两篇论文" },
  ];
  const container = new ElementStub("article");
  renderer.renderTurnDetails(container, events);

  const process = container.children[0];
  assert.equal(process.open, false);
  assert.match(renderer.processSummary(events), /1 次工具调用.*search_papers/);
  assert.equal(process.children[1].children[0].children[1].textContent, "服务返回的完整分析文本");
  assert.equal(process.children[1].children[1].open, false);
  assert.equal(process.children[1].children[2].open, false);
});

test("完整详情可默认展开，隐藏模式不创建推理或工具正文", () => {
  const events = [{ kind: "reasoning", text: "原始分析" }, { kind: "tool_call", name: "read_evidence", arguments: {} }];
  const fullContainer = new ElementStub("article");
  processRenderer("full").renderTurnDetails(fullContainer, events);
  assert.equal(fullContainer.children[0].open, true);

  const hiddenContainer = new ElementStub("article");
  processRenderer("hide").renderTurnDetails(hiddenContainer, events);
  assert.equal(hiddenContainer.childElementCount, 0);
});

test("流式重绘保留用户的展开状态，切换模式时应用新的默认状态", () => {
  const disclosure = processRenderer("summary").processDisclosureState;
  assert.equal(disclosure("full", false, true), false);
  assert.equal(disclosure("summary", true, true), true);
  assert.equal(disclosure("full", false, false), true);
  assert.equal(disclosure("summary", true, false), false);
});
