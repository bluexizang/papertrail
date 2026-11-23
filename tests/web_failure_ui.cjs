// 通过真实页面控制函数检查失败状态；DOM 和 HTTP 为显式替身。
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");
const source = readFileSync(join(__dirname, "../papertrail/static/app.js"), "utf8");

function actualFunction(name) {
  const start = source.indexOf(`async function ${name}(`);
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
