(() => {
  "use strict";
  const panel = document.getElementById("project-panel");
  const labels = { goal: "目标", constraint: "约束", progress: "进度", experiment: "实验", question: "问题", finding: "发现", decision: "决策", hypothesis: "假设", failure: "失败记录" };
  let generation = 0;

  function element(tag, text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function action(label, handler) {
    const button = element("button", label);
    button.type = "button";
    button.onclick = handler;
    return button;
  }

  // 只高亮去掉共同前后缀后剩余的区间，不对长段落做二次复杂度的对齐。
  function showChanges(container, original, current) {
    const a = Array.from(original), b = Array.from(current);
    const limit = Math.min(a.length, b.length);
    let start = 0, end = 0;
    while (start < limit && a[start] === b[start]) start++;
    while (end < limit - start && a[a.length - end - 1] === b[b.length - end - 1]) end++;
    for (const [title, chars] of [["首版摘录", a], ["本机当前段落", b]]) {
      const line = element("pre");
      const stop = chars.length - end;
      const mark = element("mark", chars.slice(start, stop).join(""));
      if (start === stop) mark.setAttribute("aria-label", "此处无文字");
      line.append(chars.slice(0, start).join(""), mark, chars.slice(stop).join(""));
      container.append(element("strong", title), line);
    }
  }

  function comparison(url, index, entry, thread) {
    const box = element("div");
    box.className = "project-compare";
    const result = element("div");
    result.setAttribute("aria-live", "polite");
    const check = action("对照本机段落", async () => {
      check.disabled = true;
      result.replaceChildren(element("p", "正在核对…"));
      try {
        const data = await api(url + "&compare=" + index);
        if (!panel.open || state.thread !== thread || !panel.contains(box)) return;
        const fresh = data.excerpts[0];
        const diff = fresh.comparison;
        if (!diff || fresh.chunk !== entry.chunk || fresh.text !== entry.text) {
          result.replaceChildren(element("p", "来源已变动，请刷新项目后重试。"));
          return;
        }
        const page = diff.page == null ? "" : " · 当前第 " + diff.page + " 页";
        result.replaceChildren(element("p", diff.state + page));
        if (typeof diff.current === "string") {
          result.append(element("small", "高亮从首处到末处差异，范围内可能包含相同文字。"));
          showChanges(result, entry.text, diff.current);
        }
      } catch {
        result.replaceChildren(element("p", "核对失败，请刷新后重试。"));
      } finally {
        check.disabled = false;
        check.textContent = "重新核对";
      }
    });
    box.append(check, result);
    return box;
  }

  function pageControls(body, scroll, frame, saved) {
    const scale = element("output", "100%");
    const hint = element("p");
    const outline = element("span");
    outline.className = "project-region";
    frame.append(outline);
    let zoom = 1;
    let drag = null;

    function draw(box) {
      outline.hidden = !box;
      if (!box) return;
      const [x, y, right, bottom] = box;
      Object.assign(outline.style, {left: x * 100 + "%", top: y * 100 + "%",
        width: (right - x) * 100 + "%", height: (bottom - y) * 100 + "%"});
    }
    function resize(value) {
      zoom = Math.max(1, Math.min(4, value));
      frame.style.width = zoom * 100 + "%";
      scale.textContent = Math.round(zoom * 100) + "%";
    }
    function focusBox(box) {
      const [x, y, right, bottom] = box;
      draw(box);
      const width = frame.clientWidth / zoom;
      const height = frame.clientHeight / zoom;
      resize(Math.min(scroll.clientWidth / (width * (right - x)),
        scroll.clientHeight / (height * (bottom - y))));
      scroll.scrollLeft = frame.clientWidth * (x + right) / 2 - scroll.clientWidth / 2;
      scroll.scrollTop = frame.clientHeight * (y + bottom) / 2 - scroll.clientHeight / 2;
    }
    function mode(active) {
      drag = null;
      frame.classList.toggle("selecting", active);
      select.setAttribute("aria-pressed", String(active));
      select.textContent = active ? "取消框选" : "框选放大";
      hint.textContent = active ? "在原页拖出矩形。选区只用于本次查看，不写入项目。" : "";
      draw(saved);
    }
    function point(event) {
      const rect = frame.getBoundingClientRect();
      const clamp = n => Math.min(1, Math.max(0, n));
      return [clamp((event.clientX - rect.left) / rect.width),
        clamp((event.clientY - rect.top) / rect.height)];
    }
    function selection(event) {
      const [x, y] = point(event);
      const [a, b] = drag.origin;
      return [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)];
    }
    frame.onpointerdown = event => {
      if (!frame.classList.contains("selecting") || event.button !== 0 || !event.isPrimary) return;
      event.preventDefault();
      frame.setPointerCapture(event.pointerId);
      drag = {id: event.pointerId, origin: point(event)};
    };
    frame.onpointermove = event => {
      if (drag?.id === event.pointerId) draw(selection(event));
    };
    frame.onpointerup = event => {
      if (drag?.id !== event.pointerId) return;
      const box = selection(event);
      mode(false);
      if ((box[2] - box[0]) * frame.clientWidth < 5 || (box[3] - box[1]) * frame.clientHeight < 5) return;
      focusBox(box);
      hint.textContent = "临时选区 · 点适宽恢复原页";
    };
    frame.onlostpointercapture = () => { if (drag) mode(false); };
    const select = action("框选放大", () => mode(!frame.classList.contains("selecting")));
    mode(false);
    body.replaceChildren(action("缩小", () => resize(zoom - 0.5)), scale,
      action("放大", () => resize(zoom + 0.5)), action("适宽", () => {
        mode(false);
        resize(1);
        scroll.scrollTo(0, 0);
      }), select);
    if (saved) body.append(action("定位选区", () => { mode(false); focusBox(saved); }));
    body.append(hint, scroll);
  }

  function pageReader(url, index, locator, thread) {
    const box = element("div");
    const body = element("div");
    body.setAttribute("aria-live", "polite");
    const label = "查看 PDF 第 " + locator.page + " 页";
    const open = action(label, async () => {
      if (body.querySelector("img")) {
        body.replaceChildren();
        open.textContent = label;
        return;
      }
      body.replaceChildren(element("p", "正在读取本机 PDF…"));
      open.disabled = true;
      try {
        const response = await fetch("/api" + url + "&preview=" + index, {
          headers: { "X-PaperTrail-Client": "1" }, cache: "no-store"
        });
        if (!response.ok) {
          body.replaceChildren(element("p", response.status === 409
            ? "PDF 与入库文件不符，已停止预览。" : "本机原页不可用，请检查论文是否仍在库中。"));
          return;
        }
        const blob = await response.blob();
        if (!panel.open || state.thread !== thread || !panel.contains(box)) return;
        const image = element("img");
        const source = URL.createObjectURL(blob);
        try {
          image.src = source;
          image.alt = "存档定位的 PDF 物理页 " + locator.page;
          await image.decode();
        } finally {
          URL.revokeObjectURL(source);
        }
        if (!panel.open || state.thread !== thread || !panel.contains(box)) return;
        const frame = element("div");
        frame.className = "project-sheet";
        const scroll = element("div");
        scroll.className = "project-scroll";
        scroll.tabIndex = 0;
        frame.append(image);
        scroll.append(frame);
        pageControls(body, scroll, frame, locator.region);
        open.textContent = "收起原页";
      } catch {
        body.replaceChildren(element("p", "原页读取失败，请重试。"));
      } finally {
        open.disabled = false;
      }
    });
    box.append(open, body);
    return box;
  }

  function record(item, thread) {
    const card = element("details");
    const summary = element("summary");
    summary.append(element("b", labels[item.kind] || item.kind), element("span", item.text),
      element("small", "v" + item.version));
    card.append(summary, element("pre", item.text), element("code", "/project history " + item.id));
    if (item.has_source) {
      const excerpts = element("div");
      excerpts.setAttribute("aria-live", "polite");
      const toggle = action("查看首版摘录", async () => {
        if (excerpts.childElementCount) {
          excerpts.replaceChildren();
          toggle.textContent = "查看首版摘录";
          return;
        }
        toggle.disabled = true;
        try {
          const url = "/sessions/" + encodeURIComponent(thread) + "/project?source=" + encodeURIComponent(item.id);
          const data = await api(url);
          if (!panel.open || state.thread !== thread || !panel.contains(card)) return;
          excerpts.append(element("p", "首版存档不验证后续修订。对照仅按同一论文与片段编号读取本机索引，不联网。"));
          if (!data.excerpts.length) excerpts.append(element("p", "没有存档摘录。"));
          for (const [index, entry] of data.excerpts.entries()) {
            const page = entry.page ? " · 第 " + entry.page + " 页" : "";
            excerpts.append(element("strong", entry.title + page),
              element("small", entry.chunk + " · " + entry.status));
            if (entry.text) excerpts.append(element("pre", entry.text));
            if (entry.comparable) excerpts.append(comparison(url, index, entry, thread));
            if (entry.preview) excerpts.append(pageReader(url, index, entry.preview, thread));
          }
          toggle.textContent = "收起摘录";
        } catch {
          toggle.textContent = "读取失败，重试";
        } finally {
          toggle.disabled = false;
        }
      });
      card.append(toggle, excerpts, element("code", "/project source " + item.id));
    }
    return card;
  }

  function studyCard(item, thread, onSaved) {
    const row = element("article");
    const title = element("strong", item.step + " · " + item.status);
    row.append(title, element("p", item.prompt));
    const card = record(item, thread);
    card.querySelector("summary span").textContent = item.kind === "question"
      ? item.text : "先回忆，再展开核对 · " + item.text.slice(0, 18) + (item.text.length > 18 ? "…" : "");
    const controls = element("div");
    controls.className = "study-controls";
    const note = element("p", item.evidence);
    for (const status of ["待复习", "已掌握", "待学习"]) {
      const button = action(status === "待学习" ? "重置自评" : status, async () => {
        if (!panel.contains(row) || state.thread !== thread) return;
        for (const control of controls.children) control.disabled = true;
        try {
          await api("/sessions/" + encodeURIComponent(thread) + "/project/learning", {
            id: item.id, version: item.version, expected: item.status, status
          });
          if (panel.open && panel.contains(row) && state.thread === thread) onSaved(status);
        } catch (err) {
          note.textContent = err.message + " 请刷新后核对自评。";
          for (const control of controls.children) control.disabled = control.dataset.status === item.status;
        }
      });
      button.dataset.status = status;
      button.disabled = status === item.status;
      controls.append(button);
    }
    card.append(note, controls);
    row.append(card);
    return row;
  }

  document.getElementById("project-open").onclick = () => {
    if (panel.open) return;
    const thread = state.thread;
    const heading = element("h2", "研究项目");
    heading.id = "project-heading";
    const top = element("div");
    const content = element("section");
    content.setAttribute("aria-live", "polite");
    const bottom = element("div");
    let page = 1;
    let studying = false;
    const mode = action("学习路线", () => {
      studying = !studying;
      mode.textContent = studying ? "返回记录" : "学习路线";
      load(1);
    });
    top.append(heading, mode, action("刷新", () => load(page)), action("关闭", () => panel.close()));
    panel.replaceChildren(top, element("p", "浏览不会发送给模型。条目可能含选篇范围外的摘录。自评仅保存在本机会话。"), content, bottom);
    panel.showModal();

    function guard() {
      if (!panel.open || !panel.contains(content)) return;
      if (state.thread !== thread) panel.close();
      else requestAnimationFrame(guard);
    }
    guard();

    async function load(number, notice = "") {
      const ticket = ++generation;
      heading.textContent = "研究项目";
      bottom.replaceChildren();
      if (!thread) {
        content.replaceChildren(element("p", "请先打开已有会话，再查看它绑定的研究项目。"));
        return;
      }
      content.replaceChildren(element("p", "正在读取项目…"));
      let result;
      try {
        result = await api("/sessions/" + encodeURIComponent(thread) + "/project?page=" + number + (studying ? "&view=learn" : ""));
      } catch {
        result = null;
      }
      if (!panel.open || generation !== ticket || thread !== state.thread) return;
      if (!result) {
        content.replaceChildren(element("p", "读取失败，请刷新重试。"));
        return;
      }
      const project = result.project;
      if (!project) {
        content.replaceChildren(element("p", "当前会话未绑定项目。在终端的同一会话中创建项目后刷新。"),
          element("code", "/project create 项目名称"));
        return;
      }
      if (number > project.pages) return load(1);
      page = number;
      heading.textContent = project.name;
      content.replaceChildren(element("small", "研究项目 · " + project.total + " 条 · 最近修订优先"));
      if (studying && project.total) {
        const stats = element("div");
        stats.className = "study-stats";
        const progress = element("progress");
        progress.max = project.total;
        progress.value = project.mastered;
        progress.setAttribute("aria-label", "自评已掌握");
        stats.append(element("strong", "自评已掌握 " + project.mastered + " / " + project.total),
          element("small", "待复习 " + project.retry + " · 版本更新 " + project.changed), progress);
        content.replaceChildren(stats);
        if (notice) content.append(element("p", notice));
        content.append(element("p", "优先复习和新修订。自评不代表证据已经核实。"));
        for (const item of project.items) {
          content.append(studyCard(item, thread, status => load(page, "已保存为「" + status + "」，路线已重新排序。")));
        }
      } else if (project.total) content.append(...project.items.map(item => record(item, thread)));
      else content.append(element("p", "项目中还没有记录。可在终端添加研究问题。"), element("code", "/project add 问题 研究内容"));
      content.scrollTop = 0;
      if (project.pages > 1) {
        if (page > 1) bottom.append(action("上一页", () => load(page - 1)));
        bottom.append(element("small", page + " / " + project.pages));
        if (page < project.pages) bottom.append(action("下一页", () => load(page + 1)));
      }
    }
    load(1);
  };

  panel.addEventListener("close", () => {
    if (panel.open) return;
    ++generation;
    panel.replaceChildren();
  });
})();
