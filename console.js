"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  wave: "M2 10v4m4-8v12m4-15v18m4-14v10m4-12v14m4-9v4",
  library: "M3 5v14M7 3v18m4-15v13m4-14 5 14",
  tools: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM17.5 14v7M14 17.5h7",
  globe: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2Q4 12 12 22Q20 12 12 2Z",
  cloud: "M6 19a4.5 4.5 0 1 1 0-9 6 6 0 1 1 12 1 4 4 0 0 1 0 8Z",
  app: "M2 5h20v13H2ZM8 22h8M12 18v4M2 9h20",
  terminal: "M5 4h14q3 0 3 3v10q0 3-3 3H5q-3 0-3-3V7q0-3 3-3M6 9l3 3-3 3m6 0h5",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 2.8q-1 .4-1 2M12 17h.01",
  sliders:
    "M3 7h4m5 0h9M3 17h9m5 0h4M12 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M17 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0",
  mic: "M9 5a3 3 0 1 1 6 0v7a3 3 0 1 1-6 0V5M5 10v2a7 7 0 0 0 14 0v-2M12 19v3",
  speaker: "M3 9h4l6-5v16l-6-5H3ZM16.5 9a4.5 4.5 0 0 1 0 6M19 5.8a8.8 8.8 0 0 1 0 12.4",
  refresh: "M20.5 10A8.6 8.6 0 0 0 5 7l-2 3m0-5v5h5M3.5 14A8.6 8.6 0 0 0 19 17l2-3m0 5v-5h-5",
  down: "M6 9l6 6 6-6",
  arrow: "M9 6l6 6-6 6",
  plus: "M5 12h14M12 5v14",
  message: "M21 12a9 9 0 0 1-12.7 8.2L3 21.5l1.2-5.1A9 9 0 1 1 21 12M8 10.5h8M8 14h5",
  bookmark: "M6 4q0-1 1-1h10q1 0 1 1v17l-6-4-6 4zM12 7v6M9 10h6",
  trash: "M3 6h18m-12 0V3h6v3M5 6l1 14q0 1 2 1h8q2 0 2-1l1-14M10 10v7m4-7v7",
  shield: "M12 2l8 3v6q0 7-8 11-8-4-8-11V5ZM8.5 12l2.5 2.5 4.8-5",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v4q0 2 2 2h12q2 0 2-2v-4",
  copy: "M10 8h9q2 0 2 2v9q0 2-2 2h-9q-2 0-2-2v-9q0-2 2-2M15 5V4q0-1-1-1H4q-1 0-1 1v10q0 1 1 1h1",
  stop: "M6 6h12v12H6Z",
  play: "M7 4l12 8-12 8z",
  layers: "M12 3 3 8l9 5 9-5-9-5ZM3 13l9 5 9-5M3 18l9 5 9-5",
  spark: "M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2Z",
};
function icon(el, key) {
  el.innerHTML =
    '<svg viewBox="0 0 24 24" aria-hidden="true" fill="' +
    (key === "stop" ? "currentColor" : "none") +
    '" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="' +
    paths[key] +
    '"/></svg>';
}
document.querySelectorAll("[data-i]").forEach((el) => icon(el, el.dataset.i));
function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
[3, 5, 9, 5, 12, 20, 10, 25, 36, 15, 25, 11, 18, 8, 13, 6, 4, 3].forEach((h) => {
  const bar = element("i");
  bar.style.height = h + "px";
  document.querySelector(".miniWave").append(bar);
});

const token = document.querySelector("meta[name=voice-token]").content;
const labels = {
  idle: "待机中",
  loading: "加载模型",
  warming: "模型预热中",
  listening: "正在聆听",
  hearing: "正在接收语音",
  speaking: "正在回复",
  preview: "合成试听中",
  reconnecting: "音频重连中",
  stopping: "正在停止",
};
const active = ["listening", "hearing", "speaking", "reconnecting"];
let state = null,
  online = false,
  page = "studio",
  serial = null,
  pending = false,
  sequence = 0;
let lastVoices = "",
  lastCards = "",
  lastReplies = "",
  lastLog = "",
  toastId,
  confirmAction,
  audio,
  audioButton;
const voiceName = (name) => (name && name !== "off" ? name : "自然音色（随机）");
function notice(text) {
  const modal = document.querySelector("dialog[open]");
  if (modal) {
    let err = modal.querySelector(".formError");
    if (!err) {
      err = element("div", "formError");
      modal.querySelector(".buttons").before(err);
    }
    err.textContent = text;
    return;
  }
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastId);
  toastId = setTimeout(() => ($("toast").hidden = true), 3600);
}
function navigate() {
  const target = location.hash.slice(1);
  page = ["studio", "library", "tools", "context", "logs"].includes(target) ? target : "studio";
  document.querySelectorAll("[data-page]").forEach((a) => {
    a.classList.toggle("active", a.dataset.page === page);
    $(a.dataset.page).hidden = a.dataset.page !== page;
  });
  if (state) render(state);
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", navigate);
navigate();
async function request(data) {
  const headers = { "X-Voice-Token": token };
  const options = { headers, signal: AbortSignal.timeout(data?.op === "import" ? 60000 : 12000) };
  if (data) {
    headers["Content-Type"] = "application/json";
    options.method = "POST";
    options.body = JSON.stringify(data);
  }
  const res = await fetch(data ? "/api/action" : "/api/state", options);
  if (!res.ok) throw Error((await res.json()).error || "操作失败");
  return data?.op === "reference" ? res.blob() : res.json();
}
function connection(ok) {
  if (ok !== online || !$("network").className) {
    online = ok;
    $("network").className = ok ? "ok" : "bad";
    $("network").replaceChildren(element("i"), ok ? "本地服务在线" : "服务未连接");
  }
}
async function sync() {
  const id = ++sequence;
  try {
    const data = await request();
    if (id !== sequence) return;
    connection(true);
    state = data;
    render(data);
  } catch (e) {
    if (id !== sequence) return;
    connection(false);
    $("start").disabled = true;
    $("error").hidden = false;
    $("error").textContent = "控制台未连接。请在 Mac 上双击 Console.command，再使用自动打开的页面。";
  }
}
async function act(data, message) {
  if (!online) {
    notice("请先连接本地服务");
    return false;
  }
  try {
    await request(data);
    await sync();
    if (message) notice(message);
    return true;
  } catch (e) {
    notice(e.message);
    await sync();
    return false;
  }
}
const pair = () => ({
  input: $("input").value === "" ? null : +$("input").value,
  output: $("output").value === "" ? null : +$("output").value,
});
async function refreshDevices(announce = false) {
  $("refresh").disabled = true;
  try {
    const { devices } = await request({ op: "devices" });
    for (const [id, key, index] of [
      ["input", "mic", 0],
      ["output", "speaker", 1],
    ]) {
      const select = $(id);
      const old = state?.running ? (state.pair?.[index] ?? "") : select.value;
      select.replaceChildren(new Option("跟随系统默认", ""));
      for (const d of devices.filter((row) => row[key] > 0)) select.add(new Option(d.name, d.id));
      select.value = String(old);
      if (select.selectedIndex < 0) select.selectedIndex = 0;
    }
    if (announce)
      notice(devices.length ? "设备列表已更新" : "未检测到设备，请检查 Mac 音频设置和终端权限");
  } catch (e) {
    if (announce) notice(e.message);
  } finally {
    $("refresh").disabled = false;
  }
}
function clock(value) {
  const pad = (v) => String(v).padStart(2, "0");
  return (
    (value >= 3600 ? pad(Math.floor(value / 3600)) + ":" : "") +
    pad(Math.floor(value / 60) % 60) +
    ":" +
    pad(value % 60)
  );
}
function render(s) {
  const ready = active.includes(s.phase),
    busy = s.running && !ready;
  const current = s.running && s.phase !== "preview" ? s.voice : s.default;
  const toolJob = s.jobs.find((j) => j.origin === "voice" && ["pending", "running"].includes(j.status));
  const phase = toolJob
    ? toolJob.status === "pending"
      ? "等待工具审批"
      : "正在执行工具"
    : labels[s.phase] || s.phase;
  renderTools(s);
  renderContext(s);
  $("error").hidden = !s.error;
  $("error").textContent = s.error;
  $("stage").classList.toggle("on", s.running);
  $("phase").textContent = $("logStatus").textContent = phase;
  $("liveBanner").hidden = !s.running || page === "studio";
  $("miniStatus").textContent = phase + " · " + voiceName(s.voice);
  $("timer").textContent = clock(s.elapsed);
  $("start").disabled = !online || pending || s.phase === "stopping";
  $("start").lastElementChild.textContent = s.running
    ? s.phase === "preview"
      ? "停止试听"
      : "停止对话"
    : "开始对话";
  const symbol = s.running ? "stop" : "mic";
  if ($("start").firstElementChild.dataset.i !== symbol) {
    $("start").firstElementChild.dataset.i = symbol;
    icon($("start").firstElementChild, symbol);
  }
  $("hint").textContent = toolJob
    ? toolJob.title + " · 可随时插话取消"
    : s.pending
      ? "本轮结束后切换到 " + voiceName(s.pending)
      : ready
        ? (s.route || "本机音频") + (s.latency != null ? " · 首音 " + s.latency + " ms" : "")
        : busy
          ? s.phase === "preview"
            ? "试听会从所选扬声器播放"
            : "请稍候，首次启动可能需要一些时间"
          : "开始后可直接说话，随时插话打断";
  $("privacy").hidden = !s.running || s.phase === "preview";
  $("aec").disabled = s.running;
  if (s.running && s.phase !== "preview") {
    $("aec").checked = s.aec;
    ["input", "output"].forEach((id, i) => {
      const value = String(s.pair[i] ?? "");
      if ($(id).value !== value && [...$(id).options].some((o) => o.value === value)) $(id).value = value;
    });
  }
  $("input").disabled = $("output").disabled = busy;
  $("voice").disabled = busy || !!s.pending;
  $("save").disabled = !ready || !s.can_save || s.phase === "speaking";
  $("clear").disabled = !s.replies.length;
  $("count").textContent = s.replies.length;
  const voices = JSON.stringify(s.voices);
  if (voices !== lastVoices) {
    lastVoices = voices;
    $("voice").replaceChildren(new Option(voiceName("off"), "off"));
    s.voices.forEach((v) => $("voice").add(new Option(v.name, v.name)));
    $("total").textContent = s.voices.length + " 个自定义音色";
    $("emptyLib").hidden = !!s.voices.length;
  }
  if ($("voice").value !== (s.pending || current)) $("voice").value = s.pending || current;
  const key = JSON.stringify([voices, current, busy, s.running, s.pending]);
  if (key !== lastCards) {
    lastCards = key;
    stopAudio();
    $("cards").replaceChildren(...[{ name: "off" }, ...s.voices].map((v) => card(v, s, current, busy)));
  }
  const replies = JSON.stringify(s.replies);
  if (replies !== lastReplies) {
    lastReplies = replies;
    $("empty").hidden = !!s.replies.length;
    $("replies").hidden = !s.replies.length;
    $("replies").replaceChildren(
      ...s.replies
        .slice()
        .reverse()
        .map((r) => {
          const row = element("div", "reply"),
            av = element("div", "avatar"),
            text = element("div");
          icon(av, "wave");
          text.append(
            element("strong", "", voiceName(r.voice)),
            element("time", "", r.at),
            element("p", "", r.text),
          );
          row.append(av, text);
          return row;
        }),
    );
  }
  const logs = s.logs.join("\n") || "暂无运行日志。开始对话或合成试听后，日志会显示在这里。";
  if (logs !== lastLog) {
    lastLog = logs;
    $("log").textContent = logs;
    $("log").scrollTop = $("log").scrollHeight;
  }
  $("copy").disabled = !s.logs.length;
  if (serial !== null && serial !== s.serial) notice(s.notice);
  serial = s.serial;
}
function stopAudio() {
  if (audio) {
    audio.pause();
    URL.revokeObjectURL(audio.src);
    audio = null;
    audioButton.textContent = "原声";
    audioButton = null;
  }
}
async function original(name, btn) {
  const same = audioButton === btn;
  stopAudio();
  if (same) return;
  try {
    const clip = await request({ op: "reference", name });
    if (!btn.isConnected) return;
    stopAudio();
    audio = new Audio(URL.createObjectURL(clip));
    audioButton = btn;
    btn.textContent = "停止";
    audio.onended = stopAudio;
    await audio.play();
  } catch (e) {
    stopAudio();
    notice(e.message);
  }
}
function card(v, s, current, busy) {
  const name = v.name,
    chosen = name === current;
  const box = element("article", chosen ? "card chosen" : "card"),
    row = element("div", "row");
  const av = element("div", "avatar"),
    info = element("div"),
    buttons = element("div", "actions");
  icon(av, "wave");
  info.append(
    element("h2", "", voiceName(name)),
    element("p", "", name === "off" ? "内置模式 · 不使用参考录音" : v.seconds + " 秒 · 本地参考录音"),
  );
  row.append(av, info);
  if (name !== "off") {
    const del = element("button", "icon");
    icon(del, "trash");
    del.title = "删除 " + name;
    del.setAttribute("aria-label", del.title);
    del.disabled = s.running && (chosen || s.pending === name);
    del.onclick = () =>
      confirmBox(
        "删除音色「" + name + "」？",
        "将删除音色库内的录音副本和原文，无法撤销。原始导入文件会保留。",
        () => act({ op: "delete", name }),
      );
    row.append(del);
    const ref = element("button", "outline", "原声");
    ref.onclick = () => original(name, ref);
    buttons.append(ref);
  }
  const preview = element("button", "outline", "合成试听");
  preview.disabled = s.running;
  preview.onclick = () => {
    stopAudio();
    act({ op: "preview", name, ...pair() });
  };
  const use = element(
    "button",
    chosen ? "outline" : "primary",
    chosen ? (s.running ? "使用中" : "当前默认") : "使用音色",
  );
  use.disabled = chosen || busy || !!s.pending;
  use.onclick = () => choose(name);
  buttons.append(preview, use);
  box.append(row, buttons);
  return box;
}
function choose(name) {
  return act({ op: "choose", name }, state?.running ? "已提交音色切换" : "已设为默认音色");
}
$("voice").onchange = (e) => choose(e.target.value);
$("input").onchange = $("output").onchange = async () => {
  if (state?.running && !(await act({ op: "route", ...pair() }, "正在切换设备"))) await refreshDevices();
};
$("refresh").onclick = () => refreshDevices(true);
$("start").onclick = async () => {
  if (!state || pending) return;
  pending = true;
  $("start").disabled = true;
  stopAudio();
  try {
    if (state.running) await act({ op: "stop" });
    else
      await act({
        op: "start",
        name: $("voice").value,
        aec: $("aec").checked,
        eager: $("eager").checked,
        buffer: Number($("buffer").value) / 1000,
        ...pair(),
      });
  } finally {
    pending = false;
    if (online) render(state);
  }
};
$("stopMini").onclick = () => act({ op: "stop" });
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(lastLog);
    notice("日志已复制");
  } catch {
    notice("请在日志区域手动选择并复制");
  }
};
function openModal(id) {
  const d = $(id);
  d.querySelector(".formError")?.remove();
  if (id === "prefs") readPrefs();
  if (id === "addModal") {
    $("upload").reset();
    $("filename").textContent = "拖入录音或点击选择";
  }
  if (id === "saveModal") $("saveForm").reset();
  d.showModal();
}
document
  .querySelectorAll("[data-open]")
  .forEach((btn) => (btn.onclick = () => openModal(btn.dataset.open)));
document
  .querySelectorAll("[data-close]")
  .forEach((btn) => (btn.onclick = () => btn.closest("dialog").close()));
function confirmBox(title, text, fn) {
  $("confirmTitle").textContent = title;
  $("confirmText").textContent = text;
  confirmAction = fn;
  openModal("confirm");
}
$("clear").onclick = () =>
  confirmBox("清空回复列表？", "只清除此处显示的回复，不重置模型上下文或运行日志。", () =>
    act({ op: "clear" }),
  );
$("confirmForm").onsubmit = (e) => {
  e.preventDefault();
  $("confirm").close();
  confirmAction();
};
function readPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem("rv-prefs") || "{}");
    $("buffer").value = p.buffer ?? 90;
    $("eager").checked = p.eager ?? true;
    if (!state?.running) $("aec").checked = localStorage.getItem("rv-aec") !== "false";
  } catch {}
  $("ms").textContent = $("buffer").value + " ms";
}
$("preferences").onsubmit = (e) => {
  e.preventDefault();
  try {
    localStorage.setItem(
      "rv-prefs",
      JSON.stringify({ buffer: $("buffer").value, eager: $("eager").checked }),
    );
  } catch {}
  $("prefs").close();
  notice("偏好已更新，下次启动对话生效");
};
$("prefs").onclose = readPrefs;
$("aec").onchange = () => {
  try {
    localStorage.setItem("rv-aec", String($("aec").checked));
  } catch {}
};
$("buffer").oninput = () => ($("ms").textContent = $("buffer").value + " ms");
$("resetPrefs").onclick = () => {
  $("eager").checked = true;
  $("buffer").value = 90;
  $("buffer").oninput();
};
readPrefs();
$("file").onchange = () => ($("filename").textContent = $("file").files[0]?.name || "拖入录音或点击选择");
$("drop").ondragover = () => $("drop").classList.add("drag");
$("drop").ondragleave = $("drop").ondrop = () => $("drop").classList.remove("drag");
function file64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(Error("读取录音失败"));
    reader.readAsDataURL(file);
  });
}
$("upload").onsubmit = async (e) => {
  e.preventDefault();
  const btn = e.submitter,
    form = new FormData(e.target),
    file = form.get("file");
  if (!file.size || file.size > 25 * 1024 * 1024) return notice("文件不能为空或超过 25 MB");
  btn.disabled = true;
  btn.textContent = "正在导入…";
  try {
    await request({
      op: "import",
      ext: file.name.split(".").pop(),
      name: form.get("name").trim(),
      text: form.get("text"),
      audio: await file64(file),
    });
    $("addModal").close();
    await sync();
    notice("已导入，可试听或设为默认音色");
  } catch (err) {
    notice(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "导入音色";
  }
};
$("saveForm").onsubmit = async (e) => {
  e.preventDefault();
  if (await act({ op: "save", name: new FormData(e.target).get("name").trim() })) {
    $("saveModal").close();
    notice("已提交保存");
  }
};
let toolsKey = "",
  jobsKey = "";
const toolIcons = {
  weather: "cloud",
  web_search: "globe",
  news_search: "message",
  open_app: "app",
  set_volume: "speaker",
  ask_expert: "spark",
};
const jobLabels = {
  pending: "等待审批",
  running: "执行中",
  denied: "已拒绝",
  cancelled: "已取消",
  timeout: "已超时",
  success: "已完成",
  error: "失败",
};

function searchDestination(source) {
  return source === "DuckDuckGo → Bing" ? "先查 DuckDuckGo，未获取结果时将同一查询词发给 Bing。" : "查询词将发给 " + source + "。";
}

function toolRow(t) {
  const row = element("div", "toolRow"),
    av = element("div", "avatar"),
    info = element("div");
  icon(av, toolIcons[t.name] || "tools");
  info.append(
    element("strong", "", t.title),
    element("small", "", t.source + " · " + t.timeout + " 秒超时"),
  );
  const policy = element("select");
  policy.setAttribute("aria-label", t.title + "权限");
  policy.add(new Option("自动允许", "auto"));
  policy.add(new Option("每次询问", "ask"));
  policy.add(new Option("停用", "off"));
  policy.value = t.policy;
  policy.onchange = async () => {
    const next = policy.value;
    policy.value = t.policy;
    policy.disabled = true;
    await act({ op: "tool_policy", name: t.name, policy: next });
    policy.disabled = false;
  };
  row.append(av, info, policy);
  return row;
}

function toolFields() {
  const target = $("toolInputs"),
    name = $("testName").value;
  const t = state.tools.find((v) => v.name === name);
  target.replaceChildren();
  $("testTool").querySelector("button").disabled = !t;
  if (!t) return;
  const field = element("label");
  if (name === "set_volume") {
    const mode = element("select"),
      input = element("input");
    mode.setAttribute("aria-label", "调节方式");
    mode.add(new Option("设置为百分比", "level"));
    mode.add(new Option("增减百分点", "delta"));
    mode.name = "mode";
    input.type = "number";
    input.setAttribute("aria-label", "音量值");
    input.required = true;
    input.name = "volume";
    input.max = 100;
    mode.onchange = () => {
      input.min = mode.value === "level" ? 0 : -100;
      input.placeholder = mode.value === "level" ? "0 至 100" : "−100 至 100";
      input.value = "";
    };
    mode.onchange();
    field.className = "volumeFields";
    field.append(mode, input);
  } else if (name === "ask_expert") {
    const q = element("textarea"),
      ctxInput = element("input");
    q.name = "question";
    q.rows = 3;
    q.required = true;
    q.maxLength = 2000;
    q.placeholder = "输入需要深度推理或分析的复杂问题";
    q.setAttribute("aria-label", q.placeholder);
    ctxInput.type = "text";
    ctxInput.name = "context";
    ctxInput.maxLength = 2000;
    ctxInput.placeholder = "可选：补充背景信息";
    ctxInput.setAttribute("aria-label", ctxInput.placeholder);
    field.className = "expertFields";
    field.append(q, ctxInput);
  } else if (!Object.hasOwn(toolIcons, name)) {
    const box = element("textarea");
    box.name = "args";
    box.rows = 3;
    box.value = "{}";
    field.append("JSON 参数", box);
    const details = element("details");
    details.append(
      element("summary", "", "查看参数说明"),
      element("p", "", t.description),
      element("code", "", JSON.stringify(t.parameters, null, 2)),
    );
    target.append(details);
  } else {
    const input = element("input");
    input.type = "text";
    input.name = Object.keys(t.parameters.properties)[0];
    input.maxLength = t.parameters.properties[input.name].maxLength;
    input.required = true;
    input.placeholder = {
      weather: "城市，如上海",
      news_search: "新闻主题，如科技",
      web_search: "想查询的实时信息",
      open_app: "应用名称，如 Safari",
    }[name];
    input.setAttribute("aria-label", input.placeholder);
    field.append(input);
  }
  target.append(field);
}
$("testName").onchange = toolFields;
$("testTool").onsubmit = async (event) => {
  event.preventDefault();
  const name = $("testName").value;
  const data = new FormData(event.target);
  let args;
  try {
    if (name === "set_volume") args = { [data.get("mode")]: Number(data.get("volume")) };
    else if (name === "ask_expert") {
      args = { question: String(data.get("question") || "").trim() };
      const extra = String(data.get("context") || "").trim();
      if (extra) args.context = extra;
    } else if (!Object.hasOwn(toolIcons, name)) args = JSON.parse(data.get("args"));
    else args = Object.fromEntries(data);
  } catch {
    return notice("请填写有效的 JSON 对象。");
  }
  const button = event.target.querySelector("button");
  button.disabled = true;
  await act({ op: "tool_run", name, args });
  button.disabled = !$("testName").value;
};

function decision(j, action, title, primary = false) {
  const btn = element("button", (primary ? "primary" : "outline") + " small", title);
  btn.onclick = async () => {
    btn.disabled = true;
    await act({ op: "tool_decide", id: j.id, decision: action });
    btn.disabled = false;
  };
  return btn;
}
function jobArgs(j) {
  if (!Object.hasOwn(toolIcons, j.name)) return j.name + " " + JSON.stringify(j.args);
  if (j.name === "set_volume")
    return j.args.delta != null ? "增减 " + j.args.delta + " 个百分点" : "设为 " + j.args.level + "%";
  if (j.name === "ask_expert") return j.args.question || "";
  return Object.values(j.args).join(" ");
}
function jobTitle(j) {
  const who = j.origin === "voice" ? "语音" : j.origin === "delegate" ? "专家" : "测试";
  return who + " · " + j.title;
}
function approval(j) {
  const row = element("article", "approve"),
    info = element("div"),
    buttons = element("div", "actions");
  const av = element("div", "avatar");
  icon(av, "shield");
  const srcLabel = j.origin === "voice" ? "语音请求" : j.origin === "delegate" ? "专家代理请求" : "手动测试";
  info.append(
    element("strong", "", "允许本次" + j.title + "？"),
    element("p", "", srcLabel + " · " + jobArgs(j)),
  );
  if (j.name === "web_search") info.append(element("p", "", searchDestination(j.source)));
  buttons.append(decision(j, "deny", "拒绝"), decision(j, "approve", "允许一次", true));
  row.append(av, info, buttons);
  return row;
}
function jobRow(j) {
  const row = element("div", "job"),
    head = element("div", "row");
  head.append(
    element("strong", "", jobTitle(j)),
    element("span", "tag " + j.status, jobLabels[j.status]),
  );
  if (j.status === "running") head.append(decision(j, "cancel", "取消"));
  row.append(
    head,
    element(
      "small",
      "",
      [j.at, j.elapsed_ms == null ? "" : (j.elapsed_ms / 1000).toFixed(1) + " 秒", jobArgs(j)]
        .filter(Boolean)
        .join(" · "),
    ),
  );
  const r = j.result;
  if (!r) return row;
  if (["web_search", "news_search"].includes(j.name) && r.items) {
    row.append(element("small", "", "来源 · " + r.source + (r.fallback ? "（" + r.fallback + "，已切换）" : "")));
    for (const item of r.items) {
      const a = element("a", "", item.title);
      if (/^https?:\/\//i.test(item.url)) {
        a.href = item.url;
        a.target = "_blank";
        a.rel = "noreferrer noopener";
      }
      row.append(a, element("small", "", item.date || item.snippet));
    }
  } else if (j.name === "weather" && r.forecast) {
    row.append(element("p", "", r.location + " · " + r.sky + " " + r.current + "°C"));
    const details = element("details");
    details.append(element("summary", "", "七天预报 · Open-Meteo"));
    for (const d of r.forecast)
      details.append(element("p", "", d.date + "　" + d.sky + "　" + d.low + " 至 " + d.high + "°C"));
    row.append(details);
  } else if (j.name === "ask_expert" && (r.answer || r.text)) {
    const acts = Array.isArray(r.actions) && r.actions.length
      ? "调用 " + r.actions.map((a) => a.name).join(" → ")
      : "";
    const meta = [
      r.source,
      r.steps > 1 ? r.steps + " 步" : "",
      acts,
      r.reasoning_tokens ? "思考 " + r.reasoning_tokens + " tok" : "",
    ]
      .filter(Boolean)
      .join(" · ");
    if (meta) row.append(element("small", "", meta));
    row.append(element("p", "", r.answer || r.text));
  } else row.append(element("p", "", r.message || r.error || r.text || JSON.stringify(r)));
  return row;
}
function renderTools(s) {
  $("mcpState").textContent = s.mcp.text;
  $("connectMcp").disabled = s.running || s.mcp.phase === "connecting";
  $("connectMcp").textContent = s.mcp.phase === "ready" ? "重新连接" : "连接服务";
  const key = JSON.stringify(s.tools);
  if (key !== toolsKey) {
    toolsKey = key;
    const old = $("testName").value,
      enabled = s.tools.filter((t) => t.policy !== "off");
    $("toolList").replaceChildren(...s.tools.map(toolRow));
    $("toolTotal").textContent = enabled.length + " / " + s.tools.length + " 已启用";
    $("testName").replaceChildren(...enabled.map((t) => new Option(t.title + " · " + t.source, t.name)));
    if (enabled.some((t) => t.name === old)) $("testName").value = old;
    else toolFields();
  }
  const jobs = JSON.stringify(s.jobs);
  if (jobs !== jobsKey) {
    jobsKey = jobs;
    const pending = s.jobs.filter((j) => j.status === "pending");
    $("approvals").hidden = !pending.length;
    $("approvals").replaceChildren(...pending.map(approval));
    $("jobTotal").textContent = s.jobs.length;
    $("clearTools").disabled = !s.jobs.some((j) => !["pending", "running"].includes(j.status));
    $("toolHistory").replaceChildren(
      ...(s.jobs.length ? s.jobs.map(jobRow) : [element("div", "noJobs", "还没有调用记录")]),
    );
  }
}
$("clearTools").onclick = () => act({ op: "tool_clear" });
$("connectMcp").onclick = () => act({ op: "mcp_connect" });

let lastPresetsKey = "",
  lastConfigKey = "",
  lastDelegateKey = "",
  lastMemoriesKey = "",
  lastHarnessKey = "",
  lastTracesKey = "",
  lastStaticPrompt = null,
  lastDynamicContext = null,
  lastCompactedSummary = null,
  configDirty = false,
  delegateDirty = false;

const harnessStateLabels = {
  idle: ["待机", ""],
  listening: ["聆听中", "info"],
  drafting: ["生成草稿", "warn"],
  waiting_tool: ["等待工具", "warn"],
  resuming_tool: ["处理工具结果", "warn"],
  speaking: ["回复中", "success"],
  compacting: ["压缩中", "warn"],
  error: ["异常", "error"],
};
const prefixCacheLabels = {
  hit: ["SSD 命中", "hit"],
  built: ["已建缓存", "built"],
  pending: ["待建立", ""],
};
const evalPhaseLabels = {
  idle: ["未运行", ""],
  running: ["运行中", "running"],
  ready: ["全部通过", "success"],
  failed: ["存在失败", "failed"],
  error: ["执行异常", "error"],
};

function presetList(raw) {
  if (Array.isArray(raw)) return raw;
  if (raw && typeof raw === "object") return Object.values(raw);
  return [];
}
function updatePresetHint() {
  const presets = presetList(state?.context?.presets);
  const chosen = presets.find((p) => p.id === $("presetSelect").value);
  $("presetHint").textContent = chosen?.summary || "";
}
function memoryRow(text, index) {
  const row = element("div", "memoryRow");
  row.append(element("span", "memoryText", text));
  const del = element("button", "icon");
  del.type = "button";
  icon(del, "trash");
  del.title = "删除该条记忆";
  del.setAttribute("aria-label", del.title);
  del.onclick = async () => {
    del.disabled = true;
    await act({ op: "memory_delete", index }, "已删除记忆");
    del.disabled = false;
  };
  row.append(del);
  return row;
}
function harnessScenarioRow(row) {
  const item = element("div", "harnessRow"),
    head = element("div", "row"),
    meta = element("div", "harnessMeta");
  const title = row.title || row.id || "未命名场景";
  const label = row.category ? "[" + row.category + "] " + title : title;
  head.append(element("strong", "", label));
  meta.append(
    element("small", "", (row.duration_ms ?? 0) + " ms"),
    element("span", "tag " + (row.ok ? "success" : "error"), row.ok ? "通过" : "失败"),
  );
  head.append(meta);
  item.append(head);
  if (row.error) item.append(element("small", "harnessErr", String(row.error)));
  return item;
}
function traceRow(t) {
  const row = element("div", "traceRow"),
    head = element("div", "traceHead");
  head.append(
    element("strong", "", "轮次 #" + (t.turn_id ?? "?")),
    element("time", "", t.at || ""),
  );
  if (t.ttfa_ms != null) head.append(element("span", "tag info", "首音 " + Math.round(t.ttfa_ms) + " ms"));
  if (t.context_tokens != null)
    head.append(element("span", "tag", Number(t.context_tokens).toLocaleString() + " tok"));
  if (t.interrupted) head.append(element("span", "tag warn", "被打断"));
  if (t.compacted) head.append(element("span", "tag info", "已压缩"));
  if (t.error) head.append(element("span", "tag error", "错误"));
  row.append(head);
  if (Array.isArray(t.tool_calls) && t.tool_calls.length) {
    const pills = element("div", "toolPills");
    for (const tc of t.tool_calls) {
      const parts = [tc.name || "tool"];
      if (tc.elapsed_ms != null) parts.push(Math.round(tc.elapsed_ms) + "ms");
      if (tc.status && tc.status !== "success") parts.push(tc.status);
      pills.append(element("span", "tag toolPill", parts.join(" · ")));
    }
    row.append(pills);
  }
  if (t.spoken) {
    const excerpt = t.spoken.length > 220 ? t.spoken.slice(0, 220) + "…" : t.spoken;
    row.append(element("p", "traceSpoken", excerpt));
  }
  if (t.error) row.append(element("small", "harnessErr", String(t.error)));
  return row;
}
function renderContext(s) {
  const c = s.context;
  const badge = $("studioContextBadge");
  if (!c) {
    badge.hidden = true;
    return;
  }
  const tokens = Number(c.context_tokens || 0);
  const maxTokens = Math.max(1, Number(c.max_context_tokens || 12000));
  const ratio = typeof c.usage_ratio === "number" ? c.usage_ratio : tokens / maxTokens;
  const pct = Math.min(100, Math.round(ratio * 100));
  const levelClass = c.needs_compaction || ratio > 0.75 ? " alert" : c.warn || ratio > 0.6 ? " warn" : "";
  if (s.running && s.phase !== "preview") {
    badge.hidden = false;
    badge.textContent = "上下文 " + tokens.toLocaleString() + " / " + maxTokens.toLocaleString();
    badge.className = "model contextBadge" + levelClass;
  } else {
    badge.hidden = true;
  }

  const presets = presetList(c.presets);
  const currentPreset = presets.find((p) => p.id === c.preset);
  $("contextSummaryTag").textContent =
    (currentPreset ? currentPreset.title : c.preset || "default") +
    " · " +
    tokens.toLocaleString() +
    " / " +
    maxTokens.toLocaleString() +
    " tokens";

  const h = s.harness || {};
  const [hLabel, hCls] = harnessStateLabels[h.state] || [h.state || "待机", ""];
  $("harnessStateTag").textContent = hLabel;
  $("harnessStateTag").className = "tag" + (hCls ? " " + hCls : "");

  $("contextTokensText").textContent = tokens.toLocaleString() + " / " + maxTokens.toLocaleString() + " tokens";
  $("contextPctText").textContent = pct + "%";
  $("contextBudgetFill").style.width = pct + "%";
  $("contextBudgetFill").className = "budgetFill" + levelClass;

  const [pLabel, pCls] = prefixCacheLabels[c.prefix_cache_status] || [c.prefix_cache_status || "待建立", ""];
  $("prefixCacheTag").textContent = pLabel;
  $("prefixCacheTag").className = "tag" + (pCls ? " " + pCls : "");
  $("compactionsTag").textContent = String(c.compactions ?? 0);
  $("tokenSplitText").textContent =
    "静态 " +
    Number(c.static_prefix_tokens || 0).toLocaleString() +
    " · 动态 " +
    Number(c.dynamic_context_tokens || 0).toLocaleString();
  $("harnessCounters").textContent =
    "轮次 " +
    (h.turns ?? c.turns_recorded ?? 0) +
    " · 工具调用 " +
    (h.tool_calls_total ?? 0) +
    " · 打断 " +
    (h.interruptions ?? 0) +
    " · 错误 " +
    (h.errors ?? 0);

  const staticPrompt = c.rendered_static_prompt || "";
  if (staticPrompt !== lastStaticPrompt) {
    lastStaticPrompt = staticPrompt;
    $("staticPromptPreview").textContent = staticPrompt || "（空）";
  }
  const dynamicCtx = c.rendered_dynamic_context || "";
  if (dynamicCtx !== lastDynamicContext) {
    lastDynamicContext = dynamicCtx;
    $("dynamicContextPreview").textContent = dynamicCtx || "（暂无动态上下文）";
  }
  const summaryText = c.compacted_summary || "";
  if (summaryText !== lastCompactedSummary) {
    lastCompactedSummary = summaryText;
    $("compactedSummaryBlock").hidden = !summaryText;
    $("compactedSummaryPreview").textContent = summaryText;
  }

  const presetsKey = JSON.stringify(presets.map((p) => [p.id, p.title, p.summary]));
  if (presetsKey !== lastPresetsKey) {
    lastPresetsKey = presetsKey;
    const prev = $("presetSelect").value;
    $("presetSelect").replaceChildren(...presets.map((p) => new Option(p.title || p.id, p.id)));
    if (presets.some((p) => p.id === prev)) $("presetSelect").value = prev;
    else $("presetSelect").value = c.preset || "default";
    updatePresetHint();
  }

  const configKey = JSON.stringify([
    c.preset,
    c.custom_instructions,
    c.max_context_tokens,
    c.compact_threshold,
    c.max_tool_steps,
    c.trace_enabled,
  ]);
  const form = $("contextConfigForm");
  if (configKey !== lastConfigKey && !configDirty && !form.contains(document.activeElement)) {
    lastConfigKey = configKey;
    $("presetSelect").value = c.preset || "default";
    $("customInstructions").value = c.custom_instructions || "";
    $("maxContextTokens").value = c.max_context_tokens ?? 12000;
    $("compactThresholdPct").value = Math.round((c.compact_threshold ?? 0.75) * 100);
    $("maxToolSteps").value = c.max_tool_steps ?? 2;
    $("traceEnabled").checked = c.trace_enabled !== false;
    updatePresetHint();
  }
  $("configDirtyHint").hidden = !configDirty;

  const memories = Array.isArray(c.memories) ? c.memories : [];
  const memKey = JSON.stringify(memories);
  if (memKey !== lastMemoriesKey) {
    lastMemoriesKey = memKey;
    $("memoryTotal").textContent = String(memories.length);
    $("clearMemories").disabled = !memories.length;
    $("memoryList").replaceChildren(
      ...(memories.length ? memories.map(memoryRow) : [element("div", "noJobs", "还没有保存长期记忆")]),
    );
  }

  const ev = s.harness_eval || { phase: "idle", text: "尚未运行离线评测", report: null };
  const [evLabel, evCls] = evalPhaseLabels[ev.phase] || [ev.phase || "未运行", ""];
  $("harnessEvalBadge").textContent = evLabel;
  $("harnessEvalBadge").className = "tag" + (evCls ? " " + evCls : "");
  $("harnessEvalText").textContent = ev.text || "尚未运行离线评测";
  $("runHarness").disabled = !online || ev.phase === "running";
  $("runHarness").lastElementChild.textContent = ev.phase === "running" ? "运行中…" : "运行离线 Harness";
  const reportKey = JSON.stringify(ev.report || null);
  if (reportKey !== lastHarnessKey) {
    lastHarnessKey = reportKey;
    const rows = Array.isArray(ev.report?.results) ? ev.report.results : [];
    $("harnessResults").replaceChildren(...rows.map(harnessScenarioRow));
  }

  const traces = Array.isArray(s.traces) ? s.traces : [];
  const tracesKey = JSON.stringify(traces);
  if (tracesKey !== lastTracesKey) {
    lastTracesKey = tracesKey;
    $("traceTotal").textContent = String(traces.length);
    $("traceList").replaceChildren(
      ...(traces.length
        ? traces.slice().reverse().map(traceRow)
        : [element("div", "noJobs", "开始对话后，每轮执行追踪会显示在这里")]),
    );
  }

  const d = s.delegate;
  if (d) {
    const statusLabel = d.configured ? "已就绪" : d.enabled ? "配置不完整" : "未启用";
    const statusCls = d.configured ? "success" : d.enabled ? "warn" : "";
    $("delegateStatusTag").textContent = statusLabel;
    $("delegateStatusTag").className = "tag" + (statusCls ? " " + statusCls : "");
    $("delegateKeyHint").textContent = d.has_api_key ? "已保存：" + (d.api_key_masked || "***") : "未设置";
    $("clearDelegateKey").hidden = !d.has_api_key;
    const dKey = JSON.stringify([
      d.enabled,
      d.base_url,
      d.model,
      d.protocol,
      d.max_tokens,
      d.routing_mode,
      d.enable_tools,
      d.max_agent_steps,
      d.filler_enabled,
      d.filler_text,
      d.has_api_key,
      d.api_key_masked,
    ]);
    const dForm = $("delegateForm");
    if (dKey !== lastDelegateKey && !delegateDirty && !dForm.contains(document.activeElement)) {
      lastDelegateKey = dKey;
      $("delegateEnabled").checked = !!d.enabled;
      $("delegateBaseUrl").value = d.base_url || "";
      $("delegateModel").value = d.model || "";
      $("delegateProtocol").value = d.protocol || "openai";
      $("delegateMaxTokens").value = d.max_tokens ?? 2048;
      $("delegateRoutingMode").value = d.routing_mode || "smart";
      $("delegateEnableTools").checked = d.enable_tools !== false;
      $("delegateMaxAgentSteps").value = d.max_agent_steps ?? 5;
      $("delegateFillerEnabled").checked = d.filler_enabled !== false;
      $("delegateFillerText").value = d.filler_text || "我想一下。";
      $("delegateApiKey").value = "";
    }
    $("delegateDirtyHint").hidden = !delegateDirty;
  }
}

["presetSelect", "customInstructions", "maxContextTokens", "compactThresholdPct", "maxToolSteps", "traceEnabled"].forEach(
  (id) => {
    const el = $(id);
    const mark = () => {
      configDirty = true;
      $("configDirtyHint").hidden = false;
      if (id === "presetSelect") updatePresetHint();
    };
    el.addEventListener("input", mark);
    el.addEventListener("change", mark);
  },
);

$("contextConfigForm").onsubmit = async (event) => {
  event.preventDefault();
  const maxContextTokens = Number($("maxContextTokens").value);
  const compactPct = Number($("compactThresholdPct").value);
  const maxToolSteps = Number($("maxToolSteps").value);
  if (!Number.isInteger(maxContextTokens) || maxContextTokens < 2048 || maxContextTokens > 65536)
    return notice("上下文预算应在 2048 至 65536 之间。");
  if (!Number.isFinite(compactPct) || compactPct < 40 || compactPct > 95)
    return notice("自动压缩阈值应在 40% 至 95% 之间。");
  if (!Number.isInteger(maxToolSteps) || maxToolSteps < 1 || maxToolSteps > 5)
    return notice("单轮最多连续工具调用应在 1 至 5 之间。");
  const btn = $("saveContextConfig");
  btn.disabled = true;
  const ok = await act(
    {
      op: "context_update",
      preset: $("presetSelect").value,
      custom_instructions: $("customInstructions").value,
      max_context_tokens: maxContextTokens,
      compact_threshold: Math.round(compactPct) / 100,
      max_tool_steps: maxToolSteps,
      trace_enabled: $("traceEnabled").checked,
    },
    "上下文配置已保存",
  );
  btn.disabled = false;
  if (ok) {
    configDirty = false;
    lastConfigKey = "";
    if (state) renderContext(state);
  }
};

$("memoryForm").onsubmit = async (event) => {
  event.preventDefault();
  const text = $("memoryInput").value.trim();
  if (!text) return notice("请输入记忆内容。");
  const btn = event.target.querySelector("button[type=submit]");
  btn.disabled = true;
  if (await act({ op: "memory_add", text }, "已添加记忆")) $("memoryInput").value = "";
  btn.disabled = false;
};
$("clearMemories").onclick = () =>
  confirmBox("清空所有长期记忆？", "将删除已保存的全部长期记忆条目，无法撤销。", () =>
    act({ op: "memory_clear" }, "已清空长期记忆"),
  );
$("compactContext").onclick = async () => {
  $("compactContext").disabled = true;
  await act(
    { op: "context_compact" },
    state?.running && active.includes(state.phase) ? "已提交上下文压缩" : "已完成上下文压缩",
  );
  $("compactContext").disabled = false;
};
$("resetContext").onclick = () =>
  confirmBox(
    "重置当前会话上下文？",
    "将清空短期轮次、工具草稿与压缩摘要，保留人设配置与长期记忆。",
    () =>
      act(
        { op: "context_reset" },
        state?.running && active.includes(state.phase) ? "已提交会话重置" : "已重置会话上下文",
      ),
  );
$("runHarness").onclick = () => act({ op: "harness_run", suite: $("harnessSuite").value });

[
  "delegateEnabled",
  "delegateBaseUrl",
  "delegateApiKey",
  "delegateModel",
  "delegateProtocol",
  "delegateMaxTokens",
  "delegateRoutingMode",
  "delegateEnableTools",
  "delegateMaxAgentSteps",
  "delegateFillerEnabled",
  "delegateFillerText",
].forEach((id) => {
  const el = $(id);
  const mark = () => {
    delegateDirty = true;
    $("delegateDirtyHint").hidden = false;
  };
  el.addEventListener("input", mark);
  el.addEventListener("change", mark);
});

$("delegateForm").onsubmit = async (event) => {
  event.preventDefault();
  const maxTokens = Number($("delegateMaxTokens").value);
  const maxAgentSteps = Number($("delegateMaxAgentSteps").value);
  if (!Number.isInteger(maxTokens) || maxTokens < 256 || maxTokens > 16384)
    return notice("Max Tokens 应在 256 至 16384 之间。");
  if (!Number.isInteger(maxAgentSteps) || maxAgentSteps < 1 || maxAgentSteps > 10)
    return notice("强模型最大工具步数应在 1 至 10 之间。");
  const payload = {
    op: "delegate_update",
    enabled: $("delegateEnabled").checked,
    base_url: $("delegateBaseUrl").value.trim(),
    model: $("delegateModel").value.trim(),
    protocol: $("delegateProtocol").value,
    max_tokens: maxTokens,
    routing_mode: $("delegateRoutingMode").value,
    enable_tools: $("delegateEnableTools").checked,
    max_agent_steps: maxAgentSteps,
    filler_enabled: $("delegateFillerEnabled").checked,
    filler_text: $("delegateFillerText").value.trim() || "我想一下。",
  };
  const keyVal = $("delegateApiKey").value.trim();
  if (keyVal) payload.api_key = keyVal;
  const btn = $("saveDelegateConfig");
  btn.disabled = true;
  const ok = await act(payload, "深度推理配置已保存");
  btn.disabled = false;
  if (ok) {
    delegateDirty = false;
    lastDelegateKey = "";
    $("delegateApiKey").value = "";
    if (state) renderContext(state);
  }
};

$("clearDelegateKey").onclick = () =>
  confirmBox("清除已保存的 API Key？", "将从 delegate.local.json 移除密钥并停用深度推理委派。", async () => {
    const ok = await act({ op: "delegate_update", clear_api_key: true, enabled: false }, "已清除密钥");
    if (ok) {
      delegateDirty = false;
      lastDelegateKey = "";
      $("delegateApiKey").value = "";
      if (state) renderContext(state);
    }
  });

$("fetchDelegateModels").onclick = async () => {
  if (!online) return notice("请先连接本地服务");
  const btn = $("fetchDelegateModels");
  btn.disabled = true;
  btn.textContent = "拉取中…";
  try {
    const payload = {
      op: "delegate_models",
      base_url: $("delegateBaseUrl").value.trim(),
      protocol: $("delegateProtocol").value,
    };
    const keyVal = $("delegateApiKey").value.trim();
    if (keyVal) payload.api_key = keyVal;
    const res = await request(payload);
    const models = Array.isArray(res.models) ? res.models : [];
    const list = $("delegateModelList");
    list.replaceChildren(
      ...models.map((id) => {
        const opt = document.createElement("option");
        opt.value = id;
        return opt;
      }),
    );
    $("delegateModelsHint").textContent = models.length ? "已拉取 " + models.length + " 个模型" : "未返回模型列表";
    if (models.length && !$("delegateModel").value.trim()) {
      $("delegateModel").value = models[0];
      delegateDirty = true;
      $("delegateDirtyHint").hidden = false;
    }
    notice(models.length ? "已拉取 " + models.length + " 个可用模型" : "接口未返回可用模型");
  } catch (e) {
    notice(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "拉取模型";
  }
};

async function poll() {
  await sync();
  setTimeout(
    poll,
    document.hidden
      ? 12000
      : state?.running ||
          page === "tools" ||
          page === "context" ||
          state?.harness_eval?.phase === "running" ||
          state?.jobs.some((j) => ["pending", "running"].includes(j.status))
        ? 480
        : 2300,
  );
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) sync();
});
poll();
if (location.protocol !== "file:") refreshDevices();

// The idle ribbon is decorative. Live activity changes its amplitude, not its shape.
const canvas = $("wave"),
  ctx = canvas.getContext("2d");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let width = 0,
  height = 0,
  lastFrame = -1000,
  energy = 0;
function resizeWave() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  lastFrame = -1000;
}
new ResizeObserver(resizeWave).observe(canvas);
function drawWave(now) {
  requestAnimationFrame(drawWave);
  const live = state?.running && state?.phase !== "stopping";
  if (
    !width ||
    page !== "studio" ||
    document.hidden ||
    now - lastFrame < (reduced.matches ? 900 : live ? 42 : 110)
  )
    return;
  lastFrame = now;
  const t = reduced.matches ? 0 : now * 0.0007;
  const tau = Math.PI * 2;
  energy +=
    (Math.max(state?.level || 0, state?.phase === "speaking" ? 0.45 + 0.3 * Math.cos(t * 9) : 0) -
      energy) *
    0.31;
  const amp = height * (0.25 + energy * 0.085),
    mid = height * 0.54;
  ctx.clearRect(0, 0, width, height);
  const gradient = ctx.createLinearGradient(0, 0, width, 0);
  for (const [x, color] of [
    [0, "#8c331d"],
    [0.14, "#fc5c24"],
    [0.32, "#ff9b66"],
    [0.51, "#ff5715"],
    [0.69, "#ffb989"],
    [0.84, "#ff6019"],
    [1, "#903212"],
  ])
    gradient.addColorStop(x, color);
  ctx.globalCompositeOperation = "lighter";
  ctx.strokeStyle = gradient;
  const drift = 0.6 * Math.sin(t * 0.64),
    pulse = 0.07 * Math.sin(t * 1.7);
  for (let layer = 0; layer < 2; layer++) {
    const n = layer ? 42 : 68;
    for (let i = 0; i < n; i++) {
      const u = i / (n - 1),
        r = u - 0.5;
      ctx.beginPath();
      for (let k = 0; k <= 242; k++) {
        const x = k / 242,
          edge = 0.28 + 0.72 * Math.sin(Math.PI * x);
        const a = tau * (x * 1.83 - 0.21) + drift * 0.56;
        const y = layer
          ? (0.54 * Math.sin(a + 1.6 + r * 2.8) + 0.27 * Math.cos(x * 18 + r * 3.5 + drift)) * edge
          : ((0.72 + pulse) * Math.sin(a + r * 1.9) +
              0.25 * Math.cos(19 * x + drift + r * 4) +
              0.44 * Math.sin(6 * x + 1.8 + r * 4.6 + drift) +
              0.36 * r * Math.cos(25 * x + t * 0.8)) *
            edge;
        const px = x * width,
          py = mid - y * amp;
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.globalAlpha = (layer ? 0.105 : 0.18) + 0.23 * Math.pow(Math.abs(2 * r), 6);
      ctx.lineWidth = i === 0 || i === n - 1 ? 1.2 : 0.68;
      ctx.stroke();
      if (!layer && i % 6 === 0) {
        ctx.globalAlpha = 0.023;
        ctx.lineWidth = 11;
        ctx.stroke();
      }
    }
  }
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
}
requestAnimationFrame(drawWave);
