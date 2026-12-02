"use strict";

const labels = {
  bm25: "BM25", minilm: "MiniLM", bge: "BGE", rrf: "RRF",
  ce: "Cross-encoder", "search-r1": "Search-R1"
};
const baselines = ["bm25", "minilm", "bge", "rrf", "ce"];
const agent = "search-r1";
const methods = [...baselines, agent];

function createRequests() {
  let version = 0;
  let controller;
  return {
    begin() {
      controller?.abort();
      controller = new AbortController();
      return {version: ++version, signal: controller.signal};
    },
    current(request) { return request.version === version && !request.signal.aborted; }
  };
}

function queryPayload(dataset, mode, qid, text) {
  return {dataset, mode, ...(mode === "benchmark" ? {qid} : {text: text.trim()})};
}

function start() {
  const byId = (id) => document.getElementById(id);
  const node = (tag, text, className) => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (className) el.className = className;
    return el;
  };
  const option = (value, text) => new Option(text, value);
  const requests = createRequests();
  const baselineSelect = byId("baseline");
  const mode = byId("mode");
  const qid = byId("qid");
  const input = byId("query-text");
  const status = byId("live-status");
  let server;
  let rows = {};
  let pending = new Set();
  const queries = new Map();

  function rowState(method) {
    return rows[method]?.status ?? (pending.has(method) ? "Pending" : "Ready");
  }

  function renderTable() {
    const body = byId("method-rows");
    body.replaceChildren();
    for (const method of methods) {
      const row = rows[method];
      const tr = document.createElement("tr");
      if (method === agent) tr.className = "agent";
      const header = node("th", labels[method]);
      header.scope = "row";
      tr.append(header);
      const missing = row ? "N/A" : "—";
      for (const metric of ["ndcg10", "recall10", "recall100"]) {
        tr.append(node("td", row?.metrics?.[metric]?.toFixed(3) ?? missing));
      }
      tr.append(node("td", row?.latency_ms == null ? missing : Math.round(row.latency_ms) + " ms"));
      tr.append(node("td", row?.source ?? "—"), node("td", rowState(method)));
      body.append(tr);
    }
  }

  function renderRanking(method, panel) {
    const row = rows[method];
    byId(panel + "-heading").textContent = labels[method];
    const ranking = byId(panel + "-ranking");
    ranking.replaceChildren();
    byId(panel + "-note").textContent = row?.error?.message ??
      (row?.ranking?.length ? row.score_type + " scores · " + row.source : rowState(method));
    for (const doc of row?.ranking ?? []) {
      const li = document.createElement("li");
      li.value = doc.rank;
      const judgment = doc.grade == null ? doc.relevance : doc.relevance + " (grade " + doc.grade + ")";
      li.append(node("p", doc.title || doc.docid, "doc-title"), node("p", doc.snippet),
        node("p", [doc.docid, "score " + doc.score.toFixed(4), judgment].join(" · "), "doc-meta"));
      ranking.append(li);
    }
  }

  function renderTrace() {
    const row = rows[agent];
    const events = row?.events ?? [];
    byId("trace-count").textContent = row?.stop_reason
      ? events.length + " actions · stop: " + row.stop_reason : rowState(agent);
    const content = byId("trace-content");
    content.replaceChildren();
    if (!events.length) {
      content.append(node("p", row?.error?.message ?? "No actions to display."));
      return;
    }
    const list = document.createElement("ol");
    for (const event of events) {
      const li = document.createElement("li");
      li.value = event.step;
      li.append(node("strong", event.action + " · " + event.status), node("p", event.value));
      const rawText = event.generation?.text ?? "";
      const thinkText = rawText.replace(/<(search|answer)>[\s\S]*$/i, "").replace(/<\/?think[\]>]/gi, "").replace(/\[\/?think\]/gi, "").trim();
      if (thinkText) li.append(node("p", "Think: " + thinkText, "think-box"));
      if (event.document_ids?.length) li.append(node("p", "Retrieved: " + event.document_ids.join(", "), "doc-meta"));
      if (event.observation) {
        const detail = document.createElement("details");
        detail.append(node("summary", "Evidence returned to the model"), node("pre", event.observation));
        li.append(detail);
      }
      list.append(li);
    }
    content.append(list);
    if (row.answer) content.append(node("strong", "Agent answer"), node("p", row.answer));
  }

  function render() {
    renderTable();
    renderRanking(baselineSelect.value, "baseline");
    renderRanking(agent, "agent");
    renderTrace();
  }

  function modeChanged() {
    const free = mode.value === "free_text";
    byId("preset-field").hidden = qid.disabled = free;
    byId("text-field").hidden = input.disabled = !free;
    if (free && !input.value) input.value = queries.get(qid.value) ?? "";
  }

  async function run() {
    const request = requests.begin();
    const payload = queryPayload(byId("dataset").value, mode.value, qid.value, input.value);
    const free = payload.mode === "free_text";
    byId("question").textContent = free ? payload.text : queries.get(payload.qid);
    byId("query-id").textContent = free ? "Free text" : payload.dataset + " / " + payload.qid;
    byId("query-note").textContent = free ? "Free text has no qrels. Metrics are N/A and documents are unjudged."
      : server.provenance === "fixture" ? "Synthetic rehearsal has no qrels or model timings. Metrics and latency are N/A."
      : "Metrics use the benchmark judgments for this query.";
    rows = {};
    pending = new Set(methods);
    status.textContent = "Retrieving baseline rankings…";
    render();

    async function loadGroup(group) {
      let error;
      try {
        const response = await fetch("/api/search", {method: "POST", signal: request.signal,
          headers: {"Content-Type": "application/json"}, body: JSON.stringify({...payload, methods: group})});
        const data = await response.json();
        if (!requests.current(request)) return;
        if (response.ok) Object.assign(rows, data.methods);
        else error = data.error;
      } catch (cause) {
        if (!requests.current(request)) return;
        error = {code: "request_failed", message: cause.message};
      }
      for (const method of group) {
        if (error) rows[method] = {status: error.code, error, source: server.provenance};
        pending.delete(method);
      }
      render();
    }

    await loadGroup(baselines);
    if (!requests.current(request)) return;
    status.textContent = "Baseline request complete · Running Search-R1…";
    await loadGroup([agent]);
    if (!requests.current(request)) return;
    const issues = [...new Set(Object.values(rows).filter(row => row.status !== "ok")
      .map(row => row.error?.message ?? row.stop_reason ?? row.status))];
    status.textContent = issues.length ? issues.join(" · ") : "Comparison complete";
  }

  for (const method of baselines) baselineSelect.add(option(method, labels[method]));
  baselineSelect.addEventListener("change", () => renderRanking(baselineSelect.value, "baseline"));
  mode.addEventListener("change", modeChanged);
  byId("search-form").addEventListener("submit", event => { event.preventDefault(); void run(); });
  render();

  async function connect() {
    try {
      const response = await fetch("/api/status");
      if (!response.ok) throw new Error("Status request returned HTTP " + response.status);
      server = await response.json();
      const fixture = server.provenance === "fixture";
      const badge = byId("provenance");
      badge.textContent = fixture ? "Fixture replay · Synthetic" : "Live testbed";
      badge.className = fixture ? "fixture" : "live";
      for (const dataset of server.datasets) byId("dataset").add(option(dataset, dataset));
      const presets = new Map(server.presets.map(preset => [preset.qid, preset.label]));
      for (const query of server.queries) {
        queries.set(query.qid, query.text);
        qid.add(option(query.qid, (presets.get(query.qid) ?? query.qid) + " · " + query.text));
      }
      const presetBar = byId("preset-bar");
      if (presetBar && server.presets.length) {
        presetBar.replaceChildren(node("span", "Quick cases:", "preset-label"));
        for (const preset of server.presets) {
          const btn = node("button", preset.label, "preset-btn");
          btn.type = "button";
          btn.addEventListener("click", () => {
            mode.value = "benchmark";
            modeChanged();
            qid.value = preset.qid;
            void run();
          });
          presetBar.append(btn);
        }
        const wild = node("button", "Live Audience Wildcard (Free text)", "preset-btn wildcard");
        wild.type = "button";
        wild.addEventListener("click", () => {
          mode.value = "free_text";
          modeChanged();
          input.value = "";
          input.focus();
        });
        presetBar.append(wild);
        presetBar.hidden = false;
      }
      const resources = Object.entries(server.unavailable);
      if (resources.length) {
        byId("resource-status").hidden = false;
        byId("resource-status").textContent = "Unavailable resources: " + resources.map(([name, hint]) => name + " — " + hint).join(" · ");
      }
      status.textContent = server.busy ? "Server busy · Search-R1 is processing another query." : "Ready to compare";
      byId("run").disabled = false;
      if (fixture && qid.value) await run();
    } catch (cause) {
      byId("provenance").textContent = "Connection failed";
      status.textContent = cause.message;
    }
  }
  void connect();
}

if (typeof module !== "undefined" && module.exports) module.exports = {createRequests, queryPayload};
if (typeof document !== "undefined") start();
