(() => {
  const form = document.getElementById("eval-form");
  const topicInput = document.getElementById("topic-input");
  const essayInput = document.getElementById("essay-input");
  const wordCountEl = document.getElementById("word-count");
  const submitBtn = document.getElementById("submit-btn");
  const formError = document.getElementById("form-error");

  const intakeSection = document.getElementById("intake-section");
  const loadingSection = document.getElementById("loading-section");
  const loadingText = document.getElementById("loading-text");
  const loadingProgress = document.getElementById("loading-progress");
  const resultsSection = document.getElementById("results-section");
  const historySection = document.getElementById("history-section");
  const historyItems = document.getElementById("history-items");
  const historyEmpty = document.getElementById("history-empty");
  const resetBtn = document.getElementById("reset-btn");

  const stampScore = document.getElementById("stamp-score");
  const confidenceValue = document.getElementById("confidence-value");
  const consistencyValue = document.getElementById("consistency-value");
  const lengthValue = document.getElementById("length-value");
  const sourceValue = document.getElementById("source-value");
  const judgeIssuesEl = document.getElementById("judge-issues");
  const reportBody = document.getElementById("report-body");
  const dimensionGrid = document.getElementById("dimension-grid");

  // ---------- view switch (New Essay / History) ----------
  document.querySelectorAll(".view-switch .provider-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".view-switch .provider-pill").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-checked", String(active));
      });

      resultsSection.hidden = true;

      if (btn.dataset.view === "history") {
        intakeSection.hidden = true;
        historySection.hidden = false;
        loadHistory();
      } else {
        historySection.hidden = true;
        intakeSection.hidden = false;
      }
    });
  });

  // ---------- word count ----------
  essayInput.addEventListener("input", () => {
    const words = essayInput.value.trim().split(/\s+/).filter(Boolean).length;
    wordCountEl.textContent = `${words} word${words === 1 ? "" : "s"}`;
  });

  // ---------- submit ----------
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    formError.hidden = true;

    const topic = topicInput.value.trim();
    const essay = essayInput.value.trim();

    if (!topic) return showError("Add the topic or quote your essay is responding to.");
    if (!essay || essay.split(/\s+/).filter(Boolean).length < 30) {
      return showError("Paste the full essay \u2014 at least a few paragraphs.");
    }

    submitBtn.disabled = true;
    intakeSection.hidden = true;
    resultsSection.hidden = true;
    loadingSection.hidden = false;
    loadingText.textContent = "Starting evaluation\u2026";
    loadingProgress.textContent = "";

    try {
      const data = await runEvaluationStream(topic, essay);
      renderResults(data);
      loadingSection.hidden = true;
      resultsSection.hidden = false;
    } catch (err) {
      loadingSection.hidden = true;
      intakeSection.hidden = false;
      showError(err.message);
    } finally {
      submitBtn.disabled = false;
    }
  });

  // Reads the /api/evaluate/stream response as newline-delimited JSON and
  // updates the loading text with the actual pipeline step in progress.
  // Resolves with the final result once a "done" event arrives.
  async function runEvaluationStream(topic, essay) {
    const res = await fetch("/api/evaluate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, essay }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || "Something went wrong while evaluating.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop(); // last chunk may be incomplete, keep it for next read

      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);

        if (event.type === "progress") {
          loadingText.textContent = event.label;
          loadingProgress.textContent = `Step ${event.completed} of ${event.total}`;
        } else if (event.type === "error") {
          throw new Error(event.message);
        } else if (event.type === "done") {
          result = event.result;
        }
      }
    }

    if (!result) throw new Error("The evaluation stream ended unexpectedly.");
    return result;
  }

  function showError(msg) {
    formError.textContent = msg;
    formError.hidden = false;
  }

  resetBtn.addEventListener("click", () => {
    resultsSection.hidden = true;
    intakeSection.hidden = false;
    form.reset();
    wordCountEl.textContent = "0 words";
    topicInput.focus();
  });

  // ---------- history ----------
  async function loadHistory() {
    historyItems.innerHTML = "";
    historyEmpty.hidden = true;
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      const entries = data.history || [];

      if (!entries.length) {
        historyEmpty.hidden = false;
        return;
      }

      entries.forEach((entry) => {
        historyItems.appendChild(buildHistoryCard(entry));
      });
    } catch (err) {
      historyEmpty.textContent = "Couldn't load past evaluations.";
      historyEmpty.hidden = false;
    }
  }

  function buildHistoryCard(entry) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "history-card";

    const topic = document.createElement("div");
    topic.className = "history-topic";
    topic.textContent = entry.topic || "(untitled)";

    const meta = document.createElement("div");
    meta.className = "history-meta";
    const date = entry.created_at ? new Date(entry.created_at).toLocaleString() : "";
    const score = entry.weighted_score != null ? `${entry.weighted_score}/10` : "--";
    meta.textContent = [date, `${entry.word_count || 0} words`, score, entry.model]
      .filter(Boolean)
      .join(" \u00b7 ");

    card.appendChild(topic);
    card.appendChild(meta);

    card.addEventListener("click", () => openHistoryEntry(entry.id));
    return card;
  }

  async function openHistoryEntry(id) {
    try {
      const res = await fetch(`/api/history/${id}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not load that evaluation.");

      historySection.hidden = true;
      renderResults(data);
      resultsSection.hidden = false;
    } catch (err) {
      historyEmpty.textContent = err.message;
      historyEmpty.hidden = false;
    }
  }

  // ---------- render results (used for both fresh runs and history) ----------
  function renderResults(data) {
    const agg = data.aggregation;
    const verdict = data.judge_verdict || {};

    stampScore.textContent = agg.weighted_score;
    confidenceValue.textContent = `${Math.round(agg.avg_confidence * 100)}%`;
    lengthValue.textContent = `${data.word_count} words \u00b7 ${data.paragraph_count} paragraphs`;
    sourceValue.textContent = `local \u00b7 ${data.model}`;

    if (verdict.consistent) {
      consistencyValue.textContent = "No issues found";
      consistencyValue.className = "verdict-value ok";
    } else {
      const n = (verdict.issues || []).length;
      consistencyValue.textContent = `${n} issue${n === 1 ? "" : "s"} flagged`;
      consistencyValue.className = "verdict-value warn";
    }

    judgeIssuesEl.innerHTML = "";
    if (!verdict.consistent && verdict.issues && verdict.issues.length) {
      const h3 = document.createElement("h3");
      h3.textContent = "Flagged by the judge";
      const ul = document.createElement("ul");
      verdict.issues.forEach((issue) => {
        const li = document.createElement("li");
        li.textContent = `[${issue.dimension}] ${issue.detail}`;
        ul.appendChild(li);
      });
      judgeIssuesEl.appendChild(h3);
      judgeIssuesEl.appendChild(ul);
      judgeIssuesEl.hidden = false;
    } else {
      judgeIssuesEl.hidden = true;
    }

    reportBody.innerHTML = renderMarkdown(data.final_report || "");

    dimensionGrid.innerHTML = "";
    const evaluations = [...data.evaluations].sort((a, b) =>
      a.dimension_name.localeCompare(b.dimension_name)
    );
    evaluations.forEach((ev, idx) => {
      dimensionGrid.appendChild(buildDimensionCard(ev, idx));
    });
  }

  function buildDimensionCard(ev, idx) {
    const card = document.createElement("div");
    card.className = "dim-card";
    card.style.animationDelay = `${Math.min(idx * 35, 600)}ms`;

    const head = document.createElement("div");
    head.className = "dim-head";
    const name = document.createElement("span");
    name.className = "dim-name";
    name.textContent = ev.dimension_name;
    const score = document.createElement("span");
    score.className = "dim-score" + (ev.scores < 5 ? " low" : "");
    score.textContent = `${ev.scores}/10`;
    head.appendChild(name);
    head.appendChild(score);

    const confidence = document.createElement("div");
    confidence.className = "dim-confidence";
    confidence.textContent = `confidence ${Math.round(ev.confidence * 100)}%`;

    const reasoning = document.createElement("div");
    reasoning.className = "dim-reasoning";
    reasoning.textContent = ev.reasoning;

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "dim-toggle";
    toggle.textContent = "strengths / weaknesses / suggestions";

    const detail = document.createElement("div");
    detail.className = "dim-detail";
    detail.appendChild(buildList("Strengths", ev.strengths));
    detail.appendChild(buildList("Weaknesses", ev.weaknesses));
    detail.appendChild(buildList("Suggestions", ev.suggestions));
    if (ev.evidence && ev.evidence.length) {
      const evTitle = document.createElement("div");
      evTitle.className = "dim-list-title";
      evTitle.textContent = "Evidence";
      const evBody = document.createElement("div");
      evBody.className = "dim-evidence";
      evBody.innerHTML = ev.evidence
        .map((e) => `<span class="evidence-tag">[${e.sentence_id}]</span> ${escapeHtml(e.quote)}`)
        .join("<br>");
      detail.appendChild(evTitle);
      detail.appendChild(evBody);
    }

    toggle.addEventListener("click", () => {
      const open = detail.classList.toggle("open");
      toggle.textContent = open
        ? "hide details"
        : "strengths / weaknesses / suggestions";
    });

    card.appendChild(head);
    card.appendChild(confidence);
    card.appendChild(reasoning);
    card.appendChild(toggle);
    card.appendChild(detail);
    return card;
  }

  function buildList(title, items) {
    const wrap = document.createElement("div");
    if (!items || !items.length) return wrap;
    const t = document.createElement("div");
    t.className = "dim-list-title";
    t.textContent = title;
    const ul = document.createElement("ul");
    ul.className = "dim-list";
    items.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      ul.appendChild(li);
    });
    wrap.appendChild(t);
    wrap.appendChild(ul);
    return wrap;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // ---------- minimal markdown renderer (headers, bold/italic, lists, paragraphs) ----------
  // The report LLM writes light markdown (##, **bold**, numbered/bulleted lists).
  // This turns that into safe HTML without pulling in a full markdown library.
  function renderInline(text) {
    let out = escapeHtml(text);
    out = out.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^*])\*(?!\*)(.+?)\*(?!\*)/g, "$1<em>$2</em>");
    return out;
  }

  function renderMarkdown(md) {
    const lines = md.replace(/\r\n/g, "\n").split("\n");
    const htmlParts = [];
    let listBuffer = [];
    let listType = null; // "ul" | "ol"
    let paraBuffer = [];

    const flushPara = () => {
      if (paraBuffer.length) {
        htmlParts.push(`<p>${renderInline(paraBuffer.join(" "))}</p>`);
        paraBuffer = [];
      }
    };
    const flushList = () => {
      if (listBuffer.length) {
        const items = listBuffer.map((li) => `<li>${renderInline(li)}</li>`).join("");
        htmlParts.push(`<${listType}>${items}</${listType}>`);
        listBuffer = [];
        listType = null;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();

      if (!line) {
        flushPara();
        flushList();
        continue;
      }

      const headerMatch = line.match(/^(#{1,3})\s+(.*)$/);
      if (headerMatch) {
        flushPara();
        flushList();
        const level = headerMatch[1].length;
        htmlParts.push(`<h${level}>${renderInline(headerMatch[2])}</h${level}>`);
        continue;
      }

      const bulletMatch = line.match(/^[-*\u2022]\s+(.*)$/);
      const numberedMatch = line.match(/^\d+[.)]\s+(.*)$/);

      if (bulletMatch) {
        flushPara();
        if (listType !== "ul") { flushList(); listType = "ul"; }
        listBuffer.push(bulletMatch[1]);
        continue;
      }
      if (numberedMatch) {
        flushPara();
        if (listType !== "ol") { flushList(); listType = "ol"; }
        listBuffer.push(numberedMatch[1]);
        continue;
      }

      flushList();
      paraBuffer.push(line);
    }

    flushPara();
    flushList();

    return htmlParts.join("");
  }
})();