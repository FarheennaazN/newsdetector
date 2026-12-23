const tabs = document.querySelectorAll(".nav-tab");
const panels = document.querySelectorAll(".tab-panel");

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    panels.forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
    if (tab.dataset.tab === "database" && !dbLoaded) {
      loadArticles();
    }
  });
});

const newsInput = document.getElementById("newsInput");
const wordCounter = document.getElementById("wordCounter");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const resultContent = document.getElementById("resultContent");

newsInput.addEventListener("input", () => {
  const words = newsInput.value.trim().split(/\s+/).filter(Boolean).length;
  wordCounter.textContent = `${words} word${words === 1 ? "" : "s"}`;
});

clearBtn.addEventListener("click", () => {
  newsInput.value = "";
  wordCounter.textContent = "0 words";
  resultContent.classList.add("hidden");
  loadingState.classList.add("hidden");
  emptyState.classList.remove("hidden");
});

analyzeBtn.addEventListener("click", () => runAnalysis(newsInput.value));

async function runAnalysis(text) {
  const trimmed = (text || "").trim();
  if (trimmed.split(/\s+/).filter(Boolean).length < 3) {
    alert("Please enter at least 3 words of a news article, headline, or claim.");
    return;
  }

  emptyState.classList.add("hidden");
  resultContent.classList.add("hidden");
  loadingState.classList.remove("hidden");
  analyzeBtn.disabled = true;

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: trimmed }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Prediction failed");
    }
    renderResult(data);
  } catch (err) {
    alert(err.message);
    emptyState.classList.remove("hidden");
  } finally {
    loadingState.classList.add("hidden");
    analyzeBtn.disabled = false;
  }
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderResult(data) {
  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict-banner ${data.verdict_code}`;
  document.getElementById("verdictText").textContent = data.verdict;
  document.getElementById("confidenceChip").textContent = `${data.confidence}% confidence`;

  document.getElementById("fakeProbVal").textContent = `${data.fake_probability}%`;
  document.getElementById("genuineProbVal").textContent = `${data.genuine_probability}%`;
  document.getElementById("fakeBar").style.width = `${data.fake_probability}%`;
  document.getElementById("genuineBar").style.width = `${data.genuine_probability}%`;

  const fakeEl = document.getElementById("fakeSignals");
  fakeEl.innerHTML = data.token_signals.fake_signals.length
    ? data.token_signals.fake_signals
        .map((s) => `<span class="token-pill fake">${escapeHtml(s.token)} (+${s.weight.toFixed(2)})</span>`)
        .join("")
    : `<span class="muted">No strong fake-leaning n-grams detected</span>`;

  const genEl = document.getElementById("genuineSignals");
  genEl.innerHTML = data.token_signals.genuine_signals.length
    ? data.token_signals.genuine_signals
        .map((s) => `<span class="token-pill genuine">${escapeHtml(s.token)} (-${s.weight.toFixed(2)})</span>`)
        .join("")
    : `<span class="muted">No strong genuine-leaning n-grams detected</span>`;

  const lc = data.linguistic_cues;
  const cues = [
    `Words: ${lc.word_count}`,
    `Uppercase ratio: ${(lc.caps_ratio * 100).toFixed(1)}%`,
    `Exclamations: ${lc.exclamation_count}`,
    `Sensational cues: ${lc.sensational_cues.length ? lc.sensational_cues.join(", ") : "None"}`,
    `Attribution cues: ${lc.attribution_cues.length ? lc.attribution_cues.join(", ") : "None"}`,
  ];
  document.getElementById("linguisticCues").innerHTML = cues
    .map((c) => `<span class="cue-badge">${escapeHtml(c)}</span>`)
    .join("");

  const kbEl = document.getElementById("kbMatches");
  kbEl.innerHTML = data.boomlive_matches.length
    ? data.boomlive_matches
        .map(
          (m) => `
          <div class="match-item">
            <div class="match-top">
              <span class="badge ${m.is_fake ? "fake" : "genuine"}">${escapeHtml(m.verdict)} · ${escapeHtml(m.section)}</span>
              <span class="muted">${m.similarity}% match</span>
            </div>
            <a class="match-title" href="${escapeHtml(m.url)}" target="_blank" rel="noopener">${escapeHtml(m.claim_reviewed || m.headline)}</a>
            <div class="match-desc">${escapeHtml(m.description || m.headline)}</div>
          </div>`
        )
        .join("")
    : `<div class="muted">No closely matching articles found in the local BoomLive snapshot.</div>`;

  resultContent.classList.remove("hidden");
}

// Load metrics & sample chips
async function initStats() {
  const res = await fetch("/api/stats");
  const { metrics, samples } = await res.json();

  const samplesGrid = document.getElementById("samplesGrid");
  samplesGrid.innerHTML = samples
    .map(
      (s, i) => `
      <button type="button" class="sample-chip" data-idx="${i}">
        <span class="sample-tag ${s.expected}">${escapeHtml(s.tag)}</span>
        <span class="sample-text">${escapeHtml(s.text)}</span>
      </button>`
    )
    .join("");

  samplesGrid.querySelectorAll(".sample-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sample = samples[Number(btn.dataset.idx)];
      newsInput.value = sample.text;
      newsInput.dispatchEvent(new Event("input"));
      runAnalysis(sample.text);
    });
  });

  // Model comparison table
  const tbody = document.getElementById("modelComparisonBody");
  tbody.innerHTML = Object.entries(metrics.models)
    .map(([name, m]) => {
      const hl = name === metrics.selected_model ? "highlight" : "";
      return `
        <tr class="${hl}">
          <td>${escapeHtml(name)}</td>
          <td>${(m.accuracy * 100).toFixed(2)}%</td>
          <td>${(m.precision * 100).toFixed(2)}%</td>
          <td>${(m.recall * 100).toFixed(2)}%</td>
          <td>${(m.f1 * 100).toFixed(2)}%</td>
          <td>${m.roc_auc.toFixed(4)}</td>
        </tr>`;
    })
    .join("");

  // Confusion matrix [[TN, FP], [FN, TP]]
  const [[tn, fp], [fn, tp]] = metrics.confusion_matrix;
  document.getElementById("confusionBox").innerHTML = `
    <div class="cm-cell"><div class="cm-val" style="color:#6ee7b7">${tn}</div><div class="cm-lbl">True Genuine (TN)</div></div>
    <div class="cm-cell"><div class="cm-val" style="color:#fca5a5">${fp}</div><div class="cm-lbl">False Alarm (FP)</div></div>
    <div class="cm-cell"><div class="cm-val" style="color:#fcd34d">${fn}</div><div class="cm-lbl">Missed Fake (FN)</div></div>
    <div class="cm-cell"><div class="cm-val" style="color:#6ee7b7">${tp}</div><div class="cm-lbl">True Fake Caught (TP)</div></div>
  `;

  // Section bars
  const maxSec = Math.max(...Object.values(metrics.section_counts));
  document.getElementById("sectionBars").innerHTML = Object.entries(metrics.section_counts)
    .map(
      ([sec, count]) => `
      <div class="sec-row">
        <span>${escapeHtml(sec)}</span>
        <div class="bar-track"><div class="sec-fill" style="width:${(count / maxSec) * 100}%"></div></div>
        <strong>${count}</strong>
      </div>`
    )
    .join("");
}

// BoomLive Database explorer
let dbLoaded = false;
let dbPage = 1;
let dbFilter = "all";
let dbQuery = "";

const dbSearch = document.getElementById("dbSearch");
let searchTimer = null;
dbSearch.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    dbQuery = dbSearch.value.trim();
    dbPage = 1;
    loadArticles();
  }, 250);
});

document.querySelectorAll(".filter-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter-chip").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    dbFilter = btn.dataset.filter;
    dbPage = 1;
    loadArticles();
  });
});

document.getElementById("prevPageBtn").addEventListener("click", () => {
  if (dbPage > 1) {
    dbPage -= 1;
    loadArticles();
  }
});

document.getElementById("nextPageBtn").addEventListener("click", () => {
  dbPage += 1;
  loadArticles();
});

async function loadArticles() {
  dbLoaded = true;
  const params = new URLSearchParams({ q: dbQuery, filter: dbFilter, page: dbPage, per_page: 12 });
  const res = await fetch(`/api/articles?${params}`);
  const data = await res.json();
  dbPage = data.page;

  document.getElementById("dbMeta").textContent = `Showing ${data.items.length} of ${data.total} BoomLive records`;
  document.getElementById("pageIndicator").textContent = `Page ${data.page} of ${data.total_pages}`;
  document.getElementById("prevPageBtn").disabled = data.page <= 1;
  document.getElementById("nextPageBtn").disabled = data.page >= data.total_pages;

  const list = document.getElementById("dbList");
  list.innerHTML = data.items
    .map((item) => {
      const testText = item.is_fake && item.claim_reviewed ? item.claim_reviewed : `${item.headline}. ${item.description}`.trim();
      return `
        <div class="db-card">
          <div>
            <div class="match-top">
              <span class="badge ${item.is_fake ? "fake" : "genuine"}">${escapeHtml(item.verdict)}</span>
              <span class="muted">${escapeHtml(item.section)}</span>
            </div>
            <h4>${escapeHtml(item.claim_reviewed || item.headline)}</h4>
            <div class="match-desc">${escapeHtml(item.description || item.headline)}</div>
          </div>
          <div class="db-card-actions">
            <a href="${escapeHtml(item.url)}" target="_blank" rel="noopener" style="font-size:0.8rem;">View on BoomLive ↗</a>
            <button type="button" class="btn-ghost test-item-btn" data-text="${escapeHtml(testText)}">Test in Analyzer</button>
          </div>
        </div>`;
    })
    .join("");

  list.querySelectorAll(".test-item-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const text = btn.dataset.text;
      document.querySelector('.nav-tab[data-tab="analyzer"]').click();
      newsInput.value = text;
      newsInput.dispatchEvent(new Event("input"));
      runAnalysis(text);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
}

initStats();
