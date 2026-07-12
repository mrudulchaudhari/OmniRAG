const API_BASE = "";

function setStatus(msg, isError = false) {
  const el = document.getElementById("statusMsg");
  el.textContent = msg;
  el.style.color = isError ? "#e05c5c" : "#6c8cff";
  setTimeout(() => { el.textContent = ""; }, 4000);
}

async function refreshDocs() {
  const res = await fetch(`${API_BASE}/api/documents`);
  const data = await res.json();
  const list = document.getElementById("docList");

  if (!data.documents || data.documents.length === 0) {
    list.innerHTML = "No documents yet.";
    return;
  }

  list.innerHTML = data.documents
    .map(d => `<div class="doc-item"><span>${d.source} (${d.source_type})</span><span>${d.chunk_count}</span></div>`)
    .join("");
}

async function ingestPDF() {
  const input = document.getElementById("pdfInput");
  if (!input.files.length) return setStatus("Choose a PDF first", true);

  const formData = new FormData();
  formData.append("file", input.files[0]);

  setStatus("Uploading & indexing PDF...");
  try {
    const res = await fetch(`${API_BASE}/api/ingest/pdf`, { method: "POST", body: formData });
    if (!res.ok) throw new Error((await res.json()).detail || "Upload failed");
    const data = await res.json();
    setStatus(`Added ${data.chunks_added} chunks from ${data.source}`);
    refreshDocs();
  } catch (e) {
    setStatus(e.message, true);
  }
}

async function ingestCSV() {
  const input = document.getElementById("csvInput");
  if (!input.files.length) return setStatus("Choose a CSV first", true);

  const formData = new FormData();
  formData.append("file", input.files[0]);

  setStatus("Uploading & indexing CSV...");
  try {
    const res = await fetch(`${API_BASE}/api/ingest/csv`, { method: "POST", body: formData });
    if (!res.ok) throw new Error((await res.json()).detail || "Upload failed");
    const data = await res.json();
    setStatus(`Added ${data.chunks_added} chunks from ${data.source}`);
    refreshDocs();
  } catch (e) {
    setStatus(e.message, true);
  }
}

async function ingestURL() {
  const input = document.getElementById("urlInput");
  const url = input.value.trim();
  if (!url) return setStatus("Enter a URL first", true);

  setStatus("Fetching & indexing page...");
  try {
    const res = await fetch(`${API_BASE}/api/ingest/web`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || "Fetch failed");
    const data = await res.json();
    setStatus(`Added ${data.chunks_added} chunks from page`);
    input.value = "";
    refreshDocs();
  } catch (e) {
    setStatus(e.message, true);
  }
}

async function clearDocs() {
  if (!confirm("Clear all ingested documents?")) return;
  await fetch(`${API_BASE}/api/documents`, { method: "DELETE" });
  refreshDocs();
  setStatus("All documents cleared");
}

function appendMessage(text, role, sources = []) {
  const chatWindow = document.getElementById("chatWindow");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;

  if (sources.length) {
    const srcDiv = document.createElement("div");
    srcDiv.className = "sources";
    srcDiv.innerHTML = "Sources: " + sources
      .map(s => `${s.source} (${s.score.toFixed(2)})`)
      .join(", ");
    div.appendChild(srcDiv);
  }

  chatWindow.appendChild(div);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

async function askQuestion() {
  const input = document.getElementById("questionInput");
  const question = input.value.trim();
  if (!question) return;

  const sourceFilter = document.getElementById("sourceFilter").value || null;

  appendMessage(question, "user");
  input.value = "";
  appendMessage("Thinking...", "assistant");

  try {
    const res = await fetch(`${API_BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, source_filter: sourceFilter }),
    });

    const raw = await res.text();
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      // Server returned something that isn't JSON (e.g. a raw 500 page) -
      // show the raw text instead of throwing an opaque parse error.
      throw new Error(raw.slice(0, 300) || `Request failed with status ${res.status}`);
    }

    document.getElementById("chatWindow").lastChild.remove();

    if (!res.ok) {
      throw new Error(data.detail || `Request failed with status ${res.status}`);
    }

    appendMessage(data.answer, "assistant", data.sources);
  } catch (e) {
    document.getElementById("chatWindow").lastChild.remove();
    appendMessage("Error: " + e.message, "assistant");
  }
}

refreshDocs();