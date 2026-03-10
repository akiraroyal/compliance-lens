
let history = [];      
let docLoaded = false;  


const fileInput    = document.getElementById("file");
const uploadBtn    = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const progressWrap = document.getElementById("progressWrap");
const progressBar  = document.getElementById("progressBar");
const chat         = document.getElementById("chat");
const msgInput     = document.getElementById("msg");
const sendBtn      = document.getElementById("send");
const docDot       = document.querySelector(".doc-dot");
const docLabel     = document.getElementById("docLabel");
const samplesRow   = document.getElementById("samplesRow");


fileInput.addEventListener("change", () => {
  const label = document.querySelector(".file-label");
  if (fileInput.files[0]) {
    label.textContent = fileInput.files[0].name;
  } else {
    label.textContent = "Choose File";
  }
});


document.querySelectorAll(".sample-chip").forEach(chip => {
  chip.addEventListener("click", () => {
    msgInput.value = chip.dataset.q;
    msgInput.focus();
  });
});

function showEmptyState() {
  if (chat.querySelector(".empty-state")) return;
  const el = document.createElement("div");
  el.className = "empty-state";
  el.innerHTML = `
    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
      <polyline points="14 2 14 8 20 8"/>
      <line x1="16" y1="13" x2="8" y2="13"/>
      <line x1="16" y1="17" x2="8" y2="17"/>
      <polyline points="10 9 9 9 8 9"/>
    </svg>
    <p>Upload a document and ask questions about compliance, risk, KYC, or policy procedures.</p>
  `;
  chat.appendChild(el);
}

showEmptyState();


function escapeHtml(text) {

  return String(text)
    .replace(/&/g,  "&amp;")
    .replace(/</g,  "&lt;")
    .replace(/>/g,  "&gt;")
    .replace(/"/g,  "&quot;")
    .replace(/\n/g, "<br>");
}


function addMessage(role, content, extraClass = "") {

  const empty = chat.querySelector(".empty-state");
  if (empty) empty.remove();

  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  const label = document.createElement("div");
  label.className = "msg-label";
  label.textContent = role === "user" ? "You" : "FinDoc AI";

  const bubble = document.createElement("div");
  bubble.className = `msg-bubble ${extraClass}`;
  bubble.innerHTML = content;

  wrapper.appendChild(label);
  wrapper.appendChild(bubble);
  chat.appendChild(wrapper);
  chat.scrollTop = chat.scrollHeight;

  return bubble; 
}


function setDocStatus(state, label) {

  docDot.className = `doc-dot ${state}`;
  docLabel.textContent = label;
}

async function uploadDoc() {
  const file = fileInput.files[0];
  if (!file) {
    uploadStatus.textContent = "Please select a .txt or .pdf file first.";
    return;
  }

  const form = new FormData();
  form.append("file", file);

  uploadStatus.textContent = `Uploading "${file.name}"…`;
  uploadBtn.disabled = true;
  progressWrap.style.display = "block";
  progressBar.style.width    = "5%";
  setDocStatus("loading", `Indexing ${file.name}…`);

  try {
    const res  = await fetch("/upload", { method: "POST", body: form });
    const data = await res.json();

    if (!res.ok || !data.ok) {
      uploadStatus.textContent = `Upload failed: ${data?.error || res.status}`;
      uploadBtn.disabled = false;
      progressWrap.style.display = "none";
      setDocStatus("error", "Upload failed");
      return;
    }

    uploadStatus.textContent =
      `${data.filename} — ${data.chunks} chunks` +
      (data.definitions ? ` + ${data.definitions} definitions` : "") +
      ` — embedding in background…`;

    progressBar.style.width = "15%";


    const poll = setInterval(async () => {
      try {
        const s    = await fetch("/upload/status");
        const stat = await s.json();


        if (typeof stat.progress === "number") {
          progressBar.style.width = `${Math.round(stat.progress * 100)}%`;
        }

        if (stat.state === "done") {
          clearInterval(poll);
          uploadBtn.disabled = false;
          uploadStatus.textContent = `✓ ${stat.filename} — ${stat.chunks} chunks ready`;
          progressBar.style.width = "100%";
          setTimeout(() => { progressWrap.style.display = "none"; }, 800);
          setDocStatus("ready", stat.filename);
          docLoaded = true;
     
        } else if (stat.state === "error") {
          clearInterval(poll);
          uploadBtn.disabled = false;
          uploadStatus.textContent = `✗ Indexing failed: ${stat.msg}`;
          progressWrap.style.display = "none";
          setDocStatus("error", "Indexing failed");
        } else {
          uploadStatus.textContent =
            `${stat.phase || "processing"}… ${stat.msg || ""}` +
            (typeof stat.progress === "number" ? ` (${Math.round(stat.progress * 100)}%)` : "");
        }
      } catch (_) {

      }
    }, 2500);

  } catch (err) {
    uploadStatus.textContent = `Network error: ${err}`;
    uploadBtn.disabled = false;
    progressWrap.style.display = "none";
    setDocStatus("error", "Network error");
  }
}

uploadBtn.addEventListener("click", uploadDoc);


async function send() {
  const text = msgInput.value.trim();
  if (!text) return;

  addMessage("user", escapeHtml(text));
  msgInput.value = "";
  sendBtn.disabled = true;


  const thinkingBubble = addMessage("assistant", `
    <div class="thinking">
      <span></span><span></span><span></span>
    </div>
  `);

  try {
    const res = await fetch("/chatbot", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ message: text, history })
    });


    if (!res.ok) {
      thinkingBubble.innerHTML = `<span style="color:#f87171">Server error: ${res.status}</span>`;
      sendBtn.disabled = false;
      return;
    }

    const data = await res.json();
    const reply = data.reply || "";


    const formatted = escapeHtml(reply).replace(
      /\[Section ([^\]]+)\]/g,
      '<em>[Section $1]</em>'
    );

    const timeTag = (typeof data.time_s === "number")
      ? `<div class="meta-tag">${data.time_s}s · hybrid RAG</div>`
      : "";

    thinkingBubble.innerHTML = formatted + timeTag;


    history.push({ role: "user",      content: text });
    history.push({ role: "assistant", content: reply });

  } catch (err) {
    thinkingBubble.innerHTML = `<span style="color:#f87171">Network error: ${err}</span>`;
  }

  sendBtn.disabled = false;
  chat.scrollTop   = chat.scrollHeight;
}

sendBtn.addEventListener("click", send);
msgInput.addEventListener("keydown", e => { if (e.key === "Enter") send(); });