(() => {
  const state = {
    storeId: "BLR-01",
    staffRole: "Floor Associate",
    liveActive: true,
    intervalSeconds: 3,
    history: [],
    prevKpis: {},
    snapshotTimer: null,
    streaming: false,
    recording: false,
    mediaRecorder: null,
    encodedChunks: [],
    audioCtx: null,
    mediaStream: null,
    pcmChunks: [],
    inputSampleRate: 16000,
    recStartTime: 0,
    recTimerId: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, isError = false) {
    const el = $("toastBanner");
    el.textContent = msg;
    el.classList.toggle("error", isError);
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 3500);
  }

  function formatMarkdown(raw) {
    const html = escapeHtml(raw)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

    const lines = html.split(/\r?\n/);
    const out = [];
    let inList = false;
    for (const line of lines) {
      const m = line.match(/^\s*[-*]\s+(.*)$/);
      if (m) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${m[1]}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        if (line.trim()) out.push(`<p>${line}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("") || "<p></p>";
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        if (body.detail) detail = body.detail;
      } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  function updateStatusUI() {
    $("contextChip").textContent = `${state.storeId} · ${state.staffRole}`;
    const badge = $("streamStatusBadge");
    badge.classList.toggle("live", state.liveActive);
    badge.classList.toggle("paused", !state.liveActive);
    $("streamStatusText").textContent = state.liveActive ? "Live" : "Paused";
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "erp") {
      refreshErpData();
    }
  }

  // ---------- CHAT ----------
  function renderRecordDetails(records) {
    if (!records || !records.length) return "";
    const items = records
      .map((rec) => {
        if (rec.record_type === "policy") {
          return `
            <div class="erp-item">
              <div class="erp-item-head">
                <span>Policy: ${escapeHtml(rec.source)}</span>
              </div>
              <div class="erp-item-meta">${escapeHtml(rec.content)}</div>
            </div>`;
        }
        const status = rec.status || "UNKNOWN";
        const cls =
          status === "OUT OF STOCK"
            ? "status-oos"
            : status === "LOW STOCK"
            ? "status-low"
            : "status-ok";
        const nearby = Object.entries(rec.nearby_branches || {})
          .map(([k, v]) => `${k}: ${v}`)
          .join(", ");

        return `
          <div class="erp-item">
            <div class="erp-item-head">
              <span>[${escapeHtml(rec.product_id)}] ${escapeHtml(rec.product_name)} · ${escapeHtml(rec.brand)}</span>
              <span class="status-tag ${cls}">${escapeHtml(status)}</span>
            </div>
            <div class="erp-item-meta">
              Floor ${rec.floor_stock} + Backroom ${rec.backroom_stock} · ${escapeHtml(rec.aisle_bin)} · Price ${escapeHtml(rec.live_price)} · Promo: ${escapeHtml(rec.active_promo)}<br/>
              Nearby: ${escapeHtml(nearby || "None")} · Updated: ${escapeHtml(rec.updated_at)}
            </div>
          </div>`;
      })
      .join("");

    return `
      <details class="erp-details">
        <summary>Live ERP Records Used (${records.length})</summary>
        <div class="erp-list">${items}</div>
      </details>`;
  }

  function appendMessage(role, content) {
    $("emptyChatState")?.classList.add("hidden");
    const row = document.createElement("div");
    row.className = `msg ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = formatMarkdown(content);
    row.appendChild(bubble);

    const container = $("chatMessages");
    container.appendChild(row);
    container.scrollTop = container.scrollHeight;
    return { row, bubble };
  }

  function clearChat() {
    state.history = [];
    $("chatMessages").querySelectorAll(".msg").forEach((el) => el.remove());
    $("emptyChatState")?.classList.remove("hidden");
  }

  async function sendQuestion(question) {
    const trimmed = question.trim();
    if (!trimmed || state.streaming) return;

    const normalized = trimmed.toLowerCase().replace(/^[\s.,!?]+|[\s.,!?]+$/g, "");
    if (["clear", "clear history", "clear chat", "reset"].includes(normalized)) {
      clearChat();
      return;
    }

    state.streaming = true;
    $("sendBtn").disabled = true;
    appendMessage("user", trimmed);
    const { row, bubble } = appendMessage("assistant", "...");

    let accumulated = "";
    let records = [];

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmed,
          history: state.history.slice(-10),
          store_id: state.storeId,
          staff_role: state.staffRole,
        }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let idx;
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          let eventType = "message";
          let dataLine = "";
          for (const line of rawEvent.split(/\r?\n/)) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
          }
          if (!dataLine) continue;
          const parsed = JSON.parse(dataLine);

          if (eventType === "records") {
            records = parsed;
          } else if (eventType === "token") {
            accumulated += parsed.delta || "";
            bubble.innerHTML = formatMarkdown(accumulated);
            $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
          } else if (eventType === "error") {
            throw new Error(parsed.message || "Streaming error");
          }
        }
      }

      if (records.length) {
        const wrap = document.createElement("div");
        wrap.innerHTML = renderRecordDetails(records);
        row.appendChild(wrap);
      }

      if (accumulated) {
        state.history.push(
          { role: "user", content: trimmed },
          { role: "assistant", content: accumulated }
        );
      }
    } catch (err) {
      bubble.innerHTML = formatMarkdown(`Error: ${err.message}`);
      showToast(err.message, true);
    } finally {
      state.streaming = false;
      $("sendBtn").disabled = false;
      $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
    }
  }

  // ---------- VOICE INPUT (MEDIARECORDER + FLOAT32 WAV -> SCIPY POLYPHASE RESAMPLE -> WHISPER) ----------
  function encodeFloat32Wav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 4);
    const view = new DataView(buffer);
    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 4, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 3, true); // IEEE float32 PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 4, true);
    view.setUint16(32, 4, true);
    view.setUint16(34, 32, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 4, true);

    let pos = 44;
    for (let i = 0; i < samples.length; i++) {
      view.setFloat32(pos, Math.max(-1, Math.min(1, samples[i])), true);
      pos += 4;
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function audioBufferToMonoFloat32(audioBuf) {
    const numChannels = audioBuf.numberOfChannels;
    const len = audioBuf.length;
    if (numChannels === 1) {
      return audioBuf.getChannelData(0);
    }
    const mono = new Float32Array(len);
    for (let ch = 0; ch < numChannels; ch++) {
      const chData = audioBuf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        mono[i] += chData[i] / numChannels;
      }
    }
    return mono;
  }

  function pickRecorderMimeType() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (const mime of candidates) {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    }
    return "";
  }

  async function toggleRecording() {
    if (state.recording) {
      await stopRecording();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Microphone requires localhost or HTTPS.", true);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      state.mediaStream = stream;
      state.pcmChunks = [];

      if (typeof MediaRecorder !== "undefined") {
        const mimeType = pickRecorderMimeType();
        const recorder = mimeType
          ? new MediaRecorder(stream, { mimeType })
          : new MediaRecorder(stream);
        state.mediaRecorder = recorder;
        state.encodedChunks = [];
        recorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) state.encodedChunks.push(e.data);
        };
        recorder.start(250);
      } else {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const audioCtx = new AudioCtx();
        if (audioCtx.state === "suspended") await audioCtx.resume();
        const source = audioCtx.createMediaStreamSource(stream);
        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        const zeroGain = audioCtx.createGain();
        zeroGain.gain.value = 0;

        state.mediaRecorder = null;
        state.inputSampleRate = audioCtx.sampleRate;
        processor.onaudioprocess = (e) => {
          if (state.recording) {
            state.pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
          }
        };
        source.connect(processor);
        processor.connect(zeroGain);
        zeroGain.connect(audioCtx.destination);
        state.audioCtx = audioCtx;
      }

      state.recording = true;
      state.recStartTime = Date.now();
      $("micBtn").classList.add("recording");
      $("micLabel").textContent = "0:00";
      state.recTimerId = setInterval(() => {
        const sec = Math.floor((Date.now() - state.recStartTime) / 1000);
        $("micLabel").textContent = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
      }, 250);
    } catch (err) {
      showToast(`Microphone error: ${err.message}`, true);
    }
  }

  async function stopRecording() {
    clearInterval(state.recTimerId);
    $("micBtn").classList.remove("recording");
    $("micLabel").textContent = "Mic";

    let wavBlob = null;

    if (state.mediaRecorder) {
      const recorder = state.mediaRecorder;
      state.mediaRecorder = null;
      state.recording = false;

      const rawBlob = await new Promise((resolve) => {
        recorder.onstop = () => {
          resolve(
            new Blob(state.encodedChunks || [], {
              type: recorder.mimeType || "audio/webm",
            })
          );
        };
        if (recorder.state !== "inactive") {
          recorder.stop();
        } else {
          resolve(new Blob(state.encodedChunks || []));
        }
      });
      state.encodedChunks = [];
      if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());

      if (rawBlob.size > 0) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const decodeCtx = new AudioCtx();
        try {
          const decoded = await decodeCtx.decodeAudioData(await rawBlob.arrayBuffer());
          const mono = audioBufferToMonoFloat32(decoded);
          wavBlob = encodeFloat32Wav(mono, decoded.sampleRate);
        } catch {
          showToast("Recording was too short or could not be decoded.", true);
          return;
        } finally {
          await decodeCtx.close().catch(() => {});
        }
      }
    } else {
      await new Promise((r) => setTimeout(r, 140));
      state.recording = false;
      if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());
      if (state.audioCtx) await state.audioCtx.close().catch(() => {});

      let totalLen = 0;
      for (const c of state.pcmChunks) totalLen += c.length;
      if (totalLen > 0) {
        const merged = new Float32Array(totalLen);
        let off = 0;
        for (const c of state.pcmChunks) {
          merged.set(c, off);
          off += c.length;
        }
        wavBlob = encodeFloat32Wav(merged, state.inputSampleRate);
      }
      state.pcmChunks = [];
    }

    if (!wavBlob || wavBlob.size <= 44) return;

    try {
      const res = await fetch("/api/voice/transcribe", {
        method: "POST",
        headers: { "Content-Type": "audio/wav" },
        body: wavBlob,
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || "Transcription failed");
      if (!body.transcript) {
        showToast("No speech detected.");
        return;
      }
      await sendQuestion(body.transcript);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ---------- LIVE ERP DATA ----------
  function setKpi(valId, deltaId, newVal, prevVal) {
    $(valId).textContent = newVal;
    const dEl = $(deltaId);
    if (prevVal === undefined) {
      dEl.textContent = "";
      return;
    }
    const diff = newVal - prevVal;
    dEl.textContent = diff === 0 ? "" : diff > 0 ? `+${diff}` : `${diff}`;
  }

  function renderEvents(events) {
    const filterType = $("eventTypeFilter").value;
    const filtered = (events || []).filter(
      (e) => filterType === "ALL" || e.event_type === filterType
    );
    $("eventFeedBody").innerHTML = filtered
      .map((e) => {
        const ts = String(e.timestamp || "").split("T")[1]?.slice(0, 8) || e.timestamp;
        const deltaStr = e.delta > 0 ? `+${e.delta}` : `${e.delta}`;
        return `
          <tr>
            <td>${escapeHtml(ts)}</td>
            <td>${escapeHtml(e.store_id)}</td>
            <td>${escapeHtml(e.product_id)}</td>
            <td>${escapeHtml(e.product_name)}</td>
            <td>${escapeHtml(e.event_type)}</td>
            <td>${escapeHtml(deltaStr)}</td>
            <td>${e.floor_after} / ${e.backroom_after}</td>
          </tr>`;
      })
      .join("");
  }

  function renderAlerts(items) {
    const filter = $("alertFilter").value;
    const filtered = (items || []).filter((item) => {
      const total = Number(item.total_stock || 0);
      if (filter === "OUT") return total === 0;
      if (filter === "LOW") return total > 0;
      return true;
    });

    if (!filtered.length) {
      $("lowStockQueue").innerHTML = `<div class="muted">No matching alerts.</div>`;
      return;
    }

    $("lowStockQueue").innerHTML = filtered
      .slice(0, 20)
      .map((item) => {
        const total = Number(item.total_stock || 0);
        const tag =
          total === 0
            ? `<span class="status-tag status-oos">OUT</span>`
            : `<span class="status-tag status-low">${total} left</span>`;
        return `
          <div class="alert-row">
            <div class="alert-text">
              <strong>[${escapeHtml(item.product_id)}] ${escapeHtml(item.product_name)}</strong> ${tag}
              <div class="alert-sub">Floor ${item.floor_stock} · Back ${item.backroom_stock} · ${escapeHtml(item.aisle_bin)}</div>
            </div>
            <div class="alert-btns">
              <button class="btn btn-success btn-xs" data-action="restock10" data-pid="${escapeHtml(item.product_id)}" type="button">+10</button>
              <button class="btn btn-xs" data-action="pull4" data-pid="${escapeHtml(item.product_id)}" type="button">Pull 4</button>
            </div>
          </div>`;
      })
      .join("");
  }

  async function refreshErpData() {
    try {
      const storeOnly = $("storeOnlyEventsCheck").checked;
      const [snap, cat] = await Promise.all([
        apiJson(
          `/api/erp/snapshot?store_id=${encodeURIComponent(state.storeId)}&store_only=${storeOnly}`
        ),
        apiJson(`/api/erp/catalog?store_id=${encodeURIComponent(state.storeId)}`),
      ]);

      const prev = state.prevKpis[state.storeId];
      setKpi("kpiInStock", "deltaInStock", snap.kpis.in_stock_count, prev?.in_stock_count);
      setKpi("kpiLowStock", "deltaLowStock", snap.kpis.low_stock_count, prev?.low_stock_count);
      setKpi("kpiOutStock", "deltaOutStock", snap.kpis.out_of_stock_count, prev?.out_of_stock_count);
      setKpi("kpiEventsMin", "deltaEventsMin", snap.kpis.events_last_60s, prev?.events_last_60s);
      $("skuCountNote").textContent = `${snap.kpis.total_skus} SKUs · ${state.storeId}`;
      state.prevKpis[state.storeId] = snap.kpis;

      const items = cat.items || [];
      const sel = $("overrideSkuSelect");
      const prevSku = sel.value;
      sel.innerHTML = items
        .map(
          (it) =>
            `<option value="${escapeHtml(it.product_id)}">${escapeHtml(it.product_id)} — ${escapeHtml(it.product_name)} (Floor ${it.floor_stock} / Back ${it.backroom_stock})</option>`
        )
        .join("");
      if (prevSku && items.some((i) => String(i.product_id) === prevSku)) {
        sel.value = prevSku;
      }

      renderEvents(snap.events);
      renderAlerts(snap.low_stock);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function schedulePolling() {
    clearInterval(state.snapshotTimer);
    if (state.liveActive) {
      state.snapshotTimer = setInterval(refreshErpData, state.intervalSeconds * 1000);
    }
  }

  async function pushStreamSettings() {
    await apiJson("/api/erp/stream-settings", {
      method: "POST",
      body: JSON.stringify({
        live_active: state.liveActive,
        interval_seconds: state.intervalSeconds,
      }),
    });
    updateStatusUI();
    schedulePolling();
  }

  async function init() {
    const cfg = await apiJson("/api/config");
    state.liveActive = cfg.stream.live_active;
    state.intervalSeconds = Math.round(cfg.stream.interval_seconds);

    $("storeSelect").innerHTML = cfg.stores
      .map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`)
      .join("");
    $("roleSelect").innerHTML = cfg.roles
      .map((r) => `<option value="${escapeHtml(r)}">${escapeHtml(r)}</option>`)
      .join("");

    state.storeId = cfg.stores[0];
    state.staffRole = cfg.roles[0];
    $("liveToggle").checked = state.liveActive;
    $("intervalSlider").value = state.intervalSeconds;
    $("intervalValue").textContent = `${state.intervalSeconds}s`;

    updateStatusUI();
    await refreshErpData();
    schedulePolling();
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("storeSelect").addEventListener("change", async (e) => {
    state.storeId = e.target.value;
    updateStatusUI();
    await refreshErpData();
  });

  $("roleSelect").addEventListener("change", (e) => {
    state.staffRole = e.target.value;
    updateStatusUI();
  });

  $("liveToggle").addEventListener("change", async (e) => {
    state.liveActive = e.target.checked;
    await pushStreamSettings();
  });

  $("intervalSlider").addEventListener("input", (e) => {
    state.intervalSeconds = Number(e.target.value);
    $("intervalValue").textContent = `${state.intervalSeconds}s`;
  });
  $("intervalSlider").addEventListener("change", pushStreamSettings);

  $("clearChatBtn").addEventListener("click", clearChat);

  $("themeToggleBtn").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    $("themeToggleBtn").textContent = next === "dark" ? "Light" : "Dark";
  });

  $("chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("chatInput");
    const q = input.value;
    input.value = "";
    await sendQuestion(q);
  });

  $("micBtn").addEventListener("click", toggleRecording);

  $("sellOutBtn").addEventListener("click", async () => {
    const pid = $("overrideSkuSelect").value;
    if (!pid) return;
    await apiJson("/api/erp/override", {
      method: "POST",
      body: JSON.stringify({
        product_id: pid,
        store_id: state.storeId,
        floor_stock: 0,
        backroom_stock: 0,
        note: "Demo sell-out override",
      }),
    });
    showToast(`[${pid}] stock set to 0 at ${state.storeId}.`);
    await refreshErpData();
  });

  $("restock15Btn").addEventListener("click", async () => {
    const pid = $("overrideSkuSelect").value;
    if (!pid) return;
    await apiJson("/api/erp/restock-quick", {
      method: "POST",
      body: JSON.stringify({
        product_id: pid,
        store_id: state.storeId,
        add_floor: 15,
        note: "Demo restock +15",
      }),
    });
    showToast(`[${pid}] restocked +15 at ${state.storeId}.`);
    await refreshErpData();
  });

  $("lowStockQueue").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-action]");
    if (!btn) return;
    const pid = btn.dataset.pid;
    try {
      if (btn.dataset.action === "restock10") {
        await apiJson("/api/erp/restock-quick", {
          method: "POST",
          body: JSON.stringify({
            product_id: pid,
            store_id: state.storeId,
            add_floor: 10,
            note: "Quick restock +10",
          }),
        });
        showToast(`[${pid}] restocked +10.`);
      } else if (btn.dataset.action === "pull4") {
        await apiJson("/api/erp/transfer", {
          method: "POST",
          body: JSON.stringify({
            product_id: pid,
            store_id: state.storeId,
            qty: 4,
          }),
        });
        showToast(`Transferred up to 4 units of [${pid}] to ${state.storeId}.`);
      }
      await refreshErpData();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("eventTypeFilter").addEventListener("change", refreshErpData);
  $("storeOnlyEventsCheck").addEventListener("change", refreshErpData);
  $("alertFilter").addEventListener("change", refreshErpData);

  init().catch((err) => showToast(err.message, true));
})();
