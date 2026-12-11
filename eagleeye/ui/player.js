// Eagle Eye replay player (Streamlit components v2, mounted in a shadow root).
//
// Plays a saved run over its face-pixelated video and draws, in sync, what the
// pipeline produced at each sampled frame: person boxes, body poses, risk, the
// rule reasons, the vision model's description and the incidents it raised.
// Detections are interpolated between sampled frames by tracker id so the
// overlay moves with the footage instead of jumping every 0.25 s.
//
// Model and rule text is inserted with textContent only: it is model output,
// never markup.

const SKELETON = [[0, 1], [0, 2], [2, 4], [1, 3], [3, 5], [0, 6], [1, 7], [6, 7], [6, 8], [8, 10], [7, 9], [9, 11]];
const SEVERITY = { critical: "#F04438", high: "#F97316", elevated: "#F5A524", normal: "#2DD4A7" };
const STATUS = {
  caught: { color: "#2DD4A7", group: "Caught" },
  quiet: { color: "#60A5FA", group: "Correctly quiet" },
  false_alarm: { color: "#F97316", group: "False alarm" },
  missed: { color: "#8B98A5", group: "Missed (shown on purpose)" },
  alerted: { color: "#F04438", group: "Your clip" },
  no_alert: { color: "#60A5FA", group: "Your clip" },
};
const MAX_INTERPOLATION_GAP_S = 1.0;
const HOLD_S = 0.5;
const instances = new WeakMap();

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function clock(t) {
  const s = Math.max(0, t || 0);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}

function riskColor(score, threshold) {
  if (score >= threshold) return "#F04438";
  if (score >= 25) return "#F5A524";
  return "#2DD4A7";
}

function frameIndexAt(frames, t) {
  let lo = 0, hi = frames.length - 1, best = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t + 1e-6) { best = mid; lo = mid + 1; } else { hi = mid - 1; }
  }
  return best;
}

function buildEvents(clip) {
  const events = [];
  let lastReason = "";
  let seenPeople = false;
  for (const f of clip.frames) {
    if (!seenPeople && f.p > 0) {
      seenPeople = true;
      events.push({ t: f.t, kind: "detect", text: `${f.p} ${f.p === 1 ? "person" : "people"} tracked with body pose` });
    }
    const reason = f.r[0] || "";
    if (reason && reason !== lastReason) events.push({ t: f.t, kind: "rule", text: reason });
    lastReason = reason;
    if (f.m) events.push({ t: f.t, kind: "model", text: f.m });
    else if (f.e) events.push({ t: f.t, kind: "error", text: `Vision model call failed: ${f.e}` });
  }
  for (const inc of clip.incidents) {
    events.push({
      t: inc.start, kind: "incident",
      text: `Incident #${inc.id} raised · ${inc.severity.toUpperCase()} · ${inc.categories.join(", ").replace(/_/g, " ")}`,
    });
  }
  return events.sort((a, b) => a.t - b.t);
}

class Player {
  constructor(root, data) {
    this.root = root;
    this.data = data;
    this.clips = data.clips;
    this.showBoxes = true;
    this.showPose = true;
    this.raf = 0;
    this.renderedEvents = -1;
    this.lastFrame = -2;
    this.build();
    this.load(data.default, true);
  }

  build() {
    const wrap = el("div", "ee");
    this.root.appendChild(wrap);

    // Clip picker, grouped by outcome.
    const picker = el("div", "picker");
    const groups = {};
    for (const clip of this.clips) {
      if (!groups[clip.status]) {
        const g = el("div", "group");
        g.appendChild(el("div", "group-label", STATUS[clip.status]?.group || clip.status));
        g.appendChild(el("div", "chips"));
        groups[clip.status] = g;
        picker.appendChild(g);
      }
      const chip = el("button", "chip");
      chip.type = "button";
      chip.dataset.id = clip.id;
      const dot = el("span", "dot");
      dot.style.background = STATUS[clip.status]?.color || "#8B98A5";
      chip.append(dot, el("span", "", clip.title));
      chip.addEventListener("click", () => this.load(clip.id, true));
      groups[clip.status].querySelector(".chips").appendChild(chip);
    }
    if (this.clips.length > 1) wrap.appendChild(picker);

    const main = el("div", "main");
    wrap.appendChild(main);

    // Left: stage + controls + timeline.
    const left = el("div", "left");
    main.appendChild(left);
    const head = el("div", "head");
    this.titleEl = el("div", "title");
    this.verdictEl = el("span", "verdict");
    this.metaEl = el("div", "meta");
    const titleRow = el("div", "title-row");
    titleRow.append(this.titleEl, this.verdictEl);
    head.append(titleRow, this.metaEl);
    left.appendChild(head);

    this.stage = el("div", "stage");
    this.video = el("video");
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.preload = "auto";
    this.video.setAttribute("aria-label", "Recorded CCTV clip with faces pixelated");
    this.canvas = el("canvas", "overlay");
    this.ctx = this.canvas.getContext("2d");
    this.clockEl = el("div", "badge clock");
    this.riskBadge = el("div", "badge risk");
    this.banner = el("div", "banner");
    this.bigPlay = el("button", "big-play");
    this.bigPlay.type = "button";
    this.bigPlay.setAttribute("aria-label", "Play");
    this.bigPlay.innerHTML = '<svg viewBox="0 0 24 24" width="30" height="30"><path d="M8 5v14l11-7z" fill="currentColor"/></svg>';
    this.endCard = el("div", "end-card");
    this.errorEl = el("div", "error", "This clip's video could not be loaded.");
    this.stage.append(this.video, this.canvas, this.clockEl, this.riskBadge, this.banner, this.bigPlay, this.endCard, this.errorEl);
    left.appendChild(this.stage);

    const controls = el("div", "controls");
    this.playBtn = el("button", "ctl play");
    this.playBtn.type = "button";
    const restart = el("button", "ctl", "↺ Restart");
    restart.type = "button";
    this.speedBtn = el("button", "ctl", "1×");
    this.speedBtn.type = "button";
    this.boxBtn = el("button", "ctl toggle on", "Boxes");
    this.boxBtn.type = "button";
    this.poseBtn = el("button", "ctl toggle on", "Pose");
    this.poseBtn.type = "button";
    this.timeEl = el("span", "time");
    controls.append(this.playBtn, restart, this.speedBtn, this.boxBtn, this.poseBtn, el("span", "spacer"), this.timeEl);
    left.appendChild(controls);

    const tl = el("div", "timeline");
    this.tlCanvas = el("canvas");
    this.tlCtx = this.tlCanvas.getContext("2d");
    tl.appendChild(this.tlCanvas);
    const legend = el("div", "legend");
    legend.innerHTML = '<span><i class="lg risk"></i>Fused risk</span><span><i class="lg line"></i>Alert line</span>' +
      '<span><i class="lg band"></i>Incident</span><span><i class="lg dia"></i>Model described a frame</span>';
    left.append(tl, legend);

    // Right: live readout.
    const right = el("div", "right");
    main.appendChild(right);

    const riskCard = el("div", "card");
    riskCard.appendChild(el("div", "label", "Risk now"));
    const riskRow = el("div", "risk-row");
    this.riskNum = el("div", "risk-num", "0");
    this.riskWord = el("div", "risk-word", "Calm");
    riskRow.append(this.riskNum, this.riskWord);
    const bar = el("div", "bar");
    this.barFill = el("div", "fill");
    this.barLine = el("div", "line");
    bar.append(this.barFill, this.barLine);
    this.subStats = el("div", "sub");
    riskCard.append(riskRow, bar, this.subStats);

    const modelCard = el("div", "card");
    modelCard.appendChild(el("div", "label", "What the vision model sees"));
    this.modelText = el("div", "model-text");
    this.modelMeta = el("div", "model-meta");
    modelCard.append(this.modelText, this.modelMeta);

    const whyCard = el("div", "card");
    whyCard.appendChild(el("div", "label", "Why (rules on tracks and poses)"));
    this.whyEl = el("div", "why");
    whyCard.appendChild(this.whyEl);

    const logCard = el("div", "card log-card");
    logCard.appendChild(el("div", "label", "Event log"));
    this.logEl = el("ol", "log");
    logCard.appendChild(this.logEl);

    right.append(riskCard, modelCard, whyCard, logCard);

    this.statsEl = el("div", "stats");
    wrap.appendChild(this.statsEl);

    // Wiring.
    this.video.addEventListener("play", () => this.onPlayState());
    this.video.addEventListener("pause", () => this.onPlayState());
    this.video.addEventListener("ended", () => this.onEnded());
    this.video.addEventListener("seeking", () => this.stage.classList.remove("ended"));
    this.video.addEventListener("seeked", () => this.tick(true));
    this.video.addEventListener("loadedmetadata", () => { this.resize(); this.tick(true); });
    this.video.addEventListener("error", () => this.stage.classList.add("has-error"));
    this.bigPlay.addEventListener("click", () => this.play());
    this.playBtn.addEventListener("click", () => (this.video.paused ? this.play() : this.video.pause()));
    restart.addEventListener("click", () => { this.video.currentTime = 0; this.play(); });
    this.speedBtn.addEventListener("click", () => {
      this.video.playbackRate = this.video.playbackRate === 1 ? 0.5 : 1;
      this.speedBtn.textContent = this.video.playbackRate === 1 ? "1×" : "0.5×";
    });
    this.boxBtn.addEventListener("click", () => { this.showBoxes = !this.showBoxes; this.boxBtn.classList.toggle("on", this.showBoxes); this.tick(true); });
    this.poseBtn.addEventListener("click", () => { this.showPose = !this.showPose; this.poseBtn.classList.toggle("on", this.showPose); this.tick(true); });
    this.stage.addEventListener("click", (e) => {
      if (e.target === this.video || e.target === this.canvas) this.video.paused ? this.play() : this.video.pause();
    });
    this.tlCanvas.addEventListener("pointerdown", (e) => this.seekFromTimeline(e));
    this.tlCanvas.addEventListener("pointermove", (e) => { if (e.buttons) this.seekFromTimeline(e); });
    this.resizeObserver = new ResizeObserver(() => { this.resize(); this.tick(true); });
    this.resizeObserver.observe(this.stage);
    this.resizeObserver.observe(tl);
    this.visible = false;
    this.pausedByScroll = false;
    // isIntersecting is true for any overlap, even on the first callback, so a
    // clip peeking in at the bottom of the page would start playing unseen.
    // Play only once most of the stage is on screen; pause once most has left.
    this.visibilityObserver = new IntersectionObserver(([entry]) => {
      this.visible = entry.intersectionRatio >= 0.6;
      if (this.visible && (this.pendingAutoplay || this.pausedByScroll)) {
        this.pendingAutoplay = false;
        this.pausedByScroll = false;
        this.play();
      } else if (!this.visible && !this.video.paused) {
        this.pausedByScroll = true;
        this.video.pause();
      }
    }, { threshold: [0, 0.6] });
    this.visibilityObserver.observe(this.stage);
  }

  load(id, autoplay) {
    const clip = this.clips.find((c) => c.id === id) || this.clips[0];
    if (!clip) return;
    this.clip = clip;
    this.events = buildEvents(clip);
    this.renderedEvents = -1;
    this.lastFrame = -2;
    this.stage.classList.remove("has-error", "ended");
    this.root.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.dataset.id === clip.id));
    this.titleEl.textContent = clip.title;
    this.verdictEl.textContent = clip.verdict;
    this.verdictEl.className = `verdict ${clip.status}`;
    this.metaEl.textContent = clip.meta || "";
    // A clip with baked-in borders is zoomed to its picture: the stage takes the
    // crop's shape and the video is scaled and shifted so the borders fall outside.
    const [cx, cy, cw, ch] = clip.crop || [0, 0, clip.width, clip.height];
    this.view = { x: cx, y: cy, w: cw, h: ch };
    this.stage.style.aspectRatio = `${cw} / ${ch}`;
    Object.assign(this.video.style, {
      width: `${(clip.width / cw) * 100}%`, height: `${(clip.height / ch) * 100}%`,
      left: `${(-cx / cw) * 100}%`, top: `${(-cy / ch) * 100}%`,
    });
    this.video.src = new URL(clip.url, document.baseURI).href;
    this.video.playbackRate = 1;
    this.speedBtn.textContent = "1×";
    this.renderStats();
    this.renderEndCard();
    this.resize();
    this.tick(true);
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.pausedByScroll = false;
    if (autoplay && !reduced && this.visible) this.play();
    else {
      this.pendingAutoplay = Boolean(autoplay && !reduced);
      this.onPlayState();
    }
  }

  play() {
    this.pendingAutoplay = false;
    this.pausedByScroll = false;
    this.stage.classList.remove("ended");
    const p = this.video.play();
    if (p && p.catch) p.catch(() => this.onPlayState());
  }

  onPlayState() {
    const playing = !this.video.paused && !this.video.ended;
    this.stage.classList.toggle("paused", !playing);
    this.playBtn.innerHTML = playing
      ? '<svg viewBox="0 0 24 24" width="16" height="16"><path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor"/></svg>'
      : '<svg viewBox="0 0 24 24" width="16" height="16"><path d="M8 5v14l11-7z" fill="currentColor"/></svg>';
    this.playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
    cancelAnimationFrame(this.raf);
    if (playing) {
      const loop = () => {
        if (!this.stage.isConnected) { this.destroy(); return; }  // unmounted by a Streamlit rerun
        this.tick(false);
        this.raf = requestAnimationFrame(loop);
      };
      this.raf = requestAnimationFrame(loop);
    } else {
      this.tick(true);
    }
  }

  onEnded() {
    this.stage.classList.add("ended");
    this.onPlayState();
  }

  seekFromTimeline(e) {
    const rect = this.tlCanvas.getBoundingClientRect();
    const duration = this.video.duration || this.clip.duration;
    if (!duration) return;
    const x = Math.min(Math.max(e.clientX - rect.left, 0), rect.width);
    this.video.currentTime = (x / rect.width) * duration;
    this.stage.classList.remove("ended");
    this.tick(true);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const sw = this.stage.clientWidth, sh = this.stage.clientHeight;
    if (sw && sh) {
      this.canvas.width = Math.round(sw * dpr);
      this.canvas.height = Math.round(sh * dpr);
      this.canvas.style.width = `${sw}px`;
      this.canvas.style.height = `${sh}px`;
    }
    const tw = this.tlCanvas.parentElement.clientWidth;
    this.tlCanvas.width = Math.round(tw * dpr);
    this.tlCanvas.height = Math.round(76 * dpr);
    this.tlCanvas.style.width = `${tw}px`;
    this.tlCanvas.style.height = "76px";
  }

  tick(force) {
    const clip = this.clip;
    if (!clip) return;
    const t = this.video.currentTime || 0;
    const duration = this.video.duration || clip.duration || 1;
    const index = frameIndexAt(clip.frames, t);
    this.drawOverlay(t, index);
    this.drawTimeline(t, duration);
    this.clockEl.textContent = `${clock(t)} / ${clock(duration)}`;
    this.timeEl.textContent = `${clock(t)} / ${clock(duration)}`;
    if (force || index !== this.lastFrame) {
      this.lastFrame = index;
      this.renderReadout(t, index);
    }
    this.renderBanner(t);
    this.renderLog(t);
  }

  detectionsAt(t, index) {
    const frames = this.clip.frames;
    if (index < 0) return [];
    const f0 = frames[index], f1 = frames[index + 1];
    const out = [];
    const nextByTrack = new Map();
    const canLerp = f1 && f1.t - f0.t <= MAX_INTERPOLATION_GAP_S;
    if (canLerp) for (const d of f1.d) if (d[0] !== null) nextByTrack.set(d[0], d);
    const a = canLerp ? (t - f0.t) / (f1.t - f0.t) : 0;
    const stale = t - f0.t > HOLD_S && !canLerp;
    if (stale) return out;
    for (const d of f0.d) {
      const n = d[0] !== null ? nextByTrack.get(d[0]) : null;
      if (!n) { out.push(d); continue; }
      const box = [2, 3, 4, 5].map((k) => d[k] + (n[k] - d[k]) * a);
      let pts = d[6];
      if (d[6] && n[6]) {
        pts = d[6].map((p, i) => (p && n[6][i] ? [p[0] + (n[6][i][0] - p[0]) * a, p[1] + (n[6][i][1] - p[1]) * a] : p));
      }
      out.push([d[0], d[1], ...box, pts]);
    }
    return out;
  }

  drawOverlay(t, index) {
    const ctx = this.ctx, clip = this.clip;
    const W = this.canvas.width, H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (!this.showBoxes && !this.showPose) return;
    const view = this.view || { x: 0, y: 0, w: clip.width, h: clip.height };
    const sx = W / view.w, sy = H / view.h;
    const dpr = window.devicePixelRatio || 1;
    ctx.save();
    ctx.translate(-view.x * sx, -view.y * sy);
    const frame = index >= 0 ? clip.frames[index] : null;
    const personColor = riskColor(frame ? frame.s : 0, clip.threshold);
    for (const d of this.detectionsAt(t, index)) {
      const [track, label, x1, y1, x2, y2, pts] = d;
      const isPerson = label === "person";
      const color = isPerson ? personColor : "#60A5FA";
      if (this.showBoxes) {
        ctx.strokeStyle = color;
        ctx.lineWidth = (isPerson ? 2 : 1.25) * dpr;
        ctx.globalAlpha = isPerson ? 0.95 : 0.6;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
        const tag = isPerson ? `#${track ?? "?"}` : label;
        ctx.font = `${600} ${11 * dpr}px Inter, system-ui, sans-serif`;
        const tw = ctx.measureText(tag).width + 8 * dpr;
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = color;
        ctx.fillRect(x1 * sx, y1 * sy - 16 * dpr, tw, 16 * dpr);
        ctx.fillStyle = "#0B0F14";
        ctx.fillText(tag, x1 * sx + 4 * dpr, y1 * sy - 4 * dpr);
      }
      if (this.showPose && pts) {
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = "#A7F3D0";
        ctx.lineWidth = 2 * dpr;
        ctx.lineCap = "round";
        for (const [i, j] of SKELETON) {
          if (!pts[i] || !pts[j]) continue;
          ctx.beginPath();
          ctx.moveTo(pts[i][0] * sx, pts[i][1] * sy);
          ctx.lineTo(pts[j][0] * sx, pts[j][1] * sy);
          ctx.stroke();
        }
        ctx.fillStyle = "#ECFDF5";
        for (const p of pts) {
          if (!p) continue;
          ctx.beginPath();
          ctx.arc(p[0] * sx, p[1] * sy, 2.4 * dpr, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.globalAlpha = 1;
    ctx.restore();
  }

  drawTimeline(t, duration) {
    const ctx = this.tlCtx, clip = this.clip;
    const W = this.tlCanvas.width, H = this.tlCanvas.height;
    const dpr = window.devicePixelRatio || 1;
    const top = 14 * dpr, bottom = H - 6 * dpr, h = bottom - top;
    const x = (time) => (time / duration) * W;
    const y = (score) => bottom - (Math.min(score, 100) / 100) * h;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "rgba(255,255,255,0.035)";
    ctx.fillRect(0, top, W, h);
    for (const inc of clip.incidents) {
      ctx.fillStyle = "rgba(240,68,56,0.22)";
      ctx.fillRect(x(inc.start), top, Math.max(x(inc.end) - x(inc.start), 3 * dpr), h);
    }
    const frames = clip.frames;
    if (frames.length) {
      const grad = ctx.createLinearGradient(0, top, 0, bottom);
      grad.addColorStop(0, "rgba(240,68,56,0.55)");
      grad.addColorStop(0.45, "rgba(245,165,36,0.35)");
      grad.addColorStop(1, "rgba(45,212,167,0.08)");
      ctx.beginPath();
      ctx.moveTo(x(frames[0].t), bottom);
      for (const f of frames) ctx.lineTo(x(f.t), y(f.s));
      ctx.lineTo(x(frames[frames.length - 1].t), bottom);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.beginPath();
      frames.forEach((f, i) => (i ? ctx.lineTo(x(f.t), y(f.s)) : ctx.moveTo(x(f.t), y(f.s))));
      ctx.strokeStyle = "#F5A524";
      ctx.lineWidth = 1.5 * dpr;
      ctx.stroke();
      ctx.fillStyle = "#93C5FD";
      for (const f of frames) {
        if (!f.m) continue;
        const cx = x(f.t), cy = 7 * dpr, r = 3.5 * dpr;
        ctx.beginPath();
        ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy); ctx.lineTo(cx, cy + r); ctx.lineTo(cx - r, cy);
        ctx.closePath();
        ctx.fill();
      }
    }
    ctx.setLineDash([4 * dpr, 4 * dpr]);
    ctx.strokeStyle = "rgba(240,68,56,0.85)";
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, y(clip.threshold));
    ctx.lineTo(W, y(clip.threshold));
    ctx.stroke();
    ctx.setLineDash([]);
    const px = x(t);
    ctx.strokeStyle = "#E6EDF3";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.stroke();
  }

  renderReadout(t, index) {
    const clip = this.clip;
    const f = index >= 0 ? clip.frames[index] : null;
    const score = f ? f.s : 0;
    const color = riskColor(score, clip.threshold);
    this.riskNum.textContent = String(score);
    this.riskNum.style.color = color;
    const inIncident = clip.incidents.some((inc) => t >= inc.start - 0.05 && t <= inc.end);
    this.riskWord.textContent = score >= clip.threshold ? "Alert" : inIncident ? "In incident" : score >= 25 ? "Watching" : "Calm";
    this.riskWord.style.color = color;
    this.barFill.style.width = `${Math.min(score, 100)}%`;
    this.barFill.style.background = color;
    this.barLine.style.left = `${clip.threshold}%`;
    this.subStats.textContent = f ? `Rules ${f.g} · ${f.p} ${f.p === 1 ? "person" : "people"} in view` : "Waiting for the first sampled frame";
    this.riskBadge.textContent = `RISK ${score}`;
    this.riskBadge.style.borderColor = color;
    this.riskBadge.style.color = color;

    let described = null;
    for (let i = index; i >= 0; i--) if (clip.frames[i].m) { described = clip.frames[i]; break; }
    if (described) {
      if (this.modelText.textContent !== described.m) {
        this.modelText.textContent = described.m;
        this.modelText.classList.remove("fresh");
        void this.modelText.offsetWidth;
        this.modelText.classList.add("fresh");
      }
      this.modelMeta.textContent = `Described the frame at ${clock(described.t)} · ${clip.model}${clip.where ? ", " + clip.where : ""}`;
    } else if (clip.frames.slice(0, index + 1).some((fr) => fr.e)) {
      const failed = clip.frames.slice(0, index + 1).filter((fr) => fr.e).pop();
      this.modelText.textContent = "The vision model call failed, so the rules decided alone.";
      this.modelMeta.textContent = failed.e;
    } else {
      this.modelText.textContent = clip.model === "none"
        ? "No vision model in this run: the detectors and rules decide alone."
        : "The model is called only when risk rises, or every 1.5 s as a heartbeat.";
      this.modelMeta.textContent = "";
    }

    this.whyEl.replaceChildren();
    const reasons = f ? f.r : [];
    if (reasons.length) for (const r of reasons) this.whyEl.appendChild(el("span", "reason", r));
    else this.whyEl.appendChild(el("span", "muted", "No risky motion in this frame."));
  }

  renderBanner(t) {
    const active = this.clip.incidents.find((inc) => t >= inc.start - 0.05 && t <= inc.end + 0.8);
    this.stage.classList.toggle("alerting", Boolean(active));
    if (!active) { this.banner.replaceChildren(); return; }
    if (this.banner.dataset.id === String(active.id) && this.banner.childElementCount) return;
    this.banner.dataset.id = String(active.id);
    const color = SEVERITY[active.severity] || SEVERITY.high;
    const pill = el("span", "sev", active.severity.toUpperCase());
    pill.style.background = color;
    const what = el("span", "what", `Incident #${active.id} · ${active.categories.join(", ").replace(/_/g, " ")}`);
    const when = el("span", "when", `flagged ${active.latencyMs} ms after the frame`);
    this.banner.replaceChildren(pill, what, when);
  }

  renderLog(t) {
    const shown = this.events.filter((e) => e.t <= t + 1e-6);
    if (shown.length === this.renderedEvents) return;
    this.renderedEvents = shown.length;
    this.logEl.replaceChildren();
    if (!shown.length) {
      this.logEl.appendChild(el("li", "muted", "Events appear here as the run plays."));
      return;
    }
    for (const e of shown.slice().reverse()) {
      const li = el("li", `ev ${e.kind}`);
      li.append(el("span", "ev-t", clock(e.t)), el("span", "ev-k", { detect: "Detect", rule: "Rule", model: "Model", error: "Error", incident: "Alert" }[e.kind]), el("span", "ev-x", e.text));
      li.addEventListener("click", () => { this.video.currentTime = e.t; this.tick(true); });
      this.logEl.appendChild(li);
    }
  }

  renderStats() {
    const s = this.clip.stats;
    const items = [
      ["Frames sampled", s.frames],
      ["Model calls", s.modelCalls],
      ["Median frame → decision", s.medianMs != null ? `${Math.round(s.medianMs)} ms` : "-"],
      ["Frames needing no review", s.skippable != null ? `${Math.round(s.skippable * 100)}%` : "-"],
      [s.peopleLabel || "People (estimate)", s.people],
    ];
    this.statsEl.replaceChildren(...items.map(([k, v]) => {
      const box = el("div", "stat");
      box.append(el("div", "v", String(v)), el("div", "k", k));
      return box;
    }));
  }

  renderEndCard() {
    const clip = this.clip;
    const tag = el("span", `verdict ${clip.status}`, clip.verdict);
    const note = el("p", "", clip.note);
    const replay = el("button", "ctl", "↺ Replay");
    replay.type = "button";
    replay.addEventListener("click", () => { this.video.currentTime = 0; this.play(); });
    const row = el("div", "end-actions");
    row.append(replay);
    if (this.clips.length > 1) {
      const index = this.clips.indexOf(clip);
      const next = this.clips[(index + 1) % this.clips.length];
      const nextBtn = el("button", "ctl primary", `Next: ${next.title} →`);
      nextBtn.type = "button";
      nextBtn.addEventListener("click", () => this.load(next.id, true));
      row.append(nextBtn);
    }
    this.endCard.replaceChildren(tag, note, row);
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.visibilityObserver.disconnect();
    this.video.pause();
    this.video.removeAttribute("src");
    this.video.load();
  }
}

// Streamlit calls this on mount and again whenever the script reruns. The
// player is built once per mount point and kept while its data is unchanged,
// so a click elsewhere on the page never restarts the video. No cleanup
// function is returned for the same reason; the animation loop stops itself
// when the element leaves the page.
export default function (component) {
  const { data, parentElement } = component;
  if (!data || !data.src) return undefined;
  const existing = instances.get(parentElement);
  if (existing && existing.src === data.src && (!existing.player || existing.player.stage.isConnected)) return undefined;
  if (existing && existing.player) existing.player.destroy();
  parentElement.querySelectorAll(".ee, .ee-status").forEach((node) => node.remove());
  const entry = { src: data.src, player: null };
  instances.set(parentElement, entry);

  const status = el("div", "ee-status", "Loading the recorded runs…");
  parentElement.appendChild(status);
  fetch(new URL(data.src, document.baseURI).href)
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((payload) => {
      if (instances.get(parentElement) !== entry) return;  // superseded by a newer mount
      status.remove();
      if (!payload.clips || !payload.clips.length) {
        parentElement.appendChild(el("div", "ee-status", "No recorded runs are available."));
        return;
      }
      entry.player = new Player(parentElement, payload);
    })
    .catch(() => {
      status.textContent = "The recorded runs could not be loaded. Reload the page to try again.";
    });
  return undefined;
}
