"use strict";

const $ = id => document.getElementById(id);
const sides = ["query", "match"];
const cache = new Map();
const seek = $("seek");
let items = [];
let scan = null;
let current = -1;
let pair = [];
let duration = 0;
let wanted = false;
let looping = true;
let audio = -1;
let generation = 0;
let dragging = false;
let frameTimer;

function icon(button, name, label) {
  button.querySelector("use").setAttribute("href", "#" + name);
  if (label) {
    button.title = label;
    button.setAttribute("aria-label", label);
  }
}

function status(message = "") {
  $("status").hidden = !message;
  $("status").textContent = message;
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

const pad = number => String(number).padStart(2, "0");

function timestamp(ms) {
  if (!Number.isFinite(ms)) return "—";
  const seconds = Math.floor(ms / 1000);
  const hours = Math.floor(seconds / 3600);
  return (hours ? hours + ":" : "") + pad(Math.floor(seconds / 60) % 60) + ":" + pad(seconds % 60);
}

function pct(value, decimals = 0) {
  return Number.isFinite(value) ? (value * 100).toFixed(decimals) + "%" : "—";
}

function mediaUrl(path) {
  if (typeof path !== "string") throw new Error("A clip is missing a local path.");
  const url = new URL(path, location.href);
  if (url.origin !== location.origin || !url.pathname.startsWith("/media/")) {
    throw new Error("The playlist contains an unsupported media path.");
  }
  return url.href;
}

function sourceLabel(item, key) {
  const { label } = item[key];
  return key === "match" && /^pro\d+$/i.test(label) ? item.agent + " POV · " + label : label;
}

function readout(item, key) {
  const side = item[key];
  const report = side.observation || {};
  const p = report.positions;
  const card = element("section", "");
  card.className = "readout";
  const panel = element("div", "");
  panel.append(element("h3", sourceLabel(item, key) + " · " + timestamp(side.at_ms)));
  card.append(panel);
  if (!p) {
    panel.append(element("p", report.reason || "No HUD data for this moment."));
    return card;
  }
  const data = element("dl", "");
  if (side.event) {
    const e = side.event;
    const recent = e.recent.map(kind => kind.replaceAll("_", " ")).join(", ");
    for (const [label, value] of [
      ["Last unchanged", e.previous_ms + " ms"], ["First change", e.event_ms + " ms"],
      ["Confirmed", e.confirmed_ms + " ms"], ["POV", e.pov],
      ["Earlier triggers", recent || "None detected"],
    ]) data.append(element("dt", label), element("dd", value));
  }
  for (const [title, value] of [
    ["Round HUD", p.phase === "clock" ? "Timer" : p.phase === "planted" ? "Spike planted" : "Unknown"],
    ["Teammates alive", p.teammates_alive],
    ["Unresolved positions", p.unresolved_teammates],
    ["Enemies alive", p.enemies_alive],
    ["Agent", p.agent],
    ["Health", p.resources?.health],
    ["Armor", p.resources?.armor],
    ["Seconds", p.resources?.clock_seconds],
    ["Own marker", p.map_obstructed ? "Obscured" : p.own_xy ? "Detected" : "Unknown"],
    ["Teammate markers", p.teammate_xy?.length],
    ["Possible groups", p.possible_groups?.length],
    ["Enemy map candidates", p.enemy_map_candidates_xy?.length],
    ["Repeated outline", p.repeated_outline == null ? "—" : p.repeated_outline ? "Detected" : "None"],
  ]) {
    data.append(element("dt", title), element("dd", value ?? "—"));
  }
  panel.append(data);
  if (side.map_preview) {
    const image = document.createElement("img");
    image.src = mediaUrl(side.map_preview);
    image.alt = "Estimated map positions for " + side.label;
    image.loading = "lazy";
    image.addEventListener("error", () => image.remove());
    card.append(image);
  }
  return card;
}

function render(item) {
  $("title").textContent = (item.context_gaps?.length ? "Location only · " : "") + item.title;
  $("map").textContent = item.map;
  $("agent").textContent = item.agent;
  $("number").textContent = pad(current + 1);
  $("total").textContent = pad(items.length);
  $("back").disabled = $("forward").disabled = items.length < 2;
  $("forward").title = current === items.length - 1 ? "Return to first pair (→)" : "Next pair (→)";
  [...$("playlist").children].forEach((button, index) => {
    button.setAttribute("aria-current", String(index === current));
  });
  for (const key of sides) {
    const side = item[key];
    const container = $(key);
    const name = container.querySelector(".name");
    name.textContent = sourceLabel(item, key);
    name.title = name.textContent;
    const time = container.querySelector("time");
    time.textContent = timestamp(side.at_ms);
    time.title = "Original moment · " + side.at_ms + " ms";
    const change = container.querySelector(".event-change");
    change.hidden = !side.event && !scan;
    if (scan) {
      const hud = side.observation.positions;
      const angle = hud.normalized?.facing_deg;
      const heading = angle == null ? "Facing unknown" : "Est. facing " + Math.round(angle)%360 + "°";
      change.replaceChildren(element("span", heading + " · " + (hud.phase === "clock" ? "Timer" : "Planted")),
        element("strong", (hud.teammates_alive + 1) + " vs " + hud.enemies_alive));
    } else if (side.event) {
      const e = side.event;
      const label = {teammate_death: "Teammates alive", enemy_death: "Enemies alive", spike_planted: "Round HUD"}[e.kind];
      change.replaceChildren(element("span", label), element("strong", e.before + " → " + e.after));
    }
  }

  const similarity = item.similarity || {};
  $("score").textContent = pct(similarity.score, 1);
  $("metrics").replaceChildren();
  const parts = similarity.components;
  const context = parts && Object.keys(parts).length > 1;
  document.querySelector(".summary h2").textContent = context ? "Scene + HUD" : "Scene only";
  document.querySelector(".note").textContent = context
    ? "This score combines the scene, map positions and available HUD cues. Missing markers earn no points. Open Map & HUD estimates for the breakdown."
    : "Similarity measures visual resemblance. A close match doesn’t establish the same situation or the best action.";
  if (scan) {
    const weak = item.context_gaps?.length;
    document.querySelector(".summary h2").textContent = weak ? "Location only" : "Situation match";
    document.querySelector(".note").textContent = weak
      ? "Excluded from close matches · " + item.context_gaps.join(" · ") + ". Use this pair for map reference only."
      : "Matched across " + scan.query_windows + " player and " + scan.expert_windows +
        " pro moments using earlier footage. Side and facing are estimates. Similar starts can lead to different encounters. Player POV " + scan.query_pov + ".";
  }
  if (item.query.event) {
    document.querySelector(".summary h2").textContent = "Before the event";
    document.querySelector(".note").textContent = "Top match from " + item.compared +
      " pro moments with the same estimated trigger. Press M to jump to the first HUD change. Only earlier footage affects the score.";
  }
  const labels = {recent: "Prior events", scene: "Scene", own: "Own position", team: "Team positions",
    teammates_alive: "Teammates alive", enemies_alive: "Enemies alive", phase: "Round HUD",
    enemy_markers: "Enemy map candidates", outline: "Repeated outline"};
  const breakdown = $("breakdown");
  breakdown.hidden = !context;
  breakdown.replaceChildren();
  if (context) {
    breakdown.append(element("h3", "Points toward similarity · " + pct(similarity.coverage) + " of query evidence compared"));
    const list = element("dl", "");
    for (const key of Object.keys(parts)) {
      const points = similarity.contributions[key];
      list.append(element("dt", labels[key]), element("dd", Number.isFinite(points) ? (points * 100).toFixed(1) : "Unknown"));
    }
    breakdown.append(list);
  }
  const metrics = context ? [["Scene", parts.scene], ["Position", parts.own], ["Team", parts.team]]
    : [["Layout", similarity.layout], ["Color", similarity.color], ["Motion", similarity.movement]];
  for (const [title, value] of metrics) {
    const group = element("div", "");
    group.className = "metric";
    const label = element("div", title);
    label.append(element("span", pct(value)));
    const bar = document.createElement("meter");
    bar.setAttribute("aria-label", title + " similarity");
    if (Number.isFinite(value)) bar.value = value;
    else {
      bar.setAttribute("aria-hidden", "true");
      label.title = "No reliable measurement";
    }
    group.append(label, bar);
    $("metrics").append(group);
  }
  const geo = item.geometry;
  const check = geo?.status === "aligned features" ? geo.inliers + " aligned points" : "Unverified";
  $("alignment").textContent = check;
  $("alignment").title = Number.isFinite(geo?.inliers) ? geo.inliers + " aligned points" : "Insufficient detail";
  $("readouts").replaceChildren(...sides.map(key => readout(item, key)));
  $("legend").hidden = !sides.some(key => item[key].map_preview);
}

function setAudio(selected) {
  audio = selected;
  pair.forEach((video, i) => {
    video.muted = i !== audio;
    const button = $(sides[i]).querySelector(".sound");
    icon(button, video.muted ? "muted" : "audible");
    button.setAttribute("aria-pressed", String(!video.muted));
  });
}

function paintTime() {
  const t = Math.min(pair[0]?.currentTime || 0, duration);
  seek.value = t;
  seek.style.setProperty("--played", (duration ? 100 * t / duration : 0) + "%");
  $("clock-readout").value = "0:" + t.toFixed(1).padStart(4, "0");
}

function moveTo(time) {
  if (!duration) return;
  for (const player of pair) player.currentTime = Math.max(0, Math.min(time, duration));
  paintTime();
}

function pause() {
  wanted = false;
  generation++;
  cancelAnimationFrame(frameTimer);
  for (const video of pair) video.pause();
  icon($("toggle"), "play", "Play both (Space)");
}

function ended() {
  if (!wanted || dragging) return;
  pause();
  if (looping) {
    moveTo(0);
    play();
  } else {
    moveTo(duration);
  }
}

function tick() {
  if (!wanted) return;
  const [left, right] = pair;
  if (left.ended || right.ended || left.currentTime >= duration) {
    ended();
    return;
  }
  // The query is the clock. Correct drift after a stall without chasing frame jitter.
  if (!dragging && !left.seeking && !right.seeking && Math.abs(right.currentTime - left.currentTime) > .08) {
    right.currentTime = left.currentTime;
  }
  paintTime();
  frameTimer = requestAnimationFrame(tick);
}

function play() {
  if (!duration || !pair.length) return;
  if (pair.some(player => player.ended || player.currentTime >= duration - .015)) moveTo(0);
  status();
  wanted = true;
  const token = ++generation;
  cancelAnimationFrame(frameTimer);
  icon($("toggle"), "pause", "Pause both (Space)");
  Promise.all(pair.map(player => player.play())).then(() => {
    if (token === generation) tick();
  }).catch(() => {
    if (token !== generation) return;
    pause();
    status("Playback paused. Press Play to start both clips.");
  });
}

function toggle() {
  if (wanted) pause();
  else play();
}

function mediaReady() {
  if (pair.some(video => video.error)) {
    pause();
    status("One of the local clips could not be opened. Try the next pair.");
    return;
  }
  if (!pair.every(player => player.readyState >= 2)) return;
  if (duration) return;
  duration = Math.min(...pair.map(player => player.duration));
  if (!Number.isFinite(duration) || duration <= 0) {
    duration = 0;
    status("Unknown video duration. Try the next pair.");
    return;
  }
  $("duration").textContent = "0:" + duration.toFixed(1).padStart(4, "0");
  seek.max = duration;
  seek.disabled = $("moment").disabled = $("toggle").disabled = $("restart").disabled = false;
  for (const player of pair) {
    player.parentElement.classList.remove("loading");
    player.playbackRate = Number($("speed").value);
    player.currentTime = 0;
  }
  if (wanted) play();
}

function loadPair(index) {
  if (!cache.has(index)) {
    const videos = sides.map(key => {
      const video = document.createElement("video");
      video.playsInline = true;
      video.preload = "auto";
      video.defaultMuted = video.muted = true;
      video.setAttribute("aria-label", sourceLabel(items[index], key));
      video.src = mediaUrl(items[index][key].src);
      for (const event of ["loadeddata", "canplay", "error"]) {
        video.addEventListener(event, () => {
          if (pair.includes(video)) mediaReady();
        });
      }
      video.addEventListener("ended", () => {
        if (pair.includes(video) && video.ended) ended();
      });
      return video;
    });
    cache.set(index, videos);
  }
  return cache.get(index);
}

function select(index, autoplay = true) {
  if (!items.length) return;
  pause();
  current = (index + items.length) % items.length;
  dragging = false;
  duration = 0;
  wanted = autoplay;
  status();
  $("duration").textContent = "–:––";
  seek.disabled = $("moment").disabled = $("toggle").disabled = $("restart").disabled = true;
  pair = loadPair(current);
  pair.forEach((video, i) => {
    const screen = $(sides[i]).querySelector(".screen");
    screen.classList.add("loading");
    screen.replaceChildren(video);
  });
  render(items[current]);
  setAudio(audio);
  paintTime();
  mediaReady();

  const next = (current + 1) % items.length;
  const previous = (current + items.length - 1) % items.length;
  for (const [index, videos] of cache) {
    if ([previous, current, next].includes(index)) continue;
    for (const video of videos) {
      video.removeAttribute("src");
      video.load();
    }
    cache.delete(index);
  }
  loadPair(next);
}

function showDialog(id) {
  pause();
  $(id).showModal();
}

function buildQueue() {
  for (const [index, item] of items.entries()) {
    const button = document.createElement("button");
    button.append(element("span", pad(index + 1)), element("b", item.title), element("time", timestamp(item.query.at_ms)));
    button.onclick = () => {
      $("queue").close();
      select(index);
    };
    $("playlist").append(button);
  }
  $("show-queue").disabled = false;
}

$("toggle").onclick = toggle;
$("forward").onclick = () => select(current + 1);
$("back").onclick = () => select(current - 1);
$("restart").onclick = () => { moveTo(0); play(); };
$("moment").onclick = () => { pause(); moveTo(duration / 2); };
$("loop").onclick = () => {
  looping = !looping;
  $("loop").setAttribute("aria-pressed", String(looping));
};
$("speed").onchange = () => {
  for (const video of pair) video.playbackRate = Number($("speed").value);
};
seek.oninput = () => {
  if (!dragging && wanted) {
    dragging = true;
    pause();
  }
  moveTo(Number(seek.value));
};
seek.onchange = () => {
  if (dragging) play();
  dragging = false;
};
sides.forEach((key, i) => {
  $(key).querySelector(".screen").onclick = toggle;
  $(key).querySelector(".sound").onclick = () => setAudio(i === audio ? -1 : i);
});
$("fullscreen").hidden = !document.fullscreenEnabled;
$("fullscreen").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await $("review").requestFullscreen();
};
document.addEventListener("fullscreenchange", () => {
  const active = Boolean(document.fullscreenElement);
  icon($("fullscreen"), active ? "shrink" : "expand", active ? "Exit fullscreen (F)" : "Fullscreen (F)");
});
$("shortcuts").onclick = () => showDialog("help");
$("show-queue").onclick = () => showDialog("queue");
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.repeat || document.querySelector("dialog[open]")) return;
  if (event.target.matches("input,select") || !items.length) return;
  if (event.key === " " && event.target.matches("button,summary")) return;
  const command = {
    " ": "toggle", ArrowLeft: "back", ArrowRight: "forward", r: "restart", m: "moment",
    f: "fullscreen", l: "loop", q: "show-queue", "?": "shortcuts",
  }[event.key.length === 1 ? event.key.toLowerCase() : event.key];
  if (command && !$(command).hidden) {
    event.preventDefault();
    $(command).click();
  }
});

async function init() {
  try {
    const response = await fetch("/playlist.json", { cache: "no-store" });
    if (!response.ok) throw new Error("Could not open the local playlist.");
    const data = await response.json();
    if (!data.tournament_only) throw new Error("This legacy queue predates the tournament requirement. Rebuild from a registered tournament using review.py --continuous --prepare.");
    scan = data.continuous;
    if (scan) {
      document.querySelector(".section").textContent = "Close matches";
      if (!data.items.length) {
        $("notice").textContent = "No close matches across " + scan.query_windows + " player moments and " + scan.expert_windows + " pro moments. Check the source indexes and side calibrations.";
        return;
      }
    }
    if (!Array.isArray(data.items) || !data.items.length) throw new Error("No pairs available. Add local clips to the review queue.");
    for (const item of data.items) {
      for (const key of sides) {
        mediaUrl(item[key].src);
        if (item[key].map_preview) mediaUrl(item[key].map_preview);
      }
    }
    items = data.items;
    if (scan && items.some(item => item.context_gaps?.length)) {
      const filter = $("event-filter");
      filter.hidden = false;
      filter.setAttribute("aria-label", "Match quality");
      const close = items.filter(item => !item.context_gaps?.length);
      const nearby = items.filter(item => item.context_gaps?.length);
      filter.add(new Option("Close matches (" + close.length + ")", "close"));
      filter.add(new Option("Location only (" + nearby.length + ")", "nearby"));
      filter.onchange = () => {
        pause();
        cache.clear();
        items = filter.value === "close" ? close : nearby;
        $("playlist").replaceChildren();
        buildQueue();
        $("review").hidden = !items.length;
        $("notice").hidden = !!items.length;
        $("notice").textContent = "No close matches. You can inspect location-only pairs using the filter above.";
        if (items.length) select(0);
      };
      items = close;
      if (!items.length) {
        filter.onchange();
        return;
      }
    }
    if (items[0].query.event) {
      document.querySelector(".section").textContent = "Opportunities";
      const filter = $("event-filter");
      filter.hidden = false;
      filter.add(new Option("All events", ""));
      for (const kind of new Set(items.map(i => i.query.event.kind))) {
        filter.add(new Option(items.find(i => i.query.event.kind === kind).title, kind));
      }
      filter.onchange = () => {
        pause();
        cache.clear();
        items = data.items.filter(i => !filter.value || i.query.event.kind === filter.value);
        $("playlist").replaceChildren();
        buildQueue();
        select(0);
      };
    }
    buildQueue();
    $("notice").hidden = true;
    $("review").hidden = false;
    const start = items.findIndex(item => item.id === location.hash.slice(1));
    select(Math.max(start, 0), !matchMedia("(prefers-reduced-motion: reduce)").matches);
  } catch (error) {
    $("notice").textContent = error.message;
    $("notice").hidden = false;
    $("review").hidden = true;
  }
}

init();
