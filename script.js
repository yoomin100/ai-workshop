import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304";

const video = document.querySelector("#camera");
const canvas = document.querySelector("#stage");
const ctx = canvas.getContext("2d", { alpha: true });
const startButton = document.querySelector("#startButton");
const resetButton = document.querySelector("#resetButton");
const fullscreenButton = document.querySelector("#fullscreenButton");
const statusTitle = document.querySelector("#statusTitle");
const statusText = document.querySelector("#statusText");
const gestureState = document.querySelector("#gestureState");
const objectCount = document.querySelector("#objectCount");
const prompt = document.querySelector(".prompt");

const inkCanvas = document.createElement("canvas");
const inkCtx = inkCanvas.getContext("2d", { alpha: true });

const coolingParticles = [];
const bridgeParticles = [];
const palmParticles = [];
const heartParticles = [];
const typeFragments = ["HEAT", "TRACE", "SIGNAL", "FIELD", "BLOOM", "FLUX", "TYPE", "WAVE", "GLOW", "ECHO"];
const palmFragments = ["BLOOM", "OPEN", "PALM", "✦", "✧", "♡", "○", "◇", "◎", "◌", "☼", "°"];
const palmIndexes = [0, 1, 5, 9, 13, 17, 0];
const fingerTips = [4, 8, 12, 16, 20];
const modeLabels = {
  idle: ["Raise your hand", "One finger writes, two erase, three pulse hearts, two hands create a bridge."],
  searching: ["Raise your hand", "Bring a hand into the camera field."],
  write: ["WRITE", "Index fingertip becomes a thermal neon brush."],
  erase: ["ERASE", "Index and middle fingers cool the ink into a soft dissolve."],
  heart: ["HEART BLOOM", "Three stable fingers release a warm emotional pulse."],
  palm: ["PALM", "Open palm releases thermal type and emoji fragments."],
  dual: ["DUAL", "Two hands connect through an elastic energy bridge."],
  blocked: ["Camera blocked", "Check camera permission and network access for the hand model."],
  loading: ["Loading field", "Preparing the hand-tracking model."]
};

let handLandmarker;
let running = false;
let lastVideoTime = -1;
let canvasWidth = 0;
let canvasHeight = 0;
let dpr = 1;
let activeMode = "";
let smoothedHands = [];
let writePoint = null;
let previousWritePoint = null;
let erasePoint = null;
let lastBridgeSpawn = 0;
let lastPalmBloom = 0;
let heartStableSince = 0;
let nextHeartPulseAt = 0;
let heartCluster = null;
let modeLabel = null;
let drawnSegments = 0;
let audioReady = false;
let audioEngine = null;
let writeVelocity = 0;
let audioFocus = { x: 0.5, y: 0.5 };
let dualDistance = 0;

function resizeCanvas() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvasWidth = window.innerWidth;
  canvasHeight = window.innerHeight;

  canvas.width = Math.round(canvasWidth * dpr);
  canvas.height = Math.round(canvasHeight * dpr);
  inkCanvas.width = canvas.width;
  inkCanvas.height = canvas.height;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  inkCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  inkCtx.clearRect(0, 0, canvasWidth, canvasHeight);
}

function setMode(mode) {
  if (activeMode === mode) {
    return;
  }

  activeMode = mode;
  const [title, text] = modeLabels[mode] || modeLabels.idle;
  statusTitle.textContent = title;
  statusText.textContent = text;
  gestureState.textContent = mode;
  if (!["idle", "searching", "loading", "blocked"].includes(mode)) {
    modeLabel = {
      text: title,
      life: 1,
      mode
    };
  }
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function lerp(start, end, amount) {
  return start + (end - start) * amount;
}

function lowPassPoint(previous, next, amount = 0.28) {
  if (!previous) {
    return { ...next };
  }

  return {
    x: lerp(previous.x, next.x, amount),
    y: lerp(previous.y, next.y, amount)
  };
}

function normalizedPoint(point) {
  return {
    x: clamp(point.x / Math.max(canvasWidth, 1), 0, 1),
    y: clamp(point.y / Math.max(canvasHeight, 1), 0, 1)
  };
}

function safeRamp(param, value, time, ramp = 0.045) {
  param.cancelScheduledValues(time);
  param.setTargetAtTime(value, time, ramp);
}

function toCanvasPoint(landmark) {
  return {
    x: (1 - landmark.x) * canvasWidth,
    y: landmark.y * canvasHeight
  };
}

function getPalmCenter(landmarks) {
  const core = [0, 5, 9, 13, 17];
  const sum = core.reduce(
    (point, index) => {
      const current = toCanvasPoint(landmarks[index]);
      return {
        x: point.x + current.x,
        y: point.y + current.y
      };
    },
    { x: 0, y: 0 }
  );

  return {
    x: sum.x / core.length,
    y: sum.y / core.length
  };
}

function getExtendedFingers(landmarks) {
  const wrist = landmarks[0];
  return {
    thumb: distance(landmarks[4], landmarks[17]) > distance(landmarks[3], landmarks[17]) * 1.14,
    index: landmarks[8].y < landmarks[6].y && distance(landmarks[8], wrist) > distance(landmarks[6], wrist) * 1.05,
    middle: landmarks[12].y < landmarks[10].y && distance(landmarks[12], wrist) > distance(landmarks[10], wrist) * 1.05,
    ring: landmarks[16].y < landmarks[14].y && distance(landmarks[16], wrist) > distance(landmarks[14], wrist) * 1.05,
    pinky: landmarks[20].y < landmarks[18].y && distance(landmarks[20], wrist) > distance(landmarks[18], wrist) * 1.05
  };
}

function countExtended(fingers) {
  return Object.values(fingers).filter(Boolean).length;
}

function analyzeHand(landmarks, previous) {
  const palm = getPalmCenter(landmarks);
  const indexTip = toCanvasPoint(landmarks[8]);
  const middleTip = toCanvasPoint(landmarks[12]);
  const fingers = getExtendedFingers(landmarks);
  const eraseCenter = {
    x: (indexTip.x + middleTip.x) * 0.5,
    y: (indexTip.y + middleTip.y) * 0.5
  };
  const smoothedIndex = lowPassPoint(previous?.indexTip, indexTip, 0.34);
  const smoothedMiddle = lowPassPoint(previous?.middleTip, middleTip, 0.34);
  const smoothedPalm = lowPassPoint(previous?.palm, palm, 0.24);
  const smoothedErase = lowPassPoint(previous?.eraseCenter, eraseCenter, 0.3);

  return {
    landmarks,
    fingers,
    extendedCount: countExtended(fingers),
    palm: smoothedPalm,
    indexTip: smoothedIndex,
    middleTip: smoothedMiddle,
    eraseCenter: smoothedErase
  };
}

function isOpenPalm(hand) {
  return hand.extendedCount >= 4 && distance(hand.indexTip, hand.middleTip) > 18;
}

function getThreeFingerCluster(hand) {
  return {
    x: (hand.indexTip.x + hand.middleTip.x + toCanvasPoint(hand.landmarks[16]).x) / 3,
    y: (hand.indexTip.y + hand.middleTip.y + toCanvasPoint(hand.landmarks[16]).y) / 3
  };
}

function drawThermalStroke(from, to) {
  if (!from || !to) {
    return;
  }

  const speed = distance(from, to);
  if (speed < 0.35) {
    return;
  }

  const width = clamp(27 - speed * 0.72, 5.5, 30);
  const intensity = clamp(1.18 - speed * 0.015, 0.34, 1);
  inkCtx.save();
  inkCtx.globalCompositeOperation = "lighter";
  inkCtx.lineCap = "round";
  inkCtx.lineJoin = "round";

  const passes = [
    { color: `rgba(24, 245, 224, ${0.18 * intensity})`, width: width * 3.2, blur: width * 1.05 },
    { color: `rgba(255, 207, 47, ${0.33 * intensity})`, width: width * 1.78, blur: width * 0.62 },
    { color: `rgba(255, 91, 21, ${0.62 * intensity})`, width: width * 0.94, blur: width * 0.24 },
    { color: `rgba(255, 246, 218, ${0.84 * intensity})`, width: width * 0.24, blur: width * 0.06 }
  ];

  passes.forEach((pass) => {
    inkCtx.strokeStyle = pass.color;
    inkCtx.lineWidth = pass.width;
    inkCtx.shadowColor = pass.color;
    inkCtx.shadowBlur = pass.blur;
    inkCtx.beginPath();
    inkCtx.moveTo(from.x, from.y);
    inkCtx.quadraticCurveTo((from.x + to.x) * 0.5, (from.y + to.y) * 0.5, to.x, to.y);
    inkCtx.stroke();
  });

  inkCtx.restore();
  drawnSegments += 1;
}

function eraseThermalInk(point, radius) {
  inkCtx.save();
  inkCtx.globalCompositeOperation = "destination-out";

  const gradient = inkCtx.createRadialGradient(point.x, point.y, radius * 0.08, point.x, point.y, radius);
  gradient.addColorStop(0, "rgba(0, 0, 0, 0.2)");
  gradient.addColorStop(0.48, "rgba(0, 0, 0, 0.105)");
  gradient.addColorStop(1, "rgba(0, 0, 0, 0)");

  inkCtx.fillStyle = gradient;
  inkCtx.beginPath();
  inkCtx.arc(point.x, point.y, radius, 0, Math.PI * 2);
  inkCtx.fill();
  inkCtx.restore();

  for (let i = 0; i < 3; i += 1) {
    coolingParticles.push({
      x: point.x + randomBetween(-radius * 0.42, radius * 0.42),
      y: point.y + randomBetween(-radius * 0.42, radius * 0.42),
      vx: randomBetween(-0.55, 0.55),
      vy: randomBetween(-0.55, 0.55),
      radius: randomBetween(2, 8),
      life: 1
    });
  }
}

function getEraseRadius(hand) {
  const spread = distance(hand.indexTip, hand.middleTip);
  return clamp(spread * 0.8 + 28, 42, 92);
}

function randomBetween(min, max) {
  return min + Math.random() * (max - min);
}

class ReactiveAudioSystem {
  constructor() {
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) {
      throw new Error("Web Audio API is not available in this browser.");
    }
    this.context = new AudioCtor();
    this.master = this.context.createGain();
    this.master.gain.value = 0.0001;
    this.master.connect(this.context.destination);

    this.write = this.createWriteLayer();
    this.erase = this.createEraseLayer();
    this.dual = this.createDualLayer();
    this.lastMode = "idle";
    this.eraseDrift = 0;
  }

  createNoiseSource(duration = 2) {
    const buffer = this.context.createBuffer(1, Math.floor(this.context.sampleRate * duration), this.context.sampleRate);
    const data = buffer.getChannelData(0);
    let last = 0;
    for (let i = 0; i < data.length; i += 1) {
      last = last * 0.92 + (Math.random() * 2 - 1) * 0.08;
      data[i] = last;
    }

    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.loop = true;
    return source;
  }

  createWriteLayer() {
    const gain = this.context.createGain();
    const pan = this.context.createStereoPanner();
    const filter = this.context.createBiquadFilter();
    const shimmerGain = this.context.createGain();
    const noiseGain = this.context.createGain();
    const noiseFilter = this.context.createBiquadFilter();
    const warm = this.context.createOscillator();
    const shimmer = this.context.createOscillator();
    const noise = this.createNoiseSource(1.5);

    gain.gain.value = 0.0001;
    shimmerGain.gain.value = 0.018;
    noiseGain.gain.value = 0.018;
    filter.type = "lowpass";
    filter.frequency.value = 720;
    filter.Q.value = 0.9;
    noiseFilter.type = "bandpass";
    noiseFilter.frequency.value = 2400;
    noiseFilter.Q.value = 0.7;
    warm.type = "sawtooth";
    warm.frequency.value = 118;
    shimmer.type = "sine";
    shimmer.frequency.value = 236;

    warm.connect(filter);
    filter.connect(gain);
    shimmer.connect(shimmerGain);
    shimmerGain.connect(gain);
    noise.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseGain.connect(gain);
    gain.connect(pan);
    pan.connect(this.master);
    warm.start();
    shimmer.start();
    noise.start();

    return { gain, pan, filter, noiseFilter, noiseGain, shimmerGain, warm, shimmer };
  }

  createEraseLayer() {
    const gain = this.context.createGain();
    const pan = this.context.createStereoPanner();
    const filter = this.context.createBiquadFilter();
    const noiseFilter = this.context.createBiquadFilter();
    const airGain = this.context.createGain();
    const osc = this.context.createOscillator();
    const air = this.createNoiseSource(2);

    gain.gain.value = 0.0001;
    airGain.gain.value = 0.028;
    filter.type = "lowpass";
    filter.frequency.value = 520;
    filter.Q.value = 1.6;
    noiseFilter.type = "highpass";
    noiseFilter.frequency.value = 1400;
    noiseFilter.Q.value = 0.8;
    osc.type = "triangle";
    osc.frequency.value = 190;

    osc.connect(filter);
    filter.connect(gain);
    air.connect(noiseFilter);
    noiseFilter.connect(airGain);
    airGain.connect(gain);
    gain.connect(pan);
    pan.connect(this.master);
    osc.start();
    air.start();

    return { gain, pan, filter, noiseFilter, airGain, osc };
  }

  createDualLayer() {
    const gain = this.context.createGain();
    const leftGain = this.context.createGain();
    const rightGain = this.context.createGain();
    const leftPan = this.context.createStereoPanner();
    const rightPan = this.context.createStereoPanner();
    const filter = this.context.createBiquadFilter();
    const tones = [0.5, 1, 1.5, 2.01].map((ratio, index) => {
      const osc = this.context.createOscillator();
      const oscGain = this.context.createGain();
      osc.type = index % 2 ? "triangle" : "sine";
      osc.frequency.value = 72 * ratio;
      oscGain.gain.value = index === 0 ? 0.08 : 0.035;
      osc.connect(oscGain);
      oscGain.connect(filter);
      osc.start();
      return { osc, gain: oscGain, ratio };
    });

    gain.gain.value = 0.0001;
    leftGain.gain.value = 0.6;
    rightGain.gain.value = 0.6;
    leftPan.pan.value = -0.35;
    rightPan.pan.value = 0.35;
    filter.type = "lowpass";
    filter.frequency.value = 760;
    filter.Q.value = 3.4;
    filter.connect(gain);
    gain.connect(leftGain);
    gain.connect(rightGain);
    leftGain.connect(leftPan);
    rightGain.connect(rightPan);
    leftPan.connect(this.master);
    rightPan.connect(this.master);

    return { gain, filter, leftPan, rightPan, tones };
  }

  async resume() {
    await this.context.resume();
    const now = this.context.currentTime;
    safeRamp(this.master.gain, 0.9, now, 0.18);
    this.triggerWake();
  }

  setLayerGain(layer, value, ramp = 0.08) {
    safeRamp(layer.gain.gain, Math.max(0.0001, value), this.context.currentTime, ramp);
  }

  update({ mode, focus, velocity, dualSpan }) {
    if (this.context.state !== "running") {
      return;
    }

    const now = this.context.currentTime;
    const pan = clamp((focus.x - 0.5) * 1.6, -0.8, 0.8);
    const brightness = clamp(1 - focus.y, 0, 1);
    const speed = clamp(velocity / 34, 0, 1);

    this.setLayerGain(this.write, mode === "write" ? 0.075 + speed * 0.11 : 0.0001, 0.075);
    this.setLayerGain(this.erase, mode === "erase" ? 0.14 : 0.0001, 0.12);
    this.setLayerGain(this.dual, mode === "dual" ? 0.16 : 0.0001, 0.18);

    safeRamp(this.write.pan.pan, pan, now, 0.06);
    safeRamp(this.write.warm.frequency, 95 + speed * 180 + brightness * 40, now, 0.055);
    safeRamp(this.write.shimmer.frequency, 235 + speed * 520 + brightness * 180, now, 0.05);
    safeRamp(this.write.filter.frequency, 520 + speed * 2600 + brightness * 1600, now, 0.05);
    safeRamp(this.write.noiseFilter.frequency, 1200 + speed * 4300 + brightness * 2100, now, 0.055);
    safeRamp(this.write.noiseGain.gain, 0.03 + speed * 0.07, now, 0.055);
    safeRamp(this.write.shimmerGain.gain, 0.02 + speed * 0.05 + brightness * 0.018, now, 0.055);

    if (mode === "erase") {
      this.eraseDrift = clamp(this.eraseDrift + 0.012, 0, 1);
    } else {
      this.eraseDrift = 0;
    }
    safeRamp(this.erase.pan.pan, pan, now, 0.07);
    safeRamp(this.erase.osc.frequency, 260 - this.eraseDrift * 170 + brightness * 55, now, 0.18);
    safeRamp(this.erase.filter.frequency, 980 - this.eraseDrift * 640 + brightness * 240, now, 0.16);
    safeRamp(this.erase.noiseFilter.frequency, 2200 - this.eraseDrift * 900 + brightness * 800, now, 0.12);

    const span = clamp(dualSpan / Math.max(canvasWidth, canvasHeight, 1), 0, 1);
    const closeness = 1 - span;
    const stereoWidth = clamp(0.25 + span * 0.72, 0.25, 0.95);
    safeRamp(this.dual.filter.frequency, 360 + span * 2600 + brightness * 700, now, 0.14);
    safeRamp(this.dual.filter.Q, 1.2 + closeness * 7.2, now, 0.14);
    safeRamp(this.dual.leftPan.pan, -stereoWidth, now, 0.16);
    safeRamp(this.dual.rightPan.pan, stereoWidth, now, 0.16);
    this.dual.tones.forEach((tone, index) => {
      safeRamp(tone.osc.frequency, (56 + closeness * 42 + index * 0.3) * tone.ratio + span * 24, now, 0.18);
      safeRamp(tone.gain.gain, index === 0 ? 0.075 + closeness * 0.06 : 0.024 + span * 0.026, now, 0.16);
    });

    this.lastMode = mode;
  }

  triggerHeart(point) {
    if (this.context.state !== "running") {
      return;
    }

    const now = this.context.currentTime;
    const pan = clamp((point.x / Math.max(canvasWidth, 1) - 0.5) * 1.5, -0.85, 0.85);
    const brightness = clamp(1 - point.y / Math.max(canvasHeight, 1), 0, 1);
    const base = randomBetween(330, 430) + brightness * 180;
    const pulseGain = this.context.createGain();
    const pulsePan = this.context.createStereoPanner();
    const filter = this.context.createBiquadFilter();
    const bell = this.context.createOscillator();
    const sparkle = this.context.createOscillator();
    const low = this.context.createOscillator();

    pulseGain.gain.setValueAtTime(0.0001, now);
    pulseGain.gain.exponentialRampToValueAtTime(0.16, now + 0.045);
    pulseGain.gain.exponentialRampToValueAtTime(0.045, now + 0.18);
    pulseGain.gain.exponentialRampToValueAtTime(0.0001, now + randomBetween(0.72, 1.05));
    pulsePan.pan.value = pan;
    filter.type = "bandpass";
    filter.frequency.value = base * randomBetween(1.7, 2.4);
    filter.Q.value = randomBetween(2.2, 4.8);
    bell.type = "sine";
    sparkle.type = "triangle";
    low.type = "sine";
    bell.frequency.setValueAtTime(base, now);
    sparkle.frequency.setValueAtTime(base * randomBetween(1.98, 2.04), now);
    low.frequency.setValueAtTime(base * 0.5, now);
    bell.frequency.exponentialRampToValueAtTime(base * 0.72, now + 0.8);
    sparkle.frequency.exponentialRampToValueAtTime(base * 1.24, now + 0.62);

    bell.connect(filter);
    sparkle.connect(filter);
    low.connect(filter);
    filter.connect(pulseGain);
    pulseGain.connect(pulsePan);
    pulsePan.connect(this.master);
    bell.start(now);
    sparkle.start(now + randomBetween(0.006, 0.028));
    low.start(now);
    bell.stop(now + 1.1);
    sparkle.stop(now + 0.9);
    low.stop(now + 0.85);
    bell.onended = () => {
      bell.disconnect();
      sparkle.disconnect();
      low.disconnect();
      filter.disconnect();
      pulseGain.disconnect();
      pulsePan.disconnect();
    };
  }

  triggerWake() {
    if (this.context.state !== "running") {
      return;
    }

    const now = this.context.currentTime;
    const gain = this.context.createGain();
    const pan = this.context.createStereoPanner();
    const filter = this.context.createBiquadFilter();
    const osc = this.context.createOscillator();
    const overtone = this.context.createOscillator();

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.07, now + 0.035);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.38);
    pan.pan.value = 0;
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(420, now);
    filter.frequency.exponentialRampToValueAtTime(1900, now + 0.18);
    filter.Q.value = 1.8;
    osc.type = "sine";
    overtone.type = "triangle";
    osc.frequency.setValueAtTime(140, now);
    osc.frequency.exponentialRampToValueAtTime(220, now + 0.2);
    overtone.frequency.setValueAtTime(420, now);

    osc.connect(filter);
    overtone.connect(filter);
    filter.connect(gain);
    gain.connect(pan);
    pan.connect(this.master);
    osc.start(now);
    overtone.start(now + 0.01);
    osc.stop(now + 0.42);
    overtone.stop(now + 0.32);
    osc.onended = () => {
      osc.disconnect();
      overtone.disconnect();
      filter.disconnect();
      gain.disconnect();
      pan.disconnect();
    };
  }
}

function spawnPalmBloom(hand) {
  const now = performance.now();
  if (now - lastPalmBloom < 82) {
    return;
  }

  lastPalmBloom = now;
  const count = activeMode === "palm" ? 5 : 12;

  for (let i = 0; i < count; i += 1) {
    const angle = randomBetween(0, Math.PI * 2);
    const speed = randomBetween(0.8, 4.2);
    palmParticles.push({
      x: hand.palm.x + randomBetween(-26, 26),
      y: hand.palm.y + randomBetween(-22, 22),
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed - randomBetween(0.2, 1.1),
      targetX: hand.palm.x,
      targetY: hand.palm.y,
      text: palmFragments[Math.floor(Math.random() * palmFragments.length)],
      size: randomBetween(14, 34),
      rotation: randomBetween(-0.8, 0.8),
      spin: randomBetween(-0.035, 0.035),
      life: 1,
      age: 0,
      maxLife: randomBetween(72, 150),
      color: Math.random() > 0.45 ? "rgba(255, 244, 218, 0.9)" : "rgba(24, 245, 224, 0.82)"
    });
  }

  if (palmParticles.length > 130) {
    palmParticles.splice(0, palmParticles.length - 130);
  }
}

function spawnHeartPulse(point) {
  const now = performance.now();
  if (now < nextHeartPulseAt || heartParticles.length >= 12) {
    return;
  }

  nextHeartPulseAt = now + randomBetween(400, 700);
  heartParticles.push({
    x: point.x + randomBetween(-16, 16),
    y: point.y + randomBetween(-14, 14),
    vx: randomBetween(-0.18, 0.18),
    vy: randomBetween(-0.78, -0.22),
    baseSize: randomBetween(26, 42),
    phase: randomBetween(0, Math.PI * 2),
    rotation: randomBetween(-0.18, 0.18),
    life: 1,
    age: 0,
    maxLife: randomBetween(58, 82),
    wobble: randomBetween(0.012, 0.03)
  });
  audioEngine?.triggerHeart(point);

  if (heartParticles.length > 12) {
    heartParticles.splice(0, heartParticles.length - 12);
  }
}

function drawCameraVeil() {
  if (video.readyState < 2) {
    return;
  }

  ctx.save();
  ctx.globalAlpha = 0.085;
  ctx.translate(canvasWidth, 0);
  ctx.scale(-1, 1);
  ctx.filter = "grayscale(1) contrast(1.32) blur(1.25px)";
  ctx.drawImage(video, 0, 0, canvasWidth, canvasHeight);
  ctx.restore();

  ctx.save();
  ctx.globalCompositeOperation = "multiply";
  ctx.fillStyle = "rgba(4, 5, 8, 0.76)";
  ctx.fillRect(0, 0, canvasWidth, canvasHeight);
  ctx.restore();
}

function drawBackground() {
  ctx.clearRect(0, 0, canvasWidth, canvasHeight);
  drawCameraVeil();

  const anchor = smoothedHands[0]?.palm || { x: canvasWidth * 0.5, y: canvasHeight * 0.52 };
  const gradient = ctx.createRadialGradient(anchor.x, anchor.y, 20, canvasWidth * 0.5, canvasHeight * 0.5, Math.max(canvasWidth, canvasHeight) * 0.82);
  gradient.addColorStop(0, "rgba(255, 91, 21, 0.095)");
  gradient.addColorStop(0.35, "rgba(24, 245, 224, 0.048)");
  gradient.addColorStop(1, "rgba(5, 6, 9, 0)");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, canvasWidth, canvasHeight);
}

function drawInkLayer() {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.drawImage(inkCanvas, 0, 0, canvasWidth, canvasHeight);
  ctx.restore();
}

function drawHandOutline(hand, emphasis = "neutral") {
  const isActive = emphasis !== "neutral";
  ctx.save();
  ctx.lineWidth = isActive ? 1.5 : 1;
  ctx.strokeStyle = isActive ? "rgba(24, 245, 224, 0.58)" : "rgba(245, 247, 251, 0.22)";
  ctx.fillStyle = isActive ? "rgba(255, 244, 210, 0.88)" : "rgba(245, 247, 251, 0.42)";
  ctx.shadowColor = isActive ? "rgba(24, 245, 224, 0.58)" : "transparent";
  ctx.shadowBlur = isActive ? 16 : 0;
  ctx.beginPath();
  palmIndexes.forEach((index, order) => {
    const point = toCanvasPoint(hand.landmarks[index]);
    if (order === 0) {
      ctx.moveTo(point.x, point.y);
    } else {
      ctx.lineTo(point.x, point.y);
    }
  });
  ctx.stroke();

  fingerTips.forEach((index) => {
    const point = toCanvasPoint(hand.landmarks[index]);
    ctx.beginPath();
    ctx.arc(point.x, point.y, isActive ? 3.4 : 2.4, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}

function drawBrushCursor(point, previous) {
  const speed = previous ? distance(point, previous) : 0;
  const radius = clamp(24 - speed * 0.38, 8, 27);
  const gradient = ctx.createRadialGradient(point.x, point.y, 1, point.x, point.y, radius * 2.4);
  gradient.addColorStop(0, "rgba(255, 248, 220, 0.98)");
  gradient.addColorStop(0.18, "rgba(255, 76, 18, 0.9)");
  gradient.addColorStop(0.42, "rgba(255, 214, 47, 0.44)");
  gradient.addColorStop(0.78, "rgba(24, 245, 224, 0.24)");
  gradient.addColorStop(1, "rgba(24, 245, 224, 0)");

  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.fillStyle = gradient;
  ctx.filter = "blur(1.4px)";
  ctx.beginPath();
  ctx.arc(point.x, point.y, radius * 2.4, 0, Math.PI * 2);
  ctx.fill();
  ctx.filter = "none";
  ctx.fillStyle = "rgba(255, 245, 220, 0.94)";
  ctx.beginPath();
  ctx.arc(point.x, point.y, clamp(radius * 0.18, 2.4, 5), 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawEraseField(hand) {
  const radius = getEraseRadius(hand);
  const point = hand.eraseCenter;
  const gradient = ctx.createRadialGradient(point.x, point.y, radius * 0.1, point.x, point.y, radius);
  gradient.addColorStop(0, "rgba(215, 255, 255, 0.46)");
  gradient.addColorStop(0.52, "rgba(24, 245, 224, 0.16)");
  gradient.addColorStop(1, "rgba(3, 9, 12, 0)");

  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.strokeStyle = "rgba(185, 255, 255, 0.54)";
  ctx.fillStyle = gradient;
  ctx.lineWidth = 1.2;
  ctx.shadowColor = "rgba(24, 245, 224, 0.56)";
  ctx.shadowBlur = 22;
  ctx.beginPath();
  ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(hand.indexTip.x, hand.indexTip.y);
  ctx.lineTo(hand.middleTip.x, hand.middleTip.y);
  ctx.stroke();
  ctx.restore();
}

function drawHeartShape(context, size) {
  const top = -size * 0.22;
  context.beginPath();
  context.moveTo(0, size * 0.36);
  context.bezierCurveTo(-size * 0.9, -size * 0.18, -size * 0.5, -size * 0.78, 0, -size * 0.36);
  context.bezierCurveTo(size * 0.5, -size * 0.78, size * 0.9, -size * 0.18, 0, size * 0.36);
  context.closePath();

  const gradient = context.createRadialGradient(0, top, size * 0.05, 0, 0, size);
  gradient.addColorStop(0, "rgba(255, 246, 238, 0.98)");
  gradient.addColorStop(0.22, "rgba(255, 93, 158, 0.92)");
  gradient.addColorStop(0.56, "rgba(220, 21, 118, 0.56)");
  gradient.addColorStop(1, "rgba(24, 245, 224, 0)");
  context.fillStyle = gradient;
  context.fill();
}

function drawModeLabel() {
  if (!modeLabel || !smoothedHands.length) {
    return;
  }

  const anchor = activeMode === "heart" && heartCluster ? heartCluster : smoothedHands[0].palm;
  modeLabel.life -= 0.012;
  if (modeLabel.life <= 0) {
    modeLabel = null;
    return;
  }

  ctx.save();
  ctx.globalAlpha = Math.min(1, modeLabel.life * 1.5);
  ctx.globalCompositeOperation = "lighter";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "800 12px ui-sans-serif, system-ui";
  ctx.fillStyle = "rgba(245, 247, 251, 0.82)";
  ctx.shadowColor = activeMode === "heart" ? "rgba(255, 93, 158, 0.84)" : "rgba(24, 245, 224, 0.72)";
  ctx.shadowBlur = 18;
  ctx.fillText(modeLabel.text, anchor.x, anchor.y - 72 - (1 - modeLabel.life) * 22);
  ctx.restore();
}

function spawnBridgeText(a, b) {
  const now = performance.now();
  if (now - lastBridgeSpawn < 96) {
    return;
  }

  lastBridgeSpawn = now;
  const mid = {
    x: (a.x + b.x) * 0.5,
    y: (a.y + b.y) * 0.5
  };
  const angle = Math.atan2(b.y - a.y, b.x - a.x);
  const length = distance(a, b);
  const count = length > 360 ? 3 : 2;

  for (let i = 0; i < count; i += 1) {
    bridgeParticles.push({
      x: mid.x + randomBetween(-28, 28),
      y: mid.y + randomBetween(-22, 22),
      vx: Math.cos(angle + Math.PI / 2) * randomBetween(-1.8, 1.8),
      vy: Math.sin(angle + Math.PI / 2) * randomBetween(-1.8, 1.8),
      text: typeFragments[Math.floor(Math.random() * typeFragments.length)],
      size: randomBetween(15, 36),
      rotation: angle + randomBetween(-0.26, 0.26),
      stretch: clamp(length / 210, 0.9, 2.8),
      life: 1
    });
  }

  if (bridgeParticles.length > 90) {
    bridgeParticles.splice(0, bridgeParticles.length - 90);
  }
}

function drawDualBridge(left, right) {
  const a = left.palm;
  const b = right.palm;
  const length = distance(a, b);
  const density = clamp(1.2 - length / 620, 0.18, 0.9);
  const mid = { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };

  spawnBridgeText(a, b);

  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.lineCap = "round";

  for (let i = 0; i < 7; i += 1) {
    const wobble = Math.sin(performance.now() * 0.002 + i) * 18;
    ctx.strokeStyle = i % 2 ? `rgba(255, 111, 20, ${0.12 + density * 0.16})` : `rgba(24, 245, 224, ${0.12 + density * 0.18})`;
    ctx.lineWidth = (7 - i) * (0.7 + density);
    ctx.shadowColor = i % 2 ? "rgba(255, 91, 21, 0.76)" : "rgba(24, 245, 224, 0.72)";
    ctx.shadowBlur = 22 + density * 48;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo(mid.x, mid.y + wobble, b.x, b.y);
    ctx.stroke();
  }

  ctx.restore();
}

function updateAndDrawParticles() {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  for (let i = coolingParticles.length - 1; i >= 0; i -= 1) {
    const particle = coolingParticles[i];
    particle.life -= 0.026;
    particle.x += particle.vx;
    particle.y += particle.vy;
    particle.radius += 0.28;

    if (particle.life <= 0) {
      coolingParticles.splice(i, 1);
      continue;
    }

    ctx.globalAlpha = particle.life * 0.62;
    ctx.strokeStyle = "rgba(184, 255, 255, 0.55)";
    ctx.shadowColor = "rgba(24, 245, 224, 0.45)";
    ctx.shadowBlur = 16;
    ctx.beginPath();
    ctx.arc(particle.x, particle.y, particle.radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  for (let i = bridgeParticles.length - 1; i >= 0; i -= 1) {
    const particle = bridgeParticles[i];
    particle.life -= 0.014;
    particle.x += particle.vx;
    particle.y += particle.vy;
    particle.vx *= 0.986;
    particle.vy *= 0.986;
    particle.rotation += 0.002;

    if (particle.life <= 0) {
      bridgeParticles.splice(i, 1);
      continue;
    }

    ctx.save();
    ctx.translate(particle.x, particle.y);
    ctx.rotate(particle.rotation);
    ctx.scale(particle.stretch, 1);
    ctx.globalAlpha = particle.life;
    ctx.fillStyle = "rgba(255, 248, 226, 0.82)";
    ctx.shadowColor = particle.stretch > 1.7 ? "rgba(24, 245, 224, 0.7)" : "rgba(255, 91, 21, 0.7)";
    ctx.shadowBlur = 24;
    ctx.font = `800 ${particle.size}px ui-sans-serif, system-ui`;
    ctx.fillText(particle.text, 0, 0);
    ctx.restore();
  }

  for (let i = palmParticles.length - 1; i >= 0; i -= 1) {
    const particle = palmParticles[i];
    particle.age += 1;
    particle.life = Math.max(0, 1 - particle.age / particle.maxLife);
    particle.x += particle.vx;
    particle.y += particle.vy;
    particle.vx *= 0.974;
    particle.vy *= 0.974;
    particle.vy -= 0.006;
    particle.rotation += particle.spin;

    if (smoothedHands[0]?.palm && activeMode === "palm") {
      particle.vx += (smoothedHands[0].palm.x - particle.x) * 0.004;
      particle.vy += (smoothedHands[0].palm.y - particle.y) * 0.004;
    }

    if (particle.life <= 0) {
      palmParticles.splice(i, 1);
      continue;
    }

    const alpha = Math.min(1, particle.life * 1.35);
    ctx.save();
    ctx.translate(particle.x, particle.y);
    ctx.rotate(particle.rotation);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = particle.color;
    ctx.shadowColor = particle.color.includes("24, 245") ? "rgba(24, 245, 224, 0.72)" : "rgba(255, 91, 21, 0.62)";
    ctx.shadowBlur = 18 * alpha;
    ctx.filter = `blur(${(1 - alpha) * 1.6}px)`;
    ctx.font = `${particle.text.length > 1 ? 800 : 500} ${particle.size}px ui-sans-serif, system-ui, "Apple Color Emoji", "Segoe UI Emoji"`;
    ctx.fillText(particle.text, 0, 0);
    ctx.restore();
  }

  for (let i = heartParticles.length - 1; i >= 0; i -= 1) {
    const particle = heartParticles[i];
    particle.age += 1;
    const progress = clamp(particle.age / particle.maxLife, 0, 1);
    particle.life = Math.max(0, 1 - progress);
    particle.x += particle.vx;
    particle.y += particle.vy;
    particle.x += Math.sin(particle.age * particle.wobble + particle.phase) * 0.42;
    particle.vx *= 0.985;
    particle.vy *= 0.985;

    if (heartCluster && activeMode === "heart") {
      particle.x += (heartCluster.x - particle.x) * 0.012;
      particle.y += (heartCluster.y - particle.y) * 0.012;
    }

    if (particle.life <= 0) {
      heartParticles.splice(i, 1);
      continue;
    }

    const pulseScale = progress < 0.42
      ? lerp(0.2, 1.4, progress / 0.42)
      : progress < 0.62
        ? lerp(1.4, 1, (progress - 0.42) / 0.2)
        : lerp(1, 0.8, (progress - 0.62) / 0.38);
    const pulse = pulseScale + Math.sin(particle.age * 0.18 + particle.phase) * 0.035;
    const size = particle.baseSize * pulse;
    const alpha = progress < 0.74 ? 1 : clamp((1 - progress) / 0.26, 0, 1);

    ctx.save();
    ctx.translate(particle.x, particle.y);
    ctx.rotate(particle.rotation);
    ctx.globalAlpha = alpha;
    ctx.shadowColor = "rgba(24, 245, 224, 0.44)";
    ctx.shadowBlur = 34;
    ctx.strokeStyle = "rgba(24, 245, 224, 0.22)";
    ctx.lineWidth = size * 0.22;
    drawHeartShape(ctx, size * 1.18);
    ctx.shadowColor = "rgba(255, 93, 158, 0.88)";
    ctx.shadowBlur = 30 + pulse * 16;
    drawHeartShape(ctx, size);
    ctx.fillStyle = "rgba(255, 230, 239, 0.92)";
    ctx.beginPath();
    ctx.arc(0, -size * 0.12, Math.max(1.6, size * 0.08), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  ctx.restore();
}

async function createHandLandmarker() {
  if (handLandmarker) {
    return handLandmarker;
  }

  setMode("loading");
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.58,
    minHandPresenceConfidence: 0.58,
    minTrackingConfidence: 0.52
  });

  return handLandmarker;
}

async function ensureAudio() {
  if (!window.AudioContext && !window.webkitAudioContext) {
    audioReady = false;
    return;
  }

  if (!audioEngine) {
    audioEngine = new ReactiveAudioSystem();
  }

  try {
    await audioEngine.resume();
    audioReady = true;
  } catch {
    audioReady = false;
  }
}

async function startCamera() {
  if (running) {
    return;
  }

  try {
    startButton.disabled = true;
    setMode("loading");
    await ensureAudio();
    await createHandLandmarker();

    const cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    });

    video.srcObject = cameraStream;
    await video.play();

    running = true;
    startButton.disabled = false;
    startButton.textContent = "Live";
    startButton.classList.add("is-live");
    prompt.classList.add("is-quiet");
    setMode("searching");
    requestAnimationFrame(render);
  } catch (error) {
    startButton.disabled = false;
    startButton.textContent = "Retry";
    setMode("blocked");
  }
}

function processHandFrame() {
  if (!handLandmarker || video.readyState < 2 || video.currentTime === lastVideoTime) {
    return;
  }

  lastVideoTime = video.currentTime;
  const result = handLandmarker.detectForVideo(video, performance.now());

  if (!result.landmarks?.length) {
    smoothedHands = [];
    writePoint = null;
    previousWritePoint = null;
    erasePoint = null;
    heartCluster = null;
    heartStableSince = 0;
    writeVelocity = 0;
    setMode("searching");
    return;
  }

  smoothedHands = result.landmarks.map((landmarks, index) => analyzeHand(landmarks, smoothedHands[index]));

  if (smoothedHands.length >= 2) {
    writePoint = null;
    previousWritePoint = null;
    erasePoint = null;
    heartCluster = null;
    heartStableSince = 0;
    writeVelocity = 0;
    dualDistance = distance(smoothedHands[0].palm, smoothedHands[1].palm);
    audioFocus = normalizedPoint({
      x: (smoothedHands[0].palm.x + smoothedHands[1].palm.x) * 0.5,
      y: (smoothedHands[0].palm.y + smoothedHands[1].palm.y) * 0.5
    });
    setMode("dual");
    return;
  }

  const hand = smoothedHands[0];
  const oneFinger = hand.fingers.index && !hand.fingers.middle && !hand.fingers.ring && !hand.fingers.pinky;
  const twoFingers = hand.fingers.index && hand.fingers.middle && !hand.fingers.ring && !hand.fingers.pinky;
  const threeFingers = hand.fingers.index && hand.fingers.middle && hand.fingers.ring && !hand.fingers.pinky && hand.extendedCount === 3;
  const now = performance.now();
  dualDistance = 0;
  audioFocus = normalizedPoint(hand.palm);

  if (twoFingers) {
    writePoint = null;
    previousWritePoint = null;
    erasePoint = hand.eraseCenter;
    heartCluster = null;
    heartStableSince = 0;
    writeVelocity = 0;
    audioFocus = normalizedPoint(hand.eraseCenter);
    setMode("erase");
    eraseThermalInk(hand.eraseCenter, getEraseRadius(hand));
    return;
  }

  if (threeFingers) {
    const cluster = getThreeFingerCluster(hand);
    heartCluster = lowPassPoint(heartCluster, cluster, 0.22);
    if (!heartStableSince) {
      heartStableSince = now;
      nextHeartPulseAt = now;
    }
    writePoint = null;
    previousWritePoint = null;
    erasePoint = null;
    writeVelocity = 0;
    audioFocus = normalizedPoint(heartCluster || cluster);
    if (now - heartStableSince >= 300) {
      setMode("heart");
      spawnHeartPulse(heartCluster);
    } else {
      setMode("searching");
    }
    return;
  }

  if (oneFinger) {
    writePoint = hand.indexTip;
    heartCluster = null;
    heartStableSince = 0;
    writeVelocity = previousWritePoint ? distance(previousWritePoint, writePoint) : 0;
    audioFocus = normalizedPoint(writePoint);
    setMode("write");
    if (!previousWritePoint) {
      previousWritePoint = writePoint;
    }
    drawThermalStroke(previousWritePoint, writePoint);
    previousWritePoint = { ...writePoint };
    erasePoint = null;
    return;
  }

  if (isOpenPalm(hand)) {
    writePoint = null;
    previousWritePoint = null;
    erasePoint = null;
    heartCluster = null;
    heartStableSince = 0;
    writeVelocity = 0;
    audioFocus = normalizedPoint(hand.palm);
    setMode("palm");
    spawnPalmBloom(hand);
    return;
  }

  writePoint = null;
  previousWritePoint = null;
  erasePoint = null;
  heartCluster = null;
  heartStableSince = 0;
  writeVelocity = 0;
  audioFocus = normalizedPoint(hand.palm);
  setMode("searching");
}

function updateAudioSystem() {
  if (!audioReady || !audioEngine) {
    return;
  }

  audioEngine.update({
    mode: activeMode,
    focus: audioFocus,
    velocity: writeVelocity,
    dualSpan: dualDistance
  });
}

function render() {
  drawBackground();
  processHandFrame();
  drawInkLayer();

  if (activeMode === "dual" && smoothedHands.length >= 2) {
    drawDualBridge(smoothedHands[0], smoothedHands[1]);
  }

  if (activeMode === "erase" && smoothedHands[0]) {
    drawEraseField(smoothedHands[0]);
  }

  smoothedHands.forEach((hand) => {
    drawHandOutline(hand, activeMode);
  });

  if (activeMode === "write" && writePoint) {
    drawBrushCursor(writePoint, previousWritePoint);
  }

  updateAndDrawParticles();
  drawModeLabel();
  updateAudioSystem();
  objectCount.textContent = `${drawnSegments} strokes / ${palmParticles.length} fragments / ${heartParticles.length} hearts`;

  if (running) {
    requestAnimationFrame(render);
  }
}

function clearField() {
  inkCtx.clearRect(0, 0, canvasWidth, canvasHeight);
  coolingParticles.length = 0;
  bridgeParticles.length = 0;
  palmParticles.length = 0;
  heartParticles.length = 0;
  heartCluster = null;
  heartStableSince = 0;
  nextHeartPulseAt = 0;
  drawnSegments = 0;
  objectCount.textContent = "0 strokes / 0 fragments / 0 hearts";
}

async function toggleFullscreen() {
  if (!document.fullscreenElement) {
    await document.documentElement.requestFullscreen();
    fullscreenButton.setAttribute("aria-label", "Exit fullscreen");
    return;
  }

  await document.exitFullscreen();
  fullscreenButton.setAttribute("aria-label", "Enter fullscreen");
}

startButton.addEventListener("click", startCamera);
resetButton.addEventListener("click", clearField);
fullscreenButton.addEventListener("click", () => {
  toggleFullscreen().catch(() => {});
});
window.addEventListener("resize", resizeCanvas);

resizeCanvas();
drawBackground();
setMode("idle");
