/*!
 * DeltaVerse — FrequencySource
 *
 * The "electric frequency response" that drives the shadow-overlord eyeball
 * tentacles. Two modes, in order of preference:
 *
 *   synthetic  — always on, no permission. A bank of detuned oscillators +
 *                value noise produces four "electric" bands + an energy scalar.
 *   audio      — opt-in. On a user gesture, getUserMedia({audio}) → AnalyserNode
 *                FFT, averaged into four bands. Falls back to synthetic on deny
 *                or any failure, so the field never goes dark.
 *
 * Bands: [bass, lowMid, highMid, treble], each eased 0..1. energy = weighted sum.
 * Zero dependencies, graphicless, Tauri-webview safe.
 */
(function (global) {
  'use strict';

  function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

  function FrequencySource(opts) {
    opts = opts || {};
    this._bands = [0, 0, 0, 0];
    this._target = [0, 0, 0, 0];
    this._energy = 0;
    this._t = 0;
    this._mode = 'synthetic';
    this._ease = opts.ease != null ? opts.ease : 6;   // per-second damping
    this._gain = opts.gain != null ? opts.gain : 1;
    // synthetic oscillator bank — detuned per band for an "electric" shimmer
    this._osc = [
      { f: 0.23, g: 0.9 },   // bass — slow swell
      { f: 0.61, g: 0.8 },   // low-mid
      { f: 1.37, g: 0.7 },   // high-mid
      { f: 3.11, g: 0.6 }    // treble — fast flicker
    ];
    // audio plumbing (created lazily)
    this._audio = null;       // { ctx, analyser, data, stream }
  }

  // Deterministic 1-D value noise so the synthetic signal feels organic, not pure sine.
  FrequencySource.prototype._noise = function (x) {
    var s = Math.sin(x * 12.9898) * 43758.5453;
    return s - Math.floor(s);
  };

  // Advance the synthetic signal. dt in seconds.
  FrequencySource.prototype._tickSynthetic = function (dt) {
    this._t += dt;
    var t = this._t;
    for (var i = 0; i < 4; i++) {
      var o = this._osc[i];
      // sine swell + a faster noise flicker, half-rectified to 0..1
      var base = 0.5 + 0.5 * Math.sin(t * o.f * 2.0 * Math.PI + i);
      var flick = this._noise(t * (1.5 + o.f) + i * 7.0);
      this._target[i] = clamp01((base * 0.7 + flick * 0.45) * o.g * this._gain);
    }
  };

  // Pull a frame of FFT data into the four bands. Returns false if audio died.
  FrequencySource.prototype._tickAudio = function () {
    var a = this._audio;
    if (!a) return false;
    try {
      a.analyser.getByteFrequencyData(a.data);
    } catch (e) { return false; }
    var n = a.data.length;            // FFT bins (e.g. 512)
    // four log-ish bands across the spectrum
    var edges = [0, (n * 0.06) | 0, (n * 0.20) | 0, (n * 0.50) | 0, n];
    for (var b = 0; b < 4; b++) {
      var sum = 0, c = 0;
      for (var k = edges[b]; k < edges[b + 1]; k++) { sum += a.data[k]; c++; }
      var avg = c ? sum / (c * 255) : 0;
      // treble is quiet — lift the upper bands so tentacles still react
      this._target[b] = clamp01(avg * (1.0 + b * 0.5) * this._gain);
    }
    return true;
  };

  // Public: advance one frame, ease bands toward target.
  FrequencySource.prototype.update = function (dt) {
    if (dt > 0.1) dt = 0.1;
    if (this._mode === 'audio') {
      if (!this._tickAudio()) { this._mode = 'synthetic'; this._teardownAudio(); }
    }
    if (this._mode === 'synthetic') this._tickSynthetic(dt);
    var k = Math.min(1, dt * this._ease), e = 0;
    var w = [0.40, 0.30, 0.18, 0.12];  // energy weighting (bass-heavy)
    for (var i = 0; i < 4; i++) {
      this._bands[i] += (this._target[i] - this._bands[i]) * k;
      e += this._bands[i] * w[i];
    }
    this._energy += (clamp01(e) - this._energy) * k;
  };

  FrequencySource.prototype.bands = function () { return this._bands; };
  FrequencySource.prototype.energy = function () { return this._energy; };
  FrequencySource.prototype.mode = function () { return this._mode; };

  // Opt-in audio upgrade — call from a user gesture (click/tap). Resolves to the
  // active mode ('audio' on success, 'synthetic' on any failure/denial).
  FrequencySource.prototype.enableAudio = function () {
    var self = this;
    var md = (global.navigator && global.navigator.mediaDevices);
    var AC = global.AudioContext || global.webkitAudioContext;
    if (!md || !md.getUserMedia || !AC) return Promise.resolve('synthetic');
    return md.getUserMedia({ audio: true, video: false }).then(function (stream) {
      var ctx = new AC();
      var src = ctx.createMediaStreamSource(stream);
      var analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.8;
      src.connect(analyser);
      self._audio = { ctx: ctx, analyser: analyser, data: new Uint8Array(analyser.frequencyBinCount), stream: stream };
      self._mode = 'audio';
      return 'audio';
    }).catch(function () { self._mode = 'synthetic'; return 'synthetic'; });
  };

  FrequencySource.prototype._teardownAudio = function () {
    var a = this._audio; this._audio = null;
    if (!a) return;
    try { if (a.stream) a.stream.getTracks().forEach(function (t) { t.stop(); }); } catch (e) {}
    try { if (a.ctx && a.ctx.close) a.ctx.close(); } catch (e) {}
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = FrequencySource;
  global.FrequencySource = FrequencySource;
})(typeof window !== 'undefined' ? window : this);
