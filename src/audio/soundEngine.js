// Procedural Web Audio engine for StoryPlay
// Generates ambient romantic/dramatic chords and crisp UI sound effects with zero external assets.

class SoundEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.ambientGain = null;
    this.muted = false;
    this.ambientTimer = null;
    this.chordIndex = 0;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.7;
      this.masterGain.connect(this.ctx.destination);

      this.ambientGain = this.ctx.createGain();
      this.ambientGain.gain.value = 0.22;
      this.ambientGain.connect(this.masterGain);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  setMuted(muted) {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(muted ? 0 : 0.7, now, 0.05);
    }
  }

  startAmbient() {
    const ctx = this.ensureContext();
    if (!ctx || this.ambientTimer) return;

    // Warm cinematic campus-drama chord progression (Fmaj7 - Dm9 - Bbmaj7 - Csus4)
    const chords = [
      [174.61, 220.0, 261.63, 329.63],
      [146.83, 220.0, 261.63, 329.63],
      [116.54, 174.61, 220.0, 293.66],
      [130.81, 174.61, 196.0, 261.63],
    ];

    const playChord = () => {
      if (!this.ctx || this.muted) return;
      const now = this.ctx.currentTime;
      const freqs = chords[this.chordIndex % chords.length];
      this.chordIndex += 1;

      freqs.forEach((f, idx) => {
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        const filter = this.ctx.createBiquadFilter();

        osc.type = idx === 0 ? 'sine' : 'triangle';
        osc.frequency.setValueAtTime(f, now);

        filter.type = 'lowpass';
        filter.frequency.setValueAtTime(620, now);
        filter.frequency.exponentialRampToValueAtTime(980, now + 2.2);
        filter.frequency.exponentialRampToValueAtTime(480, now + 4.4);

        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.linearRampToValueAtTime(idx === 0 ? 0.14 : 0.06, now + 1.1);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 4.6);

        osc.connect(filter);
        filter.connect(gain);
        gain.connect(this.ambientGain);

        osc.start(now);
        osc.stop(now + 4.8);
      });
    };

    playChord();
    this.ambientTimer = setInterval(playChord, 4300);
  }

  stopAmbient() {
    if (this.ambientTimer) {
      clearInterval(this.ambientTimer);
      this.ambientTimer = null;
    }
  }

  playTone(freq, duration = 0.2, type = 'sine', volume = 0.15, slideTo = null, delay = 0) {
    if (this.muted) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (slideTo) {
      osc.frequency.exponentialRampToValueAtTime(slideTo, now + duration);
    }

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(volume, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(gain);
    gain.connect(this.masterGain);

    osc.start(now);
    osc.stop(now + duration + 0.03);
  }

  playSfx(name) {
    if (this.muted) return;
    switch (name) {
      case 'tap':
        this.playTone(540, 0.07, 'triangle', 0.12, 720);
        break;
      case 'choice':
        this.playTone(440, 0.14, 'triangle', 0.13);
        this.playTone(659.25, 0.22, 'sine', 0.12, null, 0.07);
        break;
      case 'drama':
        this.playTone(110, 0.9, 'sawtooth', 0.09, 68);
        this.playTone(55, 1.1, 'sine', 0.22, 42);
        break;
      case 'gasp':
        this.playTone(320, 0.18, 'sine', 0.09, 190);
        this.playTone(120, 0.45, 'triangle', 0.16, 75, 0.06);
        break;
      case 'heartbeat':
        this.playTone(72, 0.16, 'sine', 0.28, 46);
        this.playTone(66, 0.22, 'sine', 0.24, 40, 0.19);
        break;
      case 'sparkle':
        this.playTone(659.25, 0.22, 'sine', 0.09);
        this.playTone(880, 0.28, 'sine', 0.09, null, 0.08);
        this.playTone(1174.66, 0.36, 'sine', 0.08, null, 0.16);
        break;
      case 'jealousy':
        this.playTone(146.83, 0.45, 'triangle', 0.16, 138.59);
        this.playTone(220, 0.4, 'sine', 0.12, 207.65, 0.1);
        break;
      case 'victory':
        this.playTone(523.25, 0.24, 'triangle', 0.11);
        this.playTone(659.25, 0.26, 'triangle', 0.11, null, 0.1);
        this.playTone(783.99, 0.3, 'triangle', 0.11, null, 0.2);
        this.playTone(1046.5, 0.55, 'sine', 0.12, null, 0.32);
        break;
      default:
        break;
    }
  }
}

export const soundEngine = new SoundEngine();

export function speakLine(text, speaker, enabled) {
  if (!enabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    if (!text) return;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-IN';
    utterance.rate = speaker === 'Rohan' ? 1.02 : speaker === 'Ranbir' ? 0.96 : 1.0;
    utterance.pitch = speaker === 'Ananya' ? 1.12 : speaker === 'Rohan' ? 0.88 : speaker === 'Ranbir' ? 0.82 : 1.0;
    utterance.volume = 0.72;
    window.speechSynthesis.speak(utterance);
  } catch {
    // Ignore speech synthesis errors on unsupported devices
  }
}

export function stopSpeaking() {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}
