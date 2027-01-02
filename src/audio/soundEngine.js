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

const FEMALE_HINTS = ['neerja', 'swara', 'heera', 'aria', 'jenny', 'zira', 'samantha', 'victoria', 'veena', 'lekha', 'female', 'woman', 'kavya'];
const MALE_HINTS = ['prabhat', 'madhur', 'ravi', 'guy', 'ryan', 'david', 'mark', 'daniel', 'george', 'alex', 'male', 'man', 'arjun'];

let cachedVoices = [];
let resumeTimer = null;

function refreshVoices() {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return [];
  const list = window.speechSynthesis.getVoices() || [];
  if (list.length) cachedVoices = list;
  return cachedVoices;
}

if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
  refreshVoices();
  window.speechSynthesis.addEventListener?.('voiceschanged', refreshVoices);
}

function scoreVoice(voice, isFemale, isMale) {
  const name = voice.name.toLowerCase();
  const lang = (voice.lang || '').toLowerCase();
  let score = 0;

  // Strongly prefer Natural / Neural / Online voices (Edge & Chrome realistic voices)
  if (/natural|neural|online|google/i.test(voice.name)) score += 60;
  // Prefer Indian English / Hindi voices for Hinglish pronunciation
  if (lang === 'en-in') score += 50;
  else if (lang === 'hi-in') score += 45;
  else if (lang.startsWith('en-')) score += 20;

  // Match gender cleanly
  if (isFemale && FEMALE_HINTS.some((h) => name.includes(h))) score += 40;
  if (isMale && MALE_HINTS.some((h) => name.includes(h))) score += 40;
  // Penalize obvious wrong gender
  if (isFemale && MALE_HINTS.some((h) => name.includes(h))) score -= 25;
  if (isMale && FEMALE_HINTS.some((h) => name.includes(h))) score -= 25;

  return score;
}

function pickVoiceForSpeaker(speaker) {
  const voices = refreshVoices();
  if (!voices.length) return null;

  const isFemale = speaker === 'Ananya' || speaker === 'Maya';
  const isMale = speaker === 'Rohan' || speaker === 'Ranbir';

  let best = voices[0];
  let bestScore = -999;
  for (const v of voices) {
    const s = scoreVoice(v, isFemale, isMale);
    if (s > bestScore) {
      bestScore = s;
      best = v;
    }
  }
  return best;
}

export function getVoiceSummary() {
  return {
    ananya: pickVoiceForSpeaker('Ananya')?.name || 'Default',
    ranbir: pickVoiceForSpeaker('Ranbir')?.name || 'Default',
    rohan: pickVoiceForSpeaker('Rohan')?.name || 'Default',
  };
}

let activeAudio = null;
let activeAudioUrl = null;
let speakRequestId = 0;
const ttsBlobCache = new Map();

async function fetchTtsBlob(cleanText, speaker) {
  const key = `${speaker || ''}|${cleanText}`;
  if (ttsBlobCache.has(key)) return ttsBlobCache.get(key);
  const res = await fetch('http://127.0.0.1:8000/api/tts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: cleanText, speaker: speaker || '' }),
  });
  if (!res.ok) throw new Error(`TTS HTTP ${res.status}`);
  const blob = await res.blob();
  ttsBlobCache.set(key, blob);
  return blob;
}

export function preloadLineAudio(text, speaker) {
  const cleanText = (text || '').replace(/\*\*/g, '').replace(/…/g, '... ').replace(/\s+/g, ' ').trim();
  if (!cleanText) return;
  fetchTtsBlob(cleanText, speaker).catch(() => {});
}

export function speakLine(text, speaker, enabled, onEnd) {
  speakRequestId += 1;
  const reqId = speakRequestId;

  if (resumeTimer) {
    clearInterval(resumeTimer);
    resumeTimer = null;
  }
  stopAudioOnly();

  if (!enabled) {
    if (onEnd) onEnd();
    return;
  }

  const cleanText = (text || '')
    .replace(/\*\*/g, '')
    .replace(/…/g, '... ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!cleanText) {
    if (onEnd) onEnd();
    return;
  }

  // Use studio-quality Hindi Neural TTS (hi-IN-SwaraNeural / hi-IN-MadhurNeural) via /api/tts!
  // Wait cleanly for the MP3 so voices never fall back to robotic browser speech prematurely.
  fetchTtsBlob(cleanText, speaker)
    .then((blob) => {
      if (reqId !== speakRequestId) return;
      const url = URL.createObjectURL(blob);
      activeAudioUrl = url;
      const audio = new Audio(url);
      activeAudio = audio;
      audio.volume = 0.96;
      audio.onended = () => {
        if (reqId !== speakRequestId) return;
        stopAudioOnly();
        if (onEnd) onEnd();
      };
      audio.onerror = () => {
        if (reqId !== speakRequestId) return;
        stopAudioOnly();
        if (onEnd) onEnd();
      };
      audio.play().catch(() => {
        if (reqId !== speakRequestId) return;
        stopAudioOnly();
        if (onEnd) onEnd();
      });
    })
    .catch(() => {
      if (reqId !== speakRequestId) return;
      speakBrowserFallback(cleanText, speaker, onEnd);
    });
}

function stopAudioOnly() {
  if (activeAudio) {
    try {
      activeAudio.pause();
      activeAudio.src = '';
    } catch {
      // ignore
    }
    activeAudio = null;
  }
  if (activeAudioUrl) {
    try {
      URL.revokeObjectURL(activeAudioUrl);
    } catch {
      // ignore
    }
    activeAudioUrl = null;
  }
}

function speakBrowserFallback(cleanText, speaker, onEnd) {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    if (onEnd) onEnd();
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(cleanText);
    const chosenVoice = pickVoiceForSpeaker(speaker);
    if (chosenVoice) {
      utterance.voice = chosenVoice;
      utterance.lang = chosenVoice.lang;
    } else {
      utterance.lang = 'en-IN';
    }
    utterance.pitch = speaker === 'Ananya' ? 1.08 : speaker === 'Maya' ? 1.0 : speaker === 'Rohan' ? 0.88 : speaker === 'Ranbir' ? 0.82 : 0.96;
    utterance.rate = speaker === 'Ranbir' ? 0.91 : speaker === 'Maya' ? 1.03 : 0.97;
    utterance.volume = 0.92;

    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      if (resumeTimer) {
        clearInterval(resumeTimer);
        resumeTimer = null;
      }
      if (onEnd) onEnd();
    };
    utterance.onend = finish;
    utterance.onerror = finish;
    resumeTimer = setInterval(() => {
      if (window.speechSynthesis.speaking && !window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
    }, 4000);
    setTimeout(() => {
      if (!finished) window.speechSynthesis.speak(utterance);
    }, 40);
  } catch {
    if (onEnd) onEnd();
  }
}

export function stopSpeaking() {
  speakRequestId += 1;
  stopAudioOnly();
  if (resumeTimer) {
    clearInterval(resumeTimer);
    resumeTimer = null;
  }
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}
