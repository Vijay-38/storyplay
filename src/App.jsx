import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { INITIAL_STATS, STORY_META, STORY_NODES, TOTAL_BEATS } from './data/story.js';
import { preloadLineAudio, soundEngine, speakLine, stopSpeaking } from './audio/soundEngine.js';
import AIStudio from './components/AIStudio.jsx';

function IconPause() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
      <rect x="6" y="4" width="4.5" height="16" rx="1.5" />
      <rect x="13.5" y="4" width="4.5" height="16" rx="1.5" />
    </svg>
  );
}

function IconPlay() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
      <path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l10.66-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14Z" />
    </svg>
  );
}

function IconVolume({ muted }) {
  if (muted) {
    return (
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M11 5 6 9H2v6h4l5 4V5Z" fill="currentColor" />
        <line x1="22" y1="9" x2="16" y2="15" />
        <line x1="16" y1="9" x2="22" y2="15" />
      </svg>
    );
  }
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M11 5 6 9H2v6h4l5 4V5Z" fill="currentColor" />
      <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
      <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
    </svg>
  );
}

function IconDots() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
      <circle cx="12" cy="5.5" r="2" />
      <circle cx="12" cy="12" r="2" />
      <circle cx="12" cy="18.5" r="2" />
    </svg>
  );
}

function clampStat(val) {
  return Math.max(0, Math.min(100, val));
}

function ToastIcon({ type }) {
  if (type === 'sparkle') return <span className="pill-emoji">✨</span>;
  if (type === 'fire') return <span className="pill-emoji">🔥</span>;
  if (type === 'heart') return <span className="pill-emoji">💗</span>;
  if (type === 'heartbreak') return <span className="pill-emoji">💔</span>;
  if (type === 'eye') return <span className="pill-emoji">👀</span>;
  return null;
}

function calcDialogueDuration(line = '', baseDuration = 0) {
  if (!line) return Math.max(2600, baseDuration || 3200);
  const words = line.trim().split(/\s+/).length;
  const computed = 1500 + words * 300;
  return Math.max(2800, Math.min(9500, computed));
}

export default function App() {
  const [phase, setPhase] = useState('title'); // 'title' | 'playing' | 'ending'
  const [nodeId, setNodeId] = useState('intro_1');
  const [history, setHistory] = useState([]);
  const [stats, setStats] = useState(INITIAL_STATS);
  const [choicesMade, setChoicesMade] = useState([]);
  const [paused, setPaused] = useState(false);
  const [muted, setMuted] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [customChoice, setCustomChoice] = useState('');
  const [submittedCustomChoice, setSubmittedCustomChoice] = useState('');
  const [customLoading, setCustomLoading] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const customAbortRef = useRef(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [selectedOption, setSelectedOption] = useState(null);
  const [beatProgress, setBeatProgress] = useState(0);
  const [activeToast, setActiveToast] = useState(null);
  const [activeMeter, setActiveMeter] = useState(null);
  const [transitionKey, setTransitionKey] = useState(0);
  const [studioOpen, setStudioOpen] = useState(false);
  const [activeMeta, setActiveMeta] = useState(STORY_META);
  const [activeNodes, setActiveNodes] = useState(STORY_NODES);
  const [activeTotalBeats, setActiveTotalBeats] = useState(TOTAL_BEATS);

  const toastTimerRef = useRef(null);
  const appliedMeterRef = useRef(null);
  const speechDoneRef = useRef(true);
  const speechFinishedAtRef = useRef(0);
  const beatProgressRef = useRef(0);
  const currentNode = activeNodes[nodeId];

  // Load last active session from localStorage on startup so progress survives refresh/Kaggle stop
  const [hasSavedSession, setHasSavedSession] = useState(() => {
    try {
      return Boolean(localStorage.getItem('storyplay_last_session'));
    } catch {
      return false;
    }
  });

  // Auto-save active session (episode nodes, current beat, stats, choices)
  useEffect(() => {
    if (phase === 'title') return;
    try {
      localStorage.setItem(
        'storyplay_last_session',
        JSON.stringify({
          meta: activeMeta,
          nodes: activeNodes,
          totalBeats: activeTotalBeats,
          nodeId,
          stats,
          choicesMade,
          savedAt: Date.now(),
        })
      );
      setHasSavedSession(true);
    } catch {
      // ignore storage quota errors
    }
  }, [phase, activeMeta, activeNodes, activeTotalBeats, nodeId, stats, choicesMade]);

  const handleResumeSession = () => {
    try {
      const raw = localStorage.getItem('storyplay_last_session');
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (!saved?.nodes?.[saved.nodeId]) return;
      soundEngine.ensureContext();
      soundEngine.startAmbient();
      soundEngine.playSfx('choice');
      setActiveMeta(saved.meta || STORY_META);
      setActiveNodes(saved.nodes);
      setActiveTotalBeats(saved.totalBeats || TOTAL_BEATS);
      setStats(saved.stats || INITIAL_STATS);
      setChoicesMade(saved.choicesMade || []);
      setNodeId(saved.nodeId);
      setHistory([]);
      setBeatProgress(0);
      setPaused(false);
      setMenuOpen(false);
      setSelectedOption(null);
    setSubmittedCustomChoice('');
    setCustomLoading(false);
      setTransitionKey((k) => k + 1);
      setPhase('playing');
    } catch {
      setHasSavedSession(false);
    }
  };

  // Preload all scene images once mounted
  useEffect(() => {
    const urls = [...new Set(Object.values(activeNodes).map((n) => n.scene))];
    urls.forEach((src) => {
      const img = new Image();
      img.src = src;
    });
  }, [activeNodes]);

  const showToast = useCallback((toast) => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setActiveToast(toast);
    toastTimerRef.current = setTimeout(() => {
      setActiveToast(null);
    }, 2800);
  }, []);

  const goToNode = useCallback(
    (nextId, { recordHistory = true } = {}) => {
      const target = activeNodes[nextId];
      if (!target) return;
      if (recordHistory) {
        setHistory((prev) => [...prev, { nodeId, stats: { ...stats } }]);
      }
      setSelectedOption(null);
    setSubmittedCustomChoice('');
    setCustomLoading(false);
      beatProgressRef.current = 0;
      setBeatProgress(0);
      setActiveMeter(null);
      appliedMeterRef.current = null;
      setNodeId(nextId);
      setTransitionKey((k) => k + 1);
      if (target.type === 'ending') {
        setPhase('playing');
      }
    },
    [activeNodes, nodeId, stats]
  );

  // Trigger audio, speech, toast, and meter when entering a node
  useEffect(() => {
    if (phase !== 'playing' || !currentNode) return;

    if (currentNode.sfx) {
      soundEngine.playSfx(currentNode.sfx);
    }

    if (currentNode.toast) {
      showToast(currentNode.toast);
    }

    if (currentNode.meter && appliedMeterRef.current !== currentNode.id) {
      appliedMeterRef.current = currentNode.id;
      const m = currentNode.meter;
      if (m.statKey && typeof m.add === 'number') {
        setStats((prev) => {
          const nextVal = clampStat(prev[m.statKey] + m.add);
          setActiveMeter({
            label: m.label,
            value: nextVal,
            color: m.color,
            icon: m.icon,
          });
          return { ...prev, [m.statKey]: nextVal };
        });
      } else if (m.statusText) {
        setActiveMeter({
          label: m.label,
          statusText: m.statusText,
          color: m.color,
          icon: m.icon,
        });
      }
    }

    if (voiceEnabled && !muted && currentNode.line) {
      speechDoneRef.current = false;
      speechFinishedAtRef.current = 0;
      setIsSpeaking(true);
      speakLine(currentNode.line, currentNode.speaker, true, () => {
        speechDoneRef.current = true;
        speechFinishedAtRef.current = performance.now();
        setIsSpeaking(false);
      });
      // Preload next beat's MP3 audio in background so voice plays with zero gap!
      if (currentNode.next && activeNodes[currentNode.next]?.line) {
        preloadLineAudio(activeNodes[currentNode.next].line, activeNodes[currentNode.next].speaker);
      }
    } else {
      speechDoneRef.current = true;
      speechFinishedAtRef.current = performance.now();
      setIsSpeaking(false);
      stopSpeaking();
    }

    return () => {
      speechDoneRef.current = true;
      setIsSpeaking(false);
      stopSpeaking();
    };
  }, [phase, nodeId, currentNode, voiceEnabled, muted, showToast]);

  // Auto-advance timer with dynamic reading speed — NEVER cuts off before voiceover completes
  useEffect(() => {
    if (phase !== 'playing' || paused || menuOpen || customLoading || !currentNode) return;
    if (currentNode.type === 'choice') return;

    const duration = calcDialogueDuration(currentNode.line, currentNode.duration);
    const start = performance.now();
    const pausedElapsed = beatProgressRef.current * duration;
    const mustWaitVoice = Boolean(voiceEnabled && !muted && currentNode.line);
    let rafId;

    const tick = (now) => {
      const elapsed = now - start + pausedElapsed;
      const ratio = Math.min(1, elapsed / duration);
      beatProgressRef.current = ratio;
      setBeatProgress(ratio);

      const voiceReady =
        !mustWaitVoice ||
        (speechDoneRef.current &&
          (speechFinishedAtRef.current === 0 || now - speechFinishedAtRef.current >= 550));

      if (ratio >= 1 && voiceReady) {
        beatProgressRef.current = 0;
        if (currentNode.type === 'ending') {
          setPhase('ending');
        } else if (currentNode.next) {
          goToNode(currentNode.next);
        }
        return;
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [phase, paused, menuOpen, customLoading, voiceEnabled, muted, nodeId, currentNode, goToNode]);

  // Keep sound engine mute synced
  useEffect(() => {
    soundEngine.setMuted(muted);
    if (muted) stopSpeaking();
  }, [muted]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      soundEngine.stopAmbient();
      stopSpeaking();
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const handleStart = () => {
    soundEngine.ensureContext();
    soundEngine.startAmbient();
    soundEngine.playSfx('choice');
    setStats(INITIAL_STATS);
    setHistory([]);
    setChoicesMade([]);
    setNodeId('intro_1');
    setBeatProgress(0);
    setPaused(false);
    setMenuOpen(false);
    setSelectedOption(null);
    setSubmittedCustomChoice('');
    setCustomLoading(false);
    setActiveMeter(null);
    setTransitionKey((k) => k + 1);
    setPhase('playing');
  };

  const handlePickOption = (opt) => {
    if (selectedOption) return;
    setSelectedOption(opt.id);
    soundEngine.playSfx('choice');

    const delta = opt.delta || {};
    setStats((prev) => ({
      ranbirInterest: clampStat(prev.ranbirInterest + (delta.ranbirInterest || 0)),
      rohanJealousy: clampStat(prev.rohanJealousy + (delta.rohanJealousy || 0)),
      selfRespect: clampStat(prev.selfRespect + (delta.selfRespect || 0)),
    }));

    setChoicesMade((prev) => [...prev, { prompt: currentNode.prompt, label: opt.label }]);

    setTimeout(() => {
      goToNode(opt.next);
    }, 620);
  };

  const handleCustomChoiceSubmit = async (e) => {
    e.preventDefault();
    const action = customChoice.trim();
    if (!action || customLoading || selectedOption) return;

    setSubmittedCustomChoice(action);
    setSelectedOption('__custom__');
    setCustomLoading(true);
    soundEngine.playSfx('choice');
    setChoicesMade((prev) => [...prev, { prompt: currentNode.prompt, label: action }]);
    setStats((prev) => ({
      ...prev,
      selfRespect: clampStat(prev.selfRespect + 15),
      rohanJealousy: clampStat(prev.rohanJealousy + 15),
    }));

    const fallbackNext = currentNode.options?.[0]?.next || 'confront_1';
    const reactor = currentNode.id === 'choice_2' ? 'Ranbir' : 'Rohan';
    const liveNodeId = `live_${Date.now()}`;

    const controller = new AbortController();
    customAbortRef.current = controller;
    const timeoutId = setTimeout(() => controller.abort(), 30000);

    try {
      const res = await fetch('http://127.0.0.1:8000/api/kaggle/custom-turn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          action,
          character: reactor,
          context: currentNode.subprompt || currentNode.prompt || 'college drama',
          current_scene: currentNode.scene,
          generate_image: true,
        }),
      });
      clearTimeout(timeoutId);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      setActiveNodes((prev) => ({
        ...prev,
        [liveNodeId]: {
          id: liveNodeId,
          scene: data.scene || currentNode.scene,
          camera: 'dramaticPush',
          speaker: data.speaker || reactor,
          line: data.line,
          sfx: 'drama',
          toast: {
            text: data.live_image_created ? 'Live AI Dialogue + Image' : 'Live AI Reaction',
            icon: 'sparkle',
          },
          next: fallbackNext,
        },
      }));
      setCustomChoice('');
      setSubmittedCustomChoice('');
      setCustomLoading(false);
      goToNode(liveNodeId);
    } catch {
      clearTimeout(timeoutId);
      setCustomChoice('');
      setSubmittedCustomChoice('');
      setCustomLoading(false);
      showToast({ text: `You chose: ${action}`, icon: 'sparkle' });
      goToNode(fallbackNext);
    }
  };

  const handleTapAdvance = (e) => {
    if (phase !== 'playing' || menuOpen || currentNode?.type === 'choice') return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;

    if (x < 0.25 && history.length > 0) {
      soundEngine.playSfx('tap');
      const prev = history[history.length - 1];
      setHistory((h) => h.slice(0, -1));
      setStats(prev.stats);
      setBeatProgress(0);
      setActiveMeter(null);
      setSelectedOption(null);
    setSubmittedCustomChoice('');
    setCustomLoading(false);
      setNodeId(prev.nodeId);
      setTransitionKey((k) => k + 1);
      return;
    }

    soundEngine.playSfx('tap');
    if (currentNode.type === 'ending') {
      setPhase('ending');
    } else if (currentNode.next) {
      goToNode(currentNode.next);
    }
  };

  const handleLoadEpisode = (episode) => {
    setActiveMeta(episode.meta);
    setActiveNodes(episode.nodes);
    setActiveTotalBeats(episode.totalBeats || Object.keys(episode.nodes).length);
    soundEngine.ensureContext();
    soundEngine.startAmbient();
    setStats(INITIAL_STATS);
    setHistory([]);
    setChoicesMade([]);
    setNodeId('intro_1');
    setBeatProgress(0);
    setPaused(false);
    setMenuOpen(false);
    setSelectedOption(null);
    setSubmittedCustomChoice('');
    setCustomLoading(false);
    setActiveMeter(null);
    setTransitionKey((k) => k + 1);
    setPhase('playing');
  };

  const overallProgress = useMemo(() => {
    if (phase === 'title') return 0;
    if (phase === 'ending') return 100;
    const step = history.length + beatProgress;
    return Math.min(98, Math.round((step / activeTotalBeats) * 100));
  }, [phase, history.length, beatProgress, activeTotalBeats]);

  const endingNode = currentNode?.type === 'ending' ? currentNode : activeNodes.ending_ranbir || currentNode;

  return (
    <div className="app-backdrop">
      <div
        className="ambient-glow"
        style={{
          backgroundImage: `url(${phase === 'title' ? STORY_META.coverScene : currentNode.scene})`,
        }}
      />

      <main className="phone-frame" aria-label="StoryPlay interactive story player">
        {/* Background animated scene */}
        <div className="scene-layer" onClick={handleTapAdvance}>
          <img
            key={`${transitionKey}-${phase === 'title' ? STORY_META.coverScene : currentNode.scene}`}
            src={phase === 'title' ? STORY_META.coverScene : currentNode.scene}
            alt={currentNode?.speaker ? `${currentNode.speaker} scene` : STORY_META.title}
            className={`scene-img cam-${phase === 'title' ? 'zoomIn' : currentNode.camera || 'zoomIn'} ${
              paused || menuOpen || currentNode?.type === 'choice' || phase === 'ending' ? 'is-paused' : ''
            } ${currentNode?.type === 'choice' && phase === 'playing' ? 'is-blurred' : ''}`}
          />
          <div className="scene-vignette" />
        </div>

        {/* Top HUD controls */}
        {phase !== 'title' && (
          <header className="top-hud">
            <div className="hud-left">
              <button
                type="button"
                className="hud-btn"
                aria-label={paused ? 'Resume story' : 'Pause story'}
                onClick={(e) => {
                  e.stopPropagation();
                  soundEngine.playSfx('tap');
                  setPaused((p) => !p);
                }}
              >
                {paused ? <IconPlay /> : <IconPause />}
              </button>
              <button
                type="button"
                className="hud-btn"
                aria-label={muted ? 'Unmute audio' : 'Mute audio'}
                onClick={(e) => {
                  e.stopPropagation();
                  setMuted((m) => !m);
                }}
              >
                <IconVolume muted={muted} />
              </button>
            </div>

            <button
              type="button"
              className="hud-btn"
              aria-label="Open story menu"
              onClick={(e) => {
                e.stopPropagation();
                soundEngine.playSfx('tap');
                setMenuOpen((o) => !o);
              }}
            >
              <IconDots />
            </button>
          </header>
        )}

        {/* Dynamic floating status toast & relationship meter */}
        {phase === 'playing' && currentNode?.type !== 'choice' && (activeToast || activeMeter) && (
          <div className="status-stack" key={`status-${nodeId}`}>
            {activeMeter && (
              <div className="meter-pill">
                <div className="meter-pill-top">
                  <span className="meter-label">
                    <ToastIcon type={activeMeter.icon} />
                    {activeMeter.label}
                  </span>
                  {activeMeter.statusText ? (
                    <span className="meter-status-badge">{activeMeter.statusText}</span>
                  ) : (
                    <span className="meter-value">
                      {activeMeter.value}
                      <span className="meter-max">/100</span>
                    </span>
                  )}
                </div>
                {typeof activeMeter.value === 'number' && (
                  <div className="meter-track">
                    <div
                      className="meter-fill"
                      style={{
                        width: `${activeMeter.value}%`,
                        backgroundColor: activeMeter.color,
                      }}
                    />
                  </div>
                )}
              </div>
            )}

            {activeToast && (
              <div className="toast-pill">
                <ToastIcon type={activeToast.icon} />
                <span>{activeToast.text}</span>
              </div>
            )}
          </div>
        )}

        {/* TITLE SCREEN */}
        {phase === 'title' && (
          <section className="title-overlay">
            <div className="title-brand">{activeMeta.brand}</div>
            <div className="title-episode-pill">{activeMeta.episode}</div>
            <h1 className="title-heading">{activeMeta.title}</h1>
            <p className="title-tagline">{activeMeta.tagline}</p>

            <div className="title-cta-group">
              <button type="button" className="cta-btn" onClick={handleStart}>
                Play Episode <span>→</span>
              </button>
              {hasSavedSession && (
                <button type="button" className="studio-launch-btn" onClick={handleResumeSession}>
                  ↺ Resume Saved Story
                </button>
              )}
              <button type="button" className="studio-launch-btn" onClick={() => setStudioOpen(true)}>
                ✦ AI Studio (3 Offline Models)
              </button>
            </div>

            <div className="title-hint">Tap left/right to rewind or advance · Headphones recommended</div>
          </section>
        )}

        {/* DIALOGUE SUBTITLE BAR */}
        {phase === 'playing' && currentNode?.type !== 'choice' && currentNode?.line && (
          <div className="subtitle-wrap" onClick={handleTapAdvance}>
            {currentNode.sceneNote && (
              <div className="scene-note-pill">{currentNode.sceneNote}</div>
            )}
            <div className="subtitle-card">
              {currentNode.speaker && <div className="speaker-tag">{currentNode.speaker}</div>}
              <p className="dialogue-text">{currentNode.line}</p>
            </div>
            <div className="tap-hint">{paused ? 'Paused' : 'Tap to continue →'}</div>
          </div>
        )}

        {/* CHOICE OVERLAY */}
        {phase === 'playing' && currentNode?.type === 'choice' && (
          <section className="choice-overlay">
            <div className="choice-header">
              <div className="choice-prompt-pill">{currentNode.prompt}</div>
              {currentNode.subprompt && <p className="choice-subprompt">{currentNode.subprompt}</p>}
            </div>

            <div className="choice-list">
              {currentNode.options.map((opt) => {
                const isSelected = selectedOption === opt.id;
                const isDimmed = selectedOption && !isSelected;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`choice-btn ${isSelected ? 'is-selected' : ''} ${isDimmed ? 'is-dimmed' : ''}`}
                    onClick={() => handlePickOption(opt)}
                  >
                    <span className="choice-badge">{opt.badge}</span>
                    <span className="choice-copy">
                      <span className="choice-label">{opt.label}</span>
                      {opt.effectText && <span className="choice-effect">{opt.effectText}</span>}
                    </span>
                    <span className="choice-check">{isSelected ? '✓' : ''}</span>
                  </button>
                );
              })}
              {submittedCustomChoice && (
                <button type="button" className="choice-btn is-selected">
                  <span className="choice-badge">✦</span>
                  <span className="choice-copy">
                    <span className="choice-label">{submittedCustomChoice}</span>
                    <span className="choice-effect">Your custom choice · Live AI reacting</span>
                  </span>
                  <span className="choice-check">✓</span>
                </button>
              )}
            </div>

            <form className="custom-choice-form" onSubmit={handleCustomChoiceSubmit}>
              <input
                type="text"
                className="custom-choice-input"
                placeholder="Or write your own choice…"
                value={customChoice}
                onChange={(e) => setCustomChoice(e.target.value)}
                disabled={customLoading || !!selectedOption}
              />
              <button
                type="submit"
                className="custom-choice-send"
                disabled={customLoading || !customChoice.trim() || !!selectedOption}
              >
                {customLoading ? '…' : '→'}
              </button>
            </form>
            {customLoading && (
              <div className="custom-choice-status" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span>Generating live dialogue &amp; image…</span>
                <button
                  type="button"
                  style={{
                    background: 'rgba(255,255,255,0.2)',
                    border: 'none',
                    color: '#fff',
                    borderRadius: 999,
                    padding: '3px 10px',
                    fontSize: 11,
                    cursor: 'pointer',
                  }}
                  onClick={() => customAbortRef.current?.abort()}
                >
                  Continue Now →
                </button>
              </div>
            )}
          </section>
        )}

        {/* ENDING CARD */}
        {phase === 'ending' && (
          <section className="ending-overlay">
            <div className="ending-brand">{STORY_META.brand}</div>
            <div className="ending-pill">{endingNode.endingBadge}</div>
            <h2 className="ending-title">{endingNode.endingTitle}</h2>
            <p className="ending-summary">{endingNode.summary}</p>

            <div className="stats-panel">
              <div className="stat-row">
                <span>✨ Ranbir&apos;s Interest</span>
                <strong>{stats.ranbirInterest}/100</strong>
              </div>
              <div className="meter-track">
                <div className="meter-fill" style={{ width: `${stats.ranbirInterest}%`, backgroundColor: '#f59e0b' }} />
              </div>

              <div className="stat-row">
                <span>💚 Rohan&apos;s Jealousy</span>
                <strong>{stats.rohanJealousy}/100</strong>
              </div>
              <div className="meter-track">
                <div className="meter-fill" style={{ width: `${stats.rohanJealousy}%`, backgroundColor: '#22c55e' }} />
              </div>

              <div className="stat-row">
                <span>👑 Self-Respect</span>
                <strong>{stats.selfRespect}/100</strong>
              </div>
              <div className="meter-track">
                <div className="meter-fill" style={{ width: `${stats.selfRespect}%`, backgroundColor: '#ec4899' }} />
              </div>
            </div>

            {choicesMade.length > 0 && (
              <div className="choices-recap">
                <div className="recap-heading">Your Choices</div>
                {choicesMade.map((c, idx) => (
                  <div className="recap-item" key={`${c.prompt}-${idx}`}>
                    <span className="recap-dot">●</span>
                    <span>{c.label}</span>
                  </div>
                ))}
              </div>
            )}

            <button type="button" className="cta-btn" onClick={handleStart}>
              Play Another Ending <span>→</span>
            </button>
          </section>
        )}

        {/* MENU DRAWER */}
        {menuOpen && (
          <div className="menu-overlay" onClick={() => setMenuOpen(false)}>
            <div className="menu-card" onClick={(e) => e.stopPropagation()}>
              <div className="menu-header">
                <span className="menu-brand">{STORY_META.brand}</span>
                <button type="button" className="menu-close" onClick={() => setMenuOpen(false)}>
                  ✕
                </button>
              </div>

              <div className="stats-panel compact">
                <div className="stat-row">
                  <span>✨ Ranbir&apos;s Interest</span>
                  <strong>{stats.ranbirInterest}/100</strong>
                </div>
                <div className="meter-track">
                  <div className="meter-fill" style={{ width: `${stats.ranbirInterest}%`, backgroundColor: '#f59e0b' }} />
                </div>

                <div className="stat-row">
                  <span>💚 Rohan&apos;s Jealousy</span>
                  <strong>{stats.rohanJealousy}/100</strong>
                </div>
                <div className="meter-track">
                  <div className="meter-fill" style={{ width: `${stats.rohanJealousy}%`, backgroundColor: '#22c55e' }} />
                </div>

                <div className="stat-row">
                  <span>👑 Self-Respect</span>
                  <strong>{stats.selfRespect}/100</strong>
                </div>
                <div className="meter-track">
                  <div className="meter-fill" style={{ width: `${stats.selfRespect}%`, backgroundColor: '#ec4899' }} />
                </div>
              </div>

              <div className="menu-actions">
                <button
                  type="button"
                  className="menu-btn"
                  onClick={() => {
                    soundEngine.playSfx('tap');
                    setVoiceEnabled((v) => !v);
                  }}
                >
                  <span>Voiceover (TTS)</span>
                  <span className={`toggle-pill ${voiceEnabled ? 'on' : ''}`}>
                    {voiceEnabled ? 'ON' : 'OFF'}
                  </span>
                </button>

                <button
                  type="button"
                  className="menu-btn"
                  onClick={() => {
                    setMenuOpen(false);
                    handleStart();
                  }}
                >
                  <span>Restart Episode</span>
                  <span>↺</span>
                </button>

                <button
                  type="button"
                  className="menu-btn"
                  onClick={() => {
                    setMenuOpen(false);
                    setStudioOpen(true);
                  }}
                >
                  <span>Open AI Studio</span>
                  <span>✦</span>
                </button>

                <button
                  type="button"
                  className="menu-btn"
                  onClick={() => {
                    setMenuOpen(false);
                    setPaused(false);
                    setPhase('title');
                  }}
                >
                  <span>Back to Title</span>
                  <span>⌂</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* AI STUDIO MODAL */}
        {studioOpen && <AIStudio onClose={() => setStudioOpen(false)} onLoadEpisode={handleLoadEpisode} />}

        {/* Bottom progress bar */}
        {phase !== 'title' && (
          <div className="bottom-progress-track">
            <div className="bottom-progress-fill" style={{ width: `${overallProgress}%` }} />
          </div>
        )}
      </main>
    </div>
  );
}
