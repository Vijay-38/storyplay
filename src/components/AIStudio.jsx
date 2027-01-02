import { useCallback, useEffect, useState } from 'react';

const API_BASE = 'http://127.0.0.1:8000';

const VIBES = [
  { id: 'jealousy_drama', label: 'Jealousy Drama' },
  { id: 'secret_admirer', label: 'Secret Admirer' },
  { id: 'rivalry_twist', label: 'Fest Night Twist' },
  { id: 'rainy_confession', label: 'Rainy Confession' },
];

const CAMERAS = [
  { id: 'dramaticPush', label: 'Dramatic Push' },
  { id: 'zoomIn', label: 'Zoom In' },
  { id: 'zoomOut', label: 'Zoom Out' },
  { id: 'panLeft', label: 'Pan Left' },
  { id: 'panRight', label: 'Pan Right' },
  { id: 'gentleFloat', label: 'Gentle Float' },
];

const CHARACTERS = ['Ananya', 'Ranbir', 'Rohan', 'Maya'];
const EMOTIONS = ['shocked', 'hurt', 'brave', 'romantic', 'defensive', 'jealous', 'charming', 'protective', 'smirk'];

export default function AIStudio({ onClose, onLoadEpisode }) {
  const [tab, setTab] = useState('story'); // 'story' | 'conversation' | 'video'
  const [health, setHealth] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const [log, setLog] = useState('');

  // Story state
  const [storyVibe, setStoryVibe] = useState('jealousy_drama');
  const [storyTitle, setStoryTitle] = useState('');
  const [protagonist, setProtagonist] = useState('Ananya');
  const [rivalBoy, setRivalBoy] = useState('Ranbir');
  const [exBoy, setExBoy] = useState('Rohan');
  const [generatedEpisode, setGeneratedEpisode] = useState(null);
  const [storyLlmUrl, setStoryLlmUrl] = useState('');
  const [storyLlmStatus, setStoryLlmStatus] = useState(null);

  // Conversation state
  const [convChar, setConvChar] = useState('Ranbir');
  const [convEmo, setConvEmo] = useState('charming');
  const [convCtx, setConvCtx] = useState('coffee date in hallway');
  const [convResult, setConvResult] = useState(null);

  // Video state
  const [vidScene, setVidScene] = useState('ananya_shocked.jpg');
  const [vidCamera, setVidCamera] = useState('dramaticPush');
  const [vidDuration, setVidDuration] = useState(3.5);
  const [vidSpeaker, setVidSpeaker] = useState('Ananya');
  const [vidCaption, setVidCaption] = useState('Rohan? Tum dono yahan kya kar rahe ho?!');
  const [vidResult, setVidResult] = useState(null);

  // Live Kaggle Image AI state
  const [kaggleUrl, setKaggleUrl] = useState('');
  const [kaggleStatus, setKaggleStatus] = useState(null);
  const [liveChar, setLiveChar] = useState('Ananya');
  const [livePrompt, setLivePrompt] = useState('smiling shyly in golden hour sunlit college hallway holding a coffee cup');
  const [liveSeed, setLiveSeed] = useState(-1);
  const [liveResult, setLiveResult] = useState(null);

  // Saved Episodes library (persisted in localStorage so nothing is lost when Kaggle stops)
  const [savedEpisodes, setSavedEpisodes] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('storyplay_saved_episodes') || '[]');
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      const savedUrl = localStorage.getItem('storyplay_kaggle_url');
      if (savedUrl) {
        setStoryLlmUrl(savedUrl);
        setKaggleUrl(savedUrl);
      }
    } catch {
      // ignore storage errors
    }
  }, []);

  const persistEpisode = useCallback((episode) => {
    if (!episode?.nodes || !episode?.meta?.title) return;
    const entry = {
      id: `ep_${Date.now()}`,
      savedAt: new Date().toLocaleString(),
      episode,
    };
    setSavedEpisodes((prev) => {
      const deduped = prev.filter((item) => item.episode?.meta?.title !== episode.meta.title);
      const next = [entry, ...deduped].slice(0, 15);
      try {
        localStorage.setItem('storyplay_saved_episodes', JSON.stringify(next));
      } catch {
        // ignore quota errors
      }
      return next;
    });
  }, []);

  const deleteSavedEpisode = (id) => {
    setSavedEpisodes((prev) => {
      const next = prev.filter((item) => item.id !== id);
      try {
        localStorage.setItem('storyplay_saved_episodes', JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  };

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (!res.ok) throw new Error(`Backend HTTP ${res.status}`);
      const data = await res.json();
      setHealth(data);
      setError('');
    } catch {
      setError('Offline AI backend not running on 127.0.0.1:8000. Start it with: uvicorn main:app --port 8000');
    }
  }, []);

  useEffect(() => {
    fetchHealth();
  }, [fetchHealth]);

  const callApi = async (path, options, label) => {
    setBusy(label);
    setError('');
    setLog('');
    try {
      const res = await fetch(`${API_BASE}${path}`, {
        headers: { 'Content-Type': 'application/json' },
        ...options,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      return data;
    } catch (err) {
      setError(err.message || 'Request failed');
      return null;
    } finally {
      setBusy('');
    }
  };

  const handleTrainStory = async () => {
    const data = await callApi('/api/story/train', { method: 'POST', body: JSON.stringify({ epochs: 35 }) }, 'Training Story AI...');
    if (data?.metrics) {
      setLog(`Story GRU trained in ${data.metrics.training_seconds}s · Loss ${data.metrics.initial_loss} → ${data.metrics.final_loss}`);
      fetchHealth();
    }
  };

  const handleGenerateStory = async () => {
    const data = await callApi(
      '/api/story/generate',
      {
        method: 'POST',
        body: JSON.stringify({
          vibe: storyVibe,
          custom_title: storyTitle || null,
          protagonist,
          rival_boy: rivalBoy,
          ex_boy: exBoy,
        }),
      },
      'Generating Episode...'
    );
    if (data?.nodes) {
      setGeneratedEpisode(data);
      persistEpisode(data);
      setLog(`Generated & saved "${data.meta.title}" (${Object.keys(data.nodes).length} nodes)`);
    }
  };

  const handleConnectStoryLlm = async () => {
    const data = await callApi(
      '/api/kaggle/story/connect',
      { method: 'POST', body: JSON.stringify({ url: storyLlmUrl }) },
      'Connecting to Kaggle GPU server...'
    );
    if (data?.connected) {
      setStoryLlmStatus(data);
      try {
        localStorage.setItem('storyplay_kaggle_url', storyLlmUrl.trim());
      } catch {
        // ignore
      }
      if (data.dual_image_connected) {
        setKaggleUrl(storyLlmUrl);
        setKaggleStatus({ connected: true, gpu: data.gpu, model: 'DreamShaper XL v2 Turbo' });
        setLog(`Dual server connected! Story LLM + Live Image AI ready on ${data.gpu}`);
      } else {
        setLog(`Connected Story LLM: ${data.model} on ${data.gpu}`);
      }
    }
  };

  const handleGenerateStoryLiveLlm = async () => {
    const data = await callApi(
      '/api/kaggle/story/generate',
      {
        method: 'POST',
        body: JSON.stringify({
          vibe: storyVibe,
          custom_title: storyTitle || null,
          protagonist,
          rival_boy: rivalBoy,
          ex_boy: exBoy,
        }),
      },
      'Writing fresh Hinglish story with live LLM...'
    );
    if (data?.episode?.nodes) {
      setGeneratedEpisode(data.episode);
      persistEpisode(data.episode);
      setLog(`LLM wrote & saved "${data.episode.meta.title}" in ${data.elapsed_sec}s`);
    }
  };

  const handleGenerateFullLiveEpisode = async () => {
    const data = await callApi(
      '/api/kaggle/generate-full-episode',
      {
        method: 'POST',
        body: JSON.stringify({
          vibe: storyVibe,
          custom_title: storyTitle || null,
          protagonist,
          rival_boy: rivalBoy,
          ex_boy: exBoy,
        }),
      },
      'Generating fresh Hinglish story + 4 live 9:16 images (takes ~1–2 min)...'
    );
    if (data?.episode?.nodes) {
      setGeneratedEpisode(data.episode);
      persistEpisode(data.episode);
      setLog(
        `Created & saved "${data.episode.meta.title}" with ${data.images_generated} fresh live images in ${data.elapsed_sec}s`
      );
    }
  };

  const handleTrainConv = async () => {
    const data = await callApi(
      '/api/conversation/train',
      { method: 'POST', body: JSON.stringify({ epochs: 80 }) },
      'Training Conversation AI...'
    );
    if (data?.metrics) {
      setLog(
        `PersonaDialogueNet trained in ${data.metrics.training_seconds}s · Accuracy ${data.metrics.accuracy_pct}%`
      );
      fetchHealth();
    }
  };

  const handleGenerateConv = async () => {
    const data = await callApi(
      '/api/conversation/generate',
      {
        method: 'POST',
        body: JSON.stringify({ character: convChar, emotion: convEmo, context: convCtx, num_suggestions: 3 }),
      },
      'Generating Dialogue...'
    );
    if (data?.suggestions) {
      setConvResult(data);
    }
  };

  const handleTrainVideo = async () => {
    const data = await callApi('/api/video/train', { method: 'POST' }, 'Preparing Video LoRA profile...');
    if (data?.metrics) {
      setLog(`Verified ${data.metrics.verified_samples} keyframes for ${data.metrics.backend_gpu_lora}`);
      fetchHealth();
    }
  };

  const handleGenerateVideo = async () => {
    const data = await callApi(
      '/api/video/generate',
      {
        method: 'POST',
        body: JSON.stringify({
          scene_filename: vidScene,
          camera: vidCamera,
          duration_sec: Number(vidDuration),
          fps: 24,
          speaker: vidSpeaker,
          caption: vidCaption,
        }),
      },
      'Rendering 9:16 MP4...'
    );
    if (data?.video) {
      setVidResult(data.video);
      setLog(`Rendered ${data.video.filename} (${data.video.size_kb} KB in ${data.video.render_seconds}s)`);
      fetchHealth();
    }
  };

  const handleConnectKaggle = async () => {
    const data = await callApi(
      '/api/kaggle/connect',
      { method: 'POST', body: JSON.stringify({ url: kaggleUrl }) },
      'Connecting to Kaggle GPU...'
    );
    if (data?.connected) {
      setKaggleStatus(data);
      setLog(`Connected to ${data.gpu} (${data.model})`);
    }
  };

  const handleGenerateLiveImage = async () => {
    const data = await callApi(
      '/api/kaggle/generate-live',
      {
        method: 'POST',
        body: JSON.stringify({
          prompt: livePrompt,
          character: liveChar,
          seed: Number(liveSeed),
          width: 768,
          height: 1344,
          steps: 8,
          guidance_scale: 2.0,
        }),
      },
      'Generating live 9:16 image on Kaggle GPU...'
    );
    if (data?.ok) {
      setLiveResult(data);
      setVidScene(data.filename);
      setLog(`Generated ${data.filename} in ${data.elapsed_sec}s (seed ${data.seed})`);
      fetchHealth();
    }
  };

  const scenes = health?.models?.video_generator?.available_scenes || [
    'caught_together.jpg',
    'ananya_shocked.jpg',
    'rohan_excuse.jpg',
    'ananya_crying.jpg',
    'ranbir_catches_hand.jpg',
    'ranbir_charming.jpg',
    'rohan_jealous.jpg',
    'holding_hands_ending.jpg',
  ];

  return (
    <div className="studio-backdrop" onClick={onClose}>
      <div className="studio-modal" onClick={(e) => e.stopPropagation()}>
        <div className="studio-header">
          <div>
            <div className="studio-title">Offline AI Studio</div>
            <div className="studio-subtitle">
              {health
                ? `${health.hardware.device.toUpperCase()} · PyTorch ${health.hardware.torch} · 3 Local Models`
                : 'Connecting to FastAPI backend…'}
            </div>
          </div>
          <button type="button" className="menu-close" onClick={onClose} aria-label="Close AI Studio">
            ✕
          </button>
        </div>

        <div className="studio-tabs" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
          <button type="button" className={`studio-tab ${tab === 'story' ? 'active' : ''}`} onClick={() => setTab('story')}>
            1. Story
          </button>
          <button
            type="button"
            className={`studio-tab ${tab === 'conversation' ? 'active' : ''}`}
            onClick={() => setTab('conversation')}
          >
            2. Dialogue
          </button>
          <button type="button" className={`studio-tab ${tab === 'video' ? 'active' : ''}`} onClick={() => setTab('video')}>
            3. Video
          </button>
          <button type="button" className={`studio-tab ${tab === 'live' ? 'active' : ''}`} onClick={() => setTab('live')}>
            4. Live Img
          </button>
        </div>

        {error && <div className="studio-alert error">{error}</div>}
        {busy && <div className="studio-alert info">{busy}</div>}
        {log && !error && <div className="studio-alert success">{log}</div>}

        <div className="studio-body">
          {/* === STORY AI === */}
          {tab === 'story' && (
            <div className="studio-section">
              <div className="model-badge-row">
                <span className={`status-dot ${health?.models?.story_generator?.trained ? 'ok' : ''}`} />
                <span>
                  {health?.models?.story_generator?.trained
                    ? `Trained · Loss ${health.models.story_generator.metrics?.final_loss}`
                    : 'Not trained yet'}
                </span>
                <span className="muted">{health?.models?.story_generator?.dataset_count || 0} episodes in dataset</span>
              </div>

              <label className="studio-label">
                Story Vibe
                <select className="studio-input" value={storyVibe} onChange={(e) => setStoryVibe(e.target.value)}>
                  {VIBES.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="studio-label">
                Custom Title (optional)
                <input
                  className="studio-input"
                  placeholder="Leave blank for AI-picked title"
                  value={storyTitle}
                  onChange={(e) => setStoryTitle(e.target.value)}
                />
              </label>

              <div className="studio-grid-3">
                <label className="studio-label">
                  Lead
                  <input className="studio-input" value={protagonist} onChange={(e) => setProtagonist(e.target.value)} />
                </label>
                <label className="studio-label">
                  Crush
                  <input className="studio-input" value={rivalBoy} onChange={(e) => setRivalBoy(e.target.value)} />
                </label>
                <label className="studio-label">
                  Ex / Rival
                  <input className="studio-input" value={exBoy} onChange={(e) => setExBoy(e.target.value)} />
                </label>
              </div>

              <div className="studio-btn-row">
                <button type="button" className="studio-btn secondary" onClick={handleTrainStory} disabled={!!busy}>
                  Train Offline GRU
                </button>
                <button type="button" className="studio-btn primary" onClick={handleGenerateStory} disabled={!!busy}>
                  Offline Generate
                </button>
              </div>

              <div className="model-badge-row" style={{ marginTop: 6 }}>
                <span className={`status-dot ${storyLlmStatus?.connected ? 'ok' : ''}`} />
                <span>
                  {storyLlmStatus?.connected
                    ? `Live LLM · ${storyLlmStatus.model}`
                    : 'Kaggle Qwen2.5-3B Story LLM (Optional)'}
                </span>
              </div>

              <label className="studio-label">
                Kaggle Story LLM Tunnel URL
                <input
                  className="studio-input"
                  placeholder="https://xxxx-xxxx.trycloudflare.com"
                  value={storyLlmUrl}
                  onChange={(e) => setStoryLlmUrl(e.target.value)}
                />
              </label>

              <div className="studio-btn-row">
                <button
                  type="button"
                  className="studio-btn secondary"
                  onClick={handleConnectStoryLlm}
                  disabled={!!busy || !storyLlmUrl}
                >
                  {storyLlmStatus?.connected ? 'Reconnect LLM' : 'Connect Story LLM'}
                </button>
                <button
                  type="button"
                  className="studio-btn primary"
                  onClick={handleGenerateStoryLiveLlm}
                  disabled={!!busy || !storyLlmStatus?.connected}
                >
                  Generate Live Episode
                </button>
              </div>

              <button
                type="button"
                className="studio-btn primary full"
                onClick={handleGenerateFullLiveEpisode}
                disabled={!!busy || !storyLlmStatus?.connected}
              >
                ✦ Generate Fresh Story + Live Images
              </button>

              {generatedEpisode && (
                <div className="studio-result">
                  <div className="result-title">{generatedEpisode.meta.title}</div>
                  <div className="result-sub">{generatedEpisode.meta.tagline}</div>
                  <button
                    type="button"
                    className="studio-btn primary full"
                    onClick={() => {
                      onLoadEpisode(generatedEpisode);
                      onClose();
                    }}
                  >
                    Play This Generated Episode →
                  </button>
                </div>
              )}

              {savedEpisodes.length > 0 && (
                <div className="studio-result">
                  <div className="result-sub" style={{ fontWeight: 700, marginBottom: 6 }}>
                    Saved Offline Episodes ({savedEpisodes.length}) — playable even after Kaggle stops
                  </div>
                  {savedEpisodes.map((item) => (
                    <div className="saved-ep-row" key={item.id}>
                      <div className="saved-ep-info">
                        <div className="saved-ep-title">{item.episode.meta.title}</div>
                        <div className="saved-ep-date">{item.savedAt}</div>
                      </div>
                      <button
                        type="button"
                        className="studio-btn primary saved-ep-play"
                        onClick={() => {
                          onLoadEpisode(item.episode);
                          onClose();
                        }}
                      >
                        Play
                      </button>
                      <button
                        type="button"
                        className="saved-ep-del"
                        aria-label="Delete saved episode"
                        onClick={() => deleteSavedEpisode(item.id)}
                      >
                        ✕
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* === CONVERSATION AI === */}
          {tab === 'conversation' && (
            <div className="studio-section">
              <div className="model-badge-row">
                <span className={`status-dot ${health?.models?.conversation_generator?.trained ? 'ok' : ''}`} />
                <span>
                  {health?.models?.conversation_generator?.trained
                    ? `Trained · Acc ${health.models.conversation_generator.metrics?.accuracy_pct}%`
                    : 'Not trained yet'}
                </span>
                <span className="muted">
                  {health?.models?.conversation_generator?.dataset_count || 0} Hinglish lines
                </span>
              </div>

              <div className="studio-grid-2">
                <label className="studio-label">
                  Character
                  <select className="studio-input" value={convChar} onChange={(e) => setConvChar(e.target.value)}>
                    {CHARACTERS.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="studio-label">
                  Emotion
                  <select className="studio-input" value={convEmo} onChange={(e) => setConvEmo(e.target.value)}>
                    {EMOTIONS.map((em) => (
                      <option key={em} value={em}>
                        {em}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <label className="studio-label">
                Scene Context
                <input
                  className="studio-input"
                  value={convCtx}
                  onChange={(e) => setConvCtx(e.target.value)}
                  placeholder="e.g. catches boyfriend with rival"
                />
              </label>

              <div className="studio-btn-row">
                <button type="button" className="studio-btn secondary" onClick={handleTrainConv} disabled={!!busy}>
                  Train Dialogue Model
                </button>
                <button type="button" className="studio-btn primary" onClick={handleGenerateConv} disabled={!!busy}>
                  Generate Replies
                </button>
              </div>

              {convResult?.suggestions && (
                <div className="studio-result">
                  <div className="result-sub">{convResult.engine_used}</div>
                  {convResult.suggestions.map((s, idx) => (
                    <div className="dialogue-suggestion" key={idx}>
                      <div className="sugg-meta">
                        <span>
                          {s.character} · {s.emotion}
                        </span>
                        {s.confidence > 0 && <span>{s.confidence}%</span>}
                      </div>
                      <div>{s.text}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* === VIDEO AI === */}
          {tab === 'video' && (
            <div className="studio-section">
              <div className="model-badge-row">
                <span className="status-dot ok" />
                <span>Offline OpenCV MP4 Renderer + GPU LoRA Ready</span>
              </div>

              <div className="studio-grid-2">
                <label className="studio-label">
                  Scene Keyframe
                  <select className="studio-input" value={vidScene} onChange={(e) => setVidScene(e.target.value)}>
                    {scenes.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="studio-label">
                  Camera Motion
                  <select className="studio-input" value={vidCamera} onChange={(e) => setVidCamera(e.target.value)}>
                    {CAMERAS.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="studio-grid-2">
                <label className="studio-label">
                  Speaker
                  <input className="studio-input" value={vidSpeaker} onChange={(e) => setVidSpeaker(e.target.value)} />
                </label>
                <label className="studio-label">
                  Duration (sec)
                  <input
                    className="studio-input"
                    type="number"
                    min="1.5"
                    max="8"
                    step="0.5"
                    value={vidDuration}
                    onChange={(e) => setVidDuration(e.target.value)}
                  />
                </label>
              </div>

              <label className="studio-label">
                Caption Burn-In
                <input className="studio-input" value={vidCaption} onChange={(e) => setVidCaption(e.target.value)} />
              </label>

              <div className="studio-btn-row">
                <button type="button" className="studio-btn secondary" onClick={handleTrainVideo} disabled={!!busy}>
                  Verify LoRA Dataset
                </button>
                <button type="button" className="studio-btn primary" onClick={handleGenerateVideo} disabled={!!busy}>
                  Render 9:16 MP4
                </button>
              </div>

              {vidResult && (
                <div className="studio-result center">
                  <div className="result-sub">
                    {vidResult.filename} · {vidResult.resolution[0]}x{vidResult.resolution[1]} · {vidResult.size_kb} KB
                  </div>
                  <video
                    className="studio-video-preview"
                    src={`${API_BASE}${vidResult.url}`}
                    controls
                    autoPlay
                    loop
                    playsInline
                  />
                </div>
              )}
            </div>
          )}

          {/* === LIVE IMAGE AI (KAGGLE GPU) === */}
          {tab === 'live' && (
            <div className="studio-section">
              <div className="model-badge-row">
                <span className={`status-dot ${kaggleStatus?.connected ? 'ok' : ''}`} />
                <span>
                  {kaggleStatus?.connected
                    ? `Live · ${kaggleStatus.gpu}`
                    : 'Not connected to Kaggle GPU'}
                </span>
              </div>

              <label className="studio-label">
                Kaggle Cloudflare Tunnel URL
                <input
                  className="studio-input"
                  placeholder="https://xxxx-xxxx.trycloudflare.com"
                  value={kaggleUrl}
                  onChange={(e) => setKaggleUrl(e.target.value)}
                />
              </label>

              <button type="button" className="studio-btn secondary" onClick={handleConnectKaggle} disabled={!!busy || !kaggleUrl}>
                {kaggleStatus?.connected ? 'Reconnect GPU' : 'Connect Kaggle GPU'}
              </button>

              <div className="studio-grid-2">
                <label className="studio-label">
                  Character Preset
                  <select className="studio-input" value={liveChar} onChange={(e) => setLiveChar(e.target.value)}>
                    <option value="None">None (custom)</option>
                    {CHARACTERS.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="studio-label">
                  Seed (-1 random)
                  <input
                    className="studio-input"
                    type="number"
                    value={liveSeed}
                    onChange={(e) => setLiveSeed(e.target.value)}
                  />
                </label>
              </div>

              <label className="studio-label">
                Live Scene Prompt
                <input
                  className="studio-input"
                  value={livePrompt}
                  onChange={(e) => setLivePrompt(e.target.value)}
                  placeholder="Describe the 9:16 scene..."
                />
              </label>

              <button
                type="button"
                className="studio-btn primary"
                onClick={handleGenerateLiveImage}
                disabled={!!busy || !kaggleStatus?.connected}
              >
                Generate Live 9:16 Image
              </button>

              {liveResult && (
                <div className="studio-result center">
                  <div className="result-sub">
                    {liveResult.filename} · seed {liveResult.seed} · {liveResult.elapsed_sec}s
                  </div>
                  <img className="studio-video-preview" src={liveResult.url} alt="Live generated scene" style={{ objectFit: 'cover' }} />
                  <button
                    type="button"
                    className="studio-btn secondary full"
                    onClick={() => setTab('video')}
                  >
                    Animate This Scene as 9:16 MP4 →
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
