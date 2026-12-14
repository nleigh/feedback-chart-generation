import { useEffect, useRef, useState } from 'react';

const STRING_COLORS = [
  '#e74c3c', // String 0 (Low E) - Red
  '#f1c40f', // String 1 (A)     - Yellow
  '#3498db', // String 2 (D)     - Blue
  '#e67e22', // String 3 (G)     - Orange
  '#2ecc71', // String 4 (B)     - Green
  '#9b59b6', // String 5 (High E) - Purple
];

const STRING_NAMES = ['E', 'A', 'D', 'G', 'B', 'e'];

/**
 * TabCanvas Component
 * Renders a 60 FPS scrolling 2D/3D guitar tablature note highway using HTML5 Canvas & requestAnimationFrame.
 *
 * @param {Object} props
 * @param {Array<{time: number, string: number, fret: number, sus?: number}>} props.notes - List of note events
 * @param {Array<{time: number, name: string}>} [props.sections=[]] - Arrangement section markers
 * @param {number} props.currentTime - Current audio playback timestamp in seconds
 * @param {boolean} props.isPlaying - Playback state flag
 * @param {number} [props.speed=250] - Scroll speed in pixels per second
 * @param {number} [props.timeWindow=4] - Visible time window ahead in seconds
 * @param {number} [props.bpm=120] - Beats per minute for grid rendering
 */
export default function TabCanvas({
  notes = [],
  sections = [],
  currentTime = 0,
  isPlaying = false,
  speed = 250,
  timeWindow = 4,
  bpm = 120,
}) {
  const canvasRef = useRef(null);
  const animFrameRef = useRef(null);
  const [fps, setFps] = useState(60);

  const frameCountRef = useRef(0);
  const lastFpsCalcRef = useRef(null);
  const currentTimeRef = useRef(currentTime);
  const isPlayingRef = useRef(isPlaying);

  useEffect(() => {
    currentTimeRef.current = currentTime;
  }, [currentTime]);

  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    lastFpsCalcRef.current ??= performance.now();

    const renderFrame = (timestamp) => {
      // Update FPS calculation every second
      frameCountRef.current++;
      if (timestamp - lastFpsCalcRef.current >= 1000) {
        setFps(frameCountRef.current);
        frameCountRef.current = 0;
        lastFpsCalcRef.current = timestamp;
      }

      // Handle HiDPI / Retina device pixel ratio scaling
      const dpr = window.devicePixelRatio || 1;
      const displayWidth = canvas.clientWidth || 800;
      const displayHeight = canvas.clientHeight || 400;

      const targetWidth = Math.floor(displayWidth * dpr);
      const targetHeight = Math.floor(displayHeight * dpr);

      if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
        canvas.width = targetWidth;
        canvas.height = targetHeight;
      }

      // Set scale transform cleanly every frame
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const width = displayWidth;
      const height = displayHeight;
      const curTime = currentTimeRef.current;
      const hitLineX = 120;
      const stringPadding = 60;
      const laneHeight = (height - stringPadding * 2) / 5;

      // 1. Clear background
      ctx.fillStyle = '#12131C';
      ctx.fillRect(0, 0, width, height);

      // 2. Draw beat grid lines
      const beatInterval = 60 / Math.max(30, bpm);
      const startBeatTime = Math.floor((curTime - 0.5) / beatInterval) * beatInterval;
      const endBeatTime = curTime + timeWindow;

      ctx.strokeStyle = '#ffffff1a';
      ctx.lineWidth = 1;
      for (let beatTime = startBeatTime; beatTime <= endBeatTime; beatTime += beatInterval) {
        const beatX = hitLineX + (beatTime - curTime) * speed;
        if (beatX >= hitLineX) {
          ctx.beginPath();
          ctx.moveTo(beatX, stringPadding - 10);
          ctx.lineTo(beatX, height - stringPadding + 10);
          ctx.stroke();
        }
      }

      // 3. Draw section markers (e.g. "Verse", "Chorus", "Solo")
      sections.forEach((sec) => {
        const secX = hitLineX + (sec.time - curTime) * speed;
        if (secX >= hitLineX - 50 && secX <= width + 50) {
          ctx.fillStyle = '#f39c1233';
          ctx.fillRect(secX, 10, 100, 24);

          ctx.strokeStyle = '#f39c12';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(secX, 10);
          ctx.lineTo(secX, height - 10);
          ctx.stroke();

          ctx.fillStyle = '#f39c12';
          ctx.font = 'bold 12px sans-serif';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(sec.name, secX + 6, 22);
        }
      });

      // 4. Draw string lanes and labels
      for (let i = 0; i < 6; i++) {
        const y = stringPadding + i * laneHeight;
        const color = STRING_COLORS[i];

        // String background line
        ctx.strokeStyle = color + '66';
        ctx.lineWidth = 2 + (5 - i) * 0.5;
        ctx.beginPath();
        ctx.moveTo(hitLineX, y);
        ctx.lineTo(width, y);
        ctx.stroke();

        // String name label
        ctx.fillStyle = color;
        ctx.font = 'bold 16px sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(STRING_NAMES[i], hitLineX - 25, y);
      }

      // 5. Draw playhead / hit line
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(hitLineX, 20);
      ctx.lineTo(hitLineX, height - 20);
      ctx.stroke();

      // Hit line glow
      ctx.strokeStyle = '#3498dbaa';
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.moveTo(hitLineX, 20);
      ctx.lineTo(hitLineX, height - 20);
      ctx.stroke();

      // 6. Render scrolling notes & sustain tails
      const visibleNotes = notes.filter((n) => {
        const noteTime = n.time;
        const noteDuration = n.sus || 0;
        return (
          noteTime + noteDuration >= curTime - 0.5 &&
          noteTime <= curTime + timeWindow
        );
      });

      visibleNotes.forEach((note) => {
        const stringIdx = Math.max(0, Math.min(5, note.string ?? 0));
        const color = STRING_COLORS[stringIdx];
        const y = stringPadding + stringIdx * laneHeight;
        const x = hitLineX + (note.time - curTime) * speed;

        // Draw sustain tail
        if (note.sus && note.sus > 0) {
          const tailWidth = note.sus * speed;
          ctx.fillStyle = color + '44';
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;

          ctx.fillRect(x, y - 8, tailWidth, 16);
          ctx.strokeRect(x, y - 8, tailWidth, 16);
        }

        // Draw note head circle
        const radius = 18;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();

        // Draw fret number
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 14px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(note.fret ?? 0), x, y);
      });

      // Request next frame
      animFrameRef.current = requestAnimationFrame(renderFrame);
    };

    animFrameRef.current = requestAnimationFrame(renderFrame);

    return () => {
      if (animFrameRef.current) {
        cancelAnimationFrame(animFrameRef.current);
      }
    };
  }, [notes, sections, speed, timeWindow, bpm]);

  return (
    <div
      style={{
        position: 'relative',
        width: '100%',
        height: '400px',
        backgroundColor: '#12131C',
        borderRadius: '8px',
        overflow: 'hidden',
      }}
      data-testid="tab-canvas-container"
    >
      <canvas
        ref={canvasRef}
        style={{
          width: '100%',
          height: '100%',
          display: 'block',
        }}
        data-testid="tab-canvas"
      />
      <div
        style={{
          position: 'absolute',
          top: '10px',
          right: '15px',
          color: '#00ffcc',
          fontFamily: 'monospace',
          fontSize: '12px',
          background: 'rgba(0,0,0,0.5)',
          padding: '4px 8px',
          borderRadius: '4px',
        }}
        data-testid="fps-counter"
      >
        {fps} FPS
      </div>
    </div>
  );
}
