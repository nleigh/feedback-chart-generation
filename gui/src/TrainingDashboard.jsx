import { useState, useEffect, useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';

const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '');

export default function TrainingDashboard() {
  const [metrics, setMetrics] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    const poll = async () => {
      try {
        const token = window.localStorage.getItem('feedbackApiToken');
        const headers = token ? { Authorization: `Bearer ${token}` } : {};
        const response = await fetch(`${API_BASE}/metrics.json`, {
          headers,
          signal: controller.signal,
        });
        if (!response.ok) {
          throw new Error('Waiting for training metrics...');
        }
        const data = await response.json();
        setMetrics(Array.isArray(data) ? data : []);
        setError(null);
      } catch (err) {
        if (err.name !== 'AbortError') {
          setError(err.message);
        }
      }
    };
    poll();
    const interval = setInterval(poll, 2000);

    return () => {
      controller.abort();
      clearInterval(interval);
    };
  }, []);

  // Calculate ETA and Progress
  const progressData = useMemo(() => {
    if (metrics.length < 2) return null;
    const latest = metrics[metrics.length - 1];
    const first = metrics[0];

    if (!latest.total_steps) return null;

    const stepsCompleted = latest.step;
    const stepsRemaining = latest.total_steps - stepsCompleted;

    // Calculate iterations per second using the span of the data
    const timeElapsedSec = latest.timestamp - first.timestamp;
    const stepsElapsed = latest.step - first.step;

    if (stepsElapsed <= 0 || timeElapsedSec <= 0) return null;

    const stepsPerSec = stepsElapsed / timeElapsedSec;
    const etaSeconds = stepsRemaining / stepsPerSec;

    const percentage = ((stepsCompleted / latest.total_steps) * 100).toFixed(1);

    // Format ETA
    const mins = Math.floor(etaSeconds / 60);
    const secs = Math.floor(etaSeconds % 60);

    return {
      percentage,
      eta: `${mins}m ${secs}s`,
      speed: stepsPerSec.toFixed(1),
      currentEpoch: latest.epoch + 1,
      totalEpochs: latest.total_epochs || '?'
    };
  }, [metrics]);

  return (
    <div className="glass-panel" style={{ marginTop: '20px', padding: '30px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '20px' }}>
        <div>
          <h2 style={{ color: 'var(--accent-primary)', marginBottom: '10px' }}>
            Live Training Visualization
          </h2>
          <p style={{ color: 'var(--text-secondary)' }}>
            Real-time F1 Score and Binary Cross-Entropy metrics streamed from PyTorch Lightning.
          </p>
        </div>

        {progressData && (
          <div style={{ backgroundColor: 'rgba(15, 23, 42, 0.6)', padding: '15px 20px', borderRadius: '10px', border: '1px solid #334155', display: 'flex', gap: '30px' }}>
            <div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>PROGRESS</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 'bold', color: '#10b981' }}>{progressData.percentage}%</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Epoch {progressData.currentEpoch}/{progressData.totalEpochs}</div>
            </div>
            <div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>EST. TIME REMAINING</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 'bold', color: '#eab308' }}>{progressData.eta}</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>{progressData.speed} it/s</div>
            </div>
          </div>
        )}
      </div>

      <div style={{ display: 'flex', gap: '20px', marginBottom: '30px' }}>
        <div style={{ flex: 1, backgroundColor: 'rgba(15, 23, 42, 0.4)', padding: '15px', borderRadius: '8px', border: '1px solid #1e293b' }}>
          <h4 style={{ color: '#8b5cf6', marginBottom: '5px' }}>What is the F1 Score?</h4>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', margin: 0, lineHeight: 1.4 }}>
            F1 Score (0 to 1) measures accurate note predictions. It balances <strong>Precision</strong> (not hallucinating notes) and <strong>Recall</strong> (not missing real notes). In sparse music transcription, an untrained model will score 0.0 because it predicts silence. Higher is better.
          </p>
        </div>
        <div style={{ flex: 1, backgroundColor: 'rgba(15, 23, 42, 0.4)', padding: '15px', borderRadius: '8px', border: '1px solid #1e293b' }}>
          <h4 style={{ color: '#ef4444', marginBottom: '5px' }}>What is BCE Loss?</h4>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', margin: 0, lineHeight: 1.4 }}>
            Binary Cross-Entropy Loss measures the error between the model's logits and the ground-truth XML chart. A plummeting Train Loss indicates the neural network is successfully learning the structure of the audio dataset. Lower is better.
          </p>
        </div>
      </div>

      {error && metrics.length === 0 ? (
        <div style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: '50px' }}>
          <div className="step-icon">⏳</div>
          <p>{error}</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '40px' }}>
          {/* F1 Score Chart */}
          <div style={{ height: '300px', width: '100%' }}>
            <h3 style={{ textAlign: 'center', marginBottom: '15px' }}>F1 Score (Frets & Strings)</h3>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metrics} margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                <XAxis dataKey="step" stroke="var(--text-secondary)" tick={{ fill: 'var(--text-secondary)' }} />
                <YAxis domain={[0, 1]} stroke="var(--text-secondary)" tick={{ fill: 'var(--text-secondary)' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.9)', border: '1px solid #334155', borderRadius: '8px' }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="val_f1_frets"
                  name="Val F1 (Frets)"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
                <Line
                  type="monotone"
                  dataKey="val_f1_strings"
                  name="Val F1 (Strings)"
                  stroke="#8b5cf6"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Loss Chart */}
          <div style={{ height: '300px', width: '100%' }}>
            <h3 style={{ textAlign: 'center', marginBottom: '15px' }}>Binary Cross-Entropy Loss</h3>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metrics} margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                <XAxis dataKey="step" stroke="var(--text-secondary)" tick={{ fill: 'var(--text-secondary)' }} />
                <YAxis stroke="var(--text-secondary)" tick={{ fill: 'var(--text-secondary)' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.9)', border: '1px solid #334155', borderRadius: '8px' }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="train_loss"
                  name="Train Loss"
                  stroke="#ef4444"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
                <Line
                  type="monotone"
                  dataKey="val_loss"
                  name="Val Loss"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
