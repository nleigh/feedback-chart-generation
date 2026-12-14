/**
 * ToneMeter component visualizes real-time pitch tuner needle, cents detuning,
 * and target note match indicators.
 */
export default function ToneMeter({
  detectedNote = 'N/A',
  targetNote = 'E2',
  centsOffset = 0.0,
  frequency = 0.0,
  confidence = 0.0,
  isVoiced = false,
}) {
  // Clamp cents offset between -50 and +50
  const clampedCents = Math.max(-50, Math.min(50, centsOffset));
  // Map cents to percentage (0% = -50 cents, 50% = 0 cents, 100% = +50 cents)
  const needlePositionPercent = ((clampedCents + 50) / 100) * 100;

  // Gate pitch validity on both voiced state and minimum confidence threshold
  const hasValidPitch = isVoiced && confidence >= 0.2;

  // Determine status color
  const absCents = Math.abs(clampedCents);
  let statusColor = '#ef4444'; // Red (Miss/Out of tune)
  let statusText = 'OUT OF TUNE';

  if (!hasValidPitch) {
    statusColor = '#6b7280'; // Neutral gray
    statusText = 'NO INPUT';
  } else if (absCents <= 15) {
    statusColor = '#10b981'; // Green (Perfect)
    statusText = 'IN TUNE';
  } else if (absCents <= 30) {
    statusColor = '#f59e0b'; // Amber (Good)
    statusText = 'CLOSE';
  }

  return (
    <div
      className="tone-meter-card"
      style={{
        background: 'rgba(17, 24, 39, 0.75)',
        backdropFilter: 'blur(12px)',
        border: '1px solid rgba(255, 255, 255, 0.12)',
        borderRadius: '16px',
        padding: '20px',
        color: '#f9fafb',
        fontFamily: 'Inter, system-ui, sans-serif',
        width: '100%',
        maxWidth: '420px',
        boxShadow: '0 8px 32px rgba(0, 0, 0, 0.37)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
        <h3 style={{ margin: 0, fontSize: '1.1rem', fontWeight: 600, color: '#9ca3af' }}>
          LIVE PITCH TRACKER
        </h3>
        <span
          style={{
            padding: '4px 10px',
            borderRadius: '9999px',
            fontSize: '0.75rem',
            fontWeight: 700,
            letterSpacing: '0.05em',
            backgroundColor: `${statusColor}22`,
            color: statusColor,
            border: `1px solid ${statusColor}44`,
          }}
        >
          {statusText}
        </span>
      </div>

      {/* Primary Note Display */}
      <div style={{ textAlign: 'center', margin: '20px 0' }}>
        <div style={{ fontSize: '3rem', fontWeight: 800, color: statusColor, lineHeight: 1 }}>
          {hasValidPitch ? detectedNote : '—'}
        </div>
        <div style={{ fontSize: '0.875rem', color: '#9ca3af', marginTop: '6px' }}>
          Target: <strong style={{ color: '#60a5fa' }}>{targetNote}</strong> &bull; {hasValidPitch && frequency > 0 ? `${frequency.toFixed(1)} Hz` : '0 Hz'}
        </div>
      </div>

      {/* Tuner Gauge Bar */}
      <div style={{ position: 'relative', margin: '24px 0 12px 0' }}>
        <div
          style={{
            height: '10px',
            borderRadius: '5px',
            background: 'linear-gradient(to right, #ef4444 0%, #f59e0b 35%, #10b981 50%, #f59e0b 65%, #ef4444 100%)',
            opacity: 0.85,
          }}
        />
        {/* Center Target Indicator */}
        <div
          style={{
            position: 'absolute',
            top: '-4px',
            left: '50%',
            transform: 'translateX(-50%)',
            width: '3px',
            height: '18px',
            backgroundColor: '#ffffff',
            borderRadius: '2px',
            boxShadow: '0 0 8px #ffffff',
          }}
        />
        {/* Active Needle */}
        {hasValidPitch && (
          <div
            style={{
              position: 'absolute',
              top: '-6px',
              left: `${needlePositionPercent}%`,
              transform: 'translateX(-50%)',
              width: '6px',
              height: '22px',
              backgroundColor: statusColor,
              borderRadius: '3px',
              boxShadow: `0 0 12px ${statusColor}`,
              transition: 'left 0.05s ease-out',
            }}
          />
        )}
      </div>

      {/* Cents Legend */}
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: '#6b7280' }}>
        <span>-50c</span>
        <span style={{ color: statusColor, fontWeight: 600 }}>
          {hasValidPitch ? `${centsOffset >= 0 ? '+' : ''}${centsOffset.toFixed(1)} cents` : '0.0 cents'}
        </span>
        <span>+50c</span>
      </div>
    </div>
  );
}
