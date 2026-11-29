import { useRef, useState } from 'react';
import { pct } from './api';

/** Train accuracy vs validation F1 per epoch (same unit, one axis). Marks the selected epoch. */
export function LearningCurve({ curve, bestEpoch, height = 220 }) {
  const ref = useRef(null);
  const [hover, setHover] = useState(null);
  if (!curve?.length) return null;
  const width = 560;
  const m = { l: 58, r: 64, t: 10, b: 46 };
  const w = width - m.l - m.r;
  const h = height - m.t - m.b;
  const n = curve.length;
  const x = (i) => m.l + (n === 1 ? w / 2 : (i / (n - 1)) * w);
  const y = (v) => m.t + h - (Math.max(0, Math.min(100, v)) / 100) * h;
  const series = [
    { key: 'valid_f1', label: 'Validation F1', color: 'var(--series-a)' },
    { key: 'train_accuracy', label: 'Train accuracy', color: 'var(--series-b)' },
  ];
  const path = (key) => curve.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p[key]).toFixed(1)}`).join('');
  const bestIndex = curve.findIndex((p) => p.epoch === bestEpoch);

  const onMove = (event) => {
    const box = ref.current.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * width;
    const i = Math.round(((px - m.l) / w) * (n - 1));
    if (i >= 0 && i < n) setHover({ i, left: (x(i) / width) * box.width });
    else setHover(null);
  };

  return (
    <div>
      <div className="legend" aria-hidden="true">
        {series.map((s) => <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>)}
        {bestEpoch ? <span><i style={{ background: 'var(--sodium)', width: 3, height: 12 }} />Kept checkpoint (epoch {bestEpoch})</span> : null}
      </div>
      <div style={{ position: 'relative' }} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        <svg ref={ref} viewBox={`0 0 ${width} ${height}`} width="100%" role="img"
          aria-label={`Learning curve over ${n} epochs. Checkpoint kept at epoch ${bestEpoch}.`}>
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={m.l} x2={m.l + w} y1={y(v)} y2={y(v)} stroke="var(--line)" />
              <text x={m.l - 6} y={y(v) + 4} textAnchor="end" fontSize="11" fill="var(--ink-3)">{v}%</text>
            </g>
          ))}
          {curve.map((p, i) => (n <= 20 || i % Math.ceil(n / 10) === 0 || i === n - 1) && (
            <text key={p.epoch} x={x(i)} y={m.t + h + 16} fontSize="10.5" fill="var(--ink-3)" textAnchor="middle">{p.epoch}</text>
          ))}
          <text x={m.l + w / 2} y={height - 6} fontSize="11.5" fill="var(--ink-2)" textAnchor="middle">Epoch: one full pass over the training images →</text>
          <text transform={`translate(14 ${m.t + h / 2}) rotate(-90)`} fontSize="11.5" fill="var(--ink-2)" textAnchor="middle">Score (higher is better) →</text>
          {bestIndex >= 0 && <line x1={x(bestIndex)} x2={x(bestIndex)} y1={m.t} y2={m.t + h} stroke="var(--sodium)" strokeWidth="2" />}
          {series.map((s) => (
            <g key={s.key}>
              <path d={path(s.key)} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />
              <text x={x(n - 1) + 6} y={y(curve[n - 1][s.key]) + 4} fontSize="11.5" fill="var(--ink-2)">{s.key === 'valid_f1' ? 'val F1' : 'train'}</text>
            </g>
          ))}
          {hover && (
            <g>
              <line x1={x(hover.i)} x2={x(hover.i)} y1={m.t} y2={m.t + h} stroke="var(--ink-3)" strokeDasharray="3 3" />
              {series.map((s) => (
                <circle key={s.key} cx={x(hover.i)} cy={y(curve[hover.i][s.key])} r={4.5} fill={s.color} stroke="var(--panel)" strokeWidth="2" />
              ))}
            </g>
          )}
        </svg>
        {hover && (
          <div className="chart-tip" style={{ left: Math.min(hover.left + 12, 380), top: 8 }}>
            <strong>Epoch {curve[hover.i].epoch}</strong><br />
            Validation F1 {pct(curve[hover.i].valid_f1)}<br />
            Train accuracy {pct(curve[hover.i].train_accuracy)}
          </div>
        )}
      </div>
      <details className="table-view">
        <summary>Show as table</summary>
        <table className="mini-table">
          <thead><tr><th>Epoch</th><th>Train loss</th><th>Train acc</th><th>Valid acc</th><th>Valid F1</th></tr></thead>
          <tbody>
            {curve.map((p) => (
              <tr key={p.epoch} style={p.epoch === bestEpoch ? { fontWeight: 700 } : undefined}>
                <td>{p.epoch}</td><td>{p.train_loss?.toFixed(3)}</td><td>{pct(p.train_accuracy)}</td><td>{pct(p.valid_accuracy)}</td><td>{pct(p.valid_f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

const COMPACT_ABOVE = 12;

/** "american_pit_bull_terrier" -> "American pit bull terrier" */
export const prettyClass = (name) => {
  const text = String(name ?? '').replace(/_/g, ' ').trim();
  return text ? text[0].toUpperCase() + text.slice(1) : text;
};

/** Plain-language facts behind a confusion matrix: totals, per-class accuracy, worst pairs. */
export function summarizeConfusion(matrix, classNames) {
  const name = (i) => prettyClass(classNames[i] || `Class ${i}`);
  const classes = matrix.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0);
    const mistakes = row.map((count, j) => ({ j, label: name(j), count })).filter((m) => m.j !== i && m.count > 0).sort((a, b) => b.count - a.count);
    return { i, label: name(i), total, correct: row[i] || 0, recall: total ? (row[i] || 0) / total : 0, mistakes };
  });
  const total = classes.reduce((a, c) => a + c.total, 0);
  const correct = classes.reduce((a, c) => a + c.correct, 0);
  return { classes, total, correct, accuracy: total ? correct / total : 0 };
}

/** The off-diagonal cells that matter most: where whole chunks of a class go astray. */
export function confusedPairs(matrix, classNames, limit = 8) {
  const pairs = [];
  matrix.forEach((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    row.forEach((count, j) => {
      if (i !== j && count > 0) pairs.push({ i, j, actual: prettyClass(classNames[i] || `Class ${i}`), predicted: prettyClass(classNames[j] || `Class ${j}`), count, total, share: count / total });
    });
  });
  return pairs.sort((a, b) => b.count - a.count || b.share - a.share).slice(0, limit);
}

const heat = (share) => `color-mix(in srgb, var(--heat-hi) ${Math.round(share * 85)}%, var(--heat-lo))`;

/** Rows = actual class, columns = predicted. Shading is row-normalised (per-class recall).
 *  Up to 12 classes it is a numbered table; beyond that a dense grid that reports what is
 *  hovered or selected through ``onFocusRow`` / ``onFocusCell`` so a panel can explain it. */
export function ConfusionMatrix({ matrix, classNames, activeRow = null, activeCell = null, onFocusRow, onFocusCell }) {
  if (!matrix?.length) return null;
  const short = (name) => (name.length > 16 ? `${name.slice(0, 15)}…` : name);
  if (matrix.length > COMPACT_ABOVE) {
    const n = matrix.length;
    return (
      <div className="confusion-axes" style={{ '--n': n }}>
      <p className="cd-x-title">Predicted class: what the model said →</p>
      <p className="cd-y-title">True class: what the image really is</p>
      <div className="confusion-dense" onMouseLeave={() => onFocusCell?.(null)}>
        <div className="cd-row cd-head" aria-hidden="true">
          <span />
          {classNames.map((name, j) => (
            <span key={j} className={`cd-col ${activeCell?.j === j ? 'is-active' : ''}`} title={prettyClass(name)}>{short(prettyClass(name))}</span>
          ))}
        </div>
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          const label = prettyClass(classNames[i] || `Class ${i}`);
          return (
            <div className={`cd-row ${activeRow === i ? 'is-active' : ''}`} key={i}>
              <button type="button" className="cd-label" title={label} aria-pressed={activeRow === i}
                onClick={() => onFocusRow?.(activeRow === i ? null : i)}>{short(label)}</button>
              {row.map((count, j) => {
                const share = count / total;
                const isActive = activeCell && activeCell.i === i && activeCell.j === j;
                return (
                  <span key={j}
                    className={`cd-cell ${i === j ? 'is-diag' : ''} ${i !== j && count ? 'is-miss' : ''} ${isActive ? 'is-focus' : ''}`}
                    title={`${label} photos predicted as ${prettyClass(classNames[j])}: ${count} of ${total}`}
                    onMouseEnter={() => onFocusCell?.({ i, j })}
                    onClick={() => onFocusRow?.(i)}
                    style={{ background: heat(share) }} />
                );
              })}
            </div>
          );
        })}
      </div>
      </div>
    );
  }
  return (
    <div style={{ overflowX: 'auto' }}>
      <table className="confusion">
        <caption className="sr-only">Confusion matrix on the test split. Rows are the true class, columns the predicted class.</caption>
        <thead>
          <tr>
            <th scope="col"><span className="sr-only">True class</span></th>
            {classNames.map((c, j) => <th key={j} scope="col" title={c}>{short(c)}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={i}>
                <th scope="row" className="rowh" title={classNames[i]}>{short(classNames[i] || `Class ${i}`)}</th>
                {row.map((count, j) => {
                  const share = count / total;
                  return (
                    <td key={j}
                      title={`${classNames[i]} predicted as ${classNames[j]}: ${count} of ${total} (${Math.round(share * 100)}%)`}
                      style={{
                        background: heat(share),
                        color: share > 0.5 ? 'var(--panel)' : 'var(--ink)',
                        outline: i === j ? '1.5px solid var(--line-strong)' : undefined,
                      }}>
                      {count}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
