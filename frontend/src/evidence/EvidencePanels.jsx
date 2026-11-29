import { useMemo, useState } from 'react';
import { pct } from './api';
import { ConfusionMatrix, LearningCurve, confusedPairs, summarizeConfusion } from './Charts';
import Inspector from './Inspector';
import LineageTree from './LineageTree';
import './evidence.css';

/** Full family tree of a search with a candidate inspector beside it. */
export function LineageBay({ history = [], winnerId, manualBaseline, numClasses, onTrain, busy }) {
  const [selectedId, setSelectedId] = useState(null);
  const [epochs, setEpochs] = useState(40);
  const winner = useMemo(() => {
    if (!history.length) return null;
    return winnerId && history.some((c) => c.candidate_id === winnerId)
      ? winnerId
      : history.reduce((best, c) => (c.score > best.score ? c : best), history[0]).candidate_id;
  }, [history, winnerId]);
  const selected = history.find((c) => c.candidate_id === (selectedId || winner));

  return (
    <div className="nf-evidence nf-evidence-grid">
      <div className="nf-evidence-bay">
        <p className="nf-bay-label">lineage / every evaluated design, ranked on validation</p>
        <div className="lineage-wrap">
          {history.length ? (
            <LineageTree history={history} winnerId={winner} selectedId={selected?.candidate_id} onSelect={setSelectedId} />
          ) : (
            <div className="empty-lineage"><div>
              <strong>No lineage for this dataset yet.</strong>
              <p className="muted" style={{ marginBottom: 0 }}>Run a search and the family tree draws itself here, with the winner's ancestry traced in lime.</p>
            </div></div>
          )}
        </div>
        {history.length > 0 && (
          <div className="lineage-legend">
            <span><i style={{ width: 22, height: 2, background: 'var(--sodium)' }} />winner's ancestry</span>
            <span><i style={{ width: 22, borderTop: '1.5px dashed var(--line-strong)' }} />elite copied forward</span>
            <span><i style={{ width: 22, height: 10, background: 'linear-gradient(90deg, var(--heat-lo), var(--heat-hi))' }} />validation F1, low → high</span>
            <span>bars in a node = its layers (taller = more filters)</span>
            {manualBaseline && <span>manual CNN baseline {pct(manualBaseline.f1)} F1</span>}
          </div>
        )}
      </div>
      <Inspector candidate={selected} winnerId={winner} baseline={manualBaseline} numClasses={numClasses}
        epochs={epochs} setEpochs={setEpochs} busy={busy} onSelect={setSelectedId}
        onTrain={onTrain ? (id) => onTrain(id, Number(epochs)) : undefined} />
    </div>
  );
}

/** Learning curve of the active checkpoint plus its test-split confusion heatmap.
 *  ``part`` renders one half on its own so a page can lay them out separately. */
export function TrainingEvidenceBay({ active, liveCurve, liveBestEpoch, part = 'both', curveHeight }) {
  const curve = liveCurve || active?.learning_curve;
  const bestEpoch = liveCurve ? liveBestEpoch : active?.best_epoch;
  const test = active?.test_metrics || {};
  const valid = active?.validation_metrics || {};
  if (!curve?.length && !test.confusion_matrix) return null;
  const showCurve = part !== 'confusion';
  const showConfusion = part !== 'curve' && !liveCurve && test.confusion_matrix;
  if (!showCurve && !showConfusion) return null;
  const classNames = active?.class_names || [];

  const curveBay = (
    <div className="nf-evidence-bay nf-bay-fill">
      <p className="nf-bay-label">{liveCurve ? 'training now / live' : 'learning curve / active checkpoint'}</p>
      <h3>{liveCurve ? `Epoch ${curve[curve.length - 1].epoch}` : 'How the champion learned'}</h3>
      {!liveCurve && (
        <div className="stat-line">
          <div><b>{pct(test.accuracy)}</b><span>test accuracy</span></div>
          <div><b>{pct(test.f1)}</b><span>test macro F1</span></div>
          <div><b>{pct(valid.f1)}</b><span>validation F1</span></div>
          <div><b>{test.sample_count ?? '—'}</b><span>test samples</span></div>
        </div>
      )}
      {curve?.length ? <LearningCurve curve={curve} bestEpoch={bestEpoch} height={curveHeight} /> : <p className="muted small">This checkpoint predates learning-curve logging. Retrain it to record one.</p>}
      {active && !active.test_is_independent && !liveCurve && (
        <div className="notice" style={{ marginTop: 12 }}>Legacy checkpoint: its test split was also used to pick it. Retrain for an independent score.</div>
      )}
    </div>
  );

  const confusionBay = showConfusion && <ConfusionExplainer matrix={test.confusion_matrix} classNames={classNames} />;

  if (part === 'curve') return <div className="nf-evidence nf-evidence-fill">{curveBay}</div>;
  if (part === 'confusion') return <div className="nf-evidence">{confusionBay}</div>;
  return (
    <div className="nf-evidence nf-evidence-grid-even">
      {curveBay}
      {confusionBay}
    </div>
  );
}

const pctText = (share) => `${Math.round(share * 1000) / 10}%`;

/** A confusion matrix that explains itself: a summary sentence, a legend, and a side
 *  panel that turns whatever row or cell you point at into words. */
function ConfusionExplainer({ matrix, classNames }) {
  const [selectedRow, setSelectedRow] = useState(null);
  const [hoverCell, setHoverCell] = useState(null);
  const [pinnedCell, setPinnedCell] = useState(null);
  const summary = useMemo(() => summarizeConfusion(matrix, classNames), [matrix, classNames]);
  const pairs = useMemo(() => confusedPairs(matrix, classNames, 6), [matrix, classNames]);
  const dense = matrix.length > 12;
  const hardest = [...summary.classes].filter((c) => c.total).sort((a, b) => a.recall - b.recall || b.total - a.total).slice(0, 5);
  const top = pairs[0];
  const focusCell = hoverCell || pinnedCell;
  const focusRow = focusCell ? focusCell.i : selectedRow;
  const rowInfo = focusRow !== null && focusRow !== undefined ? summary.classes[focusRow] : null;

  const headline = (
    <p className="cx-headline">
      Right on <b>{summary.correct.toLocaleString()} of {summary.total.toLocaleString()}</b> test images ({pctText(summary.accuracy)}).{' '}
      {top
        ? <>The most common mix-up: <b>{top.actual}</b> taken for <b>{top.predicted}</b> ({top.count} of {top.total}).</>
        : 'It made no mistakes on the test split.'}
    </p>
  );

  return (
    <div className="nf-evidence-bay">
      <p className="nf-bay-label">confusion heatmap / test split</p>
      <h3>Where it goes wrong</h3>
      {headline}
      {!dense && (
        <>
          <p className="muted small" style={{ marginTop: 0 }}>Rows are the true class, columns what the model said. The diagonal is correct.</p>
          <ConfusionMatrix matrix={matrix} classNames={classNames} />
        </>
      )}
      {dense && (
        <div className="confusion-layout">
          <div>
            <div className="cx-legend">
              <span><i className="cx-swatch cx-correct" />correct</span>
              <span><i className="cx-swatch cx-miss" />a mistake</span>
              <span className="muted">each row is one true class; point at a row or square to read it</span>
            </div>
            <ConfusionMatrix matrix={matrix} classNames={classNames}
              activeRow={focusRow ?? null} activeCell={focusCell}
              onFocusRow={(row) => { setSelectedRow(row); setPinnedCell(null); }}
              onFocusCell={setHoverCell} />
          </div>

          <div className="cx-panel" aria-live="polite">
            {rowInfo ? (
              <>
                <p className="nf-bay-label" style={{ marginBottom: 6 }}>{focusCell && focusCell.i !== focusCell.j ? 'one square' : 'one class'}</p>
                {focusCell && focusCell.i !== focusCell.j ? (
                  <p className="cx-sentence">
                    <b>{matrix[focusCell.i][focusCell.j]}</b> of {rowInfo.total} <b>{rowInfo.label}</b> images were labelled <b>{summary.classes[focusCell.j].label}</b>.
                  </p>
                ) : (
                  <p className="cx-sentence"><b>{rowInfo.label}</b>: {rowInfo.correct} of {rowInfo.total} correct ({pctText(rowInfo.recall)}).</p>
                )}
                <div className="cx-bar"><span style={{ width: pctText(rowInfo.recall) }} /></div>
                {rowInfo.mistakes.length ? (
                  <>
                    <p className="muted small" style={{ margin: '14px 0 6px' }}>When it gets {rowInfo.label} wrong, it says:</p>
                    <ul className="cx-list">
                      {rowInfo.mistakes.map((m) => <li key={m.j}><span>{m.label}</span><span className="muted">{m.count} {m.count === 1 ? 'image' : 'images'}</span></li>)}
                    </ul>
                  </>
                ) : <p className="muted small">Never confused with another class.</p>}
                {selectedRow !== null && <button type="button" className="btn small" style={{ marginTop: 14 }} onClick={() => { setSelectedRow(null); setPinnedCell(null); }}>Back to the overview</button>}
              </>
            ) : (
              <>
                <p className="nf-bay-label" style={{ marginBottom: 8 }}>hardest classes</p>
                <ul className="cx-list cx-hardest">
                  {hardest.map((c) => (
                    <li key={c.i}>
                      <button type="button" onClick={() => setSelectedRow(c.i)}>
                        <span>{c.label}</span>
                        <span className="cx-bar"><span style={{ width: pctText(c.recall) }} /></span>
                        <span className="muted">{c.correct}/{c.total}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                <p className="nf-bay-label" style={{ margin: '18px 0 8px' }}>most confused pairs</p>
                <ul className="cx-list cx-pairs">
                  {pairs.map((pair) => (
                    <li key={`${pair.i}-${pair.j}`}>
                      <button type="button" onClick={() => { setSelectedRow(pair.i); setPinnedCell({ i: pair.i, j: pair.j }); }}>
                        <span><b>{pair.count} of {pair.total}</b> {pair.actual} images were called <b>{pair.predicted}</b></span>
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
