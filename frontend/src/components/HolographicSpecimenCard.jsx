import React, { useState, useRef } from 'react';
import { Award, Copy, Check, ShieldCheck, ChevronDown } from 'lucide-react';
import soundEngine from '../utils/soundEngine';

const TIER_STYLE = {
  S: 'bg-emerald-500/20 text-emerald-300 border-emerald-400/50 shadow-[0_0_10px_rgba(16,185,129,0.3)]',
  A: 'bg-cyan-500/15 text-cyan-300 border-cyan-400/45',
  B: 'bg-blue-500/15 text-blue-300 border-blue-400/40',
  C: 'bg-amber-500/15 text-amber-300 border-amber-400/40',
  D: 'bg-zinc-500/15 text-zinc-300 border-zinc-400/35',
};

const ordinal = (n) => `${n}${['th', 'st', 'nd', 'rd'][(n % 100 > 10 && n % 100 < 14) ? 0 : n % 10] || 'th'}`;
const formatParams = (n) => (!Number.isFinite(n) ? '—' : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1e3)}k`);
const prettyDataset = (name) => String(name || '').replace(/[_-]+/g, ' ').replace(/\bdataset\b/i, '').trim();

/** A trading-card view of one NEUROFORGE model, built from /api/neuroforge-models. */
export default function HolographicSpecimenCard({ card, tierRule = '', onUseDataset = null }) {
  const config = card?.config || {};
  const modelName = card?.name || 'NEUROFORGE';
  const accuracy = Number.isFinite(card?.accuracy) ? card.accuracy.toFixed(1) : '—';
  const f1 = Number.isFinite(card?.f1) ? card.f1.toFixed(1) : '—';
  const latency = Number.isFinite(card?.latency_ms) ? card.latency_ms.toFixed(2) : '—';
  const paramCount = formatParams(card?.parameters);
  const datasetName = `${prettyDataset(card?.dataset)} (${card?.num_classes ?? '—'} classes)`;
  const ranked = Boolean(card?.tier);
  const dsLabel = prettyDataset(card?.dataset);
  const tiedForFirst = ranked && card.rank === 1 && card.leader && card.tied_with?.includes(card.leader.label);
  const rankBadge = ranked ? `RANK ${card.tier} // #${card.rank}${tiedForFirst ? '=' : ''} OF ${card.field_size}` : 'UNRANKED';
  const rankNote = !ranked
    ? 'No baselines trained on this dataset yet, so there is nothing to rank against.'
    : tiedForFirst
      ? `Tied for 1st of ${card.field_size} with ${card.leader.label}: the ${card.gap_to_leader.toFixed(1)}-pt gap is inside the ±${card.noise_margin.toFixed(1)}-pt noise of ${card.test_samples} test samples.`
      : card.rank === 1
        ? `Best of ${card.field_size} models on ${dsLabel}${card.tied_with?.length ? `, though not by more than the noise over ${card.tied_with.join(', ')}` : ''}.`
        : `${ordinal(card.rank)} of ${card.field_size} on ${dsLabel} · ${card.gap_to_leader.toFixed(1)} pts behind ${card.leader?.label}.`;
  const efficiencyNote = !ranked ? null : card.efficient
    ? 'Efficient: no model here is both smaller and more accurate.'
    : `Matched or beaten by a smaller model: ${card.dominated_by.join(', ')}.`;
  const unit = card?.modality === 'audio' ? 'clips' : 'images';
  const splits = card?.dataset_splits;
  const [mounting, setMounting] = useState(false);
  const origin = card?.pretrained
    ? `${config.backbone || 'pretrained'} backbone · picked by search${card?.generation ? ` · gen ${card.generation}` : ''}`
    : `evolved from scratch${card?.generation ? ` · gen ${card.generation}` : ''}${card?.candidate_id ? ` · ${card.candidate_id.split('-').slice(-2).join('-')}` : ''}`;
  const provenance = card?.origin;
  const ownModel = provenance?.designed_by_neuroforge;
  const sameNet = provenance?.same_network_baseline;
  const sameNetNote = !sameNet ? null
    : sameNet.verdict === 'better'
      ? `NEUROFORGE's recipe: +${sameNet.delta.toFixed(1)} pts over the same ${sameNet.label} retrained the standard way (${sameNet.accuracy.toFixed(1)}%).`
      : sameNet.verdict === 'tied'
        ? `No real gain over the same ${sameNet.label} retrained the standard way (${sameNet.accuracy.toFixed(1)}%): the gap is inside the noise.`
        : `${Math.abs(sameNet.delta).toFixed(1)} pts below the same ${sameNet.label} retrained the standard way (${sameNet.accuracy.toFixed(1)}%).`;
  const [insideOpen, setInsideOpen] = useState(false);
  const [snippetCopied, setSnippetCopied] = useState(false);
  const cardRef = useRef(null);
  const [rotateX, setRotateX] = useState(0);
  const [rotateY, setRotateY] = useState(0);
  const [glarePos, setGlarePos] = useState({ x: 50, y: 50 });
  const [copied, setCopied] = useState(false);

  const handlePointerMove = (e) => {
    if (!cardRef.current) return;
    const rect = cardRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const centerX = rect.width / 2;
    const centerY = rect.height / 2;

    const rX = ((y - centerY) / centerY) * -14;
    const rY = ((x - centerX) / centerX) * 14;

    setRotateX(rX);
    setRotateY(rY);
    setGlarePos({
      x: (x / rect.width) * 100,
      y: (y / rect.height) * 100,
    });
  };

  const handlePointerLeave = () => {
    setRotateX(0);
    setRotateY(0);
    setGlarePos({ x: 50, y: 50 });
  };

  const shareText = `${modelName}: ${ownModel ? 'designed and trained from scratch by NEUROFORGE' : provenance ? `${provenance.headline}, fine-tuned by NEUROFORGE` : 'NEUROFORGE model'}, trained on ${datasetName} (${card?.dataset_path || ''})\n• ${rankBadge}${ranked ? ` (${rankNote})` : ''}${efficiencyNote ? `\n• ${efficiencyNote}` : ''}\n• Test accuracy: ${accuracy}% · macro F1: ${f1}% (sealed test split, n=${card?.test_samples ?? '—'})\n• Latency: ${latency} ms per sample · ${paramCount} parameters\n• ${origin}\n#NEUROFORGE`;

  const handleCopyShare = () => {
    soundEngine.tick(1600, 0.015);
    navigator.clipboard.writeText(shareText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2200);
  };

  return (
    <div className="flex flex-col items-center justify-center p-4">
      {/* 3D Tilted Card Container */}
      <div
        className="perspective-[1000px] w-full max-w-[340px] select-none"
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
      >
        <div
          ref={cardRef}
          style={{
            transform: `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg)`,
            transition: 'transform 0.15s ease-out',
          }}
          className="relative w-full rounded-3xl p-6 overflow-hidden border border-emerald-400/30 bg-gradient-to-br from-[#0a121e] via-[#060a12] to-[#04060a] shadow-[0_25px_50px_rgba(0,0,0,0.9),0_0_40px_rgba(16,185,129,0.18)]"
        >
          {/* Holographic Rainbow Sheen Foil Layer */}
          <div
            className="absolute inset-0 pointer-events-none transition-opacity duration-300 mix-blend-color-dodge opacity-45"
            style={{
              background: `radial-gradient(circle at ${glarePos.x}% ${glarePos.y}%, rgba(0, 240, 255, 0.6) 0%, rgba(167, 139, 250, 0.45) 30%, rgba(217, 249, 157, 0.35) 60%, transparent 80%)`,
            }}
          />

          {/* Prismatic Diagonal Stripe Overlay */}
          <div className="absolute inset-0 pointer-events-none opacity-20 bg-[repeating-linear-gradient(45deg,transparent,transparent_10px,rgba(255,255,255,0.08)_10px,rgba(255,255,255,0.08)_20px)]" />

          {/* Top Brand & Rarity Tag */}
          <div className="relative z-10 flex items-center justify-between border-b border-white/[0.08] pb-3 mb-4">
            <div className="flex items-center gap-1.5 font-mono text-[10px] text-emerald-400 tracking-widest uppercase font-bold">
              <ShieldCheck size={13} className="text-emerald-400" />
              <span className="truncate">NEUROFORGE // {card?.modality === 'audio' ? 'AUDIO' : 'IMAGE'}</span>
            </div>
            <span className={`font-mono text-[10px] border px-2 py-0.5 rounded-full font-bold whitespace-nowrap ${ranked ? TIER_STYLE[card.tier] : TIER_STYLE.D}`} title={tierRule}>
              {rankBadge}
            </span>
          </div>

          {/* Specimen Title & Crest */}
          <div className="relative z-10 mb-5">
            <div className="w-12 h-12 rounded-2xl bg-gradient-to-tr from-emerald-500/20 via-cyan-500/20 to-purple-500/20 border border-emerald-400/40 flex items-center justify-center text-emerald-300 mb-3 shadow-[0_0_20px_rgba(16,185,129,0.3)]">
              <Award size={24} />
            </div>
            <h4 className="font-sans text-lg font-black text-white tracking-tight leading-tight flex items-center gap-2 flex-wrap">
              {modelName}
              {card?.serving && <span className="font-mono text-[9px] font-bold tracking-wider px-1.5 py-0.5 rounded bg-lime-300 text-black">SERVING NOW</span>}
            </h4>
            <div className="font-mono text-[10px] text-zinc-400 mt-1 uppercase">{origin}</div>
            {provenance && (
              <div
                className={`mt-2 inline-flex items-center gap-1.5 px-2 py-1 rounded-lg font-mono text-[10px] font-bold border ${ownModel ? 'bg-emerald-400/15 text-emerald-200 border-emerald-400/50' : 'bg-zinc-400/10 text-zinc-200 border-zinc-400/35'}`}
              >
                {ownModel ? '100% NEUROFORGE · designed + trained from scratch' : `${provenance.headline} · fine-tuned by NEUROFORGE`}
              </div>
            )}
            <p className="font-mono text-[10.5px] leading-snug text-zinc-300 mt-2">{rankNote}</p>
            {efficiencyNote && (
              <p className={`font-mono text-[10.5px] leading-snug mt-1 ${card.efficient ? 'text-emerald-300' : 'text-zinc-500'}`}>
                {card.efficient ? '◆ ' : ''}{efficiencyNote}
              </p>
            )}
          </div>

          {card?.recommendation && (
            <div className="relative z-10 mb-4 p-3 rounded-2xl border border-amber-400/40 bg-amber-500/[0.08]">
              <div className="font-mono text-[9px] tracking-wider uppercase text-amber-300">Best model for this dataset right now</div>
              <div className="font-sans text-sm font-bold text-white mt-1">
                {card.recommendation.label} · {card.recommendation.accuracy.toFixed(1)}% test accuracy
              </div>
              <p className="font-mono text-[10px] leading-snug text-zinc-300 mt-1">
                {card.recommendation.pretrained ? 'Pretrained on ImageNet, fine-tuned here' : 'Trained from scratch here'} · {formatParams(card.recommendation.parameters)} parameters.
                {' '}Same split and protocol, so use it until a NEUROFORGE search beats it.
              </p>
              <a
                href={`/api/download/model-bundle?bundle_id=${encodeURIComponent(card.recommendation.bundle_id)}`}
                download
                className="inline-block mt-2 px-2.5 py-1 rounded-lg font-mono text-[10px] font-semibold bg-amber-400/20 text-amber-100 border border-amber-400/50 hover:bg-amber-400/30"
              >
                Download {card.recommendation.label}
              </a>
            </div>
          )}

          <div className="relative z-10 mb-5 p-3 rounded-2xl border border-cyan-400/20 bg-cyan-500/[0.06]">
            <div className="font-mono text-[9px] tracking-wider uppercase text-cyan-300/80">Trained on</div>
            <div className="font-sans text-base font-bold text-white capitalize mt-0.5">{dsLabel}</div>
            <div className="font-mono text-[10px] text-zinc-300 mt-1 break-all" title={card?.dataset_root}>{card?.dataset_path}</div>
            <div className="font-mono text-[10px] text-zinc-400 mt-1">
              {card?.dataset_samples?.toLocaleString() ?? '—'} {unit} · {card?.num_classes ?? '—'} classes
              {splits ? ` · split ${splits.train}/${splits.valid}/${splits.test}` : ''}
            </div>
            <div className="flex flex-wrap gap-2 mt-2.5">
              {onUseDataset && (
                <button
                  type="button"
                  disabled={!card?.dataset_available || mounting}
                  title={card?.dataset_available ? 'Mount this dataset in the workspace' : 'This folder is no longer on disk'}
                  onClick={async () => { setMounting(true); try { await onUseDataset(card); } finally { setMounting(false); } }}
                  className="px-2.5 py-1 rounded-lg font-mono text-[10px] font-semibold bg-cyan-400/15 text-cyan-200 border border-cyan-400/40 hover:bg-cyan-400/25 disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  {mounting ? 'Mounting…' : card?.dataset_available ? 'Use this dataset' : 'Dataset missing'}
                </button>
              )}
              {card?.bundle_id && (
                <a
                  href={`/api/download/model-bundle?bundle_id=${encodeURIComponent(card.bundle_id)}`}
                  download
                  className="px-2.5 py-1 rounded-lg font-mono text-[10px] font-semibold bg-white/[0.06] text-zinc-200 border border-white/15 hover:bg-white/[0.12]"
                >
                  Download model
                </a>
              )}
            </div>
          </div>

          {/* Core Stats Grid */}
          <div className="relative z-10 grid grid-cols-2 gap-2.5 mb-5 font-mono">
            <div className="p-3 rounded-2xl bg-white/[0.03] border border-white/[0.06]">
              <span className="text-[9px] text-zinc-500 uppercase tracking-wider block">TEST ACCURACY</span>
              <strong className="text-xl text-emerald-400 font-extrabold">{accuracy}%</strong>
            </div>

            <div className="p-3 rounded-2xl bg-white/[0.03] border border-white/[0.06]">
              <span className="text-[9px] text-zinc-500 uppercase tracking-wider block">INFERENCE LATENCY</span>
              <strong className="text-xl text-cyan-400 font-extrabold">{latency}ms</strong>
            </div>

            <div className="p-3 rounded-2xl bg-white/[0.03] border border-white/[0.06]">
              <span className="text-[9px] text-zinc-500 uppercase tracking-wider block">MACRO F1 SCORE</span>
              <strong className="text-lg text-zinc-200 font-bold">{f1}%</strong>
            </div>

            <div className="p-3 rounded-2xl bg-white/[0.03] border border-white/[0.06]">
              <span className="text-[9px] text-zinc-500 uppercase tracking-wider block">MODEL PARAMS</span>
              <strong className="text-lg text-zinc-200 font-bold">{paramCount}</strong>
            </div>
          </div>

          {provenance && (
            <div className="relative z-10 mb-5 rounded-2xl border border-white/[0.1] bg-white/[0.03]">
              <button
                type="button"
                onClick={() => setInsideOpen((open) => !open)}
                aria-expanded={insideOpen}
                className="w-full flex items-center justify-between px-3 py-2.5 font-mono text-[10px] tracking-wider uppercase text-zinc-200"
              >
                <span>Inside this model</span>
                <ChevronDown size={14} className={`transition-transform ${insideOpen ? 'rotate-180' : ''}`} />
              </button>
              {insideOpen && (
                <div className="px-3 pb-3 space-y-3 font-mono text-[10.5px] leading-snug text-zinc-300">
                  <div>
                    <div className={`text-[9px] uppercase tracking-wider ${ownModel ? 'text-emerald-300' : 'text-zinc-400'}`}>Who made it</div>
                    <div className="font-sans text-sm font-bold text-white mt-0.5">{provenance.headline}</div>
                    <p className="mt-1">{provenance.summary}</p>
                    {sameNetNote && <p className={`mt-1 ${sameNet.verdict === 'better' ? 'text-emerald-300' : 'text-zinc-400'}`}>{sameNetNote}</p>}
                  </div>
                  <div>
                    <div className="text-[9px] uppercase tracking-wider text-zinc-400">{ownModel ? 'Architecture NEUROFORGE chose' : 'Recipe NEUROFORGE chose'}</div>
                    <ul className="mt-1 space-y-0.5">
                      {provenance.details.map((line) => <li key={line}>· {line}</li>)}
                    </ul>
                  </div>
                  {card?.input_spec && (
                    <div>
                      <div className="text-[9px] uppercase tracking-wider text-zinc-400">What it expects as input</div>
                      <p className="mt-1">{card.input_spec}</p>
                    </div>
                  )}
                  {card?.load_snippet && (
                    <div>
                      <div className="flex items-center justify-between">
                        <span className="text-[9px] uppercase tracking-wider text-zinc-400">Use it in your project</span>
                        <button
                          type="button"
                          onClick={() => { navigator.clipboard.writeText(card.load_snippet); setSnippetCopied(true); setTimeout(() => setSnippetCopied(false), 2000); }}
                          className="flex items-center gap-1 px-2 py-0.5 rounded border border-white/15 text-[9px] text-zinc-200 hover:bg-white/[0.08]"
                        >
                          {snippetCopied ? <Check size={11} /> : <Copy size={11} />} {snippetCopied ? 'Copied' : 'Copy code'}
                        </button>
                      </div>
                      <p className="mt-1 text-zinc-400">Download the model, unzip it, and run this next to <code>neuroforge_core.py</code>.</p>
                      <pre className="mt-1.5 p-2 rounded-lg bg-black/60 border border-white/[0.06] text-[9px] leading-[1.45] text-zinc-300 overflow-x-auto whitespace-pre">{card.load_snippet}</pre>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Specimen DNA Hash & Architecture Blueprint */}
          <div className="relative z-10 p-3 rounded-2xl bg-black/40 border border-white/[0.06] mb-5 font-mono text-[10px] space-y-1 text-zinc-400">
            <div className="flex justify-between">
              <span className="text-zinc-500 uppercase">TOPOLOGY:</span>
              <span className="text-zinc-300 font-semibold text-right">{config?.family === 'pretrained' ? `${config.backbone} · fine-tunes ${config.finetune} · ${config.input_size}px` : `${config?.num_layers ?? '—'} layers · ${config?.block_type || 'plain'} · ${config?.activation || '—'}`}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-500 uppercase">CHANNELS:</span>
              <span className="text-cyan-400 font-semibold">{config?.filters ? JSON.stringify(config.filters) : '—'}</span>
            </div>
          </div>

          {/* Footer Receipt */}
          <div className="relative z-10 flex items-center justify-between text-[9px] font-mono text-zinc-500 border-t border-white/[0.06] pt-3">
            <span>SEALED TEST SPLIT · N={card?.test_samples ?? '—'}</span>
            <span className="text-emerald-400/90 font-semibold">{card?.pretrained ? `BUILT ON ${provenance?.base || 'A PRETRAINED NETWORK'}`.toUpperCase() : 'NO OUTSIDE WEIGHTS'}</span>
          </div>
        </div>
      </div>

      {/* Share / Copy Action Bar */}
      <div className="mt-4 flex items-center gap-2">
        <button
          onClick={handleCopyShare}
          className="px-4 py-2 rounded-xl bg-white/[0.06] hover:bg-white/[0.12] text-zinc-200 font-mono text-xs flex items-center gap-1.5 border border-white/10 transition-all shadow-md active:scale-95"
        >
          {copied ? <Check size={14} className="text-emerald-400" /> : <Copy size={14} />}
          <span>{copied ? 'Card Stats Copied!' : 'Copy Specimen Card Text'}</span>
        </button>
      </div>
    </div>
  );
}
