// Turns a NEUROFORGE model config into what the 3D specimen draws.
// Every visual property maps to something real in the model:
//   column            -> one layer (or one backbone stage)
//   balls in a column -> layer width, on a log scale (16 ch thin ... 512+ ch wide)
//   column shrinking  -> pooling (the feature map gets smaller as it goes deeper)
//   arc over a column -> residual block (skip connection)
//   hollow balls      -> depthwise-separable (lightweight) layer
//   glass module      -> pretrained backbone; stages lit = trained here, dim = frozen
//   green head        -> classifier; label carries the true class count

export const BACKBONE_LABELS = {
  resnet18: 'ResNet-18',
  resnet50: 'ResNet-50',
  efficientnet_b0: 'EfficientNet-B0',
  efficientnet_v2_s: 'EfficientNet-V2-S',
  mobilenet_v3_small: 'MobileNet-V3 Small',
  mobilenet_v3: 'MobileNet-V3 Small',
  convnext_tiny: 'ConvNeXt-Tiny',
  shufflenet_v2: 'ShuffleNet-V2',
};

const FINETUNE_LABELS = {
  head: 'backbone frozen, new head trained',
  last: 'last stage + head trained',
  full: 'fully fine-tuned',
};

/** Balls per column: 16 ch -> 4, 64 -> 8, 256 -> 12, 1024+ -> 16. */
export function widthToNodes(filters) {
  const n = Math.round(2 * Math.log2(Math.max(8, filters) / 4));
  return Math.max(3, Math.min(16, n));
}

export function headNodes(numClasses) {
  return Math.max(2, Math.min(12, numClasses || 2));
}

/** Short human name for a config, e.g. "EfficientNet-B0 (pretrained, fully fine-tuned)". */
export function describeModel(config) {
  if (!config) return 'No model yet';
  if (config.family === 'pretrained') {
    const name = BACKBONE_LABELS[config.backbone] || config.backbone;
    return `${name} (pretrained, ${FINETUNE_LABELS[config.finetune] || config.finetune || 'fine-tuned'})`;
  }
  const block = config.block_type && config.block_type !== 'plain' ? ` ${config.block_type}` : '';
  return `${config.num_layers ?? config.filters?.length ?? '?'}-layer evolved${block} CNN`;
}

/** Which backbone stages were trained on this dataset, given the fine-tune mode. */
function stageTrainable(finetune, index, total) {
  if (finetune === 'full') return true;
  if (finetune === 'last') return index === total - 1;
  return false;
}

export function buildTopology(config, numClasses) {
  const classes = numClasses || 2;
  const columns = [];

  if (!config?.filters?.length) {
    return { columns: [], backbone: null, empty: true };
  }

  if (config.family === 'pretrained') {
    const stages = config.filters;
    columns.push({ kind: 'input', name: 'Input image', count: 3, filters: 3, kernel: '—', act: `${config.input_size || 224}px RGB`, label: 'input' });
    stages.forEach((filters, index) => {
      columns.push({
        kind: 'stage',
        name: `Backbone stage ${index + 1}`,
        count: widthToNodes(filters),
        filters,
        kernel: '—',
        act: stageTrainable(config.finetune, index, stages.length) ? 'trained on your data' : 'frozen (ImageNet)',
        trainable: stageTrainable(config.finetune, index, stages.length),
        shrink: 1 - index * 0.08,
      });
    });
    columns.push({ kind: 'head', name: 'Classifier head (trained here)', count: headNodes(classes), filters: classes, kernel: 1, act: 'Softmax' });
    return {
      columns,
      backbone: {
        label: BACKBONE_LABELS[config.backbone] || config.backbone,
        finetune: config.finetune,
        first: 1,
        last: stages.length,
      },
    };
  }

  const blockType = config.block_type || 'plain';
  let shrink = 1;
  columns.push({ kind: 'input', name: 'Input image', count: 3, filters: 3, kernel: '—', act: `${config.input_size || 64}px RGB` });
  config.filters.forEach((filters, index) => {
    columns.push({
      kind: 'conv',
      name: `Conv layer ${index + 1}`,
      count: widthToNodes(filters),
      filters,
      kernel: config.kernel_sizes?.[index] ?? 3,
      act: config.activation || 'ReLU',
      residual: blockType === 'residual',
      depthwise: blockType === 'depthwise',
      shrink,
    });
    if (config.pooling !== false) shrink *= 0.86;
  });
  columns.push({ kind: 'head', name: 'Classifier head', count: headNodes(classes), filters: classes, kernel: 1, act: 'Softmax' });
  return { columns, backbone: null };
}
