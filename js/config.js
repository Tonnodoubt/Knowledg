/**
 * @fileoverview Transformer Encoder 演示配置
 */

export const CONFIG = {
  // 模型参数
  DIM: 4,                    // 向量维度
  MAX_TOKENS: 6,             // 最大 token 数
  NUM_HEADS: 2,              // 注意力头数
  NUM_LAYERS: 2,             // Encoder 层数（演示用）

  // 注意力参数
  TEMPERATURE: 1.0,          // Softmax 温度
  DROPOUT_RATE: 0.1,         // Dropout 比率（仅展示）

  // UI 参数
  ANIMATION_DURATION: 300,   // 动画时长 (ms)
  SCROLL_OFFSET: 100,        // 滚动偏移量

  // 默认示例
  DEFAULT_INPUT: 'i love you',
  EXAMPLES: [
    'i love you',
    'machine learning is fun',
    '你好 世界',
    'the cat sat on mat',
    'transformers are powerful'
  ]
};

/**
 * UI 文本（支持国际化）
 */
export const I18N = {
  zh: {
    // 标题
    title: 'Transformer Encoder 过程可视化',
    eyebrow: '一页看懂 Encoder',
    lead: '输入一句话，程序用更完整的步骤展示编码器：分词、Embedding 查表、位置编码（正弦/余弦）、QKV、打分、softmax、残差、前馈网络。不是精确训练模型，但足够直观。',

    // 步骤标题
    steps: {
      tokenize: '分词 (Tokenize)',
      embedding: 'Embedding 查表 (Token → 向量)',
      positional: '词向量 + 位置',
      qkv: '自注意力 (Q / K / V)',
      matrix: 'Q/K/V 的矩阵乘法过程',
      score: '注意力打分 (Q · Kᵀ / √d)',
      softmax: 'Softmax 权重',
      residual: '残差 + LayerNorm + FFN'
    },

    // 术语
    terms: {
      token: { title: 'Token', desc: '一句话拆成词。每个词是一个 token。' },
      embedding: { title: 'Embedding', desc: '把 token 变成数字向量，方便计算。' },
      positional: { title: '位置编码', desc: '告诉模型词的位置，避免顺序信息丢失。' },
      qkv: { title: 'Q / K / V', desc: 'Q 用来提问，K 用来被匹配，V 是要汇总的内容。' },
      weight: { title: '权重矩阵 Wq/Wk/Wv', desc: '可训练参数，把输入向量变成 Q/K/V。' },
      attention: { title: '注意力权重', desc: 'softmax 后的比例，表示这个词关注谁。' },
      residual: { title: '残差 + LayerNorm', desc: '把原输入加回来再归一化，训练更稳定。' },
      ffn: { title: 'FFN', desc: '对每个 token 做相同的两层小网络，增强表达。' }
    },

    // UI 元素
    ui: {
      run: '演示',
      hint: '最多 6 个词，空格分词。',
      darkMode: '深色模式',
      lightMode: '浅色模式',
      export: '导出',
      startTour: '开始引导',
      quiz: '测验模式',
      language: '语言'
    }
  },

  en: {
    title: 'Transformer Encoder Visualization',
    eyebrow: 'Understand Encoder in One Page',
    lead: 'Enter a sentence to see the encoder process: tokenization, embedding lookup, positional encoding (sine/cosine), QKV, scoring, softmax, residual, and feed-forward network.',

    steps: {
      tokenize: 'Tokenization',
      embedding: 'Embedding Lookup (Token → Vector)',
      positional: 'Token Vector + Position',
      qkv: 'Self-Attention (Q / K / V)',
      matrix: 'Q/K/V Matrix Multiplication',
      score: 'Attention Score (Q · Kᵀ / √d)',
      softmax: 'Softmax Weights',
      residual: 'Residual + LayerNorm + FFN'
    },

    terms: {
      token: { title: 'Token', desc: 'Split sentence into words. Each word is a token.' },
      embedding: { title: 'Embedding', desc: 'Convert tokens to numerical vectors for computation.' },
      positional: { title: 'Positional Encoding', desc: 'Tell the model word positions to preserve order.' },
      qkv: { title: 'Q / K / V', desc: 'Q for query, K for matching, V for content aggregation.' },
      weight: { title: 'Weight Matrix Wq/Wk/Wv', desc: 'Trainable parameters that transform input to Q/K/V.' },
      attention: { title: 'Attention Weights', desc: 'Post-softmax ratios showing which words to attend.' },
      residual: { title: 'Residual + LayerNorm', desc: 'Add input back and normalize for stable training.' },
      ffn: { title: 'FFN', desc: 'Two-layer network per token for richer representations.' }
    },

    ui: {
      run: 'Run',
      hint: 'Max 6 tokens, space-separated.',
      darkMode: 'Dark Mode',
      lightMode: 'Light Mode',
      export: 'Export',
      startTour: 'Start Tour',
      quiz: 'Quiz Mode',
      language: 'Language'
    }
  }
};
