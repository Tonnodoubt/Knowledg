/**
 * Transformer Encoder 演示 - 独立版本 (不依赖 ES 模块)
 * 将所有功能打包到一个文件中，方便直接使用
 */

(function() {
  'use strict';

  // ==================== 配置 ====================
  const CONFIG = {
    DIM: 4,
    MAX_TOKENS: 6,
    NUM_HEADS: 2,
    ANIMATION_DURATION: 300,
    DEFAULT_INPUT: 'i love you'
  };

  // ==================== 数学工具 ====================
  function dot(a, b) {
    return a.reduce((sum, v, i) => sum + v * b[i], 0);
  }

  function addVec(a, b) {
    return a.map((v, i) => v + b[i]);
  }

  function matVec(matrix, vec) {
    return matrix.map(row => dot(row, vec));
  }

  function relu(vec) {
    return vec.map(v => (v > 0 ? v : 0));
  }

  function layerNorm(vec) {
    const mean = vec.reduce((s, v) => s + v, 0) / vec.length;
    const variance = vec.reduce((s, v) => s + (v - mean) ** 2, 0) / vec.length;
    return vec.map(v => (v - mean) / Math.sqrt(variance + 1e-5));
  }

  function softmax(arr) {
    const max = Math.max(...arr);
    const exp = arr.map(v => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0) || 1;
    return exp.map(v => v / sum);
  }

  function hashString(str) {
    let hash = 2166136261;
    for (let i = 0; i < str.length; i++) {
      hash ^= str.charCodeAt(i);
      hash = (hash + (hash << 1) + (hash << 4) + (hash << 7) + (hash << 8) + (hash << 24)) >>> 0;
    }
    return hash >>> 0;
  }

  function seededRandom(seed) {
    let x = seed || 123456789;
    return () => {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      return (x >>> 0) / 4294967296;
    };
  }

  // ==================== Transformer 核心逻辑 ====================
  function createWeightMatrix(tag, rows = CONFIG.DIM, cols = CONFIG.DIM) {
    const rand = seededRandom(hashString(`W_${tag}`));
    const matrix = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        row.push((rand() * 2 - 1) * 0.8);
      }
      matrix.push(row);
    }
    return matrix;
  }

  function getEmbedding(token) {
    const rand = seededRandom(hashString(token));
    return Array.from({ length: CONFIG.DIM }, () => (rand() * 2 - 1) * 0.9);
  }

  function positionalEncoding(pos, dim = CONFIG.DIM) {
    const vec = [];
    for (let i = 0; i < dim; i++) {
      const denom = Math.pow(10000, (2 * Math.floor(i / 2)) / dim);
      vec.push(i % 2 === 0 ? Math.sin(pos / denom) : Math.cos(pos / denom));
    }
    return vec;
  }

  function tokenize(text) {
    const raw = text.trim();
    if (!raw) return { tokens: CONFIG.DEFAULT_INPUT.split(' '), warning: '' };
    let tokens = raw.split(/\s+/).filter(Boolean);
    let warning = '';
    if (tokens.length > CONFIG.MAX_TOKENS) {
      tokens = tokens.slice(0, CONFIG.MAX_TOKENS);
      warning = `已截断为前 ${CONFIG.MAX_TOKENS} 个词。`;
    }
    return { tokens, warning };
  }

  // ==================== 状态管理 ====================
  const state = {
    tokens: [],
    embeddings: [],
    posEnc: [],
    summed: [],
    q: [],
    k: [],
    v: [],
    scores: [],
    weights: [],
    attnOut: [],
    normOut: [],
    ffnOut: [],
    // 多头
    heads: [],
    WQ: [],
    WK: [],
    WV: [],
    W1: null,
    W2: null
  };

  const uiState = {
    darkMode: false,
    currentHead: 0,
    selectedTokenIndex: 0,
    selectedEmbedIndex: 0,
    selectedPosIndex: 0,
    selectedType: 'Q',
    quizMode: false
  };

  // ==================== 初始化权重 ====================
  function initWeights() {
    state.WQ = [];
    state.WK = [];
    state.WV = [];

    for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
      state.WQ.push(createWeightMatrix(`Q_H${h}`));
      state.WK.push(createWeightMatrix(`K_H${h}`));
      state.WV.push(createWeightMatrix(`V_H${h}`));
    }

    state.W1 = createWeightMatrix('FF1', CONFIG.DIM * 2, CONFIG.DIM);
    state.W2 = createWeightMatrix('FF2', CONFIG.DIM, CONFIG.DIM * 2);
  }

  // ==================== 前向传播 ====================
  function forward(tokens) {
    state.tokens = tokens;

    // Embedding
    state.embeddings = tokens.map(getEmbedding);

    // 位置编码
    state.posEnc = tokens.map((_, idx) => positionalEncoding(idx));

    // Embedding + Position
    state.summed = state.embeddings.map((vec, idx) => addVec(vec, state.posEnc[idx]));

    // 多头注意力
    computeMultiHeadAttention();

    // 残差 + LayerNorm + FFN
    computeResidualAndFFN();
  }

  function computeMultiHeadAttention() {
    const headDim = CONFIG.DIM / CONFIG.NUM_HEADS;
    const scale = Math.sqrt(headDim);

    state.q = [];
    state.k = [];
    state.v = [];
    state.scores = [];
    state.weights = [];

    for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
      state.q[h] = state.summed.map(vec => matVec(state.WQ[h], vec));
      state.k[h] = state.summed.map(vec => matVec(state.WK[h], vec));
      state.v[h] = state.summed.map(vec => matVec(state.WV[h], vec));

      state.scores[h] = state.q[h].map(qVec =>
        state.k[h].map(kVec => dot(qVec, kVec) / scale)
      );

      state.weights[h] = state.scores[h].map(row => softmax(row));
    }
  }

  function computeResidualAndFFN() {
    state.attnOut = [];

    for (let t = 0; t < state.tokens.length; t++) {
      const combined = new Array(CONFIG.DIM).fill(0);

      for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
        state.weights[h][t].forEach((w, j) => {
          state.v[h][j].forEach((val, d) => {
            combined[d] += w * val / CONFIG.NUM_HEADS;
          });
        });
      }

      state.attnOut.push(combined);
    }

    const residual = state.attnOut.map((vec, idx) => addVec(vec, state.summed[idx]));
    state.normOut = residual.map(layerNorm);
    state.ffnOut = state.normOut.map(vec => matVec(state.W2, relu(matVec(state.W1, vec))));
  }

  // ==================== DOM 工具 ====================
  function clearElement(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function formatNumber(v) {
    return v.toFixed(2);
  }

  // 创建矩阵尺寸标注
  function createMatrixSize(rows, cols) {
    const size = document.createElement('div');
    size.className = 'matrix-size';
    size.textContent = `${rows}×${cols}`;
    return size;
  }

  // ==================== 渲染函数 ====================
  function createVectorBars(vec, animated = true) {
    const wrapper = document.createElement('div');
    wrapper.className = 'vector-bars';
    wrapper.style.setProperty('--dim', vec.length);

    vec.forEach(value => {
      const cell = document.createElement('div');
      cell.className = 'vec-cell';

      const bar = document.createElement('div');
      bar.className = `vec-bar ${value >= 0 ? 'pos' : 'neg'}`;
      const width = Math.min(100, Math.abs(value) * 100);

      if (animated) {
        bar.style.width = '0%';
        bar.style.transition = `width ${CONFIG.ANIMATION_DURATION}ms ease-out`;
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            bar.style.width = `${width}%`;
          });
        });
      } else {
        bar.style.width = `${width}%`;
      }

      const val = document.createElement('span');
      val.className = 'vec-val';
      val.textContent = formatNumber(value);

      cell.appendChild(bar);
      cell.appendChild(val);
      wrapper.appendChild(cell);
    });

    return wrapper;
  }

  function renderAttentionMatrix(container, tokens, matrix, isScore) {
    clearElement(container);

    const wrap = document.createElement('div');
    wrap.className = 'attention-wrap';

    const grid = document.createElement('div');
    grid.className = 'attention-grid';
    grid.style.setProperty('--cols', tokens.length + 1);

    const empty = document.createElement('div');
    empty.className = 'attn-header';
    grid.appendChild(empty);

    tokens.forEach(token => {
      const header = document.createElement('div');
      header.className = 'attn-header';
      header.textContent = token;
      grid.appendChild(header);
    });

    matrix.forEach((row, rowIndex) => {
      const rowHeader = document.createElement('div');
      rowHeader.className = 'attn-row-header';
      rowHeader.textContent = tokens[rowIndex];
      grid.appendChild(rowHeader);

      const max = Math.max(...row);
      const maxAbs = Math.max(...row.map(v => Math.abs(v)), 0.001);

      row.forEach(value => {
        const cell = document.createElement('div');
        cell.className = isScore ? 'score-cell' : 'attn-cell';

        if (isScore) {
          const intensity = 0.15 + (Math.abs(value) / maxAbs) * 0.7;
          cell.style.background = value >= 0
            ? `rgba(11, 143, 123, ${intensity})`
            : `rgba(231, 111, 81, ${intensity})`;
        } else {
          const intensity = 0.15 + value * 0.7;
          cell.style.background = `rgba(11, 143, 123, ${intensity})`;
        }

        cell.textContent = formatNumber(value);
        if (value === max) cell.classList.add('max');
        grid.appendChild(cell);
      });
    });

    wrap.appendChild(grid);

    // 添加尺寸标注
    const sizeLabel = createMatrixSize(matrix.length, matrix.length);
    wrap.style.position = 'relative';
    wrap.appendChild(sizeLabel);

    container.appendChild(wrap);
  }

  function renderVectorTable(container, tokens, vectors, label) {
    clearElement(container);
    const table = document.createElement('div');
    table.className = 'vector-table';

    tokens.forEach((token, idx) => {
      const row = document.createElement('div');
      row.className = 'vector-row';

      const labelEl = document.createElement('div');
      labelEl.className = 'vector-label';
      labelEl.textContent = `${label} · ${token}`;
      row.appendChild(labelEl);

      row.appendChild(createVectorBars(vectors[idx]));
      table.appendChild(row);
    });

    container.appendChild(table);
  }

  function renderQKVTable(container, tokens, q, k, v) {
    clearElement(container);

    const head = document.createElement('div');
    head.className = 'qkv-head';
    ['Q', 'K', 'V'].forEach(label => {
      const item = document.createElement('div');
      item.textContent = label;
      head.appendChild(item);
    });
    container.appendChild(head);

    tokens.forEach((token, idx) => {
      const row = document.createElement('div');
      row.className = 'qkv-row';

      const labelEl = document.createElement('div');
      labelEl.className = 'vector-label';
      labelEl.textContent = token;
      row.appendChild(labelEl);

      const columns = document.createElement('div');
      columns.className = 'qkv-columns';
      columns.appendChild(createVectorBars(q[idx]));
      columns.appendChild(createVectorBars(k[idx]));
      columns.appendChild(createVectorBars(v[idx]));
      row.appendChild(columns);

      container.appendChild(row);
    });
  }

  // ==================== UI 控制器 ====================
  const elements = {};

  function initElements() {
    elements.input = document.getElementById('inputText');
    elements.runBtn = document.getElementById('runBtn');
    elements.hint = document.getElementById('inputHint');
    elements.summary = document.getElementById('summary');
    elements.tokenList = document.getElementById('tokenList');
    elements.embedTokenList = document.getElementById('embedTokenList');
    elements.embedMatrix = document.getElementById('embedMatrix');
    elements.embedVector = document.getElementById('embedVector');
    elements.posTokenList = document.getElementById('posTokenList');
    elements.posEmbedVec = document.getElementById('posEmbedVec');
    elements.posEncVec = document.getElementById('posEncVec');
    elements.posSumVec = document.getElementById('posSumVec');
    elements.posEquation = document.getElementById('posEquation');
    elements.embedTable = document.getElementById('embedTable');
    elements.qkvTable = document.getElementById('qkvTable');
    elements.scoreMatrix = document.getElementById('scoreMatrix');
    elements.attentionMatrix = document.getElementById('attentionMatrix');
    elements.attnOutputTable = document.getElementById('attnOutputTable');
    elements.normTable = document.getElementById('normTable');
    elements.ffnTable = document.getElementById('ffnTable');
    elements.matTokenList = document.getElementById('matTokenList');
    elements.matInput = document.getElementById('matInput');
    elements.matWeight = document.getElementById('matWeight');
    elements.matOutput = document.getElementById('matOutput');
    elements.matFormula = document.getElementById('matFormula');
    elements.matWeightTitle = document.getElementById('matWeightTitle');
    elements.matOutputTitle = document.getElementById('matOutputTitle');
    elements.qkvButtons = document.querySelectorAll('.qkv-btn');
    elements.chips = document.querySelectorAll('.chip');
    elements.headSelector = document.getElementById('headSelector');
    elements.darkModeToggle = document.getElementById('darkModeToggle');
    elements.langSwitch = document.getElementById('langSwitch');
    elements.tourBtn = document.getElementById('tourBtn');
    elements.exportBtn = document.getElementById('exportBtn');
    elements.quizBtn = document.getElementById('quizBtn');
    elements.sidebarNav = document.getElementById('sidebarNav');
  }

  function run() {
    const text = elements.input.value;
    const { tokens, warning } = tokenize(text);
    elements.hint.textContent = warning || '最多 6 个词，空格分词。';

    forward(tokens);
    updateSummary(tokens);
    renderAll(tokens);
    renderMatrixSection();
    updateHeadSelector();
  }

  function updateSummary(tokens) {
    clearElement(elements.summary);

    const lines = [
      `Token 数: <strong>${tokens.length}</strong>`,
      `向量维度: <strong>${CONFIG.DIM}</strong>`,
      `注意力头: <strong>${CONFIG.NUM_HEADS}</strong>`,
      'Embedding: 查表得到向量 (演示随机)',
      '位置编码: 正弦/余弦 (论文方法)',
      '权重矩阵: 固定随机参数 (演示)',
      '包含简化版残差 / LayerNorm / FFN。'
    ];

    lines.forEach(line => {
      const item = document.createElement('div');
      item.innerHTML = line;
      elements.summary.appendChild(item);
    });
  }

  function renderAll(tokens) {
    // 步骤 1: Token 列表
    clearElement(elements.tokenList);
    const tokenRow = document.createElement('div');
    tokenRow.className = 'token-list';
    tokens.forEach(token => {
      const pill = document.createElement('span');
      pill.className = 'token-pill';
      pill.textContent = token;
      tokenRow.appendChild(pill);
    });
    elements.tokenList.appendChild(tokenRow);

    // 步骤 2: Embedding 查表
    renderEmbeddingSection(tokens);

    // 步骤 3: 位置编码
    renderPositionalSection(tokens);

    // 向量表格
    renderVectorTable(elements.embedTable, tokens, state.summed, 'E+P');

    // 步骤 4: Q/K/V
    renderQKVTable(elements.qkvTable, tokens,
      state.q[uiState.currentHead],
      state.k[uiState.currentHead],
      state.v[uiState.currentHead]
    );

    // 步骤 5: 注意力分数
    renderAttentionMatrix(elements.scoreMatrix, tokens, state.scores[uiState.currentHead], true);

    // 步骤 6: Softmax 权重
    renderAttentionMatrix(elements.attentionMatrix, tokens, state.weights[uiState.currentHead], false);

    // 步骤 7: 残差 + FFN
    renderStage(elements.attnOutputTable, '加权求和 (Attn Out)', tokens, state.attnOut, 'Attn');
    renderStage(elements.normTable, '残差 + LayerNorm', tokens, state.normOut, 'Norm');
    renderStage(elements.ffnTable, '前馈网络输出 (FFN)', tokens, state.ffnOut, 'FFN');

    // 渲染最终输出矩阵
    renderOutputMatrix(tokens);
  }

  function renderOutputMatrix(tokens) {
    const container = document.getElementById('outputMatrixTable');
    if (!container) return;

    clearElement(container);

    const table = document.createElement('div');
    table.className = 'vector-table';

    tokens.forEach((token, idx) => {
      const row = document.createElement('div');
      row.className = 'vector-row';

      const labelEl = document.createElement('div');
      labelEl.className = 'vector-label';
      labelEl.textContent = `${token}`;
      row.appendChild(labelEl);

      row.appendChild(createVectorBars(state.ffnOut[idx]));
      table.appendChild(row);
    });

    container.appendChild(table);
  }

  function renderStage(container, title, tokens, vectors, label) {
    clearElement(container);

    const stage = document.createElement('div');
    stage.className = 'stage';

    const stageTitle = document.createElement('div');
    stageTitle.className = 'stage-title';
    stageTitle.textContent = title;
    stage.appendChild(stageTitle);

    const table = document.createElement('div');
    table.className = 'vector-table';

    tokens.forEach((token, idx) => {
      const row = document.createElement('div');
      row.className = 'vector-row';

      const labelEl = document.createElement('div');
      labelEl.className = 'vector-label';
      labelEl.textContent = `${label} · ${token}`;
      row.appendChild(labelEl);

      row.appendChild(createVectorBars(vectors[idx]));
      table.appendChild(row);
    });

    stage.appendChild(table);
    container.appendChild(stage);
  }

  function renderEmbeddingSection(tokens) {
    clearElement(elements.embedTokenList);
    clearElement(elements.embedMatrix);
    clearElement(elements.embedVector);

    if (uiState.selectedEmbedIndex >= tokens.length) {
      uiState.selectedEmbedIndex = 0;
    }

    // Token 选择器
    tokens.forEach((token, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `token-pill token-select${idx === uiState.selectedEmbedIndex ? ' active' : ''}`;
      btn.innerHTML = `${token}<span class="token-index">#${idx}</span>`;
      btn.addEventListener('click', () => {
        uiState.selectedEmbedIndex = idx;
        renderEmbeddingSection(tokens);
      });
      elements.embedTokenList.appendChild(btn);
    });

    // Embedding 矩阵
    const grid = document.createElement('div');
    grid.className = 'embed-matrix';
    grid.style.setProperty('--dim', CONFIG.DIM);

    tokens.forEach((token, rowIdx) => {
      const label = document.createElement('div');
      label.className = `embed-row-label${rowIdx === uiState.selectedEmbedIndex ? ' selected' : ''}`;
      label.textContent = `${token} (#${rowIdx})`;
      grid.appendChild(label);

      state.embeddings[rowIdx].forEach(value => {
        const cell = document.createElement('div');
        cell.className = `embed-cell ${value >= 0 ? 'pos' : 'neg'}${rowIdx === uiState.selectedEmbedIndex ? ' selected' : ''}`;
        cell.textContent = formatNumber(value);
        grid.appendChild(cell);
      });
    });

    // 添加尺寸标注
    const sizeLabel = createMatrixSize(tokens.length, CONFIG.DIM);
    grid.appendChild(sizeLabel);

    elements.embedMatrix.appendChild(grid);

    // 选中的向量 (列向量)
    const vecGrid = document.createElement('div');
    vecGrid.className = 'matrix-grid vector';
    vecGrid.style.position = 'relative';
    state.embeddings[uiState.selectedEmbedIndex].forEach((value, idx) => {
      const cell = document.createElement('div');
      cell.className = `matrix-cell ${value >= 0 ? 'pos' : 'neg'}`;
      const dim = document.createElement('span');
      dim.className = 'dim';
      dim.textContent = `e${idx + 1}`;
      const val = document.createElement('span');
      val.className = 'val';
      val.textContent = formatNumber(value);
      cell.appendChild(dim);
      cell.appendChild(val);
      vecGrid.appendChild(cell);
    });
    vecGrid.appendChild(createMatrixSize(CONFIG.DIM, 1));
    elements.embedVector.appendChild(vecGrid);
  }

  function renderPositionalSection(tokens) {
    clearElement(elements.posTokenList);
    clearElement(elements.posEmbedVec);
    clearElement(elements.posEncVec);
    clearElement(elements.posSumVec);
    clearElement(elements.posEquation);

    if (!tokens.length) return;
    if (uiState.selectedPosIndex >= tokens.length) {
      uiState.selectedPosIndex = 0;
    }

    // Token 选择器
    tokens.forEach((token, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `token-pill token-select${idx === uiState.selectedPosIndex ? ' active' : ''}`;
      btn.innerHTML = `${token}<span class="token-index">#${idx}</span>`;
      btn.addEventListener('click', () => {
        uiState.selectedPosIndex = idx;
        renderPositionalSection(tokens);
      });
      elements.posTokenList.appendChild(btn);
    });

    const embVec = state.embeddings[uiState.selectedPosIndex];
    const posVec = state.posEnc[uiState.selectedPosIndex];
    const sumVec = state.summed[uiState.selectedPosIndex];

    elements.posEmbedVec.appendChild(createVectorBars(embVec));
    elements.posEncVec.appendChild(createVectorBars(posVec));
    elements.posSumVec.appendChild(createVectorBars(sumVec));

    // 公式
    const posIndex = uiState.selectedPosIndex;
    const dim = CONFIG.DIM;

    const titlePos = document.createElement('div');
    titlePos.className = 'formula-title';
    titlePos.textContent = `位置编码 (pos=${posIndex})`;
    elements.posEquation.appendChild(titlePos);

    posVec.forEach((val, idx) => {
      const i = Math.floor(idx / 2);
      const powerText = `${2 * i}/${dim}`;
      const func = idx % 2 === 0 ? 'sin' : 'cos';
      const line = document.createElement('div');
      line.className = 'formula-line';
      line.innerHTML = `<span>p${idx + 1} = ${func}(${posIndex} / 10000^(${powerText}))</span><strong>= ${formatNumber(val)}</strong>`;
      elements.posEquation.appendChild(line);
    });

    const titleSum = document.createElement('div');
    titleSum.className = 'formula-title';
    titleSum.textContent = '向量相加';
    elements.posEquation.appendChild(titleSum);

    embVec.forEach((val, idx) => {
      const line = document.createElement('div');
      line.className = 'formula-line';
      line.innerHTML = `<span>e${idx + 1} + p${idx + 1} = ${formatNumber(val)} + ${formatNumber(posVec[idx])}</span><strong>= ${formatNumber(sumVec[idx])}</strong>`;
      elements.posEquation.appendChild(line);
    });
  }

  function renderMatrixSection() {
    if (!state.tokens.length) return;

    if (uiState.selectedTokenIndex >= state.tokens.length) {
      uiState.selectedTokenIndex = 0;
    }

    // Token 选择器
    clearElement(elements.matTokenList);
    state.tokens.forEach((token, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `token-pill token-select${idx === uiState.selectedTokenIndex ? ' active' : ''}`;
      btn.textContent = token;
      btn.addEventListener('click', () => {
        uiState.selectedTokenIndex = idx;
        renderMatrixSection();
      });
      elements.matTokenList.appendChild(btn);
    });

    const weightMap = { Q: state.WQ[uiState.currentHead], K: state.WK[uiState.currentHead], V: state.WV[uiState.currentHead] };
    const outputMap = { Q: state.q[uiState.currentHead], K: state.k[uiState.currentHead], V: state.v[uiState.currentHead] };

    const weight = weightMap[uiState.selectedType];
    const output = outputMap[uiState.selectedType][uiState.selectedTokenIndex];
    const inputVec = state.summed[uiState.selectedTokenIndex];
    const lower = uiState.selectedType.toLowerCase();

    elements.matWeightTitle.textContent = `权重矩阵 W${lower}`;
    elements.matOutputTitle.textContent = `输出向量 ${uiState.selectedType}`;

    // 输入向量 (行向量显示为横向，实际是列向量 X: d×1)
    // 但运算 W×X 时，X 作为列向量
    clearElement(elements.matInput);
    const inputGrid = document.createElement('div');
    inputGrid.className = 'matrix-grid vector';
    inputGrid.style.position = 'relative';
    inputVec.forEach((value, idx) => {
      const cell = document.createElement('div');
      cell.className = `matrix-cell ${value >= 0 ? 'pos' : 'neg'}`;
      const dim = document.createElement('span');
      dim.className = 'dim';
      dim.textContent = `x${idx + 1}`;
      const val = document.createElement('span');
      val.className = 'val';
      val.textContent = formatNumber(value);
      cell.appendChild(dim);
      cell.appendChild(val);
      inputGrid.appendChild(cell);
    });
    // X 是列向量: d×1，运算顺序是 W × X
    inputGrid.appendChild(createMatrixSize(CONFIG.DIM, 1));
    elements.matInput.appendChild(inputGrid);

    // 权重矩阵
    clearElement(elements.matWeight);
    const weightGrid = document.createElement('div');
    weightGrid.className = 'matrix-grid';
    weightGrid.style.setProperty('--cols', CONFIG.DIM);
    weightGrid.style.position = 'relative';
    weight.forEach(row => {
      row.forEach(value => {
        const cell = document.createElement('div');
        cell.className = `matrix-cell ${value >= 0 ? 'pos' : 'neg'}`;
        cell.textContent = formatNumber(value);
        weightGrid.appendChild(cell);
      });
    });
    weightGrid.appendChild(createMatrixSize(CONFIG.DIM, CONFIG.DIM));
    elements.matWeight.appendChild(weightGrid);

    // 输出向量 (列向量)
    clearElement(elements.matOutput);
    const outputGrid = document.createElement('div');
    outputGrid.className = 'matrix-grid vector';
    outputGrid.style.position = 'relative';
    output.forEach((value, idx) => {
      const cell = document.createElement('div');
      cell.className = `matrix-cell ${value >= 0 ? 'pos' : 'neg'}`;
      const dim = document.createElement('span');
      dim.className = 'dim';
      dim.textContent = `${lower}${idx + 1}`;
      const val = document.createElement('span');
      val.className = 'val';
      val.textContent = formatNumber(value);
      cell.appendChild(dim);
      cell.appendChild(val);
      outputGrid.appendChild(cell);
    });
    outputGrid.appendChild(createMatrixSize(CONFIG.DIM, 1));
    elements.matOutput.appendChild(outputGrid);

    // 公式
    clearElement(elements.matFormula);
    weight.forEach((row, i) => {
      const parts = row.map((value, j) => `${formatNumber(value)}×${formatNumber(inputVec[j])}`);
      const sum = dot(row, inputVec);
      const line = document.createElement('div');
      line.className = 'formula-line';
      line.innerHTML = `<span>${uiState.selectedType}${i + 1} = ${parts.join(' + ')}</span><strong>= ${formatNumber(sum)}</strong>`;
      elements.matFormula.appendChild(line);
    });

    updateTypeButtons();
  }

  function updateTypeButtons() {
    elements.qkvButtons.forEach(btn => {
      btn.classList.toggle('active', btn.dataset.type === uiState.selectedType);
    });
  }

  function updateHeadSelector() {
    if (!elements.headSelector) return;
    clearElement(elements.headSelector);

    for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `head-btn${h === uiState.currentHead ? ' active' : ''}`;
      btn.textContent = `Head ${h + 1}`;
      btn.addEventListener('click', () => {
        uiState.currentHead = h;
        elements.headSelector.querySelectorAll('.head-btn').forEach((b, i) => {
          b.classList.toggle('active', i === h);
        });
        renderAll(state.tokens);
        renderMatrixSection();
      });
      elements.headSelector.appendChild(btn);
    }
  }

  // ==================== 功能模块 ====================
  function initDarkMode() {
    if (!elements.darkModeToggle) return;

    elements.darkModeToggle.addEventListener('click', () => {
      uiState.darkMode = !uiState.darkMode;
      document.documentElement.classList.toggle('dark', uiState.darkMode);

      elements.darkModeToggle.innerHTML = uiState.darkMode
        ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>'
        : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    });
  }

  function initExport() {
    if (!elements.exportBtn) return;

    elements.exportBtn.addEventListener('click', () => {
      const data = {
        tokens: state.tokens,
        embeddings: state.embeddings,
        attention: state.weights,
        timestamp: new Date().toISOString()
      };

      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `transformer_demo_${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  function initQuizMode() {
    if (!elements.quizBtn) return;

    elements.quizBtn.addEventListener('click', () => {
      uiState.quizMode = !uiState.quizMode;
      elements.quizBtn.classList.toggle('active', uiState.quizMode);
      document.body.classList.toggle('quiz-mode', uiState.quizMode);

      if (uiState.quizMode) {
        document.querySelectorAll('.vec-val').forEach(el => {
          el.dataset.original = el.textContent;
          el.textContent = '?';
          el.classList.add('quiz-hidden');
        });
      } else {
        document.querySelectorAll('.quiz-hidden').forEach(el => {
          el.textContent = el.dataset.original;
          el.classList.remove('quiz-hidden');
        });
      }
    });
  }

  function initSidebarNav() {
    if (!elements.sidebarNav) return;

    const steps = document.querySelectorAll('.step-card');
    if (steps.length === 0) return;

    steps.forEach((step, index) => {
      const title = step.querySelector('h2')?.textContent || `步骤 ${index + 1}`;
      const link = document.createElement('a');
      link.href = '#';
      link.className = 'nav-item';
      link.textContent = `${index + 1}. ${title.substring(0, 10)}${title.length > 10 ? '...' : ''}`;
      link.title = title;

      link.addEventListener('click', (e) => {
        e.preventDefault();
        step.scrollIntoView({ behavior: 'smooth', block: 'start' });

        elements.sidebarNav.querySelectorAll('.nav-item').forEach(item => {
          item.classList.remove('active');
        });
        link.classList.add('active');
      });

      elements.sidebarNav.appendChild(link);
    });

    elements.sidebarNav.classList.add('has-items');

    // 滚动监听
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            const index = Array.from(steps).indexOf(entry.target);
            elements.sidebarNav.querySelectorAll('.nav-item').forEach((item, i) => {
              item.classList.toggle('active', i === index);
            });
          }
        });
      },
      { threshold: 0.3, rootMargin: '-100px 0px -50% 0px' }
    );

    steps.forEach(step => observer.observe(step));
  }

  function initTour() {
    if (!elements.tourBtn) return;

    const steps = [
      { el: '#inputText', text: '在这里输入你想分析的句子' },
      { el: '#tokenList', text: '句子会被拆分成一个个 token' },
      { el: '#embedMatrix', text: '每个 token 对应一个向量' },
      { el: '#headSelector', text: '选择不同的注意力头查看不同的注意力模式' },
      { el: '#scoreMatrix', text: 'Q 和 K 计算相似度分数' },
      { el: '#attentionMatrix', text: '分数经过 softmax 变成权重' },
      { el: '#normTable', text: '残差连接和 LayerNorm 使训练更稳定' }
    ];

    let currentStep = 0;
    let overlay = null;
    let tourActive = false;

    const showStep = (index) => {
      if (index >= steps.length) {
        endTour();
        return;
      }

      const step = steps[index];
      const el = document.querySelector(step.el);
      if (!el) return;

      if (!overlay) {
        overlay = document.createElement('div');
        overlay.className = 'tour-overlay';
        document.body.appendChild(overlay);
      }

      document.querySelectorAll('.tour-tooltip').forEach(t => t.remove());

      const tooltip = document.createElement('div');
      tooltip.className = 'tour-tooltip';
      tooltip.innerHTML = `
        <p>${step.text}</p>
        <div class="tour-nav">
          <span>${index + 1} / ${steps.length}</span>
          <button class="tour-next">${index < steps.length - 1 ? '下一步' : '完成'}</button>
        </div>
      `;

      el.classList.add('tour-highlight');
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });

      setTimeout(() => {
        const rect = el.getBoundingClientRect();
        tooltip.style.top = `${rect.bottom + 10}px`;
        tooltip.style.left = `${Math.max(10, rect.left)}px`;
        document.body.appendChild(tooltip);
      }, 300);

      tooltip.querySelector('.tour-next').addEventListener('click', () => {
        el.classList.remove('tour-highlight');
        tooltip.remove();
        currentStep++;
        showStep(currentStep);
      });
    };

    const endTour = () => {
      if (overlay) {
        overlay.remove();
        overlay = null;
      }
      document.querySelectorAll('.tour-highlight').forEach(el => {
        el.classList.remove('tour-highlight');
      });
      document.querySelectorAll('.tour-tooltip').forEach(t => t.remove());
      tourActive = false;
      currentStep = 0;
    };

    elements.tourBtn.addEventListener('click', () => {
      if (tourActive) {
        endTour();
      } else {
        tourActive = true;
        currentStep = 0;
        showStep(0);
      }
    });
  }

  // ==================== 绑定事件 ====================
  function bindEvents() {
    // 运行按钮
    elements.runBtn.addEventListener('click', run);

    // 输入框
    elements.input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        run();
      }
    });

    let inputTimer = null;
    elements.input.addEventListener('input', () => {
      clearTimeout(inputTimer);
      inputTimer = setTimeout(run, 120);
    });

    // 示例 chips
    elements.chips.forEach(chip => {
      chip.addEventListener('click', () => {
        elements.input.value = chip.dataset.value || '';
        run();
      });
    });

    // Q/K/V 按钮
    elements.qkvButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        uiState.selectedType = btn.dataset.type || 'Q';
        renderMatrixSection();
      });
    });

    // 步骤卡片滚动动画
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            entry.target.classList.add('animate-in');
          }
        });
      },
      { threshold: 0.1 }
    );

    document.querySelectorAll('.step-card').forEach(card => {
      observer.observe(card);
    });
  }

  // ==================== 初始化 ====================
  function init() {
    initElements();
    initWeights();
    bindEvents();
    initDarkMode();
    initExport();
    initQuizMode();
    initSidebarNav();
    initTour();
    run();
  }

  // DOM 加载完成后初始化
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
