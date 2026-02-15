/**
 * @fileoverview 交互处理模块
 */

import { CONFIG, I18N } from '../config.js';
import { TransformerState, transformerState, tokenize } from '../core/transformer.js';
import { clearElement, div, span, button, createElement, svgIcon, ICONS, $, scrollToElement, addScrollAnimation } from '../utils/dom.js';
import { formatNumber } from '../utils/math.js';
import {
  createVectorBars,
  renderMatrixGrid,
  renderVectorGrid,
  renderTokenList,
  renderAttentionMatrix,
  renderVectorTable,
  renderEmbeddingPanel,
  renderQKVTable,
  renderFormulaLines,
  renderPosFormula,
  renderStage
} from './renderer.js';

/**
 * 应用状态管理
 */
export class AppState {
  constructor() {
    this.lang = 'zh';
    this.darkMode = false;
    this.currentHead = 0;
    this.selectedTokenIndex = 0;
    this.selectedEmbedIndex = 0;
    this.selectedPosIndex = 0;
    this.selectedType = 'Q';
    this.quizMode = false;
    this.tourActive = false;
    this.tourStep = 0;

    this.listeners = new Map();
  }

  on(event, callback) {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, []);
    }
    this.listeners.get(event).push(callback);
  }

  emit(event, data) {
    const callbacks = this.listeners.get(event);
    if (callbacks) {
      callbacks.forEach(cb => cb(data));
    }
  }

  get t() {
    return I18N[this.lang];
  }

  toggleDarkMode() {
    this.darkMode = !this.darkMode;
    document.documentElement.classList.toggle('dark', this.darkMode);
    this.emit('darkModeChange', this.darkMode);
  }

  toggleQuizMode() {
    this.quizMode = !this.quizMode;
    document.body.classList.toggle('quiz-mode', this.quizMode);
    this.emit('quizModeChange', this.quizMode);
  }

  setLanguage(lang) {
    this.lang = lang;
    this.emit('languageChange', lang);
  }
}

export const appState = new AppState();

/**
 * UI 控制器
 */
export class UIController {
  constructor() {
    this.elements = {};
    this.initElements();
  }

  initElements() {
    // 输入区域
    this.elements.input = document.getElementById('inputText');
    this.elements.runBtn = document.getElementById('runBtn');
    this.elements.hint = document.getElementById('inputHint');
    this.elements.summary = document.getElementById('summary');

    // 步骤区域
    this.elements.tokenList = document.getElementById('tokenList');
    this.elements.embedTokenList = document.getElementById('embedTokenList');
    this.elements.embedMatrix = document.getElementById('embedMatrix');
    this.elements.embedVector = document.getElementById('embedVector');
    this.elements.posTokenList = document.getElementById('posTokenList');
    this.elements.posEmbedVec = document.getElementById('posEmbedVec');
    this.elements.posEncVec = document.getElementById('posEncVec');
    this.elements.posSumVec = document.getElementById('posSumVec');
    this.elements.posEquation = document.getElementById('posEquation');
    this.elements.embedTable = document.getElementById('embedTable');
    this.elements.qkvTable = document.getElementById('qkvTable');
    this.elements.scoreMatrix = document.getElementById('scoreMatrix');
    this.elements.attentionMatrix = document.getElementById('attentionMatrix');
    this.elements.attnOutputTable = document.getElementById('attnOutputTable');
    this.elements.normTable = document.getElementById('normTable');
    this.elements.ffnTable = document.getElementById('ffnTable');

    // 矩阵乘法区域
    this.elements.matTokenList = document.getElementById('matTokenList');
    this.elements.matInput = document.getElementById('matInput');
    this.elements.matWeight = document.getElementById('matWeight');
    this.elements.matOutput = document.getElementById('matOutput');
    this.elements.matFormula = document.getElementById('matFormula');
    this.elements.matWeightTitle = document.getElementById('matWeightTitle');
    this.elements.matOutputTitle = document.getElementById('matOutputTitle');
    this.elements.qkvButtons = document.querySelectorAll('.qkv-btn');
    this.elements.chips = document.querySelectorAll('.chip');

    // 注意力头选择器
    this.elements.headSelector = document.getElementById('headSelector');
  }

  run() {
    const text = this.elements.input.value;
    const { tokens, warning } = tokenize(text);
    this.elements.hint.textContent = warning || appState.t.ui.hint;

    // 运行 Transformer
    transformerState.forward(tokens);

    // 更新 UI
    this.updateSummary(tokens);
    this.renderAll(tokens);
    this.renderMatrixSection();
  }

  updateSummary(tokens) {
    clearElement(this.elements.summary);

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
      const item = div('', '');
      item.innerHTML = line;
      this.elements.summary.appendChild(item);
    });
  }

  renderAll(tokens) {
    const state = transformerState;

    // 步骤 1: Token 列表
    clearElement(this.elements.tokenList);
    const tokenRow = div('token-list');
    tokens.forEach(token => {
      tokenRow.appendChild(span('token-pill', token));
    });
    this.elements.tokenList.appendChild(tokenRow);

    // 步骤 2: Embedding 查表
    renderEmbeddingPanel(
      this.elements.embedTokenList,
      this.elements.embedMatrix,
      this.elements.embedVector,
      tokens,
      state.embeddings,
      appState.selectedEmbedIndex,
      (idx) => {
        appState.selectedEmbedIndex = idx;
        this.renderEmbeddingSection(tokens);
      }
    );

    // 步骤 3: 位置编码
    this.renderPositionalSection(tokens);

    // 向量表格
    renderVectorTable(this.elements.embedTable, tokens, state.summed, 'E+P');

    // 步骤 4: Q/K/V
    this.renderQKVSection(tokens);

    // 步骤 5: 注意力分数
    renderAttentionMatrix(
      this.elements.scoreMatrix,
      tokens,
      state.scores[appState.currentHead],
      true
    );

    // 步骤 6: Softmax 权重
    renderAttentionMatrix(
      this.elements.attentionMatrix,
      tokens,
      state.weights[appState.currentHead],
      false
    );

    // 步骤 7: 残差 + FFN
    clearElement(this.elements.attnOutputTable);
    clearElement(this.elements.normTable);
    clearElement(this.elements.ffnTable);

    renderStage(this.elements.attnOutputTable, '加权求和 (Attn Out)', tokens, state.attnOut, 'Attn');
    renderStage(this.elements.normTable, '残差 + LayerNorm', tokens, state.normOut, 'Norm');
    renderStage(this.elements.ffnTable, '前馈网络输出 (FFN)', tokens, state.ffnOut, 'FFN');
  }

  renderEmbeddingSection(tokens) {
    renderEmbeddingPanel(
      this.elements.embedTokenList,
      this.elements.embedMatrix,
      this.elements.embedVector,
      tokens,
      transformerState.embeddings,
      appState.selectedEmbedIndex,
      (idx) => {
        appState.selectedEmbedIndex = idx;
        this.renderEmbeddingSection(tokens);
      }
    );
  }

  renderPositionalSection(tokens) {
    const state = transformerState;

    clearElement(this.elements.posTokenList);
    clearElement(this.elements.posEmbedVec);
    clearElement(this.elements.posEncVec);
    clearElement(this.elements.posSumVec);
    clearElement(this.elements.posEquation);

    if (!tokens.length) return;

    if (appState.selectedPosIndex >= tokens.length) {
      appState.selectedPosIndex = 0;
    }

    // Token 选择器
    renderTokenList(
      this.elements.posTokenList,
      tokens,
      appState.selectedPosIndex,
      (idx) => {
        appState.selectedPosIndex = idx;
        this.renderPositionalSection(tokens);
      }
    );

    const embVec = state.embeddings[appState.selectedPosIndex];
    const posVec = state.posEnc[appState.selectedPosIndex];
    const sumVec = state.summed[appState.selectedPosIndex];

    // 向量条
    this.elements.posEmbedVec.appendChild(createVectorBars(embVec));
    this.elements.posEncVec.appendChild(createVectorBars(posVec));
    this.elements.posSumVec.appendChild(createVectorBars(sumVec));

    // 公式
    renderPosFormula(this.elements.posEquation, appState.selectedPosIndex, embVec, posVec, sumVec);
  }

  renderQKVSection(tokens) {
    const { q, k, v } = transformerState.getQKV(appState.currentHead);
    renderQKVTable(this.elements.qkvTable, tokens, q, k, v);
  }

  renderMatrixSection() {
    const state = transformerState;
    const tokens = state.tokens;

    if (!tokens.length) return;

    if (appState.selectedTokenIndex >= tokens.length) {
      appState.selectedTokenIndex = 0;
    }

    // Token 选择器
    clearElement(this.elements.matTokenList);
    renderTokenList(
      this.elements.matTokenList,
      tokens,
      appState.selectedTokenIndex,
      (idx) => {
        appState.selectedTokenIndex = idx;
        this.renderMatrixSection();
      }
    );

    const { wq, wk, wv } = state.getWeights(appState.currentHead);
    const weightMap = { Q: wq, K: wk, V: wv };
    const outputMap = {
      Q: state.q[appState.currentHead],
      K: state.k[appState.currentHead],
      V: state.v[appState.currentHead]
    };

    const weight = weightMap[appState.selectedType];
    const output = outputMap[appState.selectedType][appState.selectedTokenIndex];
    const inputVec = state.summed[appState.selectedTokenIndex];
    const lower = appState.selectedType.toLowerCase();

    this.elements.matWeightTitle.textContent = `权重矩阵 W${lower}`;
    this.elements.matOutputTitle.textContent = `输出向量 ${appState.selectedType}`;

    renderVectorGrid(this.elements.matInput, inputVec, 'x');
    renderMatrixGrid(this.elements.matWeight, weight);
    renderVectorGrid(this.elements.matOutput, output, lower);
    renderFormulaLines(this.elements.matFormula, inputVec, weight, appState.selectedType);

    this.updateTypeButtons();
  }

  updateTypeButtons() {
    this.elements.qkvButtons.forEach(btn => {
      btn.classList.toggle('active', btn.dataset.type === appState.selectedType);
    });
  }

  bindEvents() {
    // 运行按钮
    this.elements.runBtn.addEventListener('click', () => this.run());

    // 输入框
    this.elements.input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        this.run();
      }
    });

    let inputTimer = null;
    this.elements.input.addEventListener('input', () => {
      clearTimeout(inputTimer);
      inputTimer = setTimeout(() => this.run(), 120);
    });

    // 示例 chips
    this.elements.chips.forEach(chip => {
      chip.addEventListener('click', () => {
        this.elements.input.value = chip.dataset.value || '';
        this.run();
      });
    });

    // Q/K/V 按钮
    this.elements.qkvButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        appState.selectedType = btn.dataset.type || 'Q';
        this.renderMatrixSection();
      });
    });

    // 步骤卡片滚动动画
    document.querySelectorAll('.step-card').forEach(card => {
      addScrollAnimation(card, 'animate-in');
    });
  }
}

/**
 * 初始化深色模式切换
 */
export function initDarkMode() {
  const toggle = document.getElementById('darkModeToggle');
  if (!toggle) return;

  toggle.addEventListener('click', () => {
    appState.toggleDarkMode();
    toggle.innerHTML = '';
    toggle.appendChild(svgIcon(
      appState.darkMode ? ICONS.sun : ICONS.moon,
      'icon'
    ));
  });
}

/**
 * 初始化语言切换
 */
export function initLanguageSwitch() {
  const switchBtn = document.getElementById('langSwitch');
  if (!switchBtn) return;

  switchBtn.addEventListener('click', () => {
    const newLang = appState.lang === 'zh' ? 'en' : 'zh';
    appState.setLanguage(newLang);
    switchBtn.textContent = newLang === 'zh' ? 'EN' : '中文';
  });
}

/**
 * 初始化注意力头选择器
 */
export function initHeadSelector(ui) {
  const container = document.getElementById('headSelector');
  if (!container) return;

  clearElement(container);

  for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
    const btn = button(
      `head-btn${h === appState.currentHead ? ' active' : ''}`,
      `Head ${h + 1}`,
      () => {
        appState.currentHead = h;
        container.querySelectorAll('.head-btn').forEach((b, i) => {
          b.classList.toggle('active', i === h);
        });
        ui.renderAll(transformerState.tokens);
        ui.renderMatrixSection();
      }
    );
    container.appendChild(btn);
  }
}

/**
 * 初始化导出功能
 */
export function initExport() {
  const exportBtn = document.getElementById('exportBtn');
  if (!exportBtn) return;

  exportBtn.addEventListener('click', async () => {
    // 使用 html2canvas 或简单的 JSON 导出
    const data = {
      tokens: transformerState.tokens,
      embeddings: transformerState.embeddings,
      attention: transformerState.weights,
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

/**
 * 初始化新手引导
 */
export function initTour() {
  const tourBtn = document.getElementById('tourBtn');
  if (!tourBtn) return;

  const steps = [
    { el: '#inputText', text: '在这里输入你想分析的句子' },
    { el: '#tokenList', text: '句子会被拆分成一个个 token' },
    { el: '#embedMatrix', text: '每个 token 对应一个向量' },
    { el: '#scoreMatrix', text: 'Q 和 K 计算相似度分数' },
    { el: '#attentionMatrix', text: '分数经过 softmax 变成权重' }
  ];

  let currentStep = 0;
  let overlay = null;

  const showStep = (index) => {
    if (index >= steps.length) {
      endTour();
      return;
    }

    const step = steps[index];
    const el = document.querySelector(step.el);
    if (!el) return;

    if (!overlay) {
      overlay = div('tour-overlay');
      document.body.appendChild(overlay);
    }

    // 移除之前的提示
    document.querySelectorAll('.tour-tooltip').forEach(t => t.remove());

    const tooltip = div('tour-tooltip');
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
      tooltip.style.left = `${rect.left}px`;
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
    appState.tourActive = false;
    currentStep = 0;
  };

  tourBtn.addEventListener('click', () => {
    if (appState.tourActive) {
      endTour();
    } else {
      appState.tourActive = true;
      currentStep = 0;
      showStep(0);
    }
  });
}

/**
 * 初始化测验模式
 */
export function initQuizMode(ui) {
  const quizBtn = document.getElementById('quizBtn');
  if (!quizBtn) return;

  quizBtn.addEventListener('click', () => {
    appState.toggleQuizMode();
    quizBtn.classList.toggle('active', appState.quizMode);

    if (appState.quizMode) {
      // 隐藏数值，显示输入框让用户预测
      document.querySelectorAll('.vec-val').forEach(el => {
        el.dataset.original = el.textContent;
        el.textContent = '?';
        el.classList.add('quiz-hidden');
      });
    } else {
      // 恢复数值
      document.querySelectorAll('.quiz-hidden').forEach(el => {
        el.textContent = el.dataset.original;
        el.classList.remove('quiz-hidden');
      });
    }
  });
}
