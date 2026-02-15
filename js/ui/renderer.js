/**
 * @fileoverview 渲染函数
 */

import { CONFIG } from '../config.js';
import { formatNumber } from '../utils/math.js';
import { clearElement, createElement, div, span, button } from '../utils/dom.js';

/**
 * 创建向量条形图
 * @param {number[]} vec
 * @param {boolean} animated
 * @returns {HTMLElement}
 */
export function createVectorBars(vec, animated = true) {
  const wrapper = div('vector-bars');
  wrapper.style.setProperty('--dim', vec.length);

  vec.forEach((value, idx) => {
    const cell = div('vec-cell');

    const bar = div(`vec-bar ${value >= 0 ? 'pos' : 'neg'}`);
    const width = Math.min(100, Math.abs(value) * 100);
    bar.style.width = `${width}%`;

    if (animated) {
      bar.style.transition = `width ${CONFIG.ANIMATION_DURATION}ms ease-out`;
      bar.style.width = '0%';
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          bar.style.width = `${width}%`;
        });
      });
    }

    const val = span('vec-val', formatNumber(value));
    cell.appendChild(bar);
    cell.appendChild(val);
    wrapper.appendChild(cell);
  });

  return wrapper;
}

/**
 * 创建矩阵单元格
 * @param {number} value
 * @param {boolean} withLabel
 * @param {string} labelText
 * @returns {HTMLElement}
 */
export function createMatrixCell(value, withLabel = false, labelText = '') {
  const cell = div(`matrix-cell ${value >= 0 ? 'pos' : 'neg'}`);

  if (withLabel) {
    const dim = span('dim', labelText);
    const val = span('val', formatNumber(value));
    cell.appendChild(dim);
    cell.appendChild(val);
  } else {
    cell.textContent = formatNumber(value);
  }

  return cell;
}

/**
 * 渲染矩阵网格
 * @param {HTMLElement} container
 * @param {number[][]} matrix
 */
export function renderMatrixGrid(container, matrix) {
  clearElement(container);
  const grid = div('matrix-grid');
  grid.style.setProperty('--cols', matrix[0]?.length || CONFIG.DIM);

  matrix.forEach(row => {
    row.forEach(value => {
      grid.appendChild(createMatrixCell(value));
    });
  });

  container.appendChild(grid);
}

/**
 * 渲染向量网格
 * @param {HTMLElement} container
 * @param {number[]} vec
 * @param {string} prefix
 */
export function renderVectorGrid(container, vec, prefix) {
  clearElement(container);
  const grid = div('matrix-grid vector');
  grid.style.setProperty('--cols', '1');

  vec.forEach((value, idx) => {
    grid.appendChild(createMatrixCell(value, true, `${prefix}${idx + 1}`));
  });

  container.appendChild(grid);
}

/**
 * 渲染 token 列表
 * @param {HTMLElement} container
 * @param {string[]} tokens
 * @param {number} [selectedIndex]
 * @param {Function} [onSelect]
 */
export function renderTokenList(container, tokens, selectedIndex = -1, onSelect = null) {
  clearElement(container);
  const list = div('token-list');

  tokens.forEach((token, idx) => {
    const pill = createElement('button', {
      className: `token-pill token-select${idx === selectedIndex ? ' active' : ''}`,
      type: 'button'
    }, [
      token,
      span('token-index', `#${idx}`)
    ]);

    if (onSelect) {
      pill.addEventListener('click', () => onSelect(idx));
    }

    list.appendChild(pill);
  });

  container.appendChild(list);
}

/**
 * 渲染注意力矩阵
 * @param {HTMLElement} container
 * @param {string[]} tokens
 * @param {number[][]} matrix
 * @param {boolean} isScore - 是否是分数矩阵
 */
export function renderAttentionMatrix(container, tokens, matrix, isScore = false) {
  clearElement(container);

  const wrap = div('attention-wrap');
  const grid = div('attention-grid');
  grid.style.setProperty('--cols', String(tokens.length + 1));

  // 空白左上角
  grid.appendChild(div('attn-header'));

  // 列标题
  tokens.forEach(token => {
    grid.appendChild(div('attn-header', token));
  });

  // 数据行
  matrix.forEach((row, rowIndex) => {
    // 行标题
    grid.appendChild(div('attn-row-header', tokens[rowIndex]));

    const max = Math.max(...row);
    const maxAbs = Math.max(...row.map(v => Math.abs(v)), 0.001);

    row.forEach(value => {
      const cell = div(isScore ? 'score-cell' : 'attn-cell');

      if (isScore) {
        const intensity = 0.15 + (Math.abs(value) / maxAbs) * 0.7;
        const color = value >= 0
          ? `rgba(11, 143, 123, ${intensity})`
          : `rgba(231, 111, 81, ${intensity})`;
        cell.style.background = color;
      } else {
        const intensity = 0.15 + value * 0.7;
        cell.style.background = `rgba(11, 143, 123, ${intensity})`;
      }

      cell.textContent = formatNumber(value);

      if (value === max) {
        cell.classList.add('max');
      }

      grid.appendChild(cell);
    });
  });

  wrap.appendChild(grid);
  container.appendChild(wrap);
}

/**
 * 渲染向量表格
 * @param {HTMLElement} container
 * @param {string[]} tokens
 * @param {number[][]} vectors
 * @param {string} label
 */
export function renderVectorTable(container, tokens, vectors, label) {
  clearElement(container);
  const table = div('vector-table');

  tokens.forEach((token, idx) => {
    const row = div('vector-row');

    const labelEl = div('vector-label', `${label} · ${token}`);
    row.appendChild(labelEl);

    row.appendChild(createVectorBars(vectors[idx]));
    table.appendChild(row);
  });

  container.appendChild(table);
}

/**
 * 渲染 Embedding 查表面板
 * @param {HTMLElement} tokenListEl
 * @param {HTMLElement} matrixEl
 * @param {HTMLElement} vectorEl
 * @param {string[]} tokens
 * @param {number[][]} embeddings
 * @param {number} selectedIndex
 * @param {Function} onSelect
 */
export function renderEmbeddingPanel(tokenListEl, matrixEl, vectorEl, tokens, embeddings, selectedIndex, onSelect) {
  clearElement(tokenListEl);
  clearElement(matrixEl);
  clearElement(vectorEl);

  if (!tokens.length) return;

  // Token 选择器
  renderTokenList(tokenListEl, tokens, selectedIndex, onSelect);

  // Embedding 矩阵
  const grid = div('embed-matrix');
  grid.style.setProperty('--dim', String(embeddings[0].length));

  tokens.forEach((token, rowIdx) => {
    const label = div(`embed-row-label${rowIdx === selectedIndex ? ' selected' : ''}`, `${token} (#${rowIdx})`);
    grid.appendChild(label);

    embeddings[rowIdx].forEach(value => {
      const cell = div(`embed-cell ${value >= 0 ? 'pos' : 'neg'}${rowIdx === selectedIndex ? ' selected' : ''}`, formatNumber(value));
      grid.appendChild(cell);
    });
  });

  matrixEl.appendChild(grid);

  // 选中的向量
  renderVectorGrid(vectorEl, embeddings[selectedIndex], 'e');
}

/**
 * 渲染 Q/K/V 表格
 * @param {HTMLElement} container
 * @param {string[]} tokens
 * @param {number[][]} q
 * @param {number[][]} k
 * @param {number[][]} v
 */
export function renderQKVTable(container, tokens, q, k, v) {
  clearElement(container);

  // 表头
  const head = div('qkv-head');
  ['Q', 'K', 'V'].forEach(label => {
    head.appendChild(div('', label));
  });
  container.appendChild(head);

  // 数据行
  tokens.forEach((token, idx) => {
    const row = div('qkv-row');

    const labelEl = div('vector-label', token);
    row.appendChild(labelEl);

    const columns = div('qkv-columns');
    columns.appendChild(createVectorBars(q[idx]));
    columns.appendChild(createVectorBars(k[idx]));
    columns.appendChild(createVectorBars(v[idx]));
    row.appendChild(columns);

    container.appendChild(row);
  });
}

/**
 * 渲染公式行
 * @param {HTMLElement} container
 * @param {number[]} inputVec
 * @param {number[][]} weight
 * @param {string} label
 */
export function renderFormulaLines(container, inputVec, weight, label) {
  clearElement(container);

  weight.forEach((row, i) => {
    const parts = row.map((value, j) => `${formatNumber(value)}×${formatNumber(inputVec[j])}`);
    const sum = row.reduce((s, v, j) => s + v * inputVec[j], 0);

    const line = div('formula-line');
    line.innerHTML = `<span>${label}${i + 1} = ${parts.join(' + ')}</span><strong>= ${formatNumber(sum)}</strong>`;
    container.appendChild(line);
  });
}

/**
 * 渲染位置编码公式
 * @param {HTMLElement} container
 * @param {number} posIndex
 * @param {number[]} embVec
 * @param {number[]} posVec
 * @param {number[]} sumVec
 */
export function renderPosFormula(container, posIndex, embVec, posVec, sumVec) {
  clearElement(container);

  const dim = embVec.length;

  // 位置编码标题
  const titlePos = div('formula-title', `位置编码 (pos=${posIndex})`);
  container.appendChild(titlePos);

  // 位置编码公式
  posVec.forEach((val, idx) => {
    const i = Math.floor(idx / 2);
    const powerText = `${2 * i}/${dim}`;
    const func = idx % 2 === 0 ? 'sin' : 'cos';

    const line = div('formula-line');
    line.innerHTML = `<span>p${idx + 1} = ${func}(${posIndex} / 10000^(${powerText}))</span><strong>= ${formatNumber(val)}</strong>`;
    container.appendChild(line);
  });

  // 向量相加标题
  const titleSum = div('formula-title', '向量相加');
  container.appendChild(titleSum);

  // 相加公式
  embVec.forEach((val, idx) => {
    const line = div('formula-line');
    line.innerHTML = `<span>e${idx + 1} + p${idx + 1} = ${formatNumber(val)} + ${formatNumber(posVec[idx])}</span><strong>= ${formatNumber(sumVec[idx])}</strong>`;
    container.appendChild(line);
  });
}

/**
 * 渲染阶段输出
 * @param {HTMLElement} container
 * @param {string} title
 * @param {string[]} tokens
 * @param {number[][]} vectors
 * @param {string} label
 */
export function renderStage(container, title, tokens, vectors, label) {
  const stage = div('stage');

  const stageTitle = div('stage-title', title);
  stage.appendChild(stageTitle);

  const content = div('');
  renderVectorTable(content, tokens, vectors, label);
  stage.appendChild(content.querySelector('.vector-table'));

  container.appendChild(stage);
}
