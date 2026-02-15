/**
 * @fileoverview Transformer Encoder 核心计算逻辑
 */

import { CONFIG } from '../config.js';
import {
  dot,
  addVec,
  matVec,
  relu,
  layerNorm,
  softmax,
  hashString,
  seededRandom
} from '../utils/math.js';

/**
 * 创建权重矩阵
 * @param {string} tag - 矩阵标识
 * @param {number} rows - 行数
 * @param {number} cols - 列数
 * @returns {number[][]}
 */
export function createWeightMatrix(tag, rows = CONFIG.DIM, cols = CONFIG.DIM) {
  const rand = seededRandom(hashString(`W_${tag}`));
  const matrix = [];
  for (let i = 0; i < rows; i += 1) {
    const row = [];
    for (let j = 0; j < cols; j += 1) {
      row.push((rand() * 2 - 1) * 0.8);
    }
    matrix.push(row);
  }
  return matrix;
}

/**
 * 获取 token 的 embedding 向量
 * @param {string} token
 * @returns {number[]}
 */
export function getEmbedding(token) {
  const rand = seededRandom(hashString(token));
  return Array.from({ length: CONFIG.DIM }, () => (rand() * 2 - 1) * 0.9);
}

/**
 * 计算位置编码
 * @param {number} pos - 位置索引
 * @param {number} dim - 向量维度
 * @returns {number[]}
 */
export function positionalEncoding(pos, dim = CONFIG.DIM) {
  const vec = [];
  for (let i = 0; i < dim; i += 1) {
    const denom = Math.pow(10000, (2 * Math.floor(i / 2)) / dim);
    const angle = pos / denom;
    vec.push(i % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
  }
  return vec;
}

/**
 * 分词
 * @param {string} text
 * @returns {{ tokens: string[], warning: string }}
 */
export function tokenize(text) {
  const raw = text.trim();
  if (!raw) {
    return { tokens: CONFIG.DEFAULT_INPUT.split(' '), warning: '' };
  }
  let tokens = raw.split(/\s+/).filter(Boolean);
  let warning = '';
  if (tokens.length > CONFIG.MAX_TOKENS) {
    tokens = tokens.slice(0, CONFIG.MAX_TOKENS);
    warning = `已截断为前 ${CONFIG.MAX_TOKENS} 个词。`;
  }
  return { tokens, warning };
}

/**
 * Transformer Encoder 状态
 */
export class TransformerState {
  constructor() {
    this.tokens = [];
    this.embeddings = [];
    this.posEnc = [];
    this.summed = [];

    // 多头注意力
    this.heads = [];

    // 每个头的 Q/K/V
    this.q = [];
    this.k = [];
    this.v = [];

    // 注意力分数和权重
    this.scores = [];
    this.weights = [];

    // 残差和归一化
    this.attnOut = [];
    this.residual = [];
    this.normOut = [];
    this.ffnOut = [];

    // 权重矩阵
    this.initWeights();
  }

  initWeights() {
    // 为每个注意力头创建权重矩阵
    this.WQ = [];
    this.WK = [];
    this.WV = [];

    for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
      this.WQ.push(createWeightMatrix(`Q_H${h}`));
      this.WK.push(createWeightMatrix(`K_H${h}`));
      this.WV.push(createWeightMatrix(`V_H${h}`));
    }

    // FFN 权重
    this.W1 = createWeightMatrix('FF1', CONFIG.DIM * 2, CONFIG.DIM);
    this.W2 = createWeightMatrix('FF2', CONFIG.DIM, CONFIG.DIM * 2);
  }

  /**
   * 运行完整的前向传播
   * @param {string[]} tokens
   */
  forward(tokens) {
    this.tokens = tokens;

    // Embedding
    this.embeddings = tokens.map(getEmbedding);

    // 位置编码
    this.posEnc = tokens.map((_, idx) => positionalEncoding(idx));

    // Embedding + Position
    this.summed = this.embeddings.map((vec, idx) => addVec(vec, this.posEnc[idx]));

    // 多头注意力
    this.computeMultiHeadAttention();

    // 残差 + LayerNorm + FFN
    this.computeResidualAndFFN();
  }

  computeMultiHeadAttention() {
    const headDim = CONFIG.DIM / CONFIG.NUM_HEADS;
    const scale = Math.sqrt(headDim);

    // 初始化数组
    this.q = Array(CONFIG.NUM_HEADS).fill(null).map(() => []);
    this.k = Array(CONFIG.NUM_HEADS).fill(null).map(() => []);
    this.v = Array(CONFIG.NUM_HEADS).fill(null).map(() => []);
    this.scores = Array(CONFIG.NUM_HEADS).fill(null).map(() => []);
    this.weights = Array(CONFIG.NUM_HEADS).fill(null).map(() => []);

    // 对每个注意力头计算
    for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
      // Q/K/V 投影
      this.q[h] = this.summed.map(vec => matVec(this.WQ[h], vec));
      this.k[h] = this.summed.map(vec => matVec(this.WK[h], vec));
      this.v[h] = this.summed.map(vec => matVec(this.WV[h], vec));

      // 注意力分数
      this.scores[h] = this.q[h].map(qVec =>
        this.k[h].map(kVec => dot(qVec, kVec) / scale)
      );

      // Softmax 权重
      this.weights[h] = this.scores[h].map(row => softmax(row, CONFIG.TEMPERATURE));
    }
  }

  computeResidualAndFFN() {
    // 合并多头注意力输出
    this.attnOut = [];
    for (let t = 0; t < this.tokens.length; t++) {
      const combined = new Array(CONFIG.DIM).fill(0);

      for (let h = 0; h < CONFIG.NUM_HEADS; h++) {
        const headOut = new Array(CONFIG.DIM).fill(0);
        this.weights[h][t].forEach((w, j) => {
          this.v[h][j].forEach((val, d) => {
            headOut[d] += w * val;
          });
        });

        // 简化：直接相加（实际应该拼接后再投影）
        headOut.forEach((val, d) => {
          combined[d] += val / CONFIG.NUM_HEADS;
        });
      }

      this.attnOut.push(combined);
    }

    // 残差连接
    this.residual = this.attnOut.map((vec, idx) => addVec(vec, this.summed[idx]));

    // LayerNorm
    this.normOut = this.residual.map(layerNorm);

    // FFN
    this.ffnOut = this.normOut.map(vec => matVec(this.W2, relu(matVec(this.W1, vec))));
  }

  /**
   * 获取指定头的 Q/K/V
   * @param {number} headIndex
   * @returns {{ q: number[][], k: number[][], v: number[][] }}
   */
  getQKV(headIndex = 0) {
    return {
      q: this.q[headIndex] || [],
      k: this.k[headIndex] || [],
      v: this.v[headIndex] || []
    };
  }

  /**
   * 获取指定头的权重矩阵
   * @param {number} headIndex
   * @returns {{ wq: number[][], wk: number[][], wv: number[][] }}
   */
  getWeights(headIndex = 0) {
    return {
      wq: this.WQ[headIndex],
      wk: this.WK[headIndex],
      wv: this.WV[headIndex]
    };
  }
}

// 创建单例状态
export const transformerState = new TransformerState();
