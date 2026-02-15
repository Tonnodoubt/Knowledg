/**
 * @fileoverview 数学工具函数
 */

/**
 * 向量点积
 * @param {number[]} a
 * @param {number[]} b
 * @returns {number}
 */
export function dot(a, b) {
  return a.reduce((sum, v, i) => sum + v * b[i], 0);
}

/**
 * 向量加法
 * @param {number[]} a
 * @param {number[]} b
 * @returns {number[]}
 */
export function addVec(a, b) {
  return a.map((v, i) => v + b[i]);
}

/**
 * 向量减法
 * @param {number[]} a
 * @param {number[]} b
 * @returns {number[]}
 */
export function subVec(a, b) {
  return a.map((v, i) => v - b[i]);
}

/**
 * 矩阵向量乘法
 * @param {number[][]} matrix
 * @param {number[]} vec
 * @returns {number[]}
 */
export function matVec(matrix, vec) {
  return matrix.map(row => dot(row, vec));
}

/**
 * ReLU 激活函数
 * @param {number[]} vec
 * @returns {number[]}
 */
export function relu(vec) {
  return vec.map(v => (v > 0 ? v : 0));
}

/**
 * Layer Normalization
 * @param {number[]} vec
 * @returns {number[]}
 */
export function layerNorm(vec) {
  const mean = vec.reduce((sum, v) => sum + v, 0) / vec.length;
  const variance = vec.reduce((sum, v) => sum + (v - mean) * (v - mean), 0) / vec.length;
  const denom = Math.sqrt(variance + 1e-5);
  return vec.map(v => (v - mean) / denom);
}

/**
 * Softmax 函数
 * @param {number[]} arr
 * @param {number} temperature - 温度参数
 * @returns {number[]}
 */
export function softmax(arr, temperature = 1.0) {
  const scaled = arr.map(v => v / temperature);
  const max = Math.max(...scaled);
  const exp = scaled.map(v => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0) || 1;
  return exp.map(v => v / sum);
}

/**
 * 字符串哈希（用于生成确定性随机数种子）
 * @param {string} str
 * @returns {number}
 */
export function hashString(str) {
  let hash = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = (hash + (hash << 1) + (hash << 4) + (hash << 7) + (hash << 8) + (hash << 24)) >>> 0;
  }
  return hash >>> 0;
}

/**
 * 带种子的伪随机数生成器
 * @param {number} seed
 * @returns {() => number}
 */
export function seededRandom(seed) {
  let x = seed || 123456789;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>> 0) / 4294967296;
  };
}

/**
 * 限制数值范围
 * @param {number} value
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
export function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

/**
 * 格式化数字显示
 * @param {number} value
 * @param {number} decimals
 * @returns {string}
 */
export function formatNumber(value, decimals = 2) {
  return value.toFixed(decimals);
}
