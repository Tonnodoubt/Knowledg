/**
 * Micrograd 可视化 - JavaScript 实现
 * 基于 Karpathy 的 micrograd 项目
 */

(function() {
  'use strict';

  // ==================== Value 类 ====================
  class Value {
    constructor(data, _children = [], _op = '') {
      this.data = data;
      this.grad = 0;
      this._backward = () => {};
      this._prev = new Set(_children);
      this._op = _op;
      this.label = '';
    }

    toString() {
      return `Value(data=${this.data.toFixed(4)}, grad=${this.grad.toFixed(4)})`;
    }

    setLabel(label) {
      this.label = label;
      return this;
    }

    __add__(other) {
      other = other instanceof Value ? other : new Value(other);
      const out = new Value(this.data + other.data, [this, other], '+');

      const _backward = () => {
        this.grad += out.grad;
        other.grad += out.grad;
      };
      out._backward = _backward;

      return out;
    }

    __sub__(other) {
      other = other instanceof Value ? other : new Value(other);
      const out = new Value(this.data - other.data, [this, other], '-');

      const _backward = () => {
        this.grad += out.grad;
        other.grad -= out.grad;
      };
      out._backward = _backward;

      return out;
    }

    __mul__(other) {
      other = other instanceof Value ? other : new Value(other);
      const out = new Value(this.data * other.data, [this, other], '*');

      const _backward = () => {
        this.grad += other.data * out.grad;
        other.grad += this.data * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    __truediv__(other) {
      other = other instanceof Value ? other : new Value(other);
      const out = new Value(this.data / other.data, [this, other], '/');

      const _backward = () => {
        this.grad += (1 / other.data) * out.grad;
        other.grad += (-this.data / (other.data * other.data)) * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    __neg__() {
      return this.__mul__(new Value(-1));
    }

    __radd__(other) {
      return this.__add__(other);
    }

    __rmul__(other) {
      return this.__mul__(other);
    }

    relu() {
      const out = new Value(Math.max(0, this.data), [this], 'ReLU');

      const _backward = () => {
        this.grad += (out.data > 0 ? 1 : 0) * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    tanh() {
      const x = this.data;
      const t = (Math.exp(2 * x) - 1) / (Math.exp(2 * x) + 1);
      const out = new Value(t, [this], 'tanh');

      const _backward = () => {
        this.grad += (1 - t * t) * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    exp() {
      const x = this.data;
      const out = new Value(Math.exp(x), [this], 'exp');

      const _backward = () => {
        this.grad += out.data * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    pow(other) {
      other = other instanceof Value ? other : new Value(other);
      const out = new Value(Math.pow(this.data, other.data), [this, other], '**');

      const _backward = () => {
        this.grad += other.data * Math.pow(this.data, other.data - 1) * out.grad;
        other.grad += Math.pow(this.data, other.data) * Math.log(this.data) * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    sigmoid() {
      const x = this.data;
      const s = 1 / (1 + Math.exp(-x));
      const out = new Value(s, [this], 'σ');

      const _backward = () => {
        this.grad += s * (1 - s) * out.grad;
      };
      out._backward = _backward;

      return out;
    }

    backward() {
      // 拓扑排序
      const topo = [];
      const visited = new Set();

      const buildTopo = (v) => {
        if (!visited.has(v)) {
          visited.add(v);
          for (const child of v._prev) {
            buildTopo(child);
          }
          topo.push(v);
        }
      };

      buildTopo(this);

      // 初始化输出梯度为 1
      this.grad = 1;

      // 反向传播
      for (let i = topo.length - 1; i >= 0; i--) {
        topo[i]._backward();
      }
    }
  }

  // ==================== 神经网络模块 ====================
  class Neuron {
    constructor(nin, nonlin = true) {
      this.w = [];
      for (let i = 0; i < nin; i++) {
        this.w.push(new Value(Math.random() * 2 - 1));
      }
      this.b = new Value(0);
      this.nonlin = nonlin;
    }

    call(x) {
      let act = this.b;
      for (let i = 0; i < this.w.length; i++) {
        act = act.__add__(this.w[i].__mul__(x[i]));
      }
      return this.nonlin ? act.tanh() : act;
    }

    parameters() {
      return [...this.w, this.b];
    }
  }

  class Layer {
    constructor(nin, nout, nonlin = true) {
      this.neurons = [];
      for (let i = 0; i < nout; i++) {
        this.neurons.push(new Neuron(nin, nonlin && i < nout - 1));
      }
    }

    call(x) {
      const out = this.neurons.map(n => n.call(x));
      return out.length === 1 ? out[0] : out;
    }

    parameters() {
      return this.neurons.flatMap(n => n.parameters());
    }
  }

  class MLP {
    constructor(nin, nouts) {
      const sz = [nin, ...nouts];
      this.layers = [];
      for (let i = 0; i < nouts.length; i++) {
        this.layers.push(new Layer(sz[i], sz[i + 1], i < nouts.length - 1));
      }
    }

    call(x) {
      for (const layer of this.layers) {
        x = layer.call(x);
      }
      return x;
    }

    parameters() {
      return this.layers.flatMap(l => l.parameters());
    }

    zeroGrad() {
      for (const p of this.parameters()) {
        p.grad = 0;
      }
    }
  }

  // ==================== 计算图可视化 ====================
  function trace(root) {
    const nodes = new Set();
    const edges = new Set();

    const build = (v) => {
      if (!nodes.has(v)) {
        nodes.add(v);
        for (const child of v._prev) {
          edges.add([child, v]);
          build(child);
        }
      }
    };

    build(root);
    return { nodes, edges };
  }

  function drawGraph(root, container, options = {}) {
    const { showGrad = false, highlightNode = null } = options;
    const { nodes, edges } = trace(root);

    // 计算布局
    const levels = {};
    const nodeArray = Array.from(nodes);

    // 简单的层级布局
    function assignLevels(node, level) {
      if (levels[node] === undefined || levels[node] < level) {
        levels[node] = level;
      }
      for (const child of node._prev) {
        assignLevels(child, level - 1);
      }
    }
    assignLevels(root, 0);

    // 找到最大层级
    let maxLevel = 0;
    let minLevel = 0;
    for (const level of Object.values(levels)) {
      maxLevel = Math.max(maxLevel, level);
      minLevel = Math.min(minLevel, level);
    }

    // 计算位置
    const positions = {};
    const levelCounts = {};
    const levelIndex = {};

    for (const node of nodeArray) {
      const level = levels[node];
      levelCounts[level] = (levelCounts[level] || 0) + 1;
    }

    for (const node of nodeArray) {
      const level = levels[node];
      levelIndex[level] = (levelIndex[level] || 0);
      const count = levelCounts[level];
      const idx = levelIndex[level]++;

      // 计算位置
      const x = 100 + (level - minLevel) * 150;
      const totalHeight = (count - 1) * 80;
      const y = 200 - totalHeight / 2 + idx * 80;

      positions[node] = { x, y };
    }

    // 创建 SVG
    const width = Math.max(800, (maxLevel - minLevel + 1) * 150 + 200);
    const height = 400;

    let svg = `<svg class="graph-svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`;

    // 绘制边
    for (const [from, to] of edges) {
      const p1 = positions[from];
      const p2 = positions[to];
      svg += `<path class="graph-edge" d="M${p1.x + 20},${p1.y} C${p1.x + 60},${p1.y} ${p2.x - 60},${p2.y} ${p2.x - 20},${p2.y}" />`;
    }

    // 绘制节点
    for (const node of nodeArray) {
      const pos = positions[node];
      const isInput = node._prev.size === 0;
      const isOutput = node === root;
      const isHighlight = highlightNode === node;

      let nodeClass = 'node-circle';
      if (isInput) nodeClass += ' input';
      if (isOutput) nodeClass += ' output';
      if (isHighlight) nodeClass += ' grad-highlight';

      svg += `<g class="graph-node" transform="translate(${pos.x}, ${pos.y})">`;
      svg += `<ellipse class="${nodeClass}" rx="35" ry="25" />`;

      // 节点标签
      const label = node.label || node._op || 'v';
      const dataStr = node.data.toFixed(2);

      svg += `<text class="node-label" y="-8">${label}</text>`;
      svg += `<text class="node-text" y="4">data: ${dataStr}</text>`;

      if (showGrad && node.grad !== 0) {
        svg += `<text class="node-grad" y="16">grad: ${node.grad.toFixed(4)}</text>`;
      }

      svg += '</g>';
    }

    svg += '</svg>';
    container.innerHTML = svg;
  }

  // ==================== 演示 1: 简单表达式 ====================
  let currentExpr = null;

  function buildSimpleExpr() {
    const exprType = document.getElementById('exprSelect').value;
    const a = parseFloat(document.getElementById('valA').value);
    const b = parseFloat(document.getElementById('valB').value);
    const c = parseFloat(document.getElementById('valC').value);
    const d = parseFloat(document.getElementById('valD').value);

    const va = new Value(a).setLabel('a');
    const vb = new Value(b).setLabel('b');
    const vc = new Value(c).setLabel('c');
    const vd = new Value(d).setLabel('d');

    let y;
    let codeText;

    switch (exprType) {
      case 'simple':
        y = va.__add__(vb).setLabel('y');
        codeText = `a = Value(${a})
b = Value(${b})
y = a + b  # = ${y.data.toFixed(4)}`;
        break;
      case 'multiply':
        y = va.__mul__(vb).setLabel('y');
        codeText = `a = Value(${a})
b = Value(${b})
y = a * b  # = ${y.data.toFixed(4)}`;
        break;
      case 'complex':
        // y = (a + b) * c
        const vsum = va.__add__(vb).setLabel('d');
        y = vsum.__mul__(vc).setLabel('y');
        codeText = `a = Value(${a})
b = Value(${b})
c = Value(${c})
d = a + b          # d = ${vsum.data.toFixed(4)}
y = d * c          # y = ${y.data.toFixed(4)}`;
        break;
      case 'deep':
        // y = ((a * b) + c) * d
        const vprod = va.__mul__(vb).setLabel('e');
        const vsum2 = vprod.__add__(vc).setLabel('f');
        y = vsum2.__mul__(vd).setLabel('y');
        codeText = `a = Value(${a})
b = Value(${b})
c = Value(${c})
d = Value(${d})
e = a * b          # e = ${vprod.data.toFixed(4)}
f = e + c          # f = ${vsum2.data.toFixed(4)}
y = f * d          # y = ${y.data.toFixed(4)}`;
        break;
    }

    currentExpr = y;
    document.getElementById('exprCode').textContent = codeText;

    const graphContainer = document.getElementById('simpleGraph');
    drawGraph(y, graphContainer);

    // 启用反向传播按钮
    document.getElementById('forwardBtn').disabled = false;
  }

  // ==================== 演示 2: 反向传播 ====================
  let backpropStep = 0;
  let backpropNodes = [];

  function forwardPass() {
    if (!currentExpr) {
      buildSimpleExpr();
    }

    const graphContainer = document.getElementById('backpropGraph');
    drawGraph(currentExpr, graphContainer);

    // 准备反向传播
    backpropStep = 0;
    backpropNodes = [];

    // 收集拓扑排序的节点
    const visited = new Set();
    const collect = (v) => {
      if (!visited.has(v)) {
        visited.add(v);
        for (const child of v._prev) {
          collect(child);
        }
        backpropNodes.push(v);
      }
    };
    collect(currentExpr);

    document.getElementById('backwardBtn').disabled = false;
  }

  function backwardPass() {
    if (backpropNodes.length === 0) return;

    currentExpr.backward();

    const graphContainer = document.getElementById('backpropGraph');
    drawGraph(currentExpr, graphContainer, { showGrad: true });

    // 显示梯度详情
    const gradientDetail = document.getElementById('gradientDetail');
    const gradientList = document.getElementById('gradientList');
    if (gradientDetail && gradientList) {
      gradientDetail.style.display = 'block';

      // 收集所有节点的梯度信息
      const gradInfo = [];
      const visited = new Set();
      const collect = (v) => {
        if (!visited.has(v)) {
          visited.add(v);
          const label = v.label || v._op || 'v';
          gradInfo.push({
            label,
            data: v.data,
            grad: v.grad
          });
          for (const child of v._prev) {
            collect(child);
          }
        }
      };
      collect(currentExpr);

      // 生成解释
      let html = '';
      for (const info of gradInfo) {
        if (info.grad !== 0) {
          const interpretation = interpretGradient(info.label, info.grad);
          html += `<div class="gradient-item">
            <strong>∂y/∂${info.label}</strong> = <span class="grad-value">${info.grad.toFixed(4)}</span>
            <span class="grad-meaning">${interpretation}</span>
          </div>`;
        }
      }
      gradientList.innerHTML = html;
    }

    document.getElementById('backwardBtn').disabled = true;
  }

  function interpretGradient(label, grad) {
    // 提供梯度的人性化解释
    const absGrad = Math.abs(grad);
    const sign = grad > 0 ? '正' : '负';
    const effect = grad > 0 ? '增加' : '减少';

    if (absGrad < 0.001) {
      return `${label} 几乎不影响输出`;
    } else if (absGrad < 0.1) {
      return `${label} 每增加 0.1，输出${effect}约 ${(absGrad * 0.1).toFixed(4)}`;
    } else if (absGrad < 1) {
      return `${label} 每增加 0.1，输出${effect}约 ${(absGrad * 0.1).toFixed(3)}`;
    } else {
      return `${label} 每增加 0.01，输出${effect}约 ${(absGrad * 0.01).toFixed(3)}`;
    }
  }

  function resetBackprop() {
    currentExpr = null;
    backpropNodes = [];
    backpropStep = 0;

    document.getElementById('backpropGraph').innerHTML = '<div class="graph-placeholder">先在上方构建计算图，然后点击"前向传播"</div>';
    document.getElementById('forwardBtn').disabled = false;
    document.getElementById('backwardBtn').disabled = true;

    const gradientDetail = document.getElementById('gradientDetail');
    if (gradientDetail) {
      gradientDetail.style.display = 'none';
    }
  }

  // ==================== 演示 3: 神经元 ====================
  function updateNeuron() {
    const x1 = parseFloat(document.getElementById('neuronX1').value);
    const x2 = parseFloat(document.getElementById('neuronX2').value);
    const w1 = parseFloat(document.getElementById('neuronW1').value);
    const w2 = parseFloat(document.getElementById('neuronW2').value);
    const b = parseFloat(document.getElementById('neuronB').value);

    document.getElementById('neuronX1Val').textContent = x1.toFixed(1);
    document.getElementById('neuronX2Val').textContent = x2.toFixed(1);
    document.getElementById('neuronW1Val').textContent = w1.toFixed(1);
    document.getElementById('neuronW2Val').textContent = w2.toFixed(1);
    document.getElementById('neuronBVal').textContent = b.toFixed(1);

    // 计算
    const z = w1 * x1 + w2 * x2 + b;
    const output = Math.tanh(z);

    document.getElementById('zValue').textContent = z.toFixed(3);
    document.getElementById('outputValue').textContent = output.toFixed(4);

    // 绘制神经元可视化
    const container = document.getElementById('neuronViz');
    const width = 400;
    const height = 300;

    let svg = `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`;

    // 输入节点
    svg += `<circle cx="60" cy="100" r="25" fill="#fff" stroke="#3498db" stroke-width="2"/>`;
    svg += `<text x="60" y="100" text-anchor="middle" dominant-baseline="middle" font-size="12">x₁=${x1.toFixed(1)}</text>`;

    svg += `<circle cx="60" cy="200" r="25" fill="#fff" stroke="#3498db" stroke-width="2"/>`;
    svg += `<text x="60" y="200" text-anchor="middle" dominant-baseline="middle" font-size="12">x₂=${x2.toFixed(1)}</text>`;

    // 权重标签
    svg += `<text x="130" y="90" font-size="11" fill="#666">w₁=${w1.toFixed(1)}</text>`;
    svg += `<text x="130" y="210" font-size="11" fill="#666">w₂=${w2.toFixed(1)}</text>`;

    // 连接线
    svg += `<line x1="85" y1="100" x2="170" y2="150" stroke="#3498db" stroke-width="2"/>`;
    svg += `<line x1="85" y1="200" x2="170" y2="150" stroke="#3498db" stroke-width="2"/>`;

    // 神经元主体
    const intensity = (output + 1) / 2; // 0 到 1
    const fillColor = `rgba(11, 143, 123, ${0.1 + intensity * 0.4})`;

    svg += `<circle cx="200" cy="150" r="35" fill="${fillColor}" stroke="#0b8f7b" stroke-width="3"/>`;
    svg += `<text x="200" y="145" text-anchor="middle" font-size="11" font-weight="bold">z=${z.toFixed(2)}</text>`;
    svg += `<text x="200" y="160" text-anchor="middle" font-size="10" fill="#0b8f7b">tanh</text>`;

    // 偏置
    svg += `<text x="200" y="200" text-anchor="middle" font-size="11" fill="#666">+ b=${b.toFixed(1)}</text>`;

    // 输出连接
    svg += `<line x1="235" y1="150" x2="300" y2="150" stroke="#0b8f7b" stroke-width="2"/>`;

    // 输出节点
    svg += `<circle cx="330" cy="150" r="30" fill="#fff" stroke="#e76f51" stroke-width="2"/>`;
    svg += `<text x="330" y="145" text-anchor="middle" font-size="11">output</text>`;
    svg += `<text x="330" y="160" text-anchor="middle" font-size="12" font-weight="bold" fill="#e76f51">${output.toFixed(3)}</text>`;

    svg += '</svg>';
    container.innerHTML = svg;
  }

  // ==================== 演示 4: 神经网络训练 ====================
  let nn = null;
  let stepCount = 0;
  let lossHistory = [];

  const xorData = [
    [[0, 0], 0],
    [[0, 1], 1],
    [[1, 0], 1],
    [[1, 1], 0]
  ];

  function initNN() {
    nn = new MLP(2, [4, 1]);  // 固定使用 4 个隐藏神经元
    stepCount = 0;
    lossHistory = [];
    updateTrainingUI();
    drawLossChart();
    updatePredictions();
  }

  function trainStep() {
    if (!nn) initNN();

    const lr = parseFloat(document.getElementById('learningRate').value);

    // 前向传播
    const inputs = xorData.map(([x, _]) => [new Value(x[0]), new Value(x[1])]);
    const predictions = inputs.map(x => nn.call(x));

    // 计算损失 (MSE)
    let loss = new Value(0);
    for (let i = 0; i < 4; i++) {
      const target = xorData[i][1];
      const diff = predictions[i].__sub__(new Value(target));
      loss = loss.__add__(diff.__mul__(diff));
    }
    loss = loss.__mul__(new Value(0.25)); // 平均

    // 反向传播
    nn.zeroGrad();
    loss.backward();

    // 更新参数
    for (const p of nn.parameters()) {
      p.data -= lr * p.grad;
    }

    // 记录
    stepCount++;
    lossHistory.push(loss.data);

    updateTrainingUI();
    drawLossChart();
    updatePredictions();
  }

  async function train10Steps() {
    for (let i = 0; i < 10; i++) {
      trainStep();
      await new Promise(r => setTimeout(r, 30));
    }
  }

  async function trainAll() {
    for (let i = 0; i < 100; i++) {
      trainStep();
      if (i % 10 === 0) {
        await new Promise(r => setTimeout(r, 50));
      }
    }
  }

  function updateTrainingUI() {
    document.getElementById('stepCount').textContent = stepCount;
    const lastLoss = lossHistory.length > 0 ? lossHistory[lossHistory.length - 1] : '-';
    document.getElementById('currentLoss').textContent = typeof lastLoss === 'number' ? lastLoss.toFixed(6) : lastLoss;
  }

  function drawLossChart() {
    const canvas = document.getElementById('lossChart');
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, width, height);

    if (lossHistory.length < 2) {
      ctx.fillStyle = '#999';
      ctx.font = '14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('开始训练后显示损失曲线', width / 2, height / 2);
      return;
    }

    // 绘制网格
    ctx.strokeStyle = '#eee';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = (height - 40) * (i / 4) + 20;
      ctx.beginPath();
      ctx.moveTo(40, y);
      ctx.lineTo(width - 20, y);
      ctx.stroke();
    }

    // 计算范围
    const maxLoss = Math.max(...lossHistory);
    const minLoss = Math.min(...lossHistory);
    const range = maxLoss - minLoss || 1;

    // 绘制曲线
    ctx.strokeStyle = '#0b8f7b';
    ctx.lineWidth = 2;
    ctx.beginPath();

    for (let i = 0; i < lossHistory.length; i++) {
      const x = 40 + (i / (lossHistory.length - 1)) * (width - 60);
      const y = 20 + ((maxLoss - lossHistory[i]) / range) * (height - 40);

      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();

    // Y轴标签
    ctx.fillStyle = '#666';
    ctx.font = '10px sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(maxLoss.toFixed(4), 35, 24);
    ctx.fillText(minLoss.toFixed(4), 35, height - 16);
  }

  function updatePredictions() {
    if (!nn) return;

    const preds = xorData.map(([x, _]) => {
      const inputs = [new Value(x[0]), new Value(x[1])];
      const out = nn.call(inputs);
      return out.data;
    });

    // 更新预测值
    document.getElementById('pred00').textContent = preds[0].toFixed(4);
    document.getElementById('pred01').textContent = preds[1].toFixed(4);
    document.getElementById('pred10').textContent = preds[2].toFixed(4);
    document.getElementById('pred11').textContent = preds[3].toFixed(4);

    // 更新状态（正确/错误）
    const targets = [0, 1, 1, 0];
    const statusIds = ['status00', 'status01', 'status10', 'status11'];

    for (let i = 0; i < 4; i++) {
      const statusEl = document.getElementById(statusIds[i]);
      const pred = preds[i];
      const target = targets[i];
      const isCorrect = Math.abs(pred - target) < 0.1;

      if (statusEl) {
        if (isCorrect) {
          statusEl.innerHTML = '<span style="color: #0b8f7b;">✓ 正确</span>';
        } else {
          statusEl.innerHTML = '<span style="color: #e74c3c;">✗ 错误</span>';
        }
      }
    }
  }

  // ==================== 事件绑定 ====================
  function init() {
    // 演示 1
    document.getElementById('buildGraphBtn').addEventListener('click', buildSimpleExpr);
    document.getElementById('exprSelect').addEventListener('change', buildSimpleExpr);

    // 演示 2
    document.getElementById('forwardBtn').addEventListener('click', forwardPass);
    document.getElementById('backwardBtn').addEventListener('click', backwardPass);
    document.getElementById('resetBtn').addEventListener('click', resetBackprop);

    // 演示 3
    ['neuronX1', 'neuronX2', 'neuronW1', 'neuronW2', 'neuronB'].forEach(id => {
      document.getElementById(id).addEventListener('input', updateNeuron);
    });

    // 演示 4
    document.getElementById('learningRate').addEventListener('input', () => {
      document.getElementById('lrValue').textContent = document.getElementById('learningRate').value;
    });

    document.getElementById('trainStepBtn').addEventListener('click', trainStep);
    document.getElementById('train10Btn').addEventListener('click', train10Steps);
    document.getElementById('trainAllBtn').addEventListener('click', trainAll);
    document.getElementById('resetNetBtn').addEventListener('click', initNN);

    // 代码标签页
    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.code-panel').forEach(p => p.classList.remove('active'));

        btn.classList.add('active');
        document.getElementById(btn.dataset.tab + 'Code').classList.add('active');
      });
    });

    // 初始化
    updateNeuron();
    initNN();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  // 导出给全局（用于调试）
  window.MicrogradDemo = { Value, Neuron, Layer, MLP };
})();
