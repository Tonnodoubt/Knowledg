(() => {
  const DIM = 4;
  const MAX_TOKENS = 6;

  const input = document.getElementById("inputText");
  const runBtn = document.getElementById("runBtn");
  const hint = document.getElementById("inputHint");
  const summary = document.getElementById("summary");
  const tokenList = document.getElementById("tokenList");
  const embedTokenList = document.getElementById("embedTokenList");
  const embedMatrix = document.getElementById("embedMatrix");
  const embedVector = document.getElementById("embedVector");
  const posTokenList = document.getElementById("posTokenList");
  const posEmbedVec = document.getElementById("posEmbedVec");
  const posEncVec = document.getElementById("posEncVec");
  const posSumVec = document.getElementById("posSumVec");
  const posEquation = document.getElementById("posEquation");
  const embedTable = document.getElementById("embedTable");
  const qkvTable = document.getElementById("qkvTable");
  const scoreMatrix = document.getElementById("scoreMatrix");
  const attentionMatrix = document.getElementById("attentionMatrix");
  const attnOutputTable = document.getElementById("attnOutputTable");
  const normTable = document.getElementById("normTable");
  const ffnTable = document.getElementById("ffnTable");
  const matTokenList = document.getElementById("matTokenList");
  const matInput = document.getElementById("matInput");
  const matWeight = document.getElementById("matWeight");
  const matOutput = document.getElementById("matOutput");
  const matFormula = document.getElementById("matFormula");
  const matWeightTitle = document.getElementById("matWeightTitle");
  const matOutputTitle = document.getElementById("matOutputTitle");
  const qkvButtons = document.querySelectorAll(".qkv-btn");
  const chips = document.querySelectorAll(".chip");

  const WQ = makeMatrix("Q");
  const WK = makeMatrix("K");
  const WV = makeMatrix("V");
  const W1 = makeMatrix("FF1");
  const W2 = makeMatrix("FF2");

  const state = {
    tokens: [],
    embeddings: [],
    posEnc: [],
    summed: [],
    q: [],
    k: [],
    v: []
  };

  let selectedTokenIndex = 0;
  let selectedType = "Q";
  let selectedEmbedIndex = 0;
  let selectedPosIndex = 0;

  function tokenize(text) {
    const raw = text.trim();
    if (!raw) {
      return { tokens: ["i", "love", "you"], warning: "" };
    }
    let tokens = raw.split(/\s+/).filter(Boolean);
    let warning = "";
    if (tokens.length > MAX_TOKENS) {
      tokens = tokens.slice(0, MAX_TOKENS);
      warning = `已截断为前 ${MAX_TOKENS} 个词。`;
    }
    return { tokens, warning };
  }

  function hashString(str) {
    let hash = 2166136261;
    for (let i = 0; i < str.length; i += 1) {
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

  function makeMatrix(tag) {
    const rand = seededRandom(hashString(`W_${tag}`));
    const matrix = [];
    for (let i = 0; i < DIM; i += 1) {
      const row = [];
      for (let j = 0; j < DIM; j += 1) {
        row.push((rand() * 2 - 1) * 0.8);
      }
      matrix.push(row);
    }
    return matrix;
  }

  function embeddingForToken(token) {
    const rand = seededRandom(hashString(token));
    return Array.from({ length: DIM }, () => (rand() * 2 - 1) * 0.9);
  }

  function positionalEncoding(pos) {
    const vec = [];
    for (let i = 0; i < DIM; i += 1) {
      const denom = Math.pow(10000, (2 * Math.floor(i / 2)) / DIM);
      const angle = pos / denom;
      vec.push(i % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
    }
    return vec;
  }

  function addVec(a, b) {
    return a.map((v, i) => v + b[i]);
  }

  function dot(a, b) {
    return a.reduce((sum, v, i) => sum + v * b[i], 0);
  }

  function matVec(matrix, vec) {
    return matrix.map(row => dot(row, vec));
  }

  function relu(vec) {
    return vec.map(v => (v > 0 ? v : 0));
  }

  function layerNorm(vec) {
    const mean = vec.reduce((sum, v) => sum + v, 0) / vec.length;
    const variance = vec.reduce((sum, v) => sum + (v - mean) * (v - mean), 0) / vec.length;
    const denom = Math.sqrt(variance + 1e-5);
    return vec.map(v => (v - mean) / denom);
  }

  function softmax(arr) {
    const max = Math.max(...arr);
    const exp = arr.map(v => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0) || 1;
    return exp.map(v => v / sum);
  }

  function clearElement(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function createVectorBars(vec) {
    const wrapper = document.createElement("div");
    wrapper.className = "vector-bars";
    wrapper.style.setProperty("--dim", vec.length);
    vec.forEach(value => {
      const cell = document.createElement("div");
      cell.className = "vec-cell";

      const bar = document.createElement("div");
      bar.className = `vec-bar ${value >= 0 ? "pos" : "neg"}`;
      const width = Math.min(100, Math.abs(value) * 100);
      bar.style.width = `${width}%`;
      cell.appendChild(bar);

      const val = document.createElement("span");
      val.className = "vec-val";
      val.textContent = value.toFixed(2);
      cell.appendChild(val);

      wrapper.appendChild(cell);
    });
    return wrapper;
  }

  function createMatrixCell(value, withLabel, labelText) {
    const cell = document.createElement("div");
    cell.className = `matrix-cell ${value >= 0 ? "pos" : "neg"}`;
    if (withLabel) {
      const dim = document.createElement("span");
      dim.className = "dim";
      dim.textContent = labelText || "";
      const val = document.createElement("span");
      val.className = "val";
      val.textContent = value.toFixed(2);
      cell.appendChild(dim);
      cell.appendChild(val);
    } else {
      cell.textContent = value.toFixed(2);
    }
    return cell;
  }

  function renderMatrixGrid(container, matrix) {
    clearElement(container);
    const grid = document.createElement("div");
    grid.className = "matrix-grid";
    grid.style.setProperty("--cols", matrix[0].length);
    matrix.forEach(row => {
      row.forEach(value => {
        grid.appendChild(createMatrixCell(value, false));
      });
    });
    container.appendChild(grid);
  }

  function renderVectorGrid(container, vec, prefix) {
    clearElement(container);
    const grid = document.createElement("div");
    grid.className = "matrix-grid vector";
    grid.style.setProperty("--cols", 1);
    vec.forEach((value, idx) => {
      grid.appendChild(createMatrixCell(value, true, `${prefix}${idx + 1}`));
    });
    container.appendChild(grid);
  }

  function renderTokens(tokens) {
    clearElement(tokenList);
    const row = document.createElement("div");
    row.className = "token-list";
    tokens.forEach(token => {
      const pill = document.createElement("span");
      pill.className = "token-pill";
      pill.textContent = token;
      row.appendChild(pill);
    });
    tokenList.appendChild(row);
  }

  function renderEmbeddingLookup(tokens, embeddings) {
    clearElement(embedTokenList);
    clearElement(embedMatrix);
    clearElement(embedVector);

    if (!tokens.length) {
      return;
    }
    if (selectedEmbedIndex >= tokens.length) {
      selectedEmbedIndex = 0;
    }

    tokens.forEach((token, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `token-pill token-select${idx === selectedEmbedIndex ? " active" : ""}`;
      btn.innerHTML = `${token}<span class="token-index">#${idx}</span>`;
      btn.addEventListener("click", () => {
        selectedEmbedIndex = idx;
        renderEmbeddingLookup(tokens, embeddings);
      });
      embedTokenList.appendChild(btn);
    });

    const grid = document.createElement("div");
    grid.className = "embed-matrix";
    grid.style.setProperty("--dim", embeddings[0].length);

    tokens.forEach((token, rowIdx) => {
      const label = document.createElement("div");
      label.className = `embed-row-label${rowIdx === selectedEmbedIndex ? " selected" : ""}`;
      label.textContent = `${token} (#${rowIdx})`;
      grid.appendChild(label);

      embeddings[rowIdx].forEach(value => {
        const cell = document.createElement("div");
        cell.className = `embed-cell ${value >= 0 ? "pos" : "neg"}${rowIdx === selectedEmbedIndex ? " selected" : ""}`;
        cell.textContent = value.toFixed(2);
        grid.appendChild(cell);
      });
    });

    embedMatrix.appendChild(grid);
    renderVectorGrid(embedVector, embeddings[selectedEmbedIndex], "e");
  }

  function renderPosEquation(posIndex, embVec, posVec, sumVec) {
    clearElement(posEquation);

    const titlePos = document.createElement("div");
    titlePos.className = "formula-title";
    titlePos.textContent = `位置编码 (pos=${posIndex})`;
    posEquation.appendChild(titlePos);

    posVec.forEach((val, idx) => {
      const i = Math.floor(idx / 2);
      const powerText = `${2 * i}/${DIM}`;
      const func = idx % 2 === 0 ? "sin" : "cos";
      const line = document.createElement("div");
      line.className = "formula-line";
      line.innerHTML = `<span>p${idx + 1} = ${func}(${posIndex} / 10000^(${powerText}))</span><strong>= ${val.toFixed(2)}</strong>`;
      posEquation.appendChild(line);
    });

    const titleSum = document.createElement("div");
    titleSum.className = "formula-title";
    titleSum.textContent = "向量相加";
    posEquation.appendChild(titleSum);

    embVec.forEach((val, idx) => {
      const line = document.createElement("div");
      line.className = "formula-line";
      line.innerHTML = `<span>e${idx + 1} + p${idx + 1} = ${val.toFixed(2)} + ${posVec[idx].toFixed(2)}</span><strong>= ${sumVec[idx].toFixed(2)}</strong>`;
      posEquation.appendChild(line);
    });
  }

  function renderPositionalPanel(tokens, embeddings, posEnc, summed) {
    clearElement(posTokenList);
    clearElement(posEmbedVec);
    clearElement(posEncVec);
    clearElement(posSumVec);
    clearElement(posEquation);

    if (!tokens.length) {
      return;
    }
    if (selectedPosIndex >= tokens.length) {
      selectedPosIndex = 0;
    }

    tokens.forEach((token, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `token-pill token-select${idx === selectedPosIndex ? " active" : ""}`;
      btn.innerHTML = `${token}<span class="token-index">#${idx}</span>`;
      btn.addEventListener("click", () => {
        selectedPosIndex = idx;
        renderPositionalPanel(tokens, embeddings, posEnc, summed);
      });
      posTokenList.appendChild(btn);
    });

    const embVec = embeddings[selectedPosIndex];
    const posVec = posEnc[selectedPosIndex];
    const sumVec = summed[selectedPosIndex];

    posEmbedVec.appendChild(createVectorBars(embVec));
    posEncVec.appendChild(createVectorBars(posVec));
    posSumVec.appendChild(createVectorBars(sumVec));
    renderPosEquation(selectedPosIndex, embVec, posVec, sumVec);
  }

  function renderTokenSelector(tokens) {
    clearElement(matTokenList);
    tokens.forEach((token, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `token-pill token-select${idx === selectedTokenIndex ? " active" : ""}`;
      btn.textContent = token;
      btn.addEventListener("click", () => {
        selectedTokenIndex = idx;
        renderMatrixSection();
      });
      matTokenList.appendChild(btn);
    });
  }

  function renderVectorTable(container, tokens, vectors, label) {
    clearElement(container);
    const table = document.createElement("div");
    table.className = "vector-table";
    tokens.forEach((token, idx) => {
      const row = document.createElement("div");
      row.className = "vector-row";

      const labelEl = document.createElement("div");
      labelEl.className = "vector-label";
      labelEl.textContent = `${label} · ${token}`;
      row.appendChild(labelEl);

      row.appendChild(createVectorBars(vectors[idx]));
      table.appendChild(row);
    });
    container.appendChild(table);
  }

  function renderQKV(tokens, q, k, v) {
    clearElement(qkvTable);

    const head = document.createElement("div");
    head.className = "qkv-head";
    ["Q", "K", "V"].forEach(label => {
      const item = document.createElement("div");
      item.textContent = label;
      head.appendChild(item);
    });
    qkvTable.appendChild(head);

    tokens.forEach((token, idx) => {
      const row = document.createElement("div");
      row.className = "qkv-row";

      const labelEl = document.createElement("div");
      labelEl.className = "vector-label";
      labelEl.textContent = token;
      row.appendChild(labelEl);

      const columns = document.createElement("div");
      columns.className = "qkv-columns";
      columns.appendChild(createVectorBars(q[idx]));
      columns.appendChild(createVectorBars(k[idx]));
      columns.appendChild(createVectorBars(v[idx]));
      row.appendChild(columns);

      qkvTable.appendChild(row);
    });
  }

  function renderScoreMatrix(tokens, scores) {
    clearElement(scoreMatrix);

    const wrap = document.createElement("div");
    wrap.className = "attention-wrap";

    const grid = document.createElement("div");
    grid.className = "attention-grid";
    grid.style.setProperty("--cols", tokens.length + 1);

    const empty = document.createElement("div");
    empty.className = "attn-header";
    grid.appendChild(empty);

    tokens.forEach(token => {
      const header = document.createElement("div");
      header.className = "attn-header";
      header.textContent = token;
      grid.appendChild(header);
    });

    scores.forEach((rowScores, rowIndex) => {
      const rowHeader = document.createElement("div");
      rowHeader.className = "attn-row-header";
      rowHeader.textContent = tokens[rowIndex];
      grid.appendChild(rowHeader);

      const rowMax = Math.max(...rowScores);
      const maxAbs = Math.max(...rowScores.map(value => Math.abs(value)), 0.001);

      rowScores.forEach(score => {
        const cell = document.createElement("div");
        cell.className = "score-cell";
        const intensity = 0.15 + (Math.abs(score) / maxAbs) * 0.7;
        const color = score >= 0
          ? `rgba(11, 143, 123, ${intensity})`
          : `rgba(231, 111, 81, ${intensity})`;
        cell.style.background = color;
        cell.textContent = score.toFixed(2);
        if (score === rowMax) {
          cell.classList.add("max");
        }
        grid.appendChild(cell);
      });
    });

    wrap.appendChild(grid);
    scoreMatrix.appendChild(wrap);
  }

  function renderAttention(tokens, weights) {
    clearElement(attentionMatrix);

    const wrap = document.createElement("div");
    wrap.className = "attention-wrap";

    const grid = document.createElement("div");
    grid.className = "attention-grid";
    grid.style.setProperty("--cols", tokens.length + 1);

    const empty = document.createElement("div");
    empty.className = "attn-header";
    grid.appendChild(empty);

    tokens.forEach(token => {
      const header = document.createElement("div");
      header.className = "attn-header";
      header.textContent = token;
      grid.appendChild(header);
    });

    weights.forEach((rowWeights, rowIndex) => {
      const rowHeader = document.createElement("div");
      rowHeader.className = "attn-row-header";
      rowHeader.textContent = tokens[rowIndex];
      grid.appendChild(rowHeader);

      const max = Math.max(...rowWeights);
      rowWeights.forEach(weight => {
        const cell = document.createElement("div");
        cell.className = "attn-cell";
        const intensity = 0.15 + weight * 0.7;
        cell.style.background = `rgba(11, 143, 123, ${intensity})`;
        cell.textContent = weight.toFixed(2);
        if (weight === max) {
          cell.classList.add("max");
        }
        grid.appendChild(cell);
      });
    });

    wrap.appendChild(grid);
    attentionMatrix.appendChild(wrap);
  }

  function updateSummary(tokens) {
    summary.innerHTML = "";
    const lines = [
      `Token 数: <strong>${tokens.length}</strong>`,
      `向量维度: <strong>${DIM}</strong>`,
      "注意力头: <strong>1</strong> (演示用)",
      "Embedding: 查表得到向量 (演示随机)",
      "位置编码: 正弦/余弦 (论文方法)",
      "权重矩阵: 固定随机参数 (演示)",
      "包含简化版残差 / LayerNorm / FFN。"
    ];
    lines.forEach(line => {
      const item = document.createElement("div");
      item.innerHTML = line;
      summary.appendChild(item);
    });
  }

  function updateTypeButtons() {
    qkvButtons.forEach(btn => {
      btn.classList.toggle("active", btn.dataset.type === selectedType);
    });
  }

  function renderMatrixFormula(inputVec, weight, label) {
    clearElement(matFormula);
    weight.forEach((row, i) => {
      const parts = row.map((value, j) => `${value.toFixed(2)}×${inputVec[j].toFixed(2)}`);
      const sum = dot(row, inputVec);
      const line = document.createElement("div");
      line.className = "formula-line";
      line.innerHTML = `<span>${label}${i + 1} = ${parts.join(" + ")}</span><strong>= ${sum.toFixed(2)}</strong>`;
      matFormula.appendChild(line);
    });
  }

  function renderMatrixSection() {
    if (!state.tokens.length) {
      return;
    }
    if (selectedTokenIndex >= state.tokens.length) {
      selectedTokenIndex = 0;
    }

    renderTokenSelector(state.tokens);

    const weightMap = { Q: WQ, K: WK, V: WV };
    const outputMap = { Q: state.q, K: state.k, V: state.v };
    const weight = weightMap[selectedType];
    const output = outputMap[selectedType][selectedTokenIndex];
    const inputVec = state.summed[selectedTokenIndex];
    const lower = selectedType.toLowerCase();

    matWeightTitle.textContent = `权重矩阵 W${lower}`;
    matOutputTitle.textContent = `输出向量 ${selectedType}`;

    renderVectorGrid(matInput, inputVec, "x");
    renderMatrixGrid(matWeight, weight);
    renderVectorGrid(matOutput, output, lower);
    renderMatrixFormula(inputVec, weight, selectedType);
    updateTypeButtons();
  }

  function run() {
    const { tokens, warning } = tokenize(input.value);
    hint.textContent = warning || "最多 6 个词，空格分词。";

    const embeddings = tokens.map(embeddingForToken);
    const posEnc = tokens.map((_, idx) => positionalEncoding(idx));
    const summed = embeddings.map((vec, idx) => addVec(vec, posEnc[idx]));

    const q = summed.map(vec => matVec(WQ, vec));
    const k = summed.map(vec => matVec(WK, vec));
    const v = summed.map(vec => matVec(WV, vec));

    const scale = Math.sqrt(DIM);
    const scores = q.map(qVec => k.map(kVec => dot(qVec, kVec) / scale));
    const weights = scores.map(row => softmax(row));

    const attnOut = weights.map(row => {
      const out = new Array(DIM).fill(0);
      row.forEach((w, j) => {
        v[j].forEach((val, d) => {
          out[d] += w * val;
        });
      });
      return out;
    });

    const residual = attnOut.map((vec, idx) => addVec(vec, summed[idx]));
    const normOut = residual.map(layerNorm);
    const ffnOut = normOut.map(vec => matVec(W2, relu(matVec(W1, vec))));

    state.tokens = tokens;
    state.embeddings = embeddings;
    state.posEnc = posEnc;
    state.summed = summed;
    state.q = q;
    state.k = k;
    state.v = v;

    updateSummary(tokens);
    renderTokens(tokens);
    renderEmbeddingLookup(tokens, embeddings);
    renderPositionalPanel(tokens, embeddings, posEnc, summed);
    renderVectorTable(embedTable, tokens, summed, "E+P");
    renderQKV(tokens, q, k, v);
    renderMatrixSection();
    renderScoreMatrix(tokens, scores);
    renderAttention(tokens, weights);
    renderVectorTable(attnOutputTable, tokens, attnOut, "Attn");
    renderVectorTable(normTable, tokens, normOut, "Norm");
    renderVectorTable(ffnTable, tokens, ffnOut, "FFN");
  }

  qkvButtons.forEach(btn => {
    btn.addEventListener("click", () => {
      selectedType = btn.dataset.type || "Q";
      renderMatrixSection();
    });
  });

  runBtn.addEventListener("click", run);
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      run();
    }
  });
  input.addEventListener("input", () => {
    window.clearTimeout(input._timer);
    input._timer = window.setTimeout(run, 120);
  });

  chips.forEach(chip => {
    chip.addEventListener("click", () => {
      input.value = chip.dataset.value || "";
      run();
    });
  });

  run();
})();
