# UI Design Tokens Skill

生成浅色主题 UI 设计规范，参考 Transformer Demo 风格。

## 触发条件

- 用户需要创建新的网页/工具页面
- 用户需要统一的配色方案
- 用户提到 "设计规范"、"UI 风格"、"配色" 等

## 输出内容

### 1. CSS 变量

```css
:root {
  /* 背景色 */
  --paper: #fdf8ef;       /* 主背景 - 米白色 */
  --paper-2: #f7efe1;     /* 次背景 - 稍深米色 */
  --card: #ffffff;        /* 卡片背景 - 纯白 */

  /* 文字色 */
  --ink: #1f2a2e;         /* 主文字 - 深灰蓝 */
  --muted: #5b6568;       /* 次要文字 - 中灰 */

  /* 强调色 */
  --accent: #0b8f7b;      /* 主强调 - 青绿色 */
  --accent-2: #e76f51;    /* 次强调 - 橙红色 */

  /* 阴影 */
  --shadow: rgba(16, 25, 28, 0.12);
  --ring: rgba(11, 143, 123, 0.22);

  /* 圆角 */
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --radius-xl: 20px;
  --radius-pill: 999px;
}
```

### 2. 背景渐变

```css
body {
  background:
    radial-gradient(circle at 15% 20%, rgba(231, 111, 81, 0.16), transparent 45%),
    radial-gradient(circle at 80% 0%, rgba(11, 143, 123, 0.18), transparent 50%),
    linear-gradient(135deg, var(--paper), var(--paper-2));
  min-height: 100vh;
}

body::before {
  content: "";
  position: fixed;
  inset: 0;
  background-image:
    linear-gradient(120deg, rgba(255, 255, 255, 0.18), transparent 65%),
    repeating-linear-gradient(45deg, rgba(0, 0, 0, 0.02) 0 2px, transparent 2px 6px);
  pointer-events: none;
  mix-blend-mode: multiply;
}
```

### 3. 卡片样式

```css
.card {
  background: var(--card);
  border: 1px solid rgba(31, 42, 46, 0.05);
  border-radius: 20px;
  box-shadow: 0 18px 36px -28px var(--shadow);
}
```

### 4. 按钮样式

```css
.btn {
  background: var(--accent);
  color: #fff;
  border-radius: 14px;
  padding: 12px 20px;
  border: none;
  cursor: pointer;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
  box-shadow: 0 12px 20px -15px rgba(11, 143, 123, 0.6);
}

.btn:hover {
  transform: translateY(-1px);
}
```

### 5. 代码块样式

```css
.code-block {
  background: rgba(31, 42, 46, 0.03);
  border: 1px solid rgba(31, 42, 46, 0.06);
  border-radius: 16px;
  font-family: 'Consolas', 'Monaco', monospace;
}
```

### 6. 标签样式

```css
.tag {
  background: rgba(11, 143, 123, 0.12);
  color: var(--ink);
  padding: 8px 15px;
  border-radius: 999px;
  border: 1px solid rgba(31, 42, 46, 0.08);
}
```

## 完整模板文件

参考文件：
- `css/design-tokens.css` - CSS 变量定义
- `docs/design-tokens.md` - 设计规范文档

## 使用示例

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <style>
    :root {
      --paper: #fdf8ef;
      --paper-2: #f7efe1;
      --ink: #1f2a2e;
      --muted: #5b6568;
      --accent: #0b8f7b;
      --accent-2: #e76f51;
      --card: #ffffff;
      --shadow: rgba(16, 25, 28, 0.12);
    }

    body {
      font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 15% 20%, rgba(231, 111, 81, 0.16), transparent 45%),
        radial-gradient(circle at 80% 0%, rgba(11, 143, 123, 0.18), transparent 50%),
        linear-gradient(135deg, var(--paper), var(--paper-2));
      min-height: 100vh;
    }

    .card {
      background: var(--card);
      border-radius: 20px;
      padding: 24px;
      box-shadow: 0 18px 36px -28px var(--shadow);
    }
  </style>
</head>
<body>
  <div class="card">
    <h1 style="color: var(--accent);">标题</h1>
    <p style="color: var(--muted);">内容</p>
  </div>
</body>
</html>
```

## 注意事项

1. 所有边框和透明背景使用 `rgba(31, 42, 46, x)` 格式
2. 强调色相关使用 `rgba(11, 143, 123, x)` 或 `rgba(231, 111, 81, x)`
3. 圆角统一使用 14-20px 的大圆角风格
4. 阴影使用柔和的底部阴影 `0 18px 36px -28px`