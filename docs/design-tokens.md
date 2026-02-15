# UI Design Tokens

浅色主题配色规范，参考 Transformer Demo 风格。适用于速查表、文档站、工具页面。

## 颜色系统

### 背景色

| 变量 | 色值 | 用途 |
|------|------|------|
| `--paper` | `#fdf8ef` | 主背景 - 米白色 |
| `--paper-2` | `#f7efe1` | 次背景 - 稍深米色 |
| `--card` | `#ffffff` | 卡片背景 - 纯白 |

### 文字色

| 变量 | 色值 | 用途 |
|------|------|------|
| `--ink` | `#1f2a2e` | 主文字 - 深灰蓝 |
| `--muted` | `#5b6568` | 次要文字 - 中灰 |

### 强调色

| 变量 | 色值 | 用途 |
|------|------|------|
| `--accent` | `#0b8f7b` | 主强调 - 青绿色 |
| `--accent-2` | `#e76f51` | 次强调 - 橙红色 |

## 背景渐变

```css
body {
  background:
    radial-gradient(circle at 15% 20%, rgba(231, 111, 81, 0.16), transparent 45%),
    radial-gradient(circle at 80% 0%, rgba(11, 143, 123, 0.18), transparent 50%),
    linear-gradient(135deg, var(--paper), var(--paper-2));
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

## 间距系统

| 变量 | 值 |
|------|-----|
| `--space-xs` | 6px |
| `--space-sm` | 8px |
| `--space-md` | 12px |
| `--space-lg` | 16px |
| `--space-xl` | 20px |
| `--space-2xl` | 24px |
| `--space-3xl` | 30px |

## 圆角系统

| 变量 | 值 | 用途 |
|------|-----|------|
| `--radius-sm` | 8px | 小元素 |
| `--radius-md` | 10px | 中等元素 |
| `--radius-lg` | 12px | 按钮、标签 |
| `--radius-xl` | 14px | 较大组件 |
| `--radius-2xl` | 16px | 代码块 |
| `--radius-3xl` | 18px | 大卡片 |
| `--radius-full` | 20px | 主卡片 |
| `--radius-pill` | 999px | 胶囊标签 |

## 使用方式

```html
<link rel="stylesheet" href="css/design-tokens.css">
```

```css
.my-card {
  background: var(--card);
  border-radius: var(--radius-full);
  padding: var(--space-xl);
  color: var(--ink);
}

.my-button {
  background: var(--accent);
  color: #fff;
  border-radius: var(--radius-xl);
}
```
