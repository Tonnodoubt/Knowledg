# Transformer 可视化演示

一个交互式的 Transformer Encoder 可视化演示项目，帮助理解 Transformer 架构的核心概念。

## 功能特性

- **Transformer Encoder 可视化** - 展示编码器的完整流程：分词、Embedding 查表、位置编码、Q/K/V 计算、注意力打分、Softmax、残差连接、前馈网络
- **Micrograd 演示** - 自动微分引擎的可视化演示
- **深色模式** - 支持明暗主题切换
- **多语言支持** - 中英文界面切换
- **引导教程** - 内置交互式引导
- **测验模式** - 检验学习效果

## 项目结构

```
transformer/
├── css/
│   ├── animations.css      # 动画样式
│   ├── dark_mode.css       # 深色模式样式
│   ├── micrograd.css       # Micrograd 页面样式
│   ├── sidebar.css         # 侧边栏样式
│   ├── tour.css            # 引导教程样式
│   └── transformer_demo.css # 主页面样式
├── js/
│   ├── config.js           # 配置文件
│   ├── main.js             # 主入口
│   ├── micrograd.js        # Micrograd 实现
│   ├── transformer_demo.js # Transformer 演示逻辑
│   ├── transformer_demo.standalone.js
│   ├── core/
│   │   └── transformer.js  # Transformer 核心实现
│   ├── ui/
│   │   ├── interaction.js  # 交互逻辑
│   │   └── renderer.js     # 渲染逻辑
│   └── utils/
│       ├── dom.js          # DOM 工具函数
│       └── math.js         # 数学工具函数
├── fonts/
│   ├── ComicNeue-Regular.ttf
│   └── ComicNeue-Bold.ttf
├── transformer_demo.html    # Transformer 演示页面
└── micrograd_demo.html      # Micrograd 演示页面
```

## 使用方法

直接在浏览器中打开 HTML 文件即可：

```bash
# 打开 Transformer 演示
open transformer_demo.html

# 打开 Micrograd 演示
open micrograd_demo.html
```

或者使用本地服务器：

```bash
# 使用 Python
python -m http.server 8080

# 使用 Node.js
npx serve .
```

然后访问 `http://localhost:8080`

## 技术栈

- 纯原生 JavaScript (无框架依赖)
- CSS3 动画
- HTML5

## License

MIT
