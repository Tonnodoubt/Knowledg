/**
 * @fileoverview Transformer Encoder 演示主入口
 * @description 重构后的模块化版本
 */

import { CONFIG, I18N } from './config.js';
import { TransformerState, transformerState, tokenize } from './core/transformer.js';
import { UIController, appState, initDarkMode, initLanguageSwitch, initHeadSelector, initExport, initTour, initQuizMode } from './ui/interaction.js';
import { addScrollAnimation } from './utils/dom.js';

// 导出给全局使用（用于 HTML 中的内联事件）
window.TransformerDemo = {
  CONFIG,
  I18N,
  transformerState,
  appState
};

/**
 * 初始化应用
 */
function init() {
  // 创建 UI 控制器
  const ui = new UIController();

  // 绑定事件
  ui.bindEvents();

  // 初始化功能模块
  initDarkMode();
  initLanguageSwitch();
  initHeadSelector(ui);
  initExport();
  initTour();
  initQuizMode(ui);

  // 初始化滚动动画
  document.querySelectorAll('.step-card').forEach(card => {
    addScrollAnimation(card, 'animate-in');
  });

  // 初始化侧边导航
  initSidebarNav();

  // 首次运行
  ui.run();

  console.log('Transformer Encoder Demo initialized');
}

/**
 * 初始化侧边导航
 */
function initSidebarNav() {
  const steps = document.querySelectorAll('.step-card');
  const nav = document.getElementById('sidebarNav');
  if (!nav || steps.length === 0) return;

  // 创建导航项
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

      // 高亮当前导航项
      nav.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
      link.classList.add('active');
    });

    nav.appendChild(link);
  });

  // 滚动时更新高亮
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          const index = Array.from(steps).indexOf(entry.target);
          nav.querySelectorAll('.nav-item').forEach((item, i) => {
            item.classList.toggle('active', i === index);
          });
        }
      });
    },
    { threshold: 0.3, rootMargin: '-100px 0px -50% 0px' }
  );

  steps.forEach(step => observer.observe(step));
}

// DOM 加载完成后初始化
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
