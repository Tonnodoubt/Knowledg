/**
 * @fileoverview DOM 工具函数
 */

/**
 * 清空元素的所有子节点
 * @param {HTMLElement} el
 */
export function clearElement(el) {
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

/**
 * 创建元素并设置属性
 * @param {string} tag - 标签名
 * @param {Object} attrs - 属性对象
 * @param {string|HTMLElement|HTMLElement[]} [children] - 子元素或文本
 * @returns {HTMLElement}
 */
export function createElement(tag, attrs = {}, children = null) {
  const el = document.createElement(tag);

  Object.entries(attrs).forEach(([key, value]) => {
    if (key === 'className') {
      el.className = value;
    } else if (key === 'style' && typeof value === 'object') {
      Object.assign(el.style, value);
    } else if (key.startsWith('on') && typeof value === 'function') {
      el.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === 'dataset') {
      Object.entries(value).forEach(([k, v]) => {
        el.dataset[k] = v;
      });
    } else {
      el.setAttribute(key, value);
    }
  });

  if (children !== null) {
    if (typeof children === 'string') {
      el.textContent = children;
    } else if (children instanceof HTMLElement) {
      el.appendChild(children);
    } else if (Array.isArray(children)) {
      children.forEach(child => {
        if (child instanceof HTMLElement) {
          el.appendChild(child);
        } else if (typeof child === 'string') {
          el.appendChild(document.createTextNode(child));
        }
      });
    }
  }

  return el;
}

/**
 * 简写：创建带 class 的 div
 * @param {string} className
 * @param {string|HTMLElement|HTMLElement[]} [children]
 * @returns {HTMLDivElement}
 */
export function div(className, children = null) {
  return createElement('div', { className }, children);
}

/**
 * 简写：创建带 class 的 span
 * @param {string} className
 * @param {string} text
 * @returns {HTMLSpanElement}
 */
export function span(className, text) {
  return createElement('span', { className }, text);
}

/**
 * 简写：创建按钮
 * @param {string} className
 * @param {string} text
 * @param {Function} onClick
 * @returns {HTMLButtonElement}
 */
export function button(className, text, onClick) {
  return createElement('button', { className, type: 'button', onClick }, text);
}

/**
 * 获取元素或抛出错误
 * @param {string} selector
 * @returns {HTMLElement}
 */
export function $(selector) {
  const el = document.querySelector(selector);
  if (!el) {
    throw new Error(`Element not found: ${selector}`);
  }
  return el;
}

/**
 * 获取所有匹配元素
 * @param {string} selector
 * @returns {NodeListOf<HTMLElement>}
 */
export function $$(selector) {
  return document.querySelectorAll(selector);
}

/**
 * 添加一次性事件监听
 * @param {HTMLElement} el
 * @param {string} event
 * @param {Function} handler
 */
export function once(el, event, handler) {
  el.addEventListener(event, handler, { once: true });
}

/**
 * 平滑滚动到元素
 * @param {HTMLElement} el
 * @param {number} offset
 */
export function scrollToElement(el, offset = 100) {
  const top = el.getBoundingClientRect().top + window.pageYOffset - offset;
  window.scrollTo({ top, behavior: 'smooth' });
}

/**
 * 检测元素是否在视口中
 * @param {HTMLElement} el
 * @returns {boolean}
 */
export function isInViewport(el) {
  const rect = el.getBoundingClientRect();
  return (
    rect.top >= 0 &&
    rect.left >= 0 &&
    rect.bottom <= (window.innerHeight || document.documentElement.clientHeight) &&
    rect.right <= (window.innerWidth || document.documentElement.clientWidth)
  );
}

/**
 * 添加滚动动画观察器
 * @param {HTMLElement} el
 * @param {string} animationClass
 * @returns {IntersectionObserver}
 */
export function addScrollAnimation(el, animationClass = 'animate-in') {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add(animationClass);
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.1 }
  );
  observer.observe(el);
  return observer;
}

/**
 * 创建 SVG 图标
 * @param {string} path - SVG path 数据
 * @param {string} [className]
 * @returns {SVGSVGElement}
 */
export function svgIcon(path, className = '') {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  if (className) {
    svg.setAttribute('class', className);
  }

  const pathEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  pathEl.setAttribute('d', path);
  svg.appendChild(pathEl);

  return svg;
}

// 常用图标路径
export const ICONS = {
  sun: 'M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42M17 12A5 5 0 1 1 12 7a5 5 0 0 1 5 5z',
  moon: 'M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z',
  download: 'M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3',
  help: 'M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3M12 17h.01',
  chevronDown: 'M6 9l6 6 6-6',
  chevronUp: 'M18 15l-6-6-6 6',
  layers: 'M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5',
  arrowRight: 'M5 12h14M12 5l7 7-7 7'
};
