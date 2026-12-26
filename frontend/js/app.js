/* ChatBI 前端逻辑：模型配置、文件上传与拖拽、对话与结果渲染、侧边栏历史会话、响应式抽屉与主题切换 */
(() => {
  'use strict';

  const LS_CONFIG_KEY = 'chatbi.config';
  const LS_SESSION_KEY = 'chatbi.session';
  const LS_THEME_KEY = 'chatbi.theme';
  const LS_CLIENT_KEY = 'chatbi.client';

  // 主流模型服务商（OpenAI 兼容端点，2026 年 9–12 月最新模型）；选择后 Base URL 与模型候选联动。
  const PROVIDERS = [
    { name: 'DeepSeek', url: 'https://api.deepseek.com/v1',
      models: ['deepseek-flash', 'deepseek-v4-pro'] },
    { name: '通义千问 Qwen', url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
      models: ['qwen4-max', 'qwen4-plus', 'qwen3.8-max', 'qwen3.8-flash', 'qwen3.8-coder'] },
    { name: 'Kimi（月之暗面）', url: 'https://api.moonshot.cn/v1',
      models: ['kimi-k3.1-pro', 'kimi-k3.1-pro-highspeed', 'kimi-k3'] },
    { name: '智谱 GLM', url: 'https://open.bigmodel.cn/api/paas/v4',
      models: ['glm-5.4', 'glm-5.3', 'glm-5.3-flash', 'glm-5.3-flashx'] },
    { name: '硅基流动 SiliconFlow', url: 'https://api.siliconflow.cn/v1',
      models: ['deepseek-ai/DeepSeek-V4.1-Flash', 'deepseek-ai/DeepSeek-V4-Pro',
        'deepseek-ai/DeepSeek-V4-Flash', 'zai-org/GLM-5.3', 'zai-org/GLM-5.3-Flash',
        'zai-org/GLM-5.2', 'moonshotai/Kimi-K3.1-Pro', 'Pro/moonshotai/Kimi-K3.1-Pro',
        'moonshotai/Kimi-K3', 'Qwen/Qwen3.8-27B'] },
    { name: 'OpenAI', url: 'https://api.openai.com/v1',
      models: ['gpt-6.2-astra', 'gpt-6.2-sol', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6-luna'] },
    { name: '自定义', url: '', models: [] },
  ];

  // 对话主题（与 style.css 中 html[data-theme] 对应）
  const THEMES = [
    { id: 'classic', name: '经典蓝', desc: '默认浅色', bg: '#f3f6fb', panel: '#ffffff', accent: '#2563eb' },
    { id: 'midnight', name: '深邃夜', desc: '深色护眼', bg: '#0b1019', panel: '#131b29', accent: '#6090ff' },
    { id: 'sepia', name: '暖阳棕', desc: '羊皮纸暖调', bg: '#f4ecdc', panel: '#fdf8ee', accent: '#b85d19' },
    { id: 'mint', name: '薄荷青', desc: '清新绿色', bg: '#eaf5ef', panel: '#ffffff', accent: '#148c56' },
  ];

  // ---------- 状态 ----------
  let config = loadConfig();
  function randomId() {
    if (self.crypto && crypto.randomUUID) return crypto.randomUUID();
    if (self.crypto && crypto.getRandomValues) {
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    }
    return Date.now().toString(16) + Math.floor(performance.now()).toString(16);
  }
  // 匿名 client id：后端按它隔离会话与数据集，不做身份认证
  let clientId = localStorage.getItem(LS_CLIENT_KEY) || '';
  if (!clientId) {
    clientId = randomId();
    localStorage.setItem(LS_CLIENT_KEY, clientId);
  }
  function newSessionId() { return 's-' + randomId(); }
  let sessionId = localStorage.getItem(LS_SESSION_KEY) || '';
  if (!sessionId) {
    sessionId = newSessionId();
    localStorage.setItem(LS_SESSION_KEY, sessionId);
  }
  const datasets = [];   // [{dataset_id, name, rows, cols}] 当前会话
  const tableStore = new Map();  // 结果表导出用：id -> {columns, rows}
  let tableSeq = 0;
  const specStore = new Map();   // 交互式图表：id -> ECharts option
  let specSeq = 0;
  const chartInstances = new Map();  // 容器元素 -> ECharts 实例
  let busy = false;
  let uploading = false;
  let switchSeq = 0;     // 防止快速切换会话时的竞态覆盖
  let requireSettingsSave = false;
  let serverConfigStatus = { server_configured: false, model: '', base_url_host: '' };
  let semanticTemplate = '';
  let sessions = [];     // 侧边栏历史会话列表（服务端 PostgreSQL）

  // ---------- DOM ----------
  const $ = (id) => document.getElementById(id);
  const els = {
    sidebar: $('sidebar'), sidebarBackdrop: $('sidebar-backdrop'),
    menuBtn: $('btn-menu'), sidebarClose: $('btn-sidebar-close'),
    chatCol: $('chat-col'), dropOverlay: $('drop-overlay'),
    messages: $('messages'),
    input: $('input'), send: $('btn-send'), add: $('btn-add'),
    fileInput: $('file-input'), chips: $('chips'),
    datasetBadge: $('dataset-badge'),
    settingsDialog: $('settings-dialog'), settingsForm: $('settings-form'),
    baseUrl: $('cfg-base-url'), apiKey: $('cfg-api-key'), model: $('cfg-model'),
    cfgError: $('cfg-error'), save: $('btn-save-settings'),
    closeSettings: $('btn-close-settings'), closeX: $('btn-close-x'),
    settingsBtn: $('btn-settings'), modelLabel: $('model-label'),
    providerRow: $('provider-row'), modelOptions: $('model-options'),
    newChat: $('btn-new-chat'), historyList: $('history-list'),
    dotsBtn: $('btn-theme-menu'), themePopup: $('theme-popup'),
    modelToggle: $('btn-model-toggle'), modelToggleText: $('model-toggle-text'),
    modelGroups: $('model-groups'),
    lightbox: $('chart-lightbox'), lightboxImg: $('lightbox-img'),
    lightboxTitle: $('lightbox-title'), lightboxDl: $('lightbox-dl'),
    lightboxClose: $('lightbox-close'),
    semanticBtn: $('btn-semantic'), semanticDialog: $('semantic-dialog'),
    semanticForm: $('semantic-form'), semanticYaml: $('semantic-yaml'),
    semanticError: $('semantic-error'), semanticClose: $('btn-close-semantic'),
    semanticX: $('btn-semantic-x'), semanticTemplate: $('btn-semantic-template'),
    semanticClear: $('btn-semantic-clear'),
  };

  const WELCOME_HTML = `
    <section class="welcome" aria-label="欢迎使用 ChatBI">
      <div class="welcome-head">
        <span class="welcome-badge" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none">
            <path d="M4 18.5h16M7 15v-4M12 15V7M17 15V9.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
          </svg>
        </span>
        <div>
          <h2>你好，我是 ChatBI 分析助手</h2>
          <p class="welcome-sub">把自然语言对话变成实时数据查询、表格汇总与可视化图表</p>
        </div>
      </div>
      <div class="welcome-caps">
        <span class="cap-pill">DuckDB + Pandas 沙箱</span>
        <span class="cap-pill">自动生成可视化图表</span>
        <span class="cap-pill">报错自动纠错重试</span>
      </div>
      <div class="welcome-prompts">
        <button type="button" class="prompt-card" data-prompt="各城市的销售额排名是什么？请画一张柱状图">
          <span class="prompt-card-tag">排名对比</span>
          <span>“各城市的销售额排名是什么？请画一张柱状图”</span>
        </button>
        <button type="button" class="prompt-card" data-prompt="帮我检查数据集里各列的数据类型和缺失值情况">
          <span class="prompt-card-tag">质量检查</span>
          <span>“帮我检查数据集里各列的数据类型和缺失值情况”</span>
        </button>
        <button type="button" class="prompt-card" data-prompt="按月份统计趋势变化，找出表现最好的前三个月">
          <span class="prompt-card-tag">趋势洞察</span>
          <span>“按月份统计趋势变化，找出表现最好的前三个月”</span>
        </button>
      </div>
      <p class="welcome-drop-hint">CSV / TSV / TXT 自动识别逗号、分号、制表符分隔与 UTF-8 / GBK 编码；支持四种 JSON 结构、JSON Lines 与 Excel (.xlsx)；单文件上限 50MB</p>
    </section>`;

  // ---------- 工具 ----------
  function loadConfig() {
    try {
      const parsed = JSON.parse(localStorage.getItem(LS_CONFIG_KEY));
      return (parsed && typeof parsed === 'object') ? parsed : null;
    } catch { return null; }
  }
  const escapeHtml = (s) => String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const inlineMd = (s) => s
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

  function mdLite(text) {
    const lines = String(text ?? '').split(/\r?\n/);
    let html = '';
    let listTag = '';
    let inCode = false;
    let codeLang = '';
    let codeLines = [];

    const closeList = () => {
      if (listTag) { html += `</${listTag}>`; listTag = ''; }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.startsWith('```')) {
        if (!inCode) {
          closeList();
          inCode = true;
          codeLang = trimmed.slice(3).trim();
          codeLines = [];
        } else {
          const langLabel = escapeHtml(codeLang || 'text');
          html += `<div class="code-block"><div class="code-bar"><span>${langLabel}</span></div><pre>${escapeHtml(codeLines.join('\n'))}</pre></div>`;
          inCode = false;
          codeLang = '';
          codeLines = [];
        }
        continue;
      }
      if (inCode) {
        codeLines.push(line);
        continue;
      }

      const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      const bqMatch = trimmed.match(/^>\s?(.*)$/);

      if (hMatch) {
        closeList();
        const level = hMatch[1].length;
        html += `<h${level}>${inlineMd(escapeHtml(hMatch[2]))}</h${level}>`;
      } else if (ulMatch) {
        if (listTag !== 'ul') { closeList(); html += '<ul>'; listTag = 'ul'; }
        html += `<li>${inlineMd(escapeHtml(ulMatch[1]))}</li>`;
      } else if (olMatch) {
        if (listTag !== 'ol') { closeList(); html += '<ol>'; listTag = 'ol'; }
        html += `<li>${inlineMd(escapeHtml(olMatch[1]))}</li>`;
      } else if (bqMatch) {
        closeList();
        html += `<blockquote>${inlineMd(escapeHtml(bqMatch[1]))}</blockquote>`;
      } else if (trimmed) {
        closeList();
        html += `<p>${inlineMd(escapeHtml(line))}</p>`;
      } else {
        closeList();
      }
    }
    if (inCode && codeLines.length) {
      html += `<div class="code-block"><pre>${escapeHtml(codeLines.join('\n'))}</pre></div>`;
    }
    closeList();
    return html || `<p>${escapeHtml(text ?? '')}</p>`;
  }

  function fmtTime(epochSec) {
    const d = new Date(epochSec * 1000);
    const now = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    if (d.toDateString() === now.toDateString()) return pad(d.getHours()) + ':' + pad(d.getMinutes());
    if (d.getFullYear() === now.getFullYear()) return (d.getMonth() + 1) + '月' + d.getDate() + '日';
    return d.getFullYear() + '年' + (d.getMonth() + 1) + '月' + d.getDate() + '日';
  }

  function scrollMessagesToBottom() {
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function addMessage(cls, bodyHtml) {
    const w = els.messages.querySelector('.welcome');
    if (w) w.remove();
    const msg = document.createElement('div');
    msg.className = 'msg ' + cls;
    const isAgent = cls.split(/\s+/).includes('agent');
    const isError = cls.split(/\s+/).includes('error');
    if (isAgent) {
      const av = document.createElement('div');
      av.className = 'msg-avatar';
      av.setAttribute('aria-hidden', 'true');
      av.textContent = isError ? '!' : 'BI';
      msg.appendChild(av);
    }
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.innerHTML = isError
      ? `<div class="error-banner"><span class="error-icon" aria-hidden="true">⚠</span><div class="error-body">${bodyHtml}</div></div>`
      : bodyHtml;
    msg.appendChild(bubble);
    els.messages.appendChild(msg);
    scrollMessagesToBottom();
    return bubble;
  }

  async function api(path, options) {
    const opts = Object.assign({}, options);
    opts.headers = Object.assign({ 'X-Client-Id': clientId }, options && options.headers);
    const resp = await fetch(path, opts);
    if (!resp.ok) {
      let detail = 'HTTP ' + resp.status;
      try {
        const body = await resp.json();
        detail = body.detail || detail;
      } catch { /* 保留默认 */ }
      throw new Error(detail);
    }
    return resp.json();
  }

  // ---------- 移动端侧边栏抽屉 ----------
  function setSidebarOpen(open) {
    els.sidebar.classList.toggle('open', open);
    els.sidebarBackdrop.hidden = !open;
    els.menuBtn.setAttribute('aria-expanded', String(open));
  }
  els.menuBtn.addEventListener('click', () => setSidebarOpen(true));
  els.sidebarClose.addEventListener('click', () => setSidebarOpen(false));
  els.sidebarBackdrop.addEventListener('click', () => setSidebarOpen(false));

  // ---------- 配置弹窗（原生 <dialog> + closedby 降级） ----------
  const normUrl = (u) => String(u || '').trim().replace(/\/+$/, '');
  function providerByUrl(url) {
    return PROVIDERS.find((p) => p.url && normUrl(p.url) === normUrl(url)) || null;
  }
  function fillModelOptions(models, setFirst) {
    els.modelOptions.innerHTML = '';
    for (const m of models) {
      const opt = document.createElement('option');
      opt.value = m;
      els.modelOptions.appendChild(opt);
    }
    if (setFirst && models.length && !models.includes(els.model.value)) {
      els.model.value = models[0];
    }
  }
  function markActiveProvider(url) {
    for (const btn of els.providerRow.querySelectorAll('button')) {
      btn.classList.toggle('active', Boolean(btn.dataset.url && normUrl(btn.dataset.url) === normUrl(url)));
    }
  }
  function renderProviders() {
    for (const p of PROVIDERS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'provider-btn';
      btn.textContent = p.name;
      btn.dataset.url = p.url;
      if (!p.url) btn.title = '手动填写任意 OpenAI 兼容端点';
      btn.addEventListener('click', () => {
        els.baseUrl.value = p.url;
        fillModelOptions(p.models, true);
        markActiveProvider(p.url);
        syncModelChips();
      });
      els.providerRow.appendChild(btn);
    }
  }
  els.baseUrl.addEventListener('input', () => {
    const p = providerByUrl(els.baseUrl.value);
    fillModelOptions(p ? p.models : [], true);
    markActiveProvider(els.baseUrl.value);
  });

  // ---------- 折叠式模型选择列表 ----------
  function pickModel(p, m) {
    els.baseUrl.value = p.url;
    fillModelOptions(p.models, false);
    markActiveProvider(p.url);
    els.model.value = m;
    syncModelChips();
  }
  function syncModelChips() {
    const cur = els.model.value.trim();
    for (const chip of els.modelGroups.querySelectorAll('.model-chip')) {
      chip.classList.toggle('selected', chip.dataset.model === cur);
    }
  }
  function renderModelGroups() {
    els.modelGroups.innerHTML = '';
    const total = PROVIDERS.reduce((n, p) => n + p.models.length, 0);
    els.modelToggleText.textContent = `从模型列表选择（${total} 个）`;
    for (const p of PROVIDERS) {
      if (!p.url || !p.models.length) continue;
      const group = document.createElement('div');
      group.className = 'model-group';
      const name = document.createElement('div');
      name.className = 'model-group-name';
      name.textContent = p.name;
      group.appendChild(name);
      const chips = document.createElement('div');
      chips.className = 'model-chips';
      for (const m of p.models) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'model-chip';
        chip.dataset.model = m;
        chip.textContent = m;
        chip.title = `${p.name} · ${m}`;
        chip.addEventListener('click', () => pickModel(p, m));
        chips.appendChild(chip);
      }
      group.appendChild(chips);
      els.modelGroups.appendChild(group);
    }
  }
  els.modelToggle.addEventListener('click', () => {
    const show = els.modelGroups.hidden;
    els.modelGroups.hidden = !show;
    els.modelToggle.classList.toggle('open', show);
    els.modelToggle.setAttribute('aria-expanded', String(show));
    if (show) syncModelChips();
  });
  els.model.addEventListener('input', syncModelChips);

  function enableDialogLightDismissFallback(dialogEl, canDismiss) {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    let pressedOutside = false;
    const isOutside = (e) => {
      const r = dialogEl.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    dialogEl.addEventListener('pointerdown', (e) => {
      pressedOutside = canDismiss() && isOutside(e);
    });
    dialogEl.addEventListener('pointerup', (e) => {
      if (pressedOutside && canDismiss() && isOutside(e)) dialogEl.close();
      pressedOutside = false;
    });
  }
  enableDialogLightDismissFallback(els.settingsDialog, () => !requireSettingsSave);
  enableDialogLightDismissFallback(els.lightbox, () => true);

  els.settingsDialog.addEventListener('cancel', (e) => {
    if (requireSettingsSave) e.preventDefault();
  });

  function openSettings(requireSave) {
    requireSettingsSave = !!requireSave;
    els.baseUrl.value = (config && config.base_url) || '';
    els.apiKey.value = (config && config.api_key) || '';
    els.model.value = (config && config.model) || '';
    const p = providerByUrl(els.baseUrl.value);
    fillModelOptions(p ? p.models : [], false);
    markActiveProvider(els.baseUrl.value);
    els.cfgError.hidden = true;
    els.closeSettings.hidden = requireSettingsSave;
    els.closeX.hidden = requireSettingsSave;
    els.settingsDialog.setAttribute('closedby', requireSettingsSave ? 'none' : 'any');
    if (!els.settingsDialog.open) els.settingsDialog.showModal();
    syncModelChips();
    (requireSettingsSave ? els.baseUrl : els.apiKey).focus();
  }
  function closeSettings() {
    if (els.settingsDialog.open) els.settingsDialog.close();
  }

  els.settingsForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const base_url = els.baseUrl.value.trim();
    const api_key = els.apiKey.value.trim();
    const model = els.model.value.trim();
    const fail = (msg) => {
      els.cfgError.textContent = msg;
      els.cfgError.hidden = false;
    };
    if (!/^https?:\/\/.+/i.test(base_url)) return fail('Base URL 必须以 http:// 或 https:// 开头。');
    try { new URL(base_url); } catch { return fail('Base URL 格式不正确，请检查。'); }
    if (!model) return fail('请填写模型名称。');
    config = { base_url, api_key, model };
    localStorage.setItem(LS_CONFIG_KEY, JSON.stringify(config));
    updateModelLabel();
    requireSettingsSave = false;
    closeSettings();
  });
  els.closeSettings.addEventListener('click', closeSettings);
  els.closeX.addEventListener('click', closeSettings);
  els.settingsBtn.addEventListener('click', () => openSettings(false));
  els.modelLabel.addEventListener('click', () => openSettings(false));

  function updateModelLabel() {
    if (config && config.model) {
      let host = '';
      try { host = new URL(config.base_url).host; } catch { host = config.base_url || ''; }
      els.modelLabel.textContent = host ? `${config.model} · ${host}` : config.model;
      els.modelLabel.classList.remove('unconfigured');
      return;
    }
    if (serverConfigStatus.server_configured) {
      els.modelLabel.textContent = `服务端托管 · ${serverConfigStatus.model}`;
      els.modelLabel.classList.remove('unconfigured');
      return;
    }
    els.modelLabel.textContent = '未配置模型';
    els.modelLabel.classList.add('unconfigured');
  }

  // ---------- 业务语义层（YAML） ----------
  async function refreshSemanticStatus() {
    try {
      const data = await api(`/api/semantic/${encodeURIComponent(sessionId)}`);
      semanticTemplate = data.template || '';
      els.semanticBtn.classList.toggle('active', !!data.configured);
      return data;
    } catch {
      els.semanticBtn.classList.remove('active');
      return { yaml: '', template: semanticTemplate, configured: false };
    }
  }
  async function openSemantic() {
    els.semanticError.hidden = true;
    const data = await refreshSemanticStatus();
    els.semanticYaml.value = data.yaml || '';
    if (!els.semanticDialog.open) els.semanticDialog.showModal();
    els.semanticYaml.focus();
  }
  function closeSemantic() {
    if (els.semanticDialog.open) els.semanticDialog.close();
  }
  enableDialogLightDismissFallback(els.semanticDialog, () => true);
  els.semanticBtn.addEventListener('click', openSemantic);
  els.semanticClose.addEventListener('click', closeSemantic);
  els.semanticX.addEventListener('click', closeSemantic);
  els.semanticTemplate.addEventListener('click', () => {
    els.semanticYaml.value = semanticTemplate || '';
    els.semanticError.hidden = true;
  });
  els.semanticClear.addEventListener('click', () => {
    els.semanticYaml.value = '';
    els.semanticError.hidden = true;
  });
  els.semanticForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    els.semanticError.hidden = true;
    try {
      const res = await api(`/api/semantic/${encodeURIComponent(sessionId)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ yaml: els.semanticYaml.value }),
      });
      els.semanticBtn.classList.toggle('active', !!res.configured);
      closeSemantic();
    } catch (err) {
      els.semanticError.textContent = err.message;
      els.semanticError.hidden = false;
    }
  });

  // ---------- 大图预览 Lightbox ----------
  function openLightbox(url, title) {
    els.lightboxImg.src = url;
    els.lightboxTitle.textContent = title || '分析图表';
    els.lightboxDl.href = url;
    els.lightboxDl.download = (title || 'chart').replace(/\s+/g, '-') + '.png';
    if (!els.lightbox.open) els.lightbox.showModal();
  }
  els.lightboxClose.addEventListener('click', () => {
    if (els.lightbox.open) els.lightbox.close();
  });

  // ---------- 数据集 chips ----------
  function renderChips() {
    els.chips.innerHTML = '';
    els.chips.hidden = datasets.length === 0;
    els.datasetBadge.hidden = datasets.length === 0;
    if (datasets.length > 0) {
      els.datasetBadge.textContent = `已加载 ${datasets.length} 个数据集`;
    }
    for (const ds of datasets) {
      const chip = document.createElement('span');
      chip.className = 'chip';
      if (ds.note) chip.title = ds.note;
      const extMatch = String(ds.name || '').match(/\.([a-z0-9]+)$/i);
      if (extMatch) {
        const ext = document.createElement('span');
        ext.className = 'chip-ext';
        ext.textContent = extMatch[1];
        chip.appendChild(ext);
      }
      const nameNode = document.createElement('span');
      nameNode.textContent = ds.name;
      const metaNode = document.createElement('span');
      metaNode.className = 'chip-meta';
      metaNode.textContent = `${ds.rows}×${ds.cols}`;
      const x = document.createElement('button');
      x.type = 'button';
      x.textContent = '✕';
      x.setAttribute('aria-label', `移除数据集 ${ds.name}`);
      x.title = '移除该数据集';
      x.addEventListener('click', async () => {
        try {
          await api(`/api/datasets/${encodeURIComponent(sessionId)}/${encodeURIComponent(ds.dataset_id)}`, { method: 'DELETE' });
        } catch { /* 数据集可能已被服务端移除，直接本地清理 */ }
        const idx = datasets.indexOf(ds);
        if (idx !== -1) datasets.splice(idx, 1);
        renderChips();
      });
      chip.appendChild(nameNode);
      chip.appendChild(metaNode);
      chip.appendChild(x);
      els.chips.appendChild(chip);
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || uploading) return;
    uploading = true;
    els.add.disabled = true;
    try {
      for (const file of files) {
        if (!/\.(csv|tsv|txt|json|jsonl|ndjson|xlsx)$/i.test(file.name)) {
          addMessage('agent error', '<p>仅支持 .csv / .tsv / .txt / .json / .jsonl / .ndjson / .xlsx 文件：「' + escapeHtml(file.name) + '」已忽略。</p>');
          continue;
        }
        if (file.size > 50 * 1024 * 1024) {
          addMessage('agent error', '<p>「' + escapeHtml(file.name) + '」超过 50MB 上限。</p>');
          continue;
        }
        const form = new FormData();
        form.append('session_id', sessionId);
        form.append('file', file);
        try {
          const info = await api('/api/datasets', { method: 'POST', body: form });
          datasets.push(info);
          const colNames = (info.columns || []).map((c) => c.name).slice(0, 12);
          const extra = (info.columns || []).length > 12 ? ` 等 ${info.columns.length} 列` : '';
          const note = info.note ? '<p>' + escapeHtml(info.note) + '</p>' : '';
          addMessage('agent', '<p>已加载数据集 <strong>' + escapeHtml(info.name) + '</strong>：'
            + info.rows + ' 行 × ' + info.cols + ' 列（'
            + escapeHtml(colNames.join('、')) + escapeHtml(extra) + '）</p>' + note);
        } catch (e) {
          addMessage('agent error', '<p>「' + escapeHtml(file.name) + '」上传失败：' + escapeHtml(e.message) + '</p>');
        }
      }
    } finally {
      uploading = false;
      els.add.disabled = false;
      els.fileInput.value = '';
      renderChips();
    }
  }

  els.add.addEventListener('click', () => els.fileInput.click());
  els.fileInput.addEventListener('change', () => uploadFiles(els.fileInput.files));

  // 拖拽上传支持
  let dragDepth = 0;
  els.chatCol.addEventListener('dragenter', (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
    e.preventDefault();
    dragDepth += 1;
    els.dropOverlay.hidden = false;
  });
  els.chatCol.addEventListener('dragover', (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
    e.preventDefault();
  });
  els.chatCol.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) els.dropOverlay.hidden = true;
  });
  els.chatCol.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    els.dropOverlay.hidden = true;
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  // ---------- 结果渲染 ----------
  function renderTable(table) {
    if (!table || !Array.isArray(table.columns)) return '';
    const tableId = 'tbl-' + (++tableSeq);
    tableStore.set(tableId, { columns: table.columns, rows: table.rows || [] });
    const wrapper = document.createElement('div');
    wrapper.className = 'table-wrapper scroller';
    wrapper.tabIndex = 0;
    wrapper.setAttribute('role', 'region');
    wrapper.setAttribute('aria-label', '分析结果数据表');

    const tbl = document.createElement('table');
    const thead = document.createElement('thead');
    const headTr = document.createElement('tr');
    for (const c of table.columns) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = c;
      headTr.appendChild(th);
    }
    thead.appendChild(headTr);
    tbl.appendChild(thead);

    const tbody = document.createElement('tbody');
    for (const row of (table.rows || [])) {
      const tr = document.createElement('tr');
      for (const cell of row) {
        const td = document.createElement('td');
        td.textContent = (cell === null || cell === undefined) ? '' : String(cell);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    wrapper.appendChild(tbl);

    const holder = document.createElement('div');
    const bar = document.createElement('div');
    bar.className = 'table-actions';
    for (const [fmt, label] of [['csv', '导出 CSV'], ['xlsx', '导出 Excel']]) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'table-export-btn';
      btn.dataset.tableId = tableId;
      btn.dataset.format = fmt;
      btn.textContent = label;
      bar.appendChild(btn);
    }
    holder.appendChild(bar);
    holder.appendChild(wrapper);
    if (table.truncated) {
      const note = document.createElement('p');
      note.className = 'table-note';
      note.textContent = `仅展示前 ${(table.rows || []).length} 行（共 ${table.total_rows} 行）`;
      holder.appendChild(note);
    }
    return holder.innerHTML;
  }

  function renderSuggestions(items) {
    if (!Array.isArray(items) || !items.length) return '';
    let html = '<div class="suggestions" aria-label="追问建议">';
    for (const s of items) {
      if (typeof s !== 'string' || !s.trim()) continue;
      html += `<button type="button" class="suggestion-chip" data-prompt="${escapeHtml(s)}">${escapeHtml(s)}</button>`;
    }
    return html + '</div>';
  }

  async function exportTable(tableId, format) {
    const table = tableStore.get(tableId);
    if (!table) return;
    try {
      const resp = await fetch('/api/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Id': clientId },
        body: JSON.stringify({ table, format }),
      });
      if (!resp.ok) {
        let detail = 'HTTP ' + resp.status;
        try { detail = (await resp.json()).detail || detail; } catch { /* 保留默认 */ }
        throw new Error(detail);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `result.${format}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      addMessage('agent error', '<p>导出失败：' + escapeHtml(e.message) + '</p>');
    }
  }

  // ---------- 交互式图表（ECharts，spec 由沙箱产出） ----------
  function renderSpecs(specs) {
    if (!Array.isArray(specs) || !specs.length) return '';
    let html = '';
    let n = 0;
    specs.forEach((spec) => {
      if (!spec || typeof spec !== 'object' || !Array.isArray(spec.series) || !spec.series.length) return;
      n += 1;
      const id = 'spec-' + (++specSeq);
      specStore.set(id, spec);
      const title = spec.title && typeof spec.title.text === 'string' && spec.title.text.trim()
        ? spec.title.text.trim() : `交互图表 ${n}`;
      html += `<figure class="chart-card">
        <figcaption>
          <span>${escapeHtml(title)}</span>
          <span class="chart-actions">
            <button type="button" class="chart-dl-btn" data-spec-id="${id}">⬇ 下载</button>
          </span>
        </figcaption>
        <div class="chart-canvas" data-spec-id="${id}"></div>
      </figure>`;
    });
    return html;
  }

  function mountCharts(root) {
    for (const [el, chart] of chartInstances) {
      if (!el.isConnected) { chart.dispose(); chartInstances.delete(el); }
    }
    if (!window.echarts || !root) return;
    root.querySelectorAll('.chart-canvas[data-spec-id]').forEach((el) => {
      if (chartInstances.has(el)) return;
      const spec = specStore.get(el.dataset.specId);
      if (!spec) return;
      try {
        const chart = window.echarts.init(el);
        chart.setOption(spec, true);
        chartInstances.set(el, chart);
      } catch (e) {
        el.textContent = '图表渲染失败：' + e.message;
      }
    });
  }

  function downloadSpec(specId) {
    const el = els.messages.querySelector(`.chart-canvas[data-spec-id="${specId}"]`);
    const chart = el && chartInstances.get(el);
    if (!chart) return;
    const a = document.createElement('a');
    a.href = chart.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: '#ffffff' });
    a.download = `chart-${specId}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  window.addEventListener('resize', () => {
    for (const chart of chartInstances.values()) chart.resize();
  });

  function renderCharts(charts) {
    if (!Array.isArray(charts) || !charts.length) return '';
    let html = '';
    charts.forEach((ch, i) => {
      if (!ch || typeof ch.url !== 'string' || !ch.url.startsWith('/api/charts/')) return;
      const safeUrl = escapeHtml(ch.url);
      const safeName = escapeHtml(ch.name || `chart-${i + 1}.png`);
      const label = `分析图表 ${i + 1}`;
      html += `<figure class="chart-card">
        <figcaption>
          <span>${label}</span>
          <span class="chart-actions">
            <button type="button" class="chart-zoom-btn" data-url="${safeUrl}" data-title="${label}">放大</button>
            <a class="chart-dl" href="${safeUrl}" download="${safeName}" title="下载 PNG 图片">⬇ 下载</a>
          </span>
        </figcaption>
        <div class="chart-img-wrap">
          <img src="${safeUrl}" alt="${label}" loading="lazy" data-zoom-url="${safeUrl}" data-zoom-title="${label}" />
        </div>
      </figure>`;
    });
    return html;
  }

  function renderClarifyOptions(options) {
    if (!Array.isArray(options) || !options.length) return '';
    let html = '<div class="clarify-options" aria-label="澄清选项">';
    for (const opt of options) {
      if (typeof opt !== 'string' || !opt.trim()) continue;
      html += `<button type="button" class="clarify-chip" data-clarify="${escapeHtml(opt)}">${escapeHtml(opt)}</button>`;
    }
    return html + '</div>';
  }

  function renderAgentResult(res) {
    let html = mdLite(res.answer || '（无回答）');
    html += renderClarifyOptions(res.clarify_options);
    html += renderSpecs(res.specs);
    html += renderCharts(res.charts);
    if (res.table) html += renderTable(res.table);
    html += renderSuggestions(res.suggestions);
    if (res.code) {
      html += `<details>
        <summary>查看执行代码</summary>
        <div class="code-block">
          <div class="code-bar">
            <span>Python · Pandas</span>
            <button type="button" class="copy-code-btn">复制代码</button>
          </div>
          <pre>${escapeHtml(res.code)}</pre>
        </div>
      </details>`;
    }
    return html;
  }

  // 消息区事件委托：复制代码、图表放大、导出表格、示例与追问建议/澄清点击
  els.messages.addEventListener('click', async (e) => {
    const clarifyBtn = e.target.closest('.clarify-chip');
    if (clarifyBtn && clarifyBtn.dataset.clarify) {
      if (busy) return;
      els.input.value = clarifyBtn.dataset.clarify;
      syncTextareaHeight();
      send();
      return;
    }

    const promptBtn = e.target.closest('.prompt-card, .suggestion-chip');
    if (promptBtn && promptBtn.dataset.prompt) {
      els.input.value = promptBtn.dataset.prompt;
      syncTextareaHeight();
      els.input.focus();
      return;
    }

    const exportBtn = e.target.closest('.table-export-btn');
    if (exportBtn && exportBtn.dataset.tableId) {
      exportTable(exportBtn.dataset.tableId, exportBtn.dataset.format || 'csv');
      return;
    }

    const specDlBtn = e.target.closest('.chart-dl-btn');
    if (specDlBtn && specDlBtn.dataset.specId) {
      downloadSpec(specDlBtn.dataset.specId);
      return;
    }

    const zoomBtn = e.target.closest('.chart-zoom-btn');
    if (zoomBtn && zoomBtn.dataset.url) {
      openLightbox(zoomBtn.dataset.url, zoomBtn.dataset.title);
      return;
    }

    const zoomImg = e.target.closest('img[data-zoom-url]');
    if (zoomImg && zoomImg.dataset.zoomUrl) {
      openLightbox(zoomImg.dataset.zoomUrl, zoomImg.dataset.zoomTitle);
      return;
    }

    const copyBtn = e.target.closest('.copy-code-btn');
    if (copyBtn) {
      const pre = copyBtn.closest('.code-block')?.querySelector('pre');
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.textContent || '');
        const prev = copyBtn.textContent;
        copyBtn.textContent = '已复制 ✓';
        setTimeout(() => { copyBtn.textContent = prev; }, 1400);
      } catch {
        copyBtn.textContent = '复制失败';
      }
    }
  });

  // ---------- 侧边栏：历史会话 ----------
  async function refreshSessionList() {
    try {
      const data = await api('/api/sessions');
      sessions = data.sessions || [];
    } catch {
      sessions = [];
    }
    renderSessionList();
  }

  function renderSessionList() {
    els.historyList.innerHTML = '';
    if (!sessions.length) {
      const empty = document.createElement('div');
      empty.className = 'history-empty';
      empty.textContent = '还没有历史会话\n上传数据并提问后会自动保存';
      empty.style.whiteSpace = 'pre-line';
      els.historyList.appendChild(empty);
      return;
    }
    for (const s of sessions) {
      const item = document.createElement('div');
      item.className = 'history-item' + (s.id === sessionId ? ' active' : '');
      item.title = s.title;
      item.tabIndex = 0;
      item.setAttribute('role', 'button');

      const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      icon.setAttribute('viewBox', '0 0 16 16');
      icon.setAttribute('fill', 'none');
      icon.setAttribute('aria-hidden', 'true');
      icon.classList.add('h-icon');
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('d', 'M3 4.5A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5v5a1.5 1.5 0 0 1-1.5 1.5H7l-2.5 2V11H4.5A1.5 1.5 0 0 1 3 9.5v-5Z');
      path.setAttribute('stroke', 'currentColor');
      path.setAttribute('stroke-width', '1.3');
      path.setAttribute('stroke-linejoin', 'round');
      icon.appendChild(path);

      const title = document.createElement('span');
      title.className = 'h-title';
      title.textContent = s.title;

      const time = document.createElement('span');
      time.className = 'h-time';
      time.textContent = fmtTime(s.updated_at);

      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'h-del';
      del.textContent = '✕';
      del.setAttribute('aria-label', `删除会话 ${s.title}`);
      del.title = '删除该会话';
      del.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (busy) return;
        if (!confirm(`确定删除会话「${s.title}」？删除后不可恢复。`)) return;
        try {
          await api(`/api/sessions/${encodeURIComponent(s.id)}`, { method: 'DELETE' });
        } catch { /* 可能已被其他窗口删除 */ }
        if (s.id === sessionId) startNewChat();
        await refreshSessionList();
      });

      item.appendChild(icon);
      item.appendChild(title);
      item.appendChild(time);
      item.appendChild(del);

      const activate = () => {
        if (!busy) {
          switchSession(s.id);
          setSidebarOpen(false);
        }
      };
      item.addEventListener('click', activate);
      item.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activate();
        }
      });
      els.historyList.appendChild(item);
    }
  }

  function clearThread() {
    els.messages.innerHTML = WELCOME_HTML;
    mountCharts(null);
  }

  async function switchSession(id) {
    if (id === sessionId && els.messages.querySelector('.msg')) return;
    const seq = ++switchSeq;
    sessionId = id;
    localStorage.setItem(LS_SESSION_KEY, sessionId);
    renderSessionList();
    clearThread();
    datasets.length = 0;
    renderChips();
    try {
      const detail = await api(`/api/sessions/${encodeURIComponent(id)}`);
      if (seq !== switchSeq) return;
      for (const m of detail.messages || []) {
        if (m.role === 'user') {
          addMessage('user', mdLite(m.content));
        } else if (m.role === 'assistant') {
          const meta = m.meta || {};
          addMessage('agent', renderAgentResult({
            answer: m.content, table: meta.table, charts: meta.charts, specs: meta.specs,
            code: meta.code, suggestions: meta.suggestions, clarify_options: meta.clarify_options,
          }));
        }
      }
      mountCharts(els.messages);
      if (!(detail.messages || []).length) clearThread();
      const ds = await api(`/api/datasets/${encodeURIComponent(id)}`);
      if (seq !== switchSeq) return;
      datasets.push(...(ds.datasets || []));
      renderChips();
      refreshSemanticStatus();
    } catch (e) {
      if (seq !== switchSeq) return;
      addMessage('agent error', '<p>加载历史会话失败：' + escapeHtml(e.message) + '</p>');
    }
    scrollMessagesToBottom();
  }

  function startNewChat() {
    switchSeq += 1;
    sessionId = newSessionId();
    localStorage.setItem(LS_SESSION_KEY, sessionId);
    datasets.length = 0;
    renderChips();
    clearThread();
    renderSessionList();
    refreshSemanticStatus();
    setSidebarOpen(false);
    els.input.focus();
  }

  els.newChat.addEventListener('click', () => { if (!busy) startNewChat(); });

  // ---------- 侧边栏：主题切换 ----------
  function applyTheme(id) {
    const valid = THEMES.some((t) => t.id === id) ? id : 'classic';
    document.documentElement.dataset.theme = valid;
    localStorage.setItem(LS_THEME_KEY, valid);
    for (const btn of els.themePopup.querySelectorAll('.theme-option')) {
      const active = btn.dataset.theme === valid;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-checked', String(active));
    }
  }
  function renderThemePopup() {
    els.themePopup.innerHTML = '<div class="theme-popup-title">选择对话主题</div>';
    for (const t of THEMES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'theme-option';
      btn.setAttribute('role', 'menuitemradio');
      btn.dataset.theme = t.id;
      const swatch = document.createElement('span');
      swatch.className = 'theme-swatch';
      swatch.style.background =
        `linear-gradient(135deg, ${t.bg} 0 55%, ${t.panel} 55% 78%, ${t.accent} 78% 100%)`;
      const label = document.createElement('span');
      label.textContent = t.name;
      const desc = document.createElement('span');
      desc.className = 'theme-desc';
      desc.textContent = t.desc;
      btn.appendChild(swatch);
      btn.appendChild(label);
      btn.appendChild(desc);
      btn.addEventListener('click', () => {
        applyTheme(t.id);
        toggleThemePopup(false);
      });
      els.themePopup.appendChild(btn);
    }
  }
  function toggleThemePopup(force) {
    const show = force !== undefined ? force : els.themePopup.hidden;
    els.themePopup.hidden = !show;
    els.dotsBtn.classList.toggle('open', show);
    els.dotsBtn.setAttribute('aria-expanded', String(show));
  }
  els.dotsBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleThemePopup();
  });
  document.addEventListener('click', (e) => {
    if (!els.themePopup.hidden && !els.themePopup.contains(e.target)) toggleThemePopup(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (!els.themePopup.hidden) toggleThemePopup(false);
      if (els.sidebar.classList.contains('open')) setSidebarOpen(false);
    }
  });

  // ---------- 输入框自适应高度（field-sizing: content 降级方案） ----------
  const supportsFieldSizing = typeof CSS !== 'undefined' && CSS.supports && CSS.supports('field-sizing', 'content');
  function syncTextareaHeight() {
    if (supportsFieldSizing) return;
    els.input.style.height = 'auto';
    els.input.style.height = Math.min(els.input.scrollHeight, 160) + 'px';
  }
  els.input.addEventListener('input', syncTextareaHeight);

  // ---------- 发送（含 IME 组合输入保护） ----------
  async function send() {
    if (busy) return;
    const question = els.input.value.trim();
    if (!question) return;
    if ((!config || !config.base_url || !config.model) && !serverConfigStatus.server_configured) {
      openSettings(true);
      return;
    }

    busy = true;
    els.send.disabled = true;
    addMessage('user', mdLite(question));
    els.input.value = '';
    syncTextareaHeight();
    const typing = addMessage('agent',
      '<span class="typing"><i class="dot"></i><i class="dot"></i><i class="dot"></i><span>正在分析数据并生成结果…</span></span>');

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Id': clientId },
        body: JSON.stringify({
          config: config || {},
          session_id: sessionId,
          message: question,
          dataset_ids: datasets.map((d) => d.dataset_id),
        }),
      });
      if (!resp.ok) {
        let detail = 'HTTP ' + resp.status;
        try {
          detail = (await resp.json()).detail || detail;
        } catch { /* 保留默认 */ }
        throw new Error(detail);
      }

      const statusEl = document.createElement('div');
      statusEl.className = 'stream-status';
      statusEl.textContent = '正在生成分析代码…';
      const answerEl = document.createElement('div');
      const extrasEl = document.createElement('div');
      typing.innerHTML = '';
      typing.append(statusEl, answerEl, extrasEl);

      let answer = '';
      let final = null;
      let suggestions = [];
      const handleEvent = (ev) => {
        if (ev.type === 'plan') {
          statusEl.textContent = ev.reason ? '思路：' + ev.reason : '正在执行代码…';
        } else if (ev.type === 'result') {
          statusEl.textContent = '已得到结果，正在生成结论…';
          extrasEl.innerHTML = renderSpecs(ev.specs) + renderCharts(ev.charts)
            + (ev.table ? renderTable(ev.table) : '');
          mountCharts(extrasEl);
          scrollMessagesToBottom();
        } else if (ev.type === 'delta') {
          answer += ev.text;
          answerEl.innerHTML = mdLite(answer);
          scrollMessagesToBottom();
        } else if (ev.type === 'done') {
          final = ev;
        } else if (ev.type === 'suggestions') {
          suggestions = ev.items || [];
        } else if (ev.type === 'title') {
          refreshSessionList();
        } else if (ev.type === 'error') {
          throw new Error(ev.message);
        }
      };

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sep = buffer.indexOf('\n\n');
        while (sep >= 0) {
          const line = buffer.slice(0, sep).split('\n').find((l) => l.startsWith('data:'));
          buffer = buffer.slice(sep + 2);
          if (line) handleEvent(JSON.parse(line.slice(5).trim()));
          sep = buffer.indexOf('\n\n');
        }
      }

      if (!final) throw new Error('连接中断，没有收到完整结果。');
      typing.innerHTML = renderAgentResult(Object.assign({}, final, { suggestions }));
      mountCharts(typing);
      refreshSessionList();
    } catch (e) {
      const msgEl = typing.closest('.msg');
      if (msgEl) msgEl.classList.add('error');
      typing.innerHTML = `<div class="error-banner"><span class="error-icon" aria-hidden="true">⚠</span><div class="error-body">${mdLite(e.message)}</div></div>`;
    } finally {
      busy = false;
      els.send.disabled = false;
      scrollMessagesToBottom();
      els.input.focus();
    }
  }

  els.send.addEventListener('click', send);
  els.input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      // IME 输入法确认候选词时不提前发送（含 Safari keyCode === 229 兼容）
      if (e.isComposing || e.keyCode === 229) return;
      send();
    }
  });

  // ---------- 启动 ----------
  clearThread();
  renderProviders();
  renderModelGroups();
  updateModelLabel();
  renderThemePopup();
  applyTheme(localStorage.getItem(LS_THEME_KEY) || 'classic');
  (async () => {
    try {
      serverConfigStatus = await api('/api/config/status');
    } catch { /* 保持默认未配置 */ }
    updateModelLabel();
    if ((!config || !config.base_url || !config.model) && !serverConfigStatus.server_configured) {
      openSettings(true);
    } else {
      els.input.focus();
    }
    await refreshSessionList();
    if (sessions.some((s) => s.id === sessionId)) switchSession(sessionId);
    else { datasets.length = 0; renderChips(); refreshSemanticStatus(); }
  })();
})();
