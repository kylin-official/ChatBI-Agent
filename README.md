# ChatBI 数据式对话分析 Agent

用自然语言对话完成数据分析的 ChatBI Agent 项目。

## 简介

本项目把「对话」变成数据查询与分析入口：用户上传数据文件，用自然语言提问，Agent 负责理解意图、生成并执行分析代码、汇总结果并给出可读的结论。

## 功能范围

- **网页版**：纯 HTML/CSS/JavaScript 前端 + Python FastAPI 后端（单端口托管，无 CORS）。
- **数据处理**：Pandas 处理一维 / 二维数据；支持上传 `.csv` / `.tsv` / `.txt` / `.json` / `.jsonl` / `.ndjson` / `.xlsx`。
  - 文本表格：UTF-8（含 BOM）/ GB18030 / UTF-16 自动解码；首选分隔符解析不出多列时自动嗅探逗号、分号、制表符、管道。
  - JSON：记录数组、二维数组、列字典、一维数组四种形态，另支持 `{"data": [...]}` 单键包装（自动展平）与 JSON Lines。
  - Excel：读取第一个工作表，多工作表时在上传结果里提示其余工作表名。
  - 类型保真：日期、时间差、类别、可空整数等 JSON 承载不了的 dtype 会随数据一起传给沙箱并还原，模型代码可直接用 `.dt` / `.cat`。
- **对话式分析**：大模型根据数据 schema 生成 Pandas 代码 → 受限沙箱执行 → 模型基于执行结果输出中文结论 + 数据表格。代码报错时自动带 traceback 重试一次。
- **流式输出**：`POST /api/chat` 以 SSE（`text/event-stream`）返回，事件依次为 `plan`（分析思路 + 代码）→ `result`（表格与图表，先于结论到达）→ `delta`（结论增量）→ `done`（整轮结果），首轮额外补一个 `title`（模型生成的会话标题），异常为 `error`。前端边收边渲染：先出状态行，再出图表/表格，最后逐字补结论。
- **列画像进 prompt**：每列向规划模型给出 dtype、唯一值数、缺失数，以及枚举取值（唯一值 ≤ 20 时全列）、高频取值 Top 5 或数值/时间范围，减少模型臆造列名与取值。
- **数据可视化**：支持 matplotlib / seaborn 绘制二维图表（柱状图、折线图、散点图、直方图、箱线图、热力图等）。模型代码画的图在沙箱内自动捕获为 PNG（Agg 后端、中文字体已配置），以图表卡片内嵌在回答中展示；每张图右上角有下载按钮（`/api/charts/{id}` 提供 PNG）。
- **上传入口**：对话框左侧 ➕ 按钮选择文件，已上传数据集以 chip 展示、可移除。
- **模型接入**：进入页面时用户自行配置（OpenAI 兼容格式：Base URL / API Key / 模型名），保存在浏览器 localStorage，右上角 ⚙️ 可修改。内置 DeepSeek / 通义千问 / OpenAI 服务商快捷选择，点击自动填充 Base URL，模型候选随 URL 联动（仍可手输自定义端点与模型）。

## 快速开始

### Windows 一键启动

双击仓库根目录的 `start.bat`（首次运行会自动创建虚拟环境并安装依赖），然后浏览器访问 <http://127.0.0.1:8000>。

> 注意：必须先启动后端服务再访问页面。直接双击 `frontend/index.html`（file:// 协议）无法工作，页面打不开通常也是因为没有正在运行的服务。

### 手动启动（跨平台）

```bash
git clone https://github.com/kylin-official/ChatBI-Agent.git
cd ChatBI-Agent

# 建议使用虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r backend/requirements.txt

# 在仓库根目录启动（单端口同时提供 API 与前端页面）
uvicorn backend.main:app --port 8000
```

打开 <http://127.0.0.1:8000>，首次进入会要求填写模型服务配置（如阿里云 DashScope 兼容模式 `https://dashscope.aliyuncs.com/compatible-mode/v1`），然后上传数据文件并开始提问。

## 自检与验证

```bash
# 沙箱执行（含图表捕获与 dtype 还原）、数据解析、URL 安全校验
python -m backend.selfcheck

# Agent 编排链路（规划→执行→总结→重试→兜底，使用内置 mock 模型服务，7 项）
python -m backend.selfcheck_agent

# 端到端演示服务器：mock 模型 + 真实前后端路由，仅供本机 UI 验收
python -m backend.e2e_demo   # 打开 http://127.0.0.1:8001
```

## 评测

用固定数据集 + 参考实现量化「模型生成的代码算得对不对」，30 条用例覆盖聚合、排名、占比、
时间趋势、缺失值、极值、中位数与出图（`backend/eval_cases.py`）。

```bash
# 校验参考实现本身可执行（不联网）
python -m backend.eval --ref

# 用参考实现冒充模型输出，走完整 规划→沙箱→总结 链路，验证评测链路本身（不联网）
python -m backend.eval --mock

# 真实评测：环境变量或命令行传入模型配置
CHATBI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1 \
CHATBI_API_KEY=sk-xxx CHATBI_MODEL=qwen-plus python -m backend.eval
python -m backend.eval --only s01,u02     # 只跑部分用例
```

评分口径：

- **执行成功**：模型代码在沙箱里跑通。
- **结果正确**：沙箱结构化输出与参考实现一致。数值按 1e-6 容差比较，默认忽略行序
  （排名类用例要求行序一致），标量与 1×1 表格互相兼容，只比取值不比列名。
- **结论含数**：结论文本里出现参考答案的关键数字（标量必须出现，表格至少出现一个）。
- **出图**：`expect_chart` 用例必须产出图表。

参考实现用与被测 Agent 相同的沙箱执行，其输出即标准答案，期望值不手写。
每轮结果写入 `backend/data/eval_report.json`（含模型代码、结论与耗时，便于逐条复盘）。
注意 `url_guard` 会拒绝 localhost/内网端点，评测需使用公网可达的模型服务。

## 目录结构

```
.
├── backend/
│   ├── main.py           # FastAPI 入口：/api/datasets 上传、/api/chat 流式对话(SSE)、/api/charts 图表、静态托管
│   ├── data_store.py     # 会话级数据集存储与 CSV/JSON 解析、列画像
│   ├── charts.py         # 图表 PNG 内存存储与取回
│   ├── agent.py          # 规划→沙箱执行→总结 编排（含自动纠错重试、流式事件）
│   ├── executor.py       # 受限沙箱：一次性子进程执行模型生成的 Pandas 代码
│   ├── llm.py            # OpenAI 兼容 /chat/completions 客户端（普通 + 流式）
│   ├── url_guard.py      # 出站 URL 安全校验（SSRF 防护）
│   ├── selfcheck.py      # 后端自检
│   ├── selfcheck_agent.py# Agent 链路自检（mock 模型）
│   ├── eval.py           # 评测入口（--ref / --mock / 真实模型）
│   ├── eval_cases.py     # 30 条评测用例（问题 + 参考实现）
│   ├── eval_data/        # 评测数据集：sales.csv / users.csv / hr.csv
│   └── e2e_demo.py       # 端到端演示服务器（测试专用）
├── frontend/
│   ├── index.html        # 聊天页 + 模型配置弹窗
│   ├── css/style.css
│   └── js/app.js
└── README.md
```

## 安全设计

- **出站 URL 校验**：所有发往用户配置模型地址的请求仅允许 `http/https`；发请求前解析 host 并拒绝 localhost、环回、私有、链路本地及保留地址段。**影响**：本机部署的模型服务（如 `http://localhost:11434` 的 Ollama）会被拒绝，P0 需使用公网可达的模型端点。
- **代码执行沙箱**（best-effort，非对抗级隔离）：模型生成的代码不进入服务进程，而是写入临时脚本以一次性子进程运行（`python -I`），15 秒超时强杀；导入白名单（pandas/numpy/math/statistics/datetime/json/re/itertools/functools/collections/matplotlib/seaborn）；`open/exec/eval` 替换为帧检查存根——用户代码直接调用一律拒绝，库内部调用仅 `open` 限读写沙箱缓存目录、读额外允许 matplotlib 数据目录（MPLCONFIGDIR 指向 `backend/data/mplcache`，跨执行复用字体索引）；数据集经 stdin 以 JSON 传入（无 pickle 反序列化），并附带每列 dtype 元数据供子进程还原日期/类别等类型；图表 PNG 回传上限 6 张/次、8MB/张。
- **多轮复用**：数据集传给沙箱的 JSON 只序列化一次并缓存在会话数据集上，后续轮次直接复用；matplotlib 字体缓存目录固定在项目内（不放系统临时目录，避免被他人预占）。20 万行数据实测：序列化复用后每轮省约 0.6s，字体缓存复用后每轮省约 1.2s。
- **上传约束**：仅 `.csv/.tsv/.txt/.json/.jsonl/.ndjson/.xlsx`，单文件 ≤ 20MB，行数 ≤ 20 万；前端渲染统一 HTML 转义，无第三方脚本注入。

## 已知限制

- 图表仅支持二维静态图（matplotlib/seaborn 默认产物），交互式图表（plotly 等）未纳入。
- 数据集与图表仅存于服务器内存，重启即失；无多用户隔离与持久化。
- 沙箱为进程级隔离，不防御蓄意逃逸（如通过对象图遍历取得受限模块引用）。
- 文本表格默认把首行当表头，无表头文件会丢掉第一行数据；单列文件若每行都含同一分隔符，会被嗅探成多列。
- Excel 只读第一个工作表；旧版 `.xls` 不支持。
- 沙箱内时区列会还原为 UTC（原时区名丢失，瞬时时刻不变）；`period` 等无法 JSON 序列化的列降级为字符串。
- 规划 prompt 只展开前 60 列画像，超宽表的其余列仅给列名。

## 路线图（草案）

- P1（已完成）：SSE 流式输出、列画像进 prompt、数据集序列化与 matplotlib 字体缓存复用。
- P1（待做）：交互式图表、更多文件格式、会话持久化。
- P2：SQL 直连数据源、多轮中间结果复用、权限与审计。

## 许可证

[MIT](LICENSE)
