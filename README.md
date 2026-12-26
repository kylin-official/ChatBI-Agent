# ChatBI 数据式对话分析 Agent

用自然语言对话完成数据分析的 ChatBI Agent 项目。

## 简介

本项目把「对话」变成数据查询与分析入口：用户上传数据文件，用自然语言提问，Agent 负责理解意图、生成并执行分析代码、汇总结果并给出可读的结论。

## 功能范围

- **网页版**：纯 HTML/CSS/JavaScript 前端 + Python FastAPI 后端（单端口托管，无 CORS）。
- **数据处理**：DuckDB + Parquet 持久化存储 + Pandas 分析，支持百万级行数据（上限 200 万行、单文件 50MB）；支持上传 `.csv` / `.tsv` / `.txt` / `.json` / `.jsonl` / `.ndjson` / `.xlsx`。
  - 文本表格：UTF-8（含 BOM）/ GB18030 / UTF-16 自动解码；首选分隔符解析不出多列时自动嗅探逗号、分号、制表符、管道。
  - JSON：记录数组、二维数组、列字典、一维数组四种形态，另支持 `{"data": [...]}` 单键包装（自动展平）与 JSON Lines。
  - Excel：读取第一个工作表，多工作表时在上传结果里提示其余工作表名。
  - 类型保真与重启恢复：数据集转存为 Parquet 与 `manifest.json` 落盘，服务重启后可自动恢复；内联传输路径保留日期、时间差、类别、可空整数等 dtype 还原。
- **对话式分析**：大模型根据数据 schema 与可选业务语义层（YAML）生成 DuckDB SQL / Pandas 代码 → 受限沙箱执行 → 模型基于执行结果输出中文结论 + 数据表格；问题存在明显歧义时支持主动反问澄清（`clarify` 模式）；代码报错时自动带 traceback 重试一次。
- **流式输出**：`POST /api/chat` 以 SSE（`text/event-stream`）返回，事件依次为 `plan`（分析思路 + 代码）→ `result`（表格与图表，先于结论到达）→ `delta`（结论增量）→ `done`（整轮结果），随后可能补 `suggestions`（追问建议）与 `title`（首轮的会话标题），异常为 `error`。前端边收边渲染：先出状态行，再出图表/表格，最后逐字补结论。
- **列画像进 prompt**：每列向规划模型给出 dtype、唯一值数、缺失数，以及枚举取值（唯一值 ≤ 20 时全列）、高频取值 Top 5 或数值/时间范围，减少模型臆造列名与取值。
- **数据可视化**：优先交互式图表——模型把 ECharts option 赋给 `chart_spec`，沙箱只做形状与体积校验（≤ 512KB/张、≤ 6 张/轮），前端用本地 vendor 的 ECharts 渲染，可悬停看数值、可下载 PNG；ECharts 不擅长的图（热力图、箱线图、直方图等）回落到 matplotlib / seaborn，在沙箱内自动捕获为 PNG（Agg 后端、中文字体已配置）。两类图都以图表卡片内嵌在回答中。
- **结果表导出**：每张结果表下方有「导出 CSV」「导出 Excel」按钮，走 `POST /api/export`（CSV 带 UTF-8 BOM，Excel 走 openpyxl；上限 2 万行 × 200 列）。
- **追问建议**：每轮结论后由一次独立的短调用生成 2–3 条可点击的追问 chip（12 秒超时，失败不影响本轮结果）。
- **多轮上下文**：历史由服务端 PostgreSQL 提供（不再信任前端传来的历史），并把上一轮的结果表前 5 行、图表数量与执行代码摘要拼进规划 prompt，「把刚才那张表按月份拆」这类追问能接上。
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

### Docker

```bash
docker compose up --build   # 然后访问 http://127.0.0.1:8000
```

会话历史落在 PostgreSQL 命名卷 `pg-data`，数据集与图表落在命名卷 `chatbi-data`（容器内 `/app/backend/data`），重建容器不丢历史。

## 自检与验证

```bash
# 回归测试（沙箱、解析、导出、会话隔离、图表 TTL、HTTP 接口）
pip install -r backend/requirements-dev.txt
python -m pytest -q

# 沙箱执行（含图表捕获与 dtype 还原）、数据解析、URL 安全校验
python -m backend.selfcheck

# Agent 编排链路（规划→执行→总结→重试→兜底，使用内置 mock 模型服务，7 项）
python -m backend.selfcheck_agent

# 端到端演示服务器：mock 模型 + 真实前后端路由，仅供本机 UI 验收
python -m backend.e2e_demo   # 打开 http://127.0.0.1:8001
```

GitHub Actions（`.github/workflows/ci.yml`）在每次 push / PR 上跑 `pytest`、`selfcheck` 与 `eval --ref`。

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
│   ├── main.py           # FastAPI 入口：上传、SSE 对话、导出、会话、图表、静态托管
│   ├── data_store.py     # 会话级数据集存储（DuckDB + Parquet 持久化）、解析与列画像
│   ├── semantic.py       # 轻量 YAML 业务语义层存储与 Prompt 格式化
│   ├── history_store.py  # 会话与消息持久化（PostgreSQL，按 owner 隔离）
│   ├── migrate_sqlite_to_pg.py # 旧版 SQLite 会话迁移到 PostgreSQL 的脚本
│   ├── charts.py         # 图表 PNG 磁盘存储、取回与过期清理
│   ├── export.py         # 结果表导出 CSV / Excel
│   ├── agent.py          # 规划→沙箱执行→总结 编排（含自动纠错重试、流式事件、追问建议）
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
│   ├── js/app.js
│   └── vendor/           # 本地 ECharts（6.1.0，Apache-2.0），不走 CDN
├── tests/                # pytest 回归测试
├── .github/workflows/ci.yml
├── Dockerfile
└── docker-compose.yml
```

## 安全设计

- **出站 URL 校验**：所有发往用户配置模型地址的请求仅允许 `http/https`；发请求前解析 host 并拒绝 localhost、环回、私有、链路本地及保留地址段。**影响**：本机部署的模型服务（如 `http://localhost:11434` 的 Ollama）会被拒绝，P0 需使用公网可达的模型端点。
- **代码执行沙箱**（best-effort 进程级隔离，非对抗级微虚机隔离）：模型生成的代码不进入服务进程，而是写入临时脚本以一次性子进程运行（`python -I`），15 秒超时强杀；POSIX 施加 `RLIMIT_AS/RLIMIT_CPU`，Windows 通过 Win32 Job Object 施加作业级内存、CPU 时间与进程数上限，父进程以信号量限制并发沙箱数；导入白名单（pandas/numpy/duckdb 受限只读代理/math/statistics/datetime/json/re/itertools/functools/collections/matplotlib/seaborn）；`open/exec/eval` 替换为帧检查存根——用户代码直接调用一律拒绝，库内部调用仅 `open` 限读写沙箱缓存目录、读额外允许 matplotlib 数据目录（MPLCONFIGDIR 指向 `backend/data/mplcache`，跨执行复用字体索引）；DuckDB 仅开放当前会话 Parquet 只读视图并锁死 `allowed_paths`、`enable_external_access=false` 与 `lock_configuration=true`，同时在 `sql()` 入口强制只读 SQL 校验、禁止 `duckdb.connect()` 新建连接；图表 PNG 回传上限 6 张/次、8MB/张。
- **惰性加载与多轮复用**：Parquet 数据集在沙箱内仅注册 DuckDB 只读视图（`t_i` / `df_i`），通过 AST 检测用户代码是否实际引用 `df_i`，纯 SQL 查询直接走 DuckDB 列式裁剪与谓词下推，不把整表反序列化到 Pandas 内存；内联 DataFrame 路径缓存 JSON 序列化结果；matplotlib 字体缓存目录固定在项目内跨执行复用；FastAPI 异步路由将沙箱执行、文件解析、导出与数据库读写卸载到线程池，避免阻塞事件循环。
- **会话隔离**：前端在 localStorage 生成匿名 `X-Client-Id`，所有会话接口据此校验归属，跨 client 读取 / 删除一律 404；历史以服务端 PostgreSQL 为准，前端不传历史。
- **图表存储**：PNG 落在 `backend/data/charts`，id 为 12 位十六进制（读取前正则校验，防路径穿越），24 小时后过期并由后台定时清理。
- **上传约束**：仅 `.csv/.tsv/.txt/.json/.jsonl/.ndjson/.xlsx`，单文件 ≤ 50MB，行数 ≤ 200 万；前端渲染统一 HTML 转义；ECharts 为本地 vendor 文件，不引入第三方 CDN。

## 已知限制

- 数据集以 Parquet 持久化落在服务器磁盘（`backend/data/datasets`，支持服务重启后恢复），但不跨会话共享。
- 交互式图表的 spec 由模型生成，ECharts 不支持的写法会被丢弃；需要热力图、箱线图这类图时仍走 matplotlib 静态 PNG。
- 匿名 `X-Client-Id` 只做隔离，不做身份认证：清空浏览器 localStorage 即丢失自己的历史会话。
- 沙箱为进程级隔离，不防御蓄意逃逸（如通过对象图遍历取得受限模块引用）。
- 文本表格默认把首行当表头，无表头文件会丢掉第一行数据；单列文件若每行都含同一分隔符，会被嗅探成多列。
- Excel 只读第一个工作表；旧版 `.xls` 不支持。
- 沙箱内时区列会还原为 UTC（原时区名丢失，瞬时时刻不变）；`period` 等无法 JSON 序列化的列降级为字符串。
- 规划 prompt 只展开前 60 列画像，超宽表的其余列仅给列名。

## 路线图

- P0（已完成）：上传 → 规划 → 沙箱执行 → 总结的最小闭环。
- P1（已完成）：SSE 流式输出、列画像进 prompt、数据集序列化与 matplotlib 字体缓存复用。
- P2（已完成）：结果表导出 CSV/Excel、追问建议、多轮带上结果表/图表摘要、交互式图表（ECharts）、pytest + CI + Docker、会话归属校验与图表 TTL。
- P3（进行中）：DuckDB + Parquet 持久化与惰性查询、轻量 YAML 语义层、反问澄清、PostgreSQL 存储已完成；待做：外部数据库只读直连、向量检索（pgvector）与 SQL 编译校验、权限与审计。

## 许可证

[MIT](LICENSE)
