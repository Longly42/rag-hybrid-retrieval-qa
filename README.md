# RAG Hybrid Retrieval QA

一个面向专业文档的高精度检索增强生成（RAG）系统。通过 **BM25 + 向量双路混合检索**、**RRF 融合** 与 **Cross-Encoder 重排**，解决大模型在专业术语、代码函数及长尾知识上的幻觉问题。

## ✨ 核心特性

- **多源异构数据管道**：自研爬虫与解析器，支持 HTML、Markdown、reStructuredText 等多格式文档的结构化清洗，基于 `<section>` 递归与标题层级精准切分。
- **混合检索（Hybrid Search）**：针对纯向量检索在专有名词 / 精确关键词上召回不足的痛点，引入 BM25 与向量双路召回。
- **RRF 分数融合**：使用 Reciprocal Rank Fusion 算法解决异构检索得分量纲不一致问题，兼顾语义泛化与字面匹配。
- **Cross-Encoder 精排**：在 Top-50 处截断并接入 `bge-reranker-base` 重排模型，逐对推理打分，大幅提升 Top-K 命中率。
- **流式生成与引用溯源**：SSE 逐字推送（首字 1.4~2.8s，不用等整段生成完），答案里每个 `[n]` 都能反查回具体文档段落。
- **多轮对话**：带前文上下文，纯指代追问（「那这个配置应该怎么写」）能接上上一轮。
- **知识库范围面板**：左侧实时展示库里有哪些源、覆盖哪些话题，先让人知道能问什么。
- **高性能底层支持（规划中）**：检索层计划下沉至 C++17 内核（连续数组存储、最小堆 top-k 剪枝、无锁并发），解决大规模语料下的延迟瓶颈。

## 📊 当前指标

评测集 120 题（108 正 + 12 负，116 条 gold），四类均衡。完整逐轮记录见 [experiments.md](experiments.md)。

| 模块 | 状态 | 核心指标 |
| :--- | :--- | :--- |
| 数据清洗 | ✅ | 584 篇 → **16,869 chunk**（Python 标准库 / Django 5.2 / Vue 3 / Python-100-Days / Python 教程） |
| BM25 检索 | ✅ | **0.4 ~ 0.8 ms** / 次（Python 手写倒排） |
| 向量检索 | ✅ | `bge-base-zh-v1.5`，numpy 暴力检索（16,869 × 768 ≈ 48MB，不依赖 Chroma）；可选 HNSW 后端（`--mode vector_hnsw` / `rrf_hnsw`，自研图索引，召回代价 < 1.5%） |
| RRF 融合 + 重排 | ✅ | **Recall@5 = 0.7278**，MRR 0.5696；节级 0.7819 / 0.6485 |
| 生成与溯源 | ✅ | 引用命中 **0.6759**（chunk）/ 0.7778（节级），引用合法率 0.9630 |
| 拒答 | ✅ | 负样本 **12/12** 全部拒答；正样本真误拒 **0** |
| HTTP + 前端 | ✅ | FastAPI + SSE，多轮对话，首字 1.4~2.8s，端到端 6~8s |
| MySQL 数据层 | ✅ | 584 篇 / 16,869 chunk 入库，会话持久化、问答日志、按 hash 增量导入 |

**已知短板**：symptom 类（「报错了怎么办」式的提问）chunk 级 0.481 / 节级 0.704，落差全在切分上——答案常散在同一小节的不同块里。这是下一步要修的地方。

## 🏗️ 系统架构与链路

```text
[ 多源数据 ]  HTML / Markdown / reStructuredText
     │
     ▼
[ 语料清洗与切分 ]  BeautifulSoup · 正则去噪 · <section> 递归切分
     │
     ├─────────────────────────┐
     │                         │
     ▼                         ▼
[ 向量索引 ]              [ 倒排索引 ]
bge + numpy               BM25 + jieba
     │                         │
     └──────────┬──────────────┘
                ▼
      [ RRF 融合 · Top-50 ]
                │
                ▼
 [ Cross-Encoder 重排 · Top-5 ]
      bge-reranker-base
                │
                ▼
 [ 上下文拼装 · 预算 6000 token ]
    同小节合并 · 多轮前文 · 编号映射
                │
                ▼
   [ LLM 流式生成 + 引用校验 ]
                │
                ▼
 [ 交互层 · FastAPI + SSE · 多轮 ]
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建并激活虚拟环境（Windows 示例）
python -m venv venv
./venv/Scripts/activate

# 安装依赖
pip install -r requirements.txt
```

**torch 要单独装，不要用 `pip install torch`。** PyPI 上 Windows 的轮子是 CPU-only 的，
装完 `torch.cuda.is_available()` 返回 `False` 但不会报任何错，只是编码慢十倍。正确装法：

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

装完跑一遍自检，四道关（设备 / 输出维度 / 自洽性 / 语义区分度）全过才算环境就位：

```bash
python scripts/check_env.py
```

模型权重默认下载到 `models/hf`（已 gitignore），走 `HF_ENDPOINT=https://hf-mirror.com` 镜像。

### 2. 一键跑通 BM25 检索

体验基于字面精准匹配的倒排索引检索效果：

```bash
python scripts/search.py
```

首次运行将自动构建或加载本地 BM25 索引，随后进入交互式查询模式。

```
查询> 类装饰器 property          # 直接输入就查
:k 10                           # 改返回条数
:tok                            # 开关分词预览
:q                              # 退出
```

带参数运行则只查一条、查完退出，方便写进脚本：

```bash
python scripts/search.py "SESSION_COOKIE_DOMAIN 不生效" -k 3
```

### 3. 启动网页问答

```bash
python scripts/serve.py --port 8000
```

打开 http://127.0.0.1:8000 。启动约需 **18 秒**（向量模型 + 重排模型加载与预热），
这段时间页面打不开是正常的，不是服务没起。

左侧是知识库范围面板，右侧支持多轮追问。接口一览：

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/ask?q=&n=&thinking=` | SSE 单轮，给 `EventSource` / `curl` 用 |
| `POST` | `/ask` | SSE 多轮，body 带 `history`，长问题走这条 |
| `GET` | `/corpus` | 知识库画像：源、篇数、话题、示例问题 |
| `GET` | `/health` | 探针，含启动耗时 |

SSE 事件顺序固定为 `sources`（材料）→ `thinking`（思考增量）→ `delta`（正文增量）→ `done`（终态，带引用与耗时），
异常统一走 `error`。**客户端收到 `done` 必须主动断开**，否则浏览器会自动重连、白跑一次生成。

## 📂 目录结构

```text
.
├── data/
│   ├── raw/            # 原始抓取文件，按「格式/域名/路径」分层存储
│   ├── urls/           # 抓取链接清单
│   ├── manifest.jsonl  # 抓取账本，支持断点续爬与溯源
│   └── corpus.jsonl    # 清洗切分后的 chunk 语料（可重建，不入库）
├── src/
│   ├── ingest/         # 数据管道：多源抓取、格式解析、切分清洗
│   ├── retrieval/      # 检索内核：BM25、向量、RRF、重排
│   ├── generate/       # 生成层：prompt 拼装、引用校验、流式输出
│   └── db/             # MySQL 数据层：连接、建表、会话/消息/日志 CRUD
├── web/                # 前端单页（原生 JS，无构建链）
├── scripts/            # 入口脚本：HTTP 服务、检索、评测、环境自检
├── models/             # 模型权重与 HF 缓存（不入库，删了自动重下）
└── experiments.md      # 实验记录与指标流水账
```

## 🧠 核心设计决策

### 为什么不直接用 LangChain？

为了彻底理解 RAG 链路的每一层，本项目从零手写了 BM25 倒排索引、RRF 融合以及切分逻辑。我们认为，只有理解底层机制，才能在实际场景中做出正确的调优与权衡。

### 向量检索的 HNSW 后端

默认走 numpy 暴力内积（16,869 × 768 在 BLAS 上几毫秒就完，且结果是精确的）。为了应对语料规模增长，
另接了一个自研 HNSW 图索引后端（`src/retrieval/vector_hnsw.py`，内核在独立的
`hnsw-ivfpq-vector-search` 项目里，纯 NumPy 无外部依赖），用 `--mode vector_hnsw`（纯向量）或
`--mode rrf_hnsw`（RRF 融合）启用。它对外签名与暴力路完全一致，召回代价实测 < 1.5%，语料上十万、
延迟成瓶颈时把向量路换成它即可，上层无需改动。

### 为什么需要混合检索？

在专业术语（如 `operator.itemgetter`）和特定错误码场景下，向量模型的 Embedding 容易发生“语义漂移”或切词破碎。引入 BM25 是为了兜住字面精确匹配的底线。

### Chunk 切分的重叠策略

基于 Sphinx 的 `<section>` 树递归提取，而非固定的字符硬切。这保证了代码块不被截断，且每个 Chunk 都自带完整的 `title_path` 上下文（如 `内置函数 > abs()`）。

### 为什么 MySQL 不参与检索

BM25 是手写倒排索引（pickle），向量是 16,869 × 768 的 float32 矩阵（npy）。这两样塞进 MySQL 只能当 BLOB 存、查出来在 Python 里算，比现在慢一个数量级。所以 MySQL 只承载**业务数据层**：会话/消息、语料元数据、问答日志。检索主路径一个字节没改，120 题基线不受影响。

`chunk.vector_row` 显式记录每行向量在 `embeddings.npy` 里的行号——这是 DB 与向量表的对齐锚点，避免「答案通顺但引用指向隔壁段」的静默错位。

### MySQL 相关命令

```bash
# 首次：建库建表 + 导入语料（已导入则只写新文档）
python scripts/import_corpus.py

# 校验库与 corpus.jsonl 逐字段一致
python scripts/import_corpus.py --verify
python scripts/export_corpus.py --verify

# 从库导出回 corpus.jsonl（行序严格按 vector_row）
python scripts/export_corpus.py

# 增量判断自检（不污染正式库）
python scripts/check_incremental.py
```

连接配置在 `.env` 的 `MYSQL_*` 五项。MySQL 不可用时服务照常问答，只是不记录会话/日志（`/health` 的 `db` 字段会显示 `false`）。

如果这个项目对你有帮助，欢迎 Star ⭐️！
