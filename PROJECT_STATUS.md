# PROJECT STATUS — MCP-RAG-AGENT-SERVER

> **本文件用于固化项目上下文，防止模型切换或上下文压缩后偏离方向。**
> 每次完成一个阶段后更新本文件。最近更新：2026-06-09

---

## 1. 项目定位

- **项目名**：MCP-RAG-AGENT-SERVER
- **目标**：用于**测试开发**和 **Agent 应用开发**实习投递的实战项目
- **定位**：基于 **MCP（Model Context Protocol）** 的企业知识库 **RAG / Agent 检索系统**
- **核心原则**：**不做大而全框架**，优先保证 **能跑、能测、能评估、能演示**
  - 每个阶段只做一个**可验收的小闭环**
  - 优先稳定可演示，而非功能堆叠

---

## 2. 已完成里程碑 ✅

| 里程碑 | 状态 | 说明 |
|--------|------|------|
| P0 main.py 入口修复 | ✅ | 从 Phase E placeholder 改为真实 `run_stdio_server`，退出码 0/1/2 |
| CI/CD smoke gate | ✅ | `.github/workflows/ci.yml`，Python 3.10/3.11，lint+typecheck+smoke |
| RAG evaluation / benchmark sample | ✅ | `scripts/evaluate_retrieval.py`（HitRate/MRR/NDCG）+ `scripts/benchmark_query.py`（latency 统计） |
| Streamlit Dashboard 启动 | ✅ | http://127.0.0.1:8501，7 个页面 |
| Query Playground 页面 | ✅ | 交互式查询，Dense→Sparse 优雅降级 |
| Evaluation Panel 误导修复 | ✅ | 增加免责声明 + ragas 检测 + placeholder 修正 |
| Dashboard ingestion 修复 | ✅ | 修复 Load/Encode/Upsert 全链路失败 |
| .md/.txt/.pdf 摄取支持 | ✅ | PdfLoader + ingest.py 扩展名支持 |
| BM25 fallback 查询 | ✅ | 无 Embedding API 时 sparse-only 查询可用 |
| Query Traces 可查看 | ✅ | 查询历史 + 阶段瀑布图 |
| Simple Agent Client | ✅ | 意图判断 + 工具调用 + 引用来源 + 空结果兜底（`src/agent/`）|
| MCP Client E2E Demo | ✅ | stdio JSON-RPC 拉起 `python main.py`，调用 `query_knowledge_hub` 全链路（`examples/mcp_client_demo.py`）|
| make ci 通过 | ✅ | lint + typecheck + smoke 全绿 |

---

## 3. 当前 demo 闭环

- **demo 文档**：`tests/fixtures/sample_documents/demo_rag.md`
  - 内容含 RAG、MCP、BM25、Dense Retrieval、RRF、Rerank 等关键词
- **闭环路径**：
  1. **摄取**：`python scripts/ingest.py --path tests/fixtures/sample_documents/demo_rag.md --collection default --force`
  2. **Data Browser**：可见 `demo_rag.md`，4 chunks
  3. **Query Playground**：可查 `What is RAG?` / `What is MCP?` / `What is BM25?`
- **降级行为**：
  - 未配置 Embedding API 时，**Dense Retrieval 会失败**
  - 系统**自动 fallback 到 BM25-only**，黄色提示用户
  - **当前 demo 不依赖真实 OpenAI/Azure API**

---

## 4. 当前限制 ⚠️

| 限制 | 影响 | 应对 |
|------|------|------|
| `OPENAI_API_KEY` 未配置 | Dense Retrieval 不工作 | BM25-only fallback 仍可演示 |
| `ragas` 未安装 | Ragas Evaluation 不可用 | 可选功能，`pip install ragas datasets` 启用 |
| 历史 full pytest 仍有环境依赖失败 | ~78 failed / 28 errors | **不作为当前 CI gate**，不修复 |
| 当前 CI 只跑 smoke gate | 覆盖范围有限 | 仅 gate `main.py` + `test_main_entry.py` |

---

## 5. 下一阶段计划 🎯

- **已完成**：~~Simple Agent Client~~ ✅（见 `src/agent/simple_rag_agent.py` + `examples/agent_client_demo.py`）
  - ✅ 意图判断（`is_knowledge_query`）
  - ✅ 工具调用（复用 HybridSearch 查询链路）
  - ✅ 返回引用来源（source / document_id / chunk_id / score）
  - ✅ 空结果兜底（`No reliable evidence found in the knowledge base.`，不编造）
  - ✅ Dense 失败 → BM25-only fallback
  - ✅ 27 个 mock 单元测试
- **下一阶段候选**（待定，仍遵守单闭环原则）：
  - Agent 多问题批量演示 / 简单交互式 REPL
  - ~~MCP Client 侧真实调用 query_knowledge_hub tool~~ ✅（见 `examples/mcp_client_demo.py`）
    - ✅ subprocess 拉起 `python main.py`，stdio JSON-RPC 握手（initialize + tools/list）
    - ✅ tools/call 调用 `query_knowledge_hub`
    - ✅ 输出 tool name / query / summary / source / chunk_id / score / bm25_fallback
    - ✅ 空结果兜底（`No reliable evidence found in the knowledge base.`）
    - ✅ Server 端 tool metadata 透传 `used_bm25_fallback`（仅加性，未改核心检索链路）
    - ✅ 11 个 mock 单元测试（fake session + 合成 CallToolResult，无 subprocess / 无真实 API）
- **明确不做**：
  - ❌ ReAct 多步推理 / 多轮长期记忆
  - ❌ 多 Agent 协作
  - ❌ LangChain / CrewAI / AutoGen
  - ❌ GraphRAG / Docker / OpenTelemetry / 多 Provider

---

## 6. 工程约束（硬性）

1. **每次修改后必须运行 `make ci`**（lint + typecheck + smoke）
2. **不修历史全量 pytest 失败**（环境依赖问题，与本阶段无关）
3. **不大规模重构核心检索链路**（HybridSearch / RRF / Reranker 保持稳定）
4. **不引入重型依赖**（不加 Docker、Neo4j、OpenTelemetry 等）
5. **每个阶段只做一个小闭环**（可验收 + 可演示）

---

## 7. 关键文件索引

| 用途 | 路径 |
|------|------|
| MCP Server 入口 | `main.py` → `src/mcp_server/server.py` |
| MCP 工具 | `src/mcp_server/tools/query_knowledge_hub.py` |
| 摄取 CLI | `scripts/ingest.py` |
| 查询 CLI | `scripts/query.py` |
| Dashboard 启动 | `scripts/start_dashboard.py` |
| Query Playground | `src/observability/dashboard/pages/query_playground.py` |
| 检索评估 | `scripts/evaluate_retrieval.py` |
| 延迟基准 | `scripts/benchmark_query.py` |
| demo 文档 | `tests/fixtures/sample_documents/demo_rag.md` |
| Simple Agent Client | `src/agent/simple_rag_agent.py` + `examples/agent_client_demo.py` |
| MCP Client E2E Demo | `examples/mcp_client_demo.py` |
| CI 配置 | `.github/workflows/ci.yml` |
| 命令入口 | `Makefile`（ci / test-smoke / eval-sample / benchmark-sample） |

---

## 8. 常用命令速查

```bash
# CI gate（每次修改后必跑）
make ci

# 摄取 demo 文档
python scripts/ingest.py --path tests/fixtures/sample_documents/demo_rag.md --collection default --force

# 启动 Dashboard
python scripts/start_dashboard.py        # http://127.0.0.1:8501

# 启动 MCP Server (stdio)
python main.py

# 评估与基准
make eval-sample
make benchmark-sample
```
