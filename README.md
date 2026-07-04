# ME Engineering Assistant

基于本地 ECU 文档的 RAG 工程助手。项目使用规则路由选择相关文档，通过 Chroma 和 HuggingFace Embedding 检索内容，再由本地 Ollama 模型生成答案。

## 本地部署架构

项目的核心组件都可以运行在本机或内网环境：

```text
用户请求
  -> Python / MLflow 接口
  -> Chroma 文档检索
  -> HuggingFace Embedding
  -> Ollama + qwen2.5:3b
  -> 返回答案和来源文档
```

各组件职责如下：

- Ollama 负责运行本地大语言模型。
- HuggingFace Embedding 负责将问题和文档转换为向量。
- Chroma 保存本地文档索引并执行相似度检索。
- MLflow 负责记录模型版本，并提供统一的 `predict` 调用接口。

MLflow 不是云服务要求，也不会自动包含 Ollama 模型、Embedding 权重和 Chroma 数据库。使用 MLflow 模型前，这些本地资源仍需准备完成。

## 环境要求

- Python 3.10+
- [Ollama](https://ollama.com/)

安装并准备本地模型：

```bash
ollama pull qwen2.5:3b
```

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 配置

复制示例配置：

```bash
cp .env.example .env
```

默认配置如下：

```env
OLLAMA_MODEL=qwen2.5:3b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_DIR=.chroma
CHROMA_COLLECTION=langchain
DATA_DIR=data
```

相对路径会基于项目根目录解析。

## 设计决策

Agent 使用固定的 LangGraph 流程：

```text
route -> retrieve -> generate
```

- `route` 根据 ECU 型号和关键词选择允许查询的文档组。
- `retrieve` 仅在选定来源中执行 Chroma 相似度检索。
- `generate` 将检索内容交给 Ollama，并要求答案只能基于文档。

文档使用 `chunk_size=500`、`chunk_overlap=80` 切分。500 字符适合当前较短的规格文档，能够保留单项参数及其上下文；80 字符重叠用于降低信息被切分边界截断的风险。当前策略优先保持实现简单，尚未针对 Markdown 标题或表格进行结构化切分。

## 构建向量库

将 Markdown 文档放入 `data/`，然后执行：

```bash
python scripts/ingest.py
```

首次运行可能需要下载 HuggingFace Embedding 模型。
每次执行入库都会清空并重建配置的 Chroma collection，避免残留或重复 chunk。

## 运行助手

确保 Ollama 服务正在运行，然后执行：

```bash
python scripts/run_agent.py "Compare ECU-850 and ECU-850b."
```

## 测试与验证

运行测试：

```bash
pytest
```

默认测试使用 mock，覆盖路由、Graph 流转、无文档 fallback 和 MLflow 输入校验，不依赖本地模型服务。真实 Chroma 和 Ollama 验证可作为独立的 integration test。

后续评估可维护包含问题、标准答案、来源和预期路由的 golden dataset，关注路由准确率、Recall@K、答案正确率、groundedness、来源准确率和延迟。ECU 领域专家抽样复核技术正确性与拒答行为；生产环境持续监控延迟、无结果率、Ollama 错误率和用户反馈。模型或文档更新后重新评估，并通过 MLflow 比较版本。

## MLflow

MLflow 是可选的模型管理和服务化入口。直接运行 `scripts/run_agent.py` 时不需要先启动 MLflow。

记录 MLflow pyfunc 模型：

```bash
python scripts/log_mlflow_model.py
```

脚本执行完成后会输出 Run ID 和 Model URI。可以使用输出的 URI 加载模型：

```bash
python scripts/test_mlflow_predict.py "<model-uri>"
```

也可以将模型作为本地 HTTP 服务启动：

```bash
mlflow models serve -m "<model-uri>" -p 5001
```

MLflow artifact 包含 `me_assistant` 源码和记录时的 Chroma 数据库，但仍依赖本地 HuggingFace Embedding、Ollama 服务和 `qwen2.5:3b` 模型。修改文档后需要重新入库并记录新的模型版本。

## 推荐启动顺序

首次部署：

```bash
ollama pull qwen2.5:3b
python scripts/ingest.py
python scripts/run_agent.py "What is the CAN bus speed of ECU-750?"
```

如果需要使用 MLflow：

```bash
python scripts/log_mlflow_model.py
mlflow models serve -m "<model-uri>" -p 5001
```

后续如果修改了 `data/` 中的文档，需要重新执行 `python scripts/ingest.py` 构建索引。

## 限制与后续工作

当前版本面向单机 MVP：路由仅覆盖已知型号，使用固定字符切分，检索没有 reranker 或 token 预算，回答质量受本地模型能力限制。后续可增加结构化切分、检索阈值、上下文控制、正式评估数据集和 integration test。
