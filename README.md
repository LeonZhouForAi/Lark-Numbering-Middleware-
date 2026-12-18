# 飞书 + DeepSeek RAG 机器人

这是一个面向公司 Ubuntu 服务器部署的轻量 RAG 服务：文档先在本地解析，再由 DeepSeek 可选地优化语义切片，飞书自建应用负责接收员工问题并回复。版本与实际部署状态分别见 CHANGELOG.md、handoff.md 和 docs/operations/，不要把源码版本当作生产验收记录。

## 目录

```text
RAGcode/
├── pyproject.toml
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── README.md
├── src/feishu_rag/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── chunker.py
│   ├── store.py
│   ├── ingest.py
│   ├── llm.py
│   ├── rag.py
│   ├── semantic_chunker.py
│   ├── feishu_client.py
│   ├── sync.py
│   └── web.py
├── tests/
│   ├── test_config.py
│   ├── test_chunker.py
│   ├── test_store.py
│   ├── test_ingest.py
│   ├── test_rag.py
│   ├── test_webhook.py
│   ├── test_feishu_sync.py
│   ├── test_evaluation.py
│   ├── test_evaluate_chunking.py
│   ├── test_index_local_documents.py
│   ├── test_llm_json.py
│   ├── test_long_connection.py
│   └── test_semantic_chunker.py
├── scripts/
│   ├── index_local_documents.py
│   ├── evaluate_chunking.py
│   └── smoke_test.py
├── data/                         # 运行时 SQLite，已加入 gitignore
└── documents/                    # Ubuntu 上的待索引文档，已加入 gitignore
```

## 运行方式

### 本地测试

需要 Python 3.14+。真实密钥只放在本机或服务器的 `.env`，不要提交 Git。

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[test]"
cp .env.example .env
python -m pytest -q
```

### 准备 DeepSeek

在 `.env` 设置：

```dotenv
DEEPSEEK_API_KEY=你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_CHUNK_MODEL=deepseek-v4-flash
DEEPSEEK_CHUNK_BATCH_CHARS=12000
RAG_SEMANTIC_CHUNKING=true
RAG_CHUNK_STRATEGY_VERSION=hybrid-v4
RAG_MIN_RELEVANCE=0.42
RAG_QUESTION_MAX_CHARS=500
RAG_RATE_LIMIT_PER_MINUTE=10
RAG_RATE_LIMIT_PER_DAY=200
RAG_WORKER_THREADS=4
RAG_MAX_PENDING_MESSAGES=32
API_RETRY_MAX_ATTEMPTS=3
API_RETRY_BASE_DELAY=0.5
```

DeepSeek 使用 OpenAI 兼容的 `/chat/completions` 接口，模型和价格以官方文档为准：
<https://api-docs.deepseek.com/guides/function_calling/>

### 准备飞书自建应用

1. 在飞书开放平台创建企业自建应用并启用机器人能力。
2. 订阅事件 `im.message.receive_v1`。
3. 服务器有公网 HTTPS 地址时，可将事件请求地址配置为：`https://你的域名/webhook/feishu`；没有公网入口时，推荐改用飞书长连接模式。
4. 把飞书后台生成的 Verification Token 和 Encrypt Key 写入 `.env`。
5. 为应用申请机器人发消息、知识库只读、文档只读和云盘只读权限。常用知识读取权限包括 `wiki:wiki:readonly`、`docx:document:readonly`、`drive:drive:readonly`，最终以开放平台权限列表为准。
6. 如知识库不是企业公开范围，把应用或机器人加入对应知识库成员/管理员，否则 Wiki API 可能返回无权限。
7. 发布应用并让管理员审批权限。

服务会自动处理 URL verification challenge，并校验 `X-Lark-Signature`。机器人处理文本、文件和图片消息，忽略机器人自己发送的消息，避免循环回复。

### 按型号找资料（v0.13.1）

可以直接问「请列出 140025 型号的资料」或「那有关 140025D LCM 段电测的资料呢？」。助手会列出当前可访问的现行资料；需要原文时，再发送「把《完整文档名》的全文发给我」。

直接发送「HJR140025D 控制计划」可查找并打开唯一匹配的现行文件，无需先结束正在进行的附件任务。

支持「SIP清单」「PFMEA」「BOM」「功能性不良Failure_Mode资料库」「棱镜复盘法有哪些内容」和 SIP 短编号。资料列表按可访问的现行标题生成。型号与 SIP 连写、空格写法一致。工程名匹配的关联文件单独列出，不作为专用标准。继续回复“通用”“SIP”可看通用目录。文档标注、表头和索引版次不一致时需文控核对。短问“螺丝孔”“阻抗量测治具”在唯一可见的规范或指导书中取原文。可识别的编号式来料检验表直接摘录，不补写表格缺项；其他格式仍按证据检查流程处理。

耗时任务按原消息发送进度。等待工作线程超过 5 秒时提示排队，实际处理到 5、30、60 秒时提示当前阶段。进度不含问题正文，提示失败不影响最终交付。同一服务进程中，同一用户、同一聊天重复发送正在处理的相同文字时，第二条会说明不重复执行。请求完成后可主动重新发送，附件清空不受阻塞。

### 完整 Word 报告（自 v0.13.0 起）

明确要求「生成报告」或「生成文档」时，助手回复可编辑 `.docx` 附件，聊天内只说明交付及待核对事项。常见用法：

- 装配公司范本后，「终检发现2件黑屏，生成8D报告」默认返回 19 页公司版 PPT。指定「生成8D Word报告」仍发 Word。审核、RCA 和 FA 分开处理。「生成8D报告，PPT模板」使用同一范本。表格事实取自本案输入，模型只补调查建议。数量核对时 PCS 与件按同一计数单位处理，保留原始记录。某项建议未通过校验时改用该项模板提示，全部建议不可用时返回事实初稿，不能作为已核准的结论。
- 打包前运行 python scripts/prepare_8d_template.py <受控范本路径> src/feishu_rag/company_8d.pptx，原件和生成的内部资源不提交 Git。只接受已核对哈希的范本，替换时须重新复核保留的图形、表格和页码。发布前检查安装包内有脱敏模板。无模板的独立安装保留原 Word 默认和简版 PPT 行为。
- 「生成8D报告PPT：终检发现2件黑屏」或「根据本次附件生成FA报告PPT」直接返回可编辑的 .pptx，支持 8D、RCA、FA。仅有现象也可生成，已有记录和建议分别展示。程序校验摘录、章节和版本后排版，模型用量记入 quality_slides。PPT Master 和 PPTX Generator 的简报规则及 MIT 许可随 report_skills 打包，服务仅读取本地规则，无需执行上游脚本或更换模型。
- 「5Why问题分析方法有哪些」从权限范围内唯一匹配的方法文件提取原则和流程，支持继续询问「基本原则」「标准流程」「原文」。
- 「根据知识库资料，生成一份完整的品质异常处理培训报告」：按报告主题检索可访问的现行资料，分批输出完整章节并在文件里列可核对的依据与版本。也可要求「根据《现行作业办法》生成一份培训报告」，指定资料需能唯一找到并已准备全文。操作、数据与审批仍需人工核对。
- 分条生成 8D 时，先发送“机型：……；不良现象：……”这类现场记录，收到摘要后再发“生成8D报告”。按用户、聊天隔离，原始输入只在私有任务库临时保存，首次接收起最多 15 分钟可读，不进共享问答或索引。在私有任务库下一次清理时删除过期行。最多暂存三份，重复输入去重，多份时用“生成8D报告，选2”选择。交付、清空、切换话题或上传附件后不复用本组记录。没有待选记录时不读取历史附件。
- 「根据本次附件生成8D报告」：只读取当前用户、当前会话的有效附件，不读取其他人或已清空的附件。没有明确提到附件的文字报告不读取旧附件。

质量报告支持 8D、RCA 和 FA。私聊中可直接发送以下请求。

- 「生成FA报告：终检发现两件黑屏；疑似连接不良；复测一件恢复」会生成可编辑的 Word 初稿。缺失的调查记录在对应段落标注【待补充】，可能原因保留待确认状态。
- 「审核RCA报告：……」审核粘贴的正文。上传并收到接收提示后，发送「审核附件中的8D报告」可审核当前会话材料。审核按问题描述、发生原因、流出原因、纠正措施、效果验证五项输出原文、意见和补证建议。上传可识别的质量报告后，“审核报告问题”也走五项审核。PPT 的引文从可提取正文和备注回取，标记所在页，不凭未提取的图片认定事实。
- 工程师可据实补入调查数据、文件规格和确认结论后复核签发。知识问答引用可访问的受控资料并显示版本，版本缺失时提示待确认。

只问「会不会写报告」返回用法；只说「生成8D报告」但无异常记录时先追问。查模板、已有报告和索要原文保持旧路径。资料不足、正文不完整或版本变更时不发送半成品文件。生成的报告不自动入库或写入共享问答；群聊回件仍按飞书会话范围可见。

### 临时附件任务（v0.11.0）

自 v0.13.2 起，PPTX 还在解析时也可以先发送「帮我识别报告哪里存在问题」。助手会先提示正在处理，完成后回复原审核消息；解析失败会说明，清空任务会取消等待中的审核。

员工建议与机器人私聊：先上传附件，收到接收提示后，再输入“结合这些异常记录和已有经验，整理改善方案，列出缺失信息”等要求。可继续文字追问、修改草稿；生成后开始上传受支持格式的新附件就会清除上轮材料并预留新任务，即使随后下载/解析失败也不恢复旧任务。请先保存需要保留的草稿。普通提问默认查知识库。发送“导光板来料”后可在同一聊天中连续追问“厚度呢”“外观呢”“包装要求呢”，短问上下文有效期为 15 分钟。切换到其他物料后，追问沿用新物料。需要重新分析历史附件时，请明确发送“分析刚才上传的附件”。

- 支持 PDF（最多60页）、DOCX、XLSX、PPTX（最多200页）、TXT/MD/CSV、PNG/JPG/WEBP 文字 OCR。旧 DOC/XLS/PPT 请另存新格式或 PDF；DWG 不下载、不转换。
- 每任务最多5份；单份50 MiB、总计100 MiB、提取正文合计60000字符。超限明确拒绝，不静默截断。图片和复杂图表未完整识别，不能代替视觉检验或正式判定。
- 按事件中的用户及聊天共同隔离，创建后固定24小时到期。发送“清空附件”“结束本次任务”“新建任务”“新任务”立即撤销当前任务，清空命令不消耗提问配额。群聊回复仍对群成员可见，推荐私聊。
- 原件只进入有时限的解析进程和临时目录，完成或超时后清理；文本及草稿位于 `data/rag.attachments.sqlite3` 独立临时库，不写长期资料、FAQ或资料缺口，不上传飞书知识库。
- 到期立即禁止访问，下次任务入口清理过期行；不承诺 SQLite 空闲页、WAL 或外部备份的取证级擦除。普通备份只通过 SQLite Backup API 备份主库，整目录备份必须排除 `*.attachments.sqlite3*`。
- 结果区分附件记录、历史经验、待验证推测、建议、缺失信息，并标注“待人工核对”。短稿直接显示，长稿为完整 Markdown 附件加目录；不展示来源区块。规则检查不等于事实正确性保证。
- 同一事件不会重复调用模型；超时或结果不明不会自动重试。如需重试，请发一条新消息。费用以服务商账单为准。

消息附件使用 `im/v1/messages/{message_id}/resources/{file_key}`，必须是本应用实际收到的配对消息和 key；Drive token 不通用。已有应用需具备读取收到的消息资源及发送文件权限，权限名称、群消息接收范围以当前飞书开放平台为准。代码发布不会自动申请或放宽权限。发送“附件怎么用”可查看员工指引。

### 索引本地文档

把需要检索的 PDF、DOCX、XLSX、Markdown、TXT 文件复制到 Ubuntu 的 `documents/`。`.doc` 和 `.wps` 请先转换为 `.docx`，`.xls` 请先转换为 `.xlsx`。扫描型 PDF 需要中文 OCR，Docker 镜像会安装 Poppler 和 Tesseract 中文语言包。

```bash
python scripts/index_local_documents.py documents --db data/rag.sqlite3
```

索引过程在服务器本地解析和 OCR，先按结构初切，再将文档正文按批次发送给 DeepSeek 做语义分组。模型只返回段落编号和检索元数据，程序用原文重组切片。DOCX 会按文档顺序提取父页正文、表格和嵌套可见文本；XLSX 会按工作表、合并表头和数据行生成可检索文本；混合 PDF 仅对没有原生文本的页面逐页 OCR。重复运行同一个文件会按内容、解析器、模型和策略签名跳过，不会产生重复片段；模型失败时自动退回本地切片。

本地文件名形如 `HBW-OP-022 不合格品控制程序B1.docx` 时，索引会提取文件编号 `HBW-OP-022` 和版本 `B1`。同一编号且版本都能按“字母 + 数字”比较时，仅最高版本标记为现行，较低版本标记为旧版并退出检索；版本缺失、无法比较或最高版本重复时，相关文件标记为冲突并继续参与检索，避免资料意外消失。新文件解析失败时不会提交半成品快照，上一份成功索引保持可用。

查看文档格式、现行、旧版和冲突数量：

```bash
python scripts/report_indexing.py --db data/rag.sqlite3
```

报告只读取文档元数据；冲突明细不包含制度正文。

飞书同步只有在整个空间成功完成完整快照后，才会清理本次快照中已失效的索引；分页异常或同步失败不会触发删除。质量可用 `scripts/evaluate_chunking.py` 配合不含制度正文的金标 JSON/报告脱敏 CLI 验收（支持 `--cases`、`--retrieval-only` 和阈值参数）。

### 启动服务

```bash
uvicorn feishu_rag.web:app --host 0.0.0.0 --port 8000
python scripts/smoke_test.py
```

Docker 宿主机端口发布绑定地址由 `RAG_BIND_HOST` 控制，默认仅发布到 `127.0.0.1:8010`。手工运行 Uvicorn 仍监听 `0.0.0.0:8000`。生产环境使用 Docker：

```bash
cp .env.example .env
chmod 600 .env
# 编辑 .env，填入 DeepSeek 和飞书配置
docker compose up -d --build
docker compose run --rm rag python scripts/index_local_documents.py /app/documents --db /app/data/rag.sqlite3
docker compose ps
```

生产环境可启用 `deploy/feishu-rag-sync.timer`，每小时递归同步三个知识库并刷新索引。

飞书 Webhook 必须通过 HTTPS 暴露。建议在服务前放置公司网关、Caddy 或 Nginx，只开放 443。容器内部使用 8000，Docker 默认映射为服务器的 8010 端口（可通过 `RAG_HOST_PORT` 修改）。

长连接模式由 `rag-events` 服务运行：在飞书后台选择“使用长连接接收事件”，订阅 `im.message.receive_v1` 后，该服务会主动连接飞书，不需要公网域名或开放 443 端口，也无需将 8010 端口暴露到公网。每条消息处理完成后才向飞书确认。处理中收到同一消息 ID 的重投，共用原任务的成功或失败结果。已读等非消息通知单独确认。

- 默认有 4 个常规工作线程，同一用户最多同时使用其中 3 个，多出的请求等待空位。常规线程数由 `RAG_WORKER_THREADS` 控制，配置为 1 时允许使用该线程。
- 繁忙时为学习目录、受控文件编号、料号查询和附件控制等操作提供 1 个额外线程。默认在途上限为 32 条，其中 1 个位置优先留给这类请求。若 `RAG_MAX_PENDING_MESSAGES` 等于常规线程数，所有位置共用。
- 达到上限时同时最多发送 1 条繁忙提示。收到提示的请求没有进入处理，可稍后重发，不扣提问配额。提示通道也被占用时向飞书返回 503。日志中 `message_wait` 表示等待调度至少 1 秒，`message_redelivery_joined` 表示重复投递合并，`message_queue_full` 表示容量不足。

### 从 v0.4 回滚到 v0.3

v0.4 的 `chunks_fts` 列结构与 v0.3 不兼容，不能直接用 v0.3 容器打开并继续写入。切换代码前必须停止问答、长连接和同步定时器，并使用 SQLite Backup API 生成一致性备份：

```bash
sudo systemctl stop feishu-rag-sync.timer
sudo docker compose stop rag rag-events
mkdir -p data/backups

# 第一次只读预检，不修改数据库
python scripts/prepare_v03_rollback.py data/rag.sqlite3 \
  --backup data/backups/rag-before-v03.sqlite3

# 核对路径后显式执行：先备份，再只删除 v2 chunks_fts
python scripts/prepare_v03_rollback.py data/rag.sqlite3 \
  --backup data/backups/rag-before-v03.sqlite3 --execute
```

备份路径必须位于已经存在的目录且不能已有同名文件，脚本永不覆盖备份。执行成功后再切换到 v0.3；v0.3 首次启动会创建旧 FTS 列，现有 `documents/chunks` 不会被删除。v0.3 的字面检索仍可使用；若需要完整重建旧 FTS，应在启动后执行一次全量同步。详细步骤见 [`docs/operations/v0.4-to-v0.3-rollback.md`](docs/operations/v0.4-to-v0.3-rollback.md)。

### 从飞书知识库同步

在 `.env` 设置 `FEISHU_SPACE_ID` 后，可手动同步知识库节点和附件：

```bash
python -m feishu_rag.sync --db data/rag.sqlite3
```

查看按日期、模型和用途聚合的 Token 用量，并从命令行传入输入/输出单价：

```bash
python scripts/report_usage.py data/rag.sqlite3 --input-price 1 --output-price 2
```

FAQ 运维指标仅输出按日期和匿名范围聚合的数量（不包含问题、答案、来源或员工身份）；日报中的 `rag_answers` 是模型请求尝试数，`rejected_answers` 是因安全/证据校验拒绝的回答数：

```bash
python scripts/report_faq.py data/rag.sqlite3
python scripts/report_faq.py data/rag.sqlite3 --since 2026-08-01
python scripts/report_faq.py data/rag.sqlite3 --promotion-count 3
python scripts/cleanup_faq.py data/rag.sqlite3 --today 2026-08-31
```

FAQ 在最近 15 天内同一意图/同义问法第 3 次安全回答后晋级，第 4 次起可直接回复；知识库资料更新后，首个安全回答会刷新旧条目。可将 `RAG_FAQ_ENABLED=false` 关闭 FAQ 功能，其余阈值由 `.env` 中的 `RAG_FAQ_PROMOTION_COUNT`、`RAG_FAQ_WINDOW_DAYS`、`RAG_FAQ_MIN_TEXT_SIMILARITY` 和 `RAG_FAQ_MIN_SOURCE_OVERLAP` 控制。

资料同步发生变化后会写入后台预热作业。预热器按本地规则为每个空间选出最多 10 个高价值切片，再以最多 2 个并行 DeepSeek 请求生成标准问题、同义问法和答案；员工首次命中即可从 SQLite 直接回复。未变化候选不会重复调用模型，资料更新会使旧预热答案失效。

IE 工作簿会额外生成结构化事实，当前支持三类精确问题：

- “Cell AOI2线开机的 UPPH 是多少？”
- “氧化物系列绑定工时是多少？”
- “055010D 总工时是多少？”

精确命中直接读取 SQLite 原值，不调用 DeepSeek，也不让模型计算数字。问题缺少产品系列、工序或工段时只追问一个必要条件；未知料号或无法唯一命中时回退普通 RAG。Excel 中的 `0` 是有效值，不会被当成无结果。

```bash
python scripts/preheat_faq.py data/rag.sqlite3 --once
python scripts/report_question_gaps.py --db data/rag.sqlite3 --min-count 2
```

生产环境可安装并启用 `deploy/feishu-rag-preheat.service` 与 `deploy/feishu-rag-preheat.timer`，每分钟处理一个待办作业。关闭 `RAG_FAQ_PREHEAT_ENABLED` 后同步不再创建新作业，普通 FAQ 和 RAG 不受影响。资料缺口报告只显示归一化问题和聚合次数，不包含员工身份、答案或来源。

报表摘要中的“估算节省 DeepSeek 请求数”按 FAQ 直接命中次数统计，并非账单数据；`--promotion-count` 缺省读取 `RAG_FAQ_PROMOTION_COUNT`（未设置时为 3）。

回答质量评测包含 `answerable`、`ambiguous`、`insufficient`、`missing` 四种状态。可用以下门禁阻止低质量发布：

```bash
python scripts/evaluate_chunking.py --cases eval/golden_questions.json \
  --min-hit-rate 0.80 --min-status-accuracy 0.85 \
  --max-answerable-insufficient-rate 0.10 \
  --max-unanswerable-answer-rate 0.05 --max-leak-rate 0
```

`--retrieval-only` 不允许使用回答质量阈值，因为该模式不会调用回答服务。评测报告只包含用例编号、状态与聚合指标，不保存问题对应的回答正文。

该报表只汇总 DeepSeek 成功响应中返回的 `usage`，属于本地观测值而非服务商账单。网络中断、超时、429 或 5xx 等未返回可用 `usage` 的调用可能已经产生费用，但本地无法取得其 Token 数，因此不会进入报表；成本核对应以 DeepSeek 账单为准。

你当前的三个知识库 ID 如下，可分别执行同步：

```bash
python -m feishu_rag.sync --space-id 7678686555778583752 --db data/rag.sqlite3  # 财务内控库
python -m feishu_rag.sync --space-id 7678686754827685162 --db data/rag.sqlite3  # 采购与供应商管理库
python -m feishu_rag.sync --space-id 7678687286343273653 --db data/rag.sqlite3  # 行政人事内部库
```

同步使用飞书应用的只读权限；PDF 和支持的附件会自动下载到内存临时文件并在服务器本地解析，不保留额外副本。

## 当前 RAG 行为

- 先使用 SQLite FTS5/BM25 和字面关键词检索生成候选，再以 RRF 混排；confidence 低于 `RAG_MIN_RELEVANCE`（默认 0.42）的泛词或无关命中会被过滤。
- 当前不使用向量数据库或外部 Embedding 服务；针对中文制度文档，检索完全在本地 SQLite 完成。
- 回答模型只接收匿名结构化 JSON 中的原始正文，不接收标题、来源、页码或引用编号；员工不会看到来源列表或 `[1]`、`[2]` 引用编号。
- 回答严格校验结构化 JSON；证据不足、来源/链接/密钥泄漏或其他危险输出均 fail-closed，返回固定提示。
- 新回答协议严格校验 `status`、`answer`、`clarifying_question`：有歧义时只追问一个关键条件，证据不足时返回固定提示；旧 `answer` 与 `evidence_sufficient` 两字段协议仅用于滚动升级兼容。
- 无命中时不会调用 DeepSeek，直接返回“知识库中暂无依据”。
- 提示词要求模型只依据召回资料回答，不补造金额、日期、审批人或制度条款。
- `RAG_SEMANTIC_CHUNKING=true` 时使用本地结构切片加 DeepSeek 语义分组；失败自动回退本地切片。
- 模型生成的标题、关键词和摘要只参与检索，最终回答上下文只包含原始正文。
- DeepSeek Chat Completions 属于可能计费的生成 POST，429、5xx、网络中断和超时均只尝试一次，不自动重试；飞书幂等读取请求仍按有限次数重试，发送回复等非幂等写入也不重试。Token usage 可用上方 `report_usage.py` 命令查看。
- 消息去重后按用户哈希执行固定分钟/日限流（默认每分钟 10 次、每天 200 次，设为 0 可禁用）；数据库不保存原始用户 ID。
- `RetrievalScope` 对检索提供空间过滤 seam：未指定时检索全库，指定空间集合时严格限制候选范围；后续可在此接入更细粒度 ACL。

## 密钥和数据安全

- `.env`、SQLite 数据库和 `documents/` 均不提交 Git。
- API Key 和 App Secret 只从环境变量读取，日志和对象 repr 不包含密钥。
- FAQ 为加速会存储经过 PII 过滤的归一化意图、答案和资料特征；报表和日志不输出问题、答案、来源或员工身份。员工可见回答会拦截密码、口令、密钥、API 密钥、访问令牌等中英文凭据标签和值，并返回固定安全提示。
- Webhook 开启 Encrypt Key 后强制校验签名。
- 语义切片开启时，完整文档会在索引阶段按批次发送给 DeepSeek；回答阶段只发送命中的原始片段。
- 切片策略版本固定为 `hybrid-v4`，解析器版本固定为 `parser-v2`；修改任一版本后应重新索引现有文档。
- 当前飞书知识库按你的要求设置为企业全员可读；如果以后改为分部门权限，Webhook 需要增加按用户过滤召回结果的逻辑。

## 验收清单

- `python -m pytest -q` 全部通过。
- `/healthz` 返回 `{"status":"ok"}`。
- 飞书 URL verification 返回 challenge。
- 错误签名返回 HTTP 403。
- 员工发送“报销怎么走”能收到不带来源区块的回答。
- 缺少 API Key 时服务健康检查报配置不完整，且不会发起外部请求。
- 回滚预检不修改数据库；带 `--execute` 才会创建独占备份并移除 v2 FTS。

代码版本为 **v0.10.1**：在 IE 精确查询、口语化检索和品质指引基础上，增加 Markdown 预处理缓存及全文直返，PPT 可显示页目录并读取指定页。仍使用 SQLite（含 FTS5/BM25），没有引入向量数据库。普通原件解析沿用 `hybrid-v4/parser-v2`；离线转换正文使用 `markdown-v1` 来源指纹。详见 [版本说明](CHANGELOG.md)；历史测试或部署记录不等于服务实时状态或员工手机端业务验收。

### 完整正文与详细章节

- 如“请完整输出《087027D黑屏不良分析报告8-28》”，唯一匹配现行且可访问文档后，直接读取更新时保存的 Markdown，不调用模型再次摘要。
- 正文不超过 3500 UTF-8 字节直接在聊天显示；更长内容先发完整 Markdown 附件，再发目录与转换提示。文档不唯一则要求指定，不从片段拼接冒充全文。
- 可请求准确的 Markdown 章节标题，保留子标题和正文；未找到或标题重复时给目录澄清。
- `scripts/prepare_markdown.py` 供本地离线转换使用（本次使用 `markitdown[docx,pptx,xlsx]==0.1.6`）；旧 Word 可先用 `scripts/convert_word_readonly.ps1` 导出 DOCX。生成清单经 `scripts/index_preconverted.py` 核对原件和正文哈希后入库。
- 本次只为 7 份新资料建立全文缓存；旧文档尚无缓存时会明确提示，不用摘要代替原文。图像、箭头、缺陷照片和复杂图示不保证转成文字，正文内保留警告并提供原件核对路径。
- 全文与普通检索共用来源、版本和访问范围。附件上传后、实际发送前再核对快照；文档更新/删除/撤权时不继续发送已过期的待发附件。凭据保护不会因全文请求而关闭。
- 上述校验针对已经同步到索引的来源状态；未接入飞书在线文档事件，云端删除或撤权需先同步索引，不将本地快照检查当作云端实时权限事件处理。

长连接适配器依赖 `lark-oapi==1.7.3` 的私有 ACK 契约。升级 SDK 必须显式修改锁定版本，并通过 `tests/test_lark_sdk_contract.py` 的真实 SDK 合约测试后才能发布。

启用 MiniMax M4 时，在受控的服务环境文件中设置 `RAG_LLM_PROVIDER=minimax` 和 `MINIMAX_API_KEY`。对话、报告及语义分段共用国内开放平台接口和中等思考量。未设置服务商时沿用 DeepSeek 配置。

当主服务为 MiniMax 时，可在受控运行环境中设置 RAG_QA_PROVIDER=deepseek。普通知识问答和需要模型的来料查询使用 DEEPSEEK_API_KEY、DEEPSEEK_MODEL 及官方 DEEPSEEK_BASE_URL；附件、报告生成、审核、学习、预热和分段继续使用主模型。文件目录、原文和已验证结构化条款直接从本地返回。按请求目的分配，不根据用户文字临时指定地址，不在出错时跨服务商重发。删除或留空 RAG_QA_PROVIDER 并重建问答和事件服务即可恢复单模型。

飞书私聊发送「今日学习」可查看质量分析方法目录。回复「第3天」学习如何设计对照验证；同一会话刚打开目录时也可回复数字。「学习案例：现场记录」可自选例题，「第3天：案例描述」可按选定环节练习，「学习《完整文件名》」使用当前可访问的文件正文节选。每课包含解释、应用练习、自测和中文示意图；加「纯文字」可跳过配图。课程图由程序按模型生成的本课标签绘制。8D 生成和审核使用同一证据原则，区分现象、假设、判别性对照与根因，并区分全检围堵和永久纠正措施。
