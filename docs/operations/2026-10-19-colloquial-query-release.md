# v0.9.1 口语化检索发布记录

记录版本：v1.0.0。日期：2026-10-19。执行：Codex，按周安阳的优化要求。

## 实际交付

- 应用版本 `0.9.1`，代码提交 `b8b1bbcddf6d480d462bf540e0304f97731b9aaa`。
- 本地隔离分支 `fix/colloquial-query`，工作区为 `RAGcode/.worktrees/colloquial-query`。保留分支与工作区，未合并 main，未推送远端。
- 比较、原因、安排类问句及首尾礼貌词先作本地清理；“安排表”“酒吧”、型号、数字、单位和否定条件有保留测试。
- 中文连写概念的伪双字词仅在左右词都有当前授权范围内的资料依据时忽略；未知实体仍参与相关性判断。
- 已命中文档内按正文词频和章节标题补充最多三段，并结合相邻页，总补充不超过六段。不引入新来源，不绕过权限或旧版本过滤。
- FAQ 直接命中仍无需模型；普通问答仍一次模型调用。正文补充可能增加输入长度，不能表述为完全不增加 token 用量，也未承诺所有自然语言问题均可理解。
- 不降低相关性门槛 `0.42`，不加向量库、不做模型改写，不重建 59 份资料。

## 验证证据

先运行失败用例，再逐项实现。最初确认原因问法和礼貌请求漏检；随后真实库暴露连写概念及目录/正文分离，补充针对性失败测试后修复。

- 本地新建独立 Python 3.14.6 测试环境，完整结果为 **621 passed、0 failed、0 error、0 skipped**；48 条警告来自第三方依赖的弃用提示。
- 生成平台无关 wheel，SHA-256 为 `2e3e621bab4042ff45346135ddb897d2c618c6d82817763b61fdcb57e8a59c00`。
- 已提交源码归档 SHA-256 为 `9c59a32f6264ad3d33e9c854fd2fc713737041f90cc564ad67102b1a22dc947a`，上传后两端一致。
- SQLite 在线备份为 `/app/data/rag-colloquial-check-20261019.sqlite3`。先在副本和新镜像上验证，再切换线上。
- 生产库仍为 59 份文档、423 个片段、knowledge_revision 5；`integrity_check` 为 `ok`。

生产容器内使用现有 DeepSeek 配置实际调用，未向员工自动发送测试消息：

| 原始问题 | 实际结果 |
| --- | --- |
| COG和FOG有什么区别 | answerable，回答连接对象及工艺关注点 |
| 光学贴合为什么会产生气泡 | answerable，包含异物、真空及前沿失稳等排查点 |
| 新员工工艺培训如何安排 | answerable，覆盖五天学习安排与上岗认证 |
| 火星基地工艺培训如何安排 | missing，未把未知实体丢弃后强行作答 |
| 氧化物系列绑定工时是多少 | answerable，仍为 101 |

前三题已断言不展示“来源”区块。服务 `/healthz` 为 `ok`，rag 容器为 `healthy`，rag-events 日志经仅输出布尔状态的检查确认已 connected、无 Traceback。同步和预热两个 timer 均 active。尚未由员工手机端验收。

## 发布位置和过程

服务器 `10.2.13.173`，应用 `/opt/data-assistant/feishu-rag`。

- 新镜像：`hbw-rag:0.9.1-b8b1bbc`，镜像短 ID `b69f69200398`。
- 当前两个 Compose 标签 `feishu-rag-rag`、`feishu-rag-rag-events` 均切至新镜像，并仅重建这两个服务。
- 基础镜像：`hbw-rag:before-colloquial-20261019`，原镜像 ID `7d3a61523ac14d569614f9ee7c135b5651d58ab9d53e68e131a39fc5665dde3b`。
- 用旧线上镜像为基础，以 `pip install --no-deps` 安装已验证 wheel；没有升级生产依赖。原镜像未包含 setuptools，因此没有在服务器临时搭建构建链。
- 源码归档、wheel 和补丁 Dockerfile 保存于 `releases/0.9.1-b8b1bbc/`。根目录仅更新 `src/feishu_rag/store.py`、`src/feishu_rag/rag.py`、`pyproject.toml`、`CHANGELOG.md`，其旧副本在 `releases/before-colloquial-20261019/`。
- `.env`、员工权限、原件权限、问数助手及其他应用不变。未向 Git 提交 PDF、数据库、日志、构建包、运行时或凭据。

## 回滚

仅在需要回滚时执行：

```sh
cd /opt/data-assistant/feishu-rag
sudo docker tag hbw-rag:before-colloquial-20261019 feishu-rag-rag
sudo docker tag hbw-rag:before-colloquial-20261019 feishu-rag-rag-events
sudo docker compose up -d --no-build --force-recreate rag rag-events
curl -fsS http://127.0.0.1:8010/healthz
```

随后将 `releases/before-colloquial-20261019/` 内四个源码/版本文件分别恢复原位置，防止后续误用新源码重建。本次无数据库结构迁移，不应为代码回退覆盖正在更新的生产数据库。

## 已知边界

这是局部规则与上下文召回改进，不是完整语义搜索。新术语、错别字、多轮省略和未收录资料仍可能不命中；应按实际失败问题继续补评测，不以整体降阈值解决。仅处理第一个已命中文档的补充上下文，若首个文档本身选错，仍可能证据不足。旧财务原件读取权限问题仍存在，不影响本次已保留的索引，但后续全目录重建前须另行处理。

本地生成的测试临时目录、XML 和 wheel 没有入 Git；自动清理请求被执行策略拒绝后未尝试绕过。需要时可由负责人在保留交付包后清理。
