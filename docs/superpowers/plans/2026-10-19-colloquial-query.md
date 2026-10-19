# 口语化检索优化实现计划

> 在本会话使用 executing-plans 内联执行；用户已要求常规开发连续进行，检查点自动核验，不重复逐项询问。

**目标：** 消除明确问句外壳对已有资料检索的干扰。

**架构：** 扩展 store 的本地 query 清理，召回与评分共用结果；原问题和原文不变。

**技术栈：** Python、SQLite FTS5、pytest、Docker Compose。

## 任务 1：失败用例和最小实现

文件：`tests/test_store_colloquial.py`、`src/feishu_rag/store.py`、`tests/test_rag.py`、`src/feishu_rag/rag.py`。

- [x] 小语料含 COG/FOG 对比、光学贴合气泡、培训路径以及无关差旅文档。断言每个口语问题首个命中为对应正文。
- [x] 执行 `python -m pytest tests/test_store_colloquial.py -q`，确认失败由漏检引起。
- [x] 在 `_meaningful_query` 添加完整问句外壳及锚定首尾词清理；`IndexStore.search` 用清理后的问题召回。
- [x] 真实库复测暴露跨词边界和目录/正文分离：先写失败测试，再补同范围伪词过滤和最多六段同文档上下文，保留一次模型调用；已通过相关测试和真实模型三题验证。
- [x] 执行新测试和完整 `tests`；Python 3.14.6 全量 621 项通过，48 条来自第三方依赖的弃用警告。

## 任务 2：版本和提交

文件：`pyproject.toml`、`CHANGELOG.md`、`handoff.md`。

- [x] 版本改为 `0.9.1`；说明不新增模型调用、不需要重建资料。
- [x] 只暂存本次源码、测试和文档，执行 `git diff --cached --check`，创建本地提交 `b8b1bbc`。

## 任务 3：验证和发布

- [x] 打包已提交源码，服务器保留旧镜像；以当前线上镜像为基底安装纯 Python wheel，不下载新依赖。
- [x] SQLite 在线备份后对数据库副本测试三个真实口语问题；三个问题均可回答，无关问题拒答。
- [x] 只切换 rag/rag-events，健康、长连接以及新模型问答通过，原 IE 精确查询保持 101。
- [x] 写入实际验证数、问题限制、镜像及回滚说明，独立提交发布记录；保留分支，不自行合并 main 或推送。
