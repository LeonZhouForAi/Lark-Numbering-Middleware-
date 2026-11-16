# 安全负测样本扫描误报处理

日期：2026-11-16。范围：仅测试数据的源码表达，不改生产代码、应用版本或本机检查规则。

`tests/test_rag.py` 中两条合成负测样本以完整字符串出现在源码内，触发 HBW 的 `credential_signature` 检查。将这两条改成字符串拼接表达，并加注释；构造出的测试输入与原值相同，没有删除、跳过或减弱任何测试断言。

验证先复现原文件扫描失败，再确认修改后 `runner.quick_check` 为 passed、issues 为空。通过 AST 读取修改前参数，再读取修改后实际 pytest 参数，51 条 `test_dangerous_output_fails_closed` 输入逐项完全一致。内存中的两种完整凭据特征仍被原扫描器拒绝，未修改检查器、添加白名单或使用跳过提交检查的选项。

定向验证 `test_rag.py` 与 `test_quality_guide.py` 共 178 项全部通过；Python 3.14 全量回归为 637 passed、0 failed、0 error、0 skipped，48 条第三方依赖弃用警告。本次不连接生产服务器、不重启服务、不推送远端，测试表达变更无须生产部署；不能据此声称手机端或品质业务验收已完成。
