# 2026-11-16 品质部资料增量更新

记录版本：v1.0.0。执行：Codex，按用户本轮更新要求。

## 本次范围

本机 `D:\瀚邦为工作\AI\知识库\各部门文档\品质部` 当前 32 个文件。对比当前服务器 `documents/quality` 的 SHA-256，15 份既有 DOCX 内容均未变化，7 个 DOC 为其历史格式副本，本次不重复导入。新增 7 份 PDF、3 份 XLSX，无旧文件替换、删除或权限撤销。

飞书目标为“品质管理知识库” `7681574666615475447` 下“质量检测方法”节点 `Y9GowllS4iD3NmkFd9mclwvWn6l`。上传前列出子节点，无此次同名文件；上传后回读确认新增 10 个 file 节点。逐份查询确认 `tenant_readable`、`external_access_entity=closed`，未修改权限。另一个同名空知识空间未操作。

## 文件清单及内容哈希

| 文件 | SHA-256 | 新片段 |
| --- | --- | ---: |
| HBW-PZ-LCM-SIP-003 POL来料检验规范A1.pdf | 0c429dc7098e97dbff5a880001d502f78d3d88cbcab1227522948d00bfc0c0dc | 9 |
| HBW-PZ-LCM-SIP-004 FPC&FPCA&PCBA来料检验规范A3.pdf | 8522ca309303c20760db9d2f2b5ed6f307979666b6ae6b91e14add37d6266b8f | 13 |
| HBW-PZ-LCM-SIP-016 铝&铁框来料检验规范.pdf | 5f5807fd00db9d29f0d2ce8a3549f02e693a54d8c46dfdff6441d9beca841048 | 8 |
| HBW-PZ-LCM-SIP-017 灯条组件来料检验规范.pdf | 42ba2b895dbac136df26755dc0ce1699e018afa39fc80cf8f403490e7933d8e9 | 6 |
| HBW-PZ-LCM-SIP-018 膜材来料检验规范A1.pdf | 5bb4bcfe886c81d38292ac723992a2a3eeecaab844903f66453f7922a561d55c | 7 |
| HBW-PZ-LCM-SIP-019 导光板来料检验规范.pdf | a3686f45dbd7c00184e658911b2aeb145fc02b3d6ed1750bd497090fe7fc8c3f | 11 |
| HBW-PZ-LCM-SIP-142 LB LCM段外观检验 SIP.xlsx | b45f40d2074e97969a78df7388203229c5feb6a07ad40ebce7e16d72e93cc6a2 | 30 |
| HBW-PZ-LCM-SIP-143 LB 通用型号LCM电测 SIP.xlsx | 7242ebaf1ac91bb634b696e132bf959128567d18583e82344756a46bc47d5713 | 53 |
| HBW-PZ-LCM-SOP-004 LCD大板来料检验指引.pdf | cf825529454654635dcf78008db26cd7007fa28cd1fad73cecef72f3983904cf | 2 |
| HBW-PZ-LCM-WI-046 A1 HJR140025D 控制计划.xlsx | a2a236a786dc4d4c3a27998c604e54c35e49f49514ab9cbb0e0371d38d912705 | 685 |

表中部分连续空格作了显示压缩，服务器实际文件名保留本机原样。文件中的版本、页码、工作表等由现有解析器保留，不自行补写未标注的版次。

## 当前线上核验及操作

- 本次实际连接 `10.2.13.173`，应用 `/opt/data-assistant/feishu-rag`；实际查询版本 `0.9.1`。两个服务启动 13 天，rag 为 healthy，不能用上月发布记录代替此检查。
- 先用 SQLite 在线备份保存 `/app/data/before-quality-20261116.sqlite3`。
- 仅复制新增文件到 `documents/quality`，新件属主 `10001:10001`、模式 `0644`；未改旧原件权限。
- 使用现有 `index_file`，root 保持 `/app/documents`，切分策略 `hybrid-v4`、解析器 `parser-v2`；不执行全目录删除或重建。
- 更新前 59 份文档、423 个片段、revision 5；更新后 69 份、1247 个片段、revision 15，净新增 824 个片段。
- 重复执行同参数索引返回更新数 0；SQLite integrity_check 为 ok，服务健康为 ok。未重启服务、未部署新镜像或改动独立问数助手。
- 回读 FAQ：旧 revision 答案均为 stale，revision 15 有 9 条 enabled；不能将这 9 条表述为新文档专用标准答案。

## 验证与边界

- 固定主题检索：POL、FPC/FPCA/PCBA、铝铁框、灯条组件、膜材、导光板、LCM 外观、LCM 电测、LCD 大板、HJR140025D 控制计划，10/10 首个结果为对应新增文件。
- 真实模型问题 `POL 检查环境` 返回 answerable。温度、湿度、照度及检测距离等与索引中的源文要求核对一致，不仅依据关键词命中作判断。
- 原 IE 问题 `氧化物系列绑定工时是多少` 仍为 answerable、101；无资料问题 `火星基地来料检验规范是什么` 返回 missing。
- 长问句 `POL来料检验的温度、湿度和照度要求是什么` 返回 missing，相应验证断言未通过。本次未扩大到程序修改，该漏检作为待优化项保留，不能宣称所有口语化问法均已验收。
- `knowledge-chunking` 注册离线回归通过，6 项测试；仅代表本地离线切分检查，不等于全部新增规范业务验收。
- XLSX 解析提示 WMF 图片不支持；文字和单元格已入库，嵌入图片、图示及缺陷照片未完整识别，不据此承诺图像中的检验标准全部可问答。WI-046 为多行控制计划，产生 685 个片段；未将片段数当作正确性的证明。
- 未接入在线文档变更事件；本次为按需手动刷新。飞书原件与本地机器人索引为两条路径，后续内容变化、删除或撤权仍需同步两端。
- 本轮不改源码、不改变应用版本，只提交本记录和交接更新；原始资料、数据库、归档及凭据均不入 Git。员工手机端收发与品质专业人员业务验收待实际反馈。
