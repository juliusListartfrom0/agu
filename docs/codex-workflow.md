# Codex 篮球复核工作流

Codex 中的模型负责读片和解释。AGU 只提供本地证据、断点、统计和可选交接工具。当前使用的是复核模式，结果固定标记 `independent_acceptance_passed=false`，不能混入原有本地自主模型的盲测。没有原片、实际读片工具或会话授权时保留未审状态。

## 安装本地插件

需要 Python 3.12 和项目的 `.venv`。从仓库根目录运行，替换下方授权视频目录并选择新的输出目录。

```bash
uv sync --locked --extra codex --extra dev
.venv/bin/python scripts/build_workflow_plugin.py analysis_outputs/marketplace /path/to/authorized/videos analysis_outputs/ledger
codex plugin marketplace add "$PWD/analysis_outputs/marketplace"
codex plugin add agu-basketball@agu-local
codex mcp list
```

已安装模型推理等其他 extras 的开发环境用 `uv sync --locked --all-extras` 保留这些依赖。生成的市场清单绑定当前主机、解释器、代码位置和素材目录，不应提交。换机器或位置后重新生成。市场包含三个业务技能。默认只启用本地工具。可在新会话里先要求列出指定文件夹的比赛候选，只读盘点。

独立测试可以直接启动 `.venv/bin/python -B -m app.workflow.server local`。STDIO 协议使用 [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)。客户端按 [Codex MCP](https://developers.openai.com/codex/mcp/) 配置。命令只读进程环境变量，避免读取其他项目的 .env。

| 环境变量 | 用途 |
| --- | --- |
| BASKETBALL_MEDIA_ROOT | 绝对路径。只准读取该目录内的本地视频。 |
| BASKETBALL_WORKFLOW_ROOT | 私有状态目录，默认 analysis_outputs/workflow。持久使用时设为同一绝对路径。 |
| BASKETBALL_HANDOFF_URL | 可选专用 HTTPS 网关，不接受查询参数和重定向。 |
| BASKETBALL_HANDOFF_ENVIRONMENT | 发布端期望环境名。 |
| BASKETBALL_HANDOFF_TOKEN | 运行时注入有效操作者访问令牌。禁止写进插件清单、提示词或日志。 |

## 一场比赛的操作

1. `list_media` 列出目录。用 `create_game` 指定本地场次和规则版本，ID 只使用字母、数字、下划线和连字符。原始视频未经授权不外传。外部视频工具处理本地路径可能上传对应素材。
2. 用 `index_video` 指定源文件、节次、唯一片序、窗口秒数和排除理由。核对文件大小、哈希、逐帧 PTS 和帧数。读取 `index_status`，必要时取消。大文件索引任务在本地后台串行，重启后重交未完成登记。已完成的登记不重复计数。不同编码的回放需人工或模型核实动作后排除。
3. `claim_window` 领取半开区间 [start,stop)。由不同线程共用同一台主机上的同一 SQLite 文件，禁止放在多机同步盘上。租期到期可重新领取。返回空也可能是所有窗口正在处理。用 `review_page` 读取进度。文件变化时停止复用旧索引。
4. `evidence_clip` 输出本地静音视频、片段 SHA、原始帧及时间基。按 PTS 校验帧序列后再交给获准的视频工具。按片段 offset_seconds 加片内秒数，用 `locate_frame` 回到原片。重叠上下文只作辅助，事件锚点必须属于当前窗口。帧差很小的疑似重复仍须复核。
5. `submit_window` 记录来源、审阅者、取帧区间、事件或明确无事件。reads 中 first 含、stop 不含，samples 是实际看到的不同帧数。区间由审阅者声明，工具可检查连续性、样本数和片段摘要，无法证明模型看懂每帧。漏审必须使用 uncertain 或 `release_window`。重复提交同一请求返回已有版本。用已完成的 claim 重新打开窗口，旧事件必须逐条保留或标为 void。
6. `review_page(history=true)` 查事件有效版本。用 `revise_event` 提交变更。使用 `bind_actor` 把球队内代号关联至经确认的球员 ID，传空值解除关联。换衣可映射多条代号。身份不明保留匿名。覆盖、事件、身份分开记录。
7. `box_score` 返回已观察统计。常规出手和罚球分开，未分区投失计入总出手，缺球员时保留球队统计。分值、动作关系、匿名和未知结果在 issues 列表中。缺失字段不可解释成零。计时用毫秒，只有相同原片、同一节、相邻阵容一致且明确指定 continuous_from_previous 的区间才累积在 observed_lineup_ms。球员在画面中短暂消失不能自动推定换人。最终比分需要独立证据，牌面差额不自动补记。

底层使用 SQLite 事务、PyAV 时间索引、Pydantic 校验和独立的复核事件层。旧账本继续约束正式自主推理。切片和数据库包含私有证据，保留在本机，处理结束后按保留策略清理。

## 离线历史回放

```bash
.venv/bin/python -m app.workflow.replay <新状态目录> <原片目录> <事件CSV> <清单JSON> --board <比分CSV>
```

清单包含 game、teams（按主客顺序的旧表队名）、score（最终两队比分）和有序 sources，每项有 file、period，可选 exclude。兼容现有中文事件 CSV 的序号、原片、片内秒、队别、球衣或特征、动作结果、口径与录像依据与限制。可选比分表按唯一进球编号逐次核对读牌增量。输出 replay.json。所有回放窗口标为 uncertain，既不计为重新看过，也不能直接发布。可选 --cache 仅用于可信的本地索引目录，会再核验原片摘要。

## 私有草稿与发布

独立部署包在 [integrations/cloudbase](../integrations/cloudbase/README.md)。生成市场时可指定 `--with-handoff`，也可单独配置 `app.workflow.server handoff`。默认关闭。使用专用操作权限和单独的发布确认。不得开放客户端直接访问原始集合。

1. 用 `find_matches` 检索同日期候选，核实场次、来源、重复编码和分组。日期不是唯一标识。用 `match_roster` 读取一个已授权场次的候选 ID 和昵称。排除标记未上场者。名单不能证明实际出场或场内身份。
2. 明确授权后 `save_private_draft` 分块写入私有空间。剔除原片路径、自由文本和映射理由。包含事件、标识、证据时间、声明覆盖和摘要，仍属于私有数据。
3. `preview_changes` 验证完整性及球员统计并返回目标摘要。确认原片确实覆盖整场，身份、事件和差异已解决。正式发布要求单独授权、匹配的摘要、唯一请求 ID 和显式确认。
4. 用 `publish_game` 发布，`read_receipt` 核对当前快照。超时先查回执，不能换请求 ID 盲重试。回执不等同于已验证客户端画面。检查详情和个人历史后才能报告展示一致。
5. `rollback_revision` 仅回退没有后续变更的版本。原始草稿和修订记录继续留存。

## 验证

```bash
.venv/bin/python -m pytest -q tests/test_workflow*.py
node --test integrations/cloudbase/test.js
.venv/bin/python scripts/verify_harness.py
```

本地回归使用合成可变帧率视频、独立进程和内存数据库。云网关、生产权限、真实比赛准确率和原有独立验收需要分别验证。
