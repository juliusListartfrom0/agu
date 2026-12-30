# Codex 篮球复核工作流

Codex 中的模型负责读片和解释。AGU 提供本地证据、候选、断点、统计和可选交接工具。当前使用的是复核模式，结果固定标记 `independent_acceptance_passed=false`，不能混入原有本地自主模型的盲测。没有原片、实际读片工具或会话授权时保留未审状态。

## 安装本地插件

需要 Python 3.12 和项目的 `.venv`。从仓库根目录运行，替换下方授权视频目录并选择新的输出目录。

```bash
uv sync --locked --extra codex --extra dev
.venv/bin/python scripts/build_workflow_plugin.py analysis_outputs/marketplace /path/to/authorized/videos analysis_outputs/ledger
codex plugin marketplace add "$PWD/analysis_outputs/marketplace"
codex plugin add agu-basketball@agu-local
codex mcp list
```

已安装模型推理等其他 extras 的开发环境用 `uv sync --locked --all-extras` 保留这些依赖。生成的市场清单绑定当前主机、解释器、代码位置和素材目录，不应提交。换机器或位置后重新生成。市场包含三个业务技能。默认只启用本地工具。升级时重新生成到新目录，更新本机市场中的插件包并再次安装。新会话检查版本、技能和工具清单。已打开会话可能仍保留旧的工具定义。

独立测试可以直接启动 `.venv/bin/python -B -m app.workflow.server local`。STDIO 协议使用 [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)。客户端按 [Codex MCP](https://developers.openai.com/codex/mcp/) 配置。命令只读进程环境变量，避免读取其他项目的 .env。

| 环境变量 | 用途 |
| --- | --- |
| BASKETBALL_MEDIA_ROOT | 绝对路径。只准读取该目录内的本地视频。 |
| BASKETBALL_WORKFLOW_ROOT | 私有状态目录，默认 analysis_outputs/workflow。持久使用时设为同一绝对路径。 |
| BASKETBALL_HANDOFF_URL | 可选专用 HTTPS 网关，不接受查询参数和重定向。 |
| BASKETBALL_HANDOFF_ENVIRONMENT | 发布端期望环境名。 |
| BASKETBALL_HANDOFF_TOKEN | 运行时注入有效操作者访问令牌。禁止写进插件清单、提示词或日志。 |

## 从现有场次开始

在可用的 [Astra 6.3](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 会话中，把一次任务限定在一个可核实的问题，例如“第三节这球是否有效，下一次由谁发球”。先取动作和结果，再把原声、裁判、赛钟和后续球权放在一起核对。AGU 在本机完成索引、媒体处理、版本控制与复算。选择模型不代表客户端自动获得音视频输入能力。检查当前工具和素材传输范围，尤其是仅限本地的任务。

已有场次用 `review_summary` 读取版本和下一项。新场次用 `list_media`、`create_game`、`index_video`，登记 game、rules、原片、节次、唯一片序和窗口秒数。标识只用字母、数字、下划线和连字符。登记前核对回放、剪辑和重复编码，排除片填写 exclude_reason。用 `index_status` 查询串行后台作业。已完成登记可幂等重试，文件变化须重新核实。账本适合单机多进程协作，避免多机同步盘。升级前保留备份，关闭旧写入进程，避免混用新旧租约协议。

| 需求 | 工具和读法 |
| --- | --- |
| 确定起点 | `review_summary(game, final_score)` 提供账本、规则和来源摘要、窗口、事件、分差、草稿与阻塞项。单次结构化数据上限 8 KiB。终场牌面按主客顺序传入，未确认则省略。该参数不写入账本。 |
| 选一个问题 | `next_review` 默认返回 5 项。按 gap、pending、scoring、identity、unassigned、distance、outcome、duplicate、relationship、rotation 或 coverage 选择。身份任务按未绑定轨迹得分排序。`note_review_task` 保存当前版本的 waiting、checked 或 open，include_deferred 可查看全部。注记不会修改得分或消除审计疑点。 |
| 查看差异 | `review_delta` 的 facts、history、bindings、windows 支持 since，表示严格大于给定版本。facts 返回各事件最新版本，包含已撤销记录，history 含被替代的版本。可按源摘要和帧区间缩小范围。reads 提供相交的已登记、未登记或稀疏区间。issues、checkpoints、scores、timeline 与技术关系按需翻页。 |
| 对齐牌面 | `score_gap_review` 只列累计差额变化的位置、之前与之后的读牌、区间得分和拍摄接缝。设备时钟有偏差，剪辑可改变容器日期。检查换边、计分延迟和判罚。缺分保持未归属。 |
| 回读旧版 | `box_score` 和 `review_page` 保留兼容。全量分页先在本机脚本过滤。需要新提交的事实时优先用 `review_delta`。窗口复核可以增加提交版本而不新增事实版本。 |

分页用返回的 next 作为下一次 cursor，保持其他参数相同。每页 1–50 行，上限 32 KiB。预算按单个结构化 JSON 计算，不含 MCP 封装、文件或模型输入。游标与内容和版本绑定，变更后从摘要重新定位。连续读取缓存最近一次投影，数据库变更、租约过期或素材变化时重新核验。单行超出预算时查看本地导出。

## 媒体和断点

1. `claim_window` 领取 [start,stop) 原片帧，按 source 和 start 可定向领取。返回空时检查在审租约。复核已交窗口用其 reopen_completed_claim，旧提交保持可读，重审期间不能宣布连续覆盖。到期后可重新领取。`release_window` 释放租约，保留草稿。
2. `evidence_preview` 返回一张本地 JPEG 的路径、帧号和 PTS，可指定 1–12 帧及原图像素 [x,y,width,height]。分歧按需用 `evidence_detail` 的 video 获取至多 130 秒静音画面，audio 获取至多 30 秒 16 kHz 单声道 WAV。recorded_samples 为有音轨的半开采样区间，空洞补零供同步，不可视为已听到的沉默。原片时间以 PTS 和 time_base 为准。片内秒数加 offset_seconds 后可用 `locate_frame` 回到原片。
3. 主窗口使用 `evidence_clip` 取静音片段和 SHA。指定 background=true 后通过 `index_status(job)` 查询心跳和进度，cancel=true 请求取消。细节片段默认后台处理。缓存按原片摘要、实际帧范围、尺寸、裁切、模式和实现版本隔离。复用前检查源文件签名、成品摘要及回执。索引时计算原片 SHA，后续签名检查不能替代独立的全文件校验。
4. 每个争议动作或约 30–60 秒比赛内容 `save_checkpoint` 一次。首条 previous=0，之后传最新 checkpoint。draft 只写本批 next_frame、reviewer、note、carry、viewed、crop、listened 和 facts。分别记录实际看过的原片帧、已听的半开帧区间和未完球权。草稿上限 24 KiB，不进统计。用 `resume_review` 查最近一条或指定 checkpoint 和 request_id。若要恢复原租约，提供该窗口最新草稿的原 request_id。过期或已交后不得复用旧租约。
5. `submit_window` 传 claim、review 和最新 expected_checkpoint。origin 如实区分 codex、human。evidence 使用该租约最后一次主片段 SHA。reads 的 first 含、stop 不含，samples 是实际读到的不同原片帧数。events 和 empty 要求无间隙、不重叠、样本数等于跨度。抽样、缺帧或证据不全用 uncertain。只在锚点所属窗口入账，重审全窗需明确保留或 void 旧事件。
6. 对局部补读用 `submit_patch`，传 prior_submission、versions、changes、new_frames、expected_checkpoint、reviewer、origin 和 evidence。versions 须覆盖窗口内所有未撤销事件和要恢复的已撤销事件。只合并位置明确的帧，含糊的稀疏重叠会拒绝。补丁固定为 uncertain。只改一个事件时用 `revise_event` 和最新事件版本。确认球员才用 `bind_actor` 和最新比赛版本，传空解除绑定。
7. 写入响应丢失时先 `review_receipt(game, claim)`。已提交就按版本回读，仍在租约内可原样重试，冲突则重新核对。草稿重试保持 request_id、previous 和正文不变。过期时先核查草稿与已交版本，重新领取后再取回执。不要从历史对话推断已完成进度。

## 核验与交付

- `identity_candidates` 在本地比较最多 48 段轨迹的球衣、已确认身份和共现冲突。不会自动绑定。可选 `ocr` 依赖启用 `scoreboard_candidates`，仅取指定帧，建议裁至正放的两侧数码管。独立子进程运行 RapidOCR，小图按多个倍率比较。方向固定，冲突、缺少依赖、超时或无法识别时查原图。候选不会生成得分。已有本地检测结果并安装感知依赖时，可用 Python 函数 `app.workflow.candidates.shot_candidates` 在指定原片区间核对球筐附近的动作候选。缺少感知依赖返回 inference_extra_unavailable。
- `review_delta` 的 links、checks、without_rebound、free_throws、sequences、rotations 用于核对技术关系、首次控制、罚球分组、推定球权和阵容。推定回合仍要对照原片。ruling 可表达 and_one、retained、next_attempt、dead_ball、cancelled。取消罚中且规则保留出手用 free_throw、missed、value=1、cancelled。规则不计出手时用 void 并说明原因。旧版自由文本不会自动编码。
- 总出手含距离未知的投失，分区出手只计已确认的二分或三分。未知值留空。时间用赛钟毫秒。连续读帧、同原片同节、相邻五人相同、无身份或段内动作冲突且明确 continuous_from_previous 才累计 observed_lineup_ms。候选阵容输入 period_ms 和 intervals，段内 first、last 是两个观测帧，起止都含。每段有 source、start_clock_ms、end_clock_ms、home 和 away 各五个场上代号以及 evidence。时间估算和剩余缺口另列。
- `export_review` 输出版本化私有 HTML、CSV、audit.json 和 SHA256SUMS，含窗口证据、覆盖区间、事件版本变化和独立复算差异。球员匿名号只在单次导出内使用。文件包含私有记录，不直接对外传输。独立复算一致只说明账目可重算。仍需核对原片完整性、覆盖、计分、身份、技术关系和时间，不能自动认定审核完成或自主模型准确率。

### 在只读原账本上复验

设置前述两个本地环境变量。以下命令仅读取所选比赛，复制到临时私有目录，兼容原版账本。选择位于原片、账本目录之外的全新输出目录。命令完成后只留下 comparison.json 和 review 目录。

```bash
.venv/bin/python -B scripts/verify_workflow_copy.py GAME /private/output/new-review
```

可传 `--final-score HOME AWAY`、`--reference 已保存的同版box_score.json`、`--candidates 候选阵容.json`。参考文件必须使用相同的终场对照。复算或参考结果不一致返回非零。命令成功也要查看 blockers 和未决数据。

### 遇到停顿

`review_health` 只读当前进程的作业、阶段、最近八次工具耗时与参数和结构化结果字节数、缓存命中及账本进度。可选 signals 只接收宿主实际测得的数字和阶段。缺少数据会提示 host_unknown。约 12 万 tokens 或压缩后请求体约 25 MB 时建议保存断点。连续两次流错误且至少 540 秒无进展时先查回执。近期仍有作业或压缩心跳时保护正在进行的工作。这些是操作提示，不是模型上下文上限，也不会主动终止进程。可额外运行 `.venv/bin/python scripts/monitor_codex_memory.py --json` 检查主机资源，避免用日志大小代替本次请求量。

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
