# AGU — Basketball Video Analysis Engine

[中文](#中文) · [English](#english)

AGU 是一个以 Python、FastAPI、传统视觉模型与本地 VLM 为核心的开源篮球视频分析组件。项目同时保留稳定的通用分析 API，并持续建设面向完整比赛技术统计的原片自主识别链路。

AGU is an open-source basketball video analysis component built with Python, FastAPI, conventional vision models, and local VLMs. It keeps a stable general-purpose analysis API while developing an autonomous raw-game pipeline for full box-score statistics.

---

<a id="中文"></a>

## 篮球复核插件 · Codex plugin 0.3.0 (unreleased)

[中英文安装与卸载指南 · Install and uninstall](docs/workflow-install.md) · [28 个工具与示例 · MCP examples](docs/workflow-tools.md) · [复核流程](docs/codex-workflow.md)

从本分支运行以下命令可生成一份合成示例报告。首次使用需要 uv 和 Python 3.12。默认启用两个本地 Skill，第三个云端交接 Skill 仅在安装时加 `--with-handoff` 启用。插件与 Python 引擎 0.1.0 分别编号，使用同一份源码。模型由客户端提供，向模型发送画面、声音或工具结果前需确认授权。素材和状态目录不能相互包含。重复安装可复用相同配置。统计摘要用当前版本内的代号代替球员账号，私有报告仍可能包含复核备注。

```sh
uv sync --locked --inexact --extra codex
.venv/bin/python scripts/run_workflow.py doctor
.venv/bin/python scripts/run_workflow.py demo analysis_outputs/first-demo
.venv/bin/python scripts/run_workflow.py install --media "/path/to/footage" --state "/path/to/private-state"
```

Try the synthetic report before registering a private marketplace. Replace the paths with separate directories. Open a new Codex session after installation. The local server needs neither FastAPI nor model weights. The host may send selected evidence to a remote model.

## 中文

### 1. 项目定位

AGU 的目标是从比赛原片中自主识别球员、动作和技术统计，并输出可审计的结构化结果。在独立自主验收中，运行时答案必须来自 AGU 自身的传统模型与本地 VLM，不能由 Codex 或人工技术统计直接注入。

日常复核可在 Codex 中使用 Astra 6.3 和[篮球工作流插件](docs/codex-workflow.md)。模型结合实际收到的画面、声音与赛钟判断动作。AGU 管理原片索引、证据缓存、身份候选、修订和独立复算。已解码、已抽样、连续读帧声明与自主验收分开统计。

- **本地启动**　使用项目 Python 3.12 环境和 `codex` 可选依赖，设置 `BASKETBALL_MEDIA_ROOT` 与 `BASKETBALL_WORKFLOW_ROOT`。用 `scripts/build_workflow_plugin.py` 生成本机插件，或运行 stdio 服务 `agu-workflow local`。记分牌候选另需 `ocr` 依赖。
- **接续复核**　从 `review_summary` 定位到一个未决动作，按需取预览、连续片段或原声。用 `save_checkpoint` 保存未计分草稿，`resume_review` 恢复，`review_receipt` 核实提交。重审保留旧提交，稀疏抽样不计作连续覆盖。
- **离线验算**　用 `score_gap_review` 定位差额，用 `export_review` 生成私有 HTML、明细表和校验清单。[只读复验命令](docs/codex-workflow.md#在只读原账本上复验)可以核对同版本参考结果。缺分、候选身份和候选上场时间不会自动转成确认统计。

独立的 `agu-workflow handoff` 默认关闭。只有配置 BASKETBALL_HANDOFF_URL、BASKETBALL_HANDOFF_ENVIRONMENT、BASKETBALL_HANDOFF_TOKEN 并部署[专用服务](integrations/cloudbase/README.md)后才可交接。发布与回退需分别授权。FastAPI 不写入业务数据库。

本地自主验收路径对 Codex 的使用限于以下两个角色。

- 训练前：辅助框选、动作标注和人脸候选审核，并生成可追溯、与验收比赛隔离的标注清单。
- 模型冻结后：对独立原片结果做验收、误差归因和报告，不向推理过程提供答案。

AGU 只提供分析引擎和稳定返回。统一鉴权、限流、跨服务聚合及 BFF/API 网关属于外部 `visual_coach` 项目，不在本仓库实现。

### 2. 当前能力与真实性边界

| 条目 | 当前状态 | 说明 |
| --- | --- | --- |
| FastAPI 异步分析 API | 可用 | 支持创建、查询、取消、重试和结果读取；任务状态保存在进程内存中。 |
| v3 动作分类链路 | 可用，兼容用途 | R(2+1)D 输出动作代理标签；`action_proxy` 不能作为官方技术统计。 |
| 跟踪、姿态、身份与 VLM 审核 | 可用/可配置 | 可按后端和本地模型路径启用；模型权重不随仓库分发。 |
| 原片官方统计离线链路 | 已实现，实验阶段 | 感知、姿态、身份图、事件候选、AGU 自主推理、对账均有独立脚本；尚未接入默认 API 返回。 |
| 人脸名单识别与身份去重 | 已实现，跨比赛验证中 | 支持 YuNet + SFace 多模板人脸库、审核清单、身份图和严格名单约束；LAL–BOS 已冻结为 19/19，ATL–CHI 有 21/23 个条目，其中 19/23 通过严格质量门槛。 |
| Codex 标注防泄漏 | 已实现 | 训练标注清单必须记录源视频、任务类型和验收包，并进行 benchmark-disjoint 校验。 |
| 真实投篮时序门禁 | 已实现，未晋级 | 四场 118 窗口的端到端留一微调已运行；Kinetics 与 SpaceJam 初始化均未达到逐场 P≥0.95/R≥0.85，权重保持非运行时。 |
| 单场比赛独立完成技术统计 | 尚未达到 | 当前不能宣称可无人干预、稳定完成整场比赛官方技术统计。 |
| 最终正确率 ≥ 95% | 尚未证明 | 两场球队命中分值组件 F1 为 `0.8600`/`0.9703`，但这不是逐球员六项结果；身份映射后的得分事件中，LAL 仅 1 个含唯一具名候选，ATL 为 0。 |

这里的最终正确率指冻结后的独立比赛验收结果，而不是训练集精度、单一动作分类准确率或人工/Codex 修正后的结果。内部较低门槛只能用于集成调试，不能替代 95% 产品验收。

### 3. 两条分析链路

#### 3.1 稳定兼容链路

```text
视频
  -> 球员检测与跟踪
  -> v3 R(2+1)D 动作分类
  -> 可选身份合并 / 姿态 / 记分牌审核 / VLM 抽检
  -> AnalysisResponse + JSON + 可选标注视频
```

这条链路服务于现有 API 和集成兼容。其动作结果是 `action_proxy`，不等价于投篮命中、篮板、助攻、抢断、盖帽等官方统计。

#### 3.2 原片官方统计链路

```text
独立比赛原片
  -> 感知包（球员、球、篮筐、轨迹）
  -> 姿态包
  -> 人脸名单 + 身份图
  -> 原片事件候选
  -> 可选稳定广播比分增量 / 原片解说 ASR 候选
  -> AGU 两阶段自主推理（传统模型 + 可选本地 VLM）
  -> 官方统计包
  -> 冻结后独立真值对账
```

当前支持的统计维度为：

- 两分命中/出手、三分命中/出手；
- 进攻篮板、防守篮板；
- 助攻、抢断、盖帽。

高光、投丢、失误视频和已有 CSV 只能用于训练参考、误差分析或冻结后验收；官方推理入口只接收原片产生的候选包，不读取这些答案资产。

### 4. 开源能力与 AGU 边界

AGU 优先以 adapter、配置和 feature flag 封装开源组件：

- 视频 IO：OpenCV、FFmpeg；
- 检测与跟踪：Ultralytics YOLO、可选的离线 Transformers RF-DETR、ByteTrack、BoT-SORT；
- 姿态：可配置本地姿态模型；
- 人脸识别：OpenCV YuNet + SFace；另提供显式 opt-in 的 FaceNet/VGGFace2 本地实验 adapter；
- 动作识别：PyTorch R(2+1)D；
- VLM：Ollama 兼容的本地模型；
- 原片音频：可选 MLX Whisper adapter（仅产生候选，不确认事件或球员）；
- API：FastAPI + Pydantic。

Ultralytics 的 AGPL/商业许可需要部署方自行确认。仓库不绑定线上服务、密钥、固定模型路径或单一 GPU 环境；CPU、MPS、CUDA 和离线模型路径均通过配置层选择。RTMDet、RTMPose 等是可评估的替换方向，并不代表当前已内置对应 adapter。

实验性 RF-DETR adapter 默认关闭。仅当
`BASKETBALL_OFFICIAL_DETECTOR_BACKEND=transformers_rfdetr` 且
`BASKETBALL_OFFICIAL_DETECTOR_MODEL_PATH` 指向已下载的本地 Transformers
模型目录时启用；加载强制离线，不隐式联网。当前该路线只用于候选提议，尚未通过
0.85 精度门禁。

[MLX Examples/`mlx-whisper`](https://github.com/ml-explore/mlx-examples) 代码为 MIT 许可。AGU 不默认指定或再分发 ASR 权重；启用时必须显式配置本地路径或模型仓库并复核该权重页面的许可证。该后端仅为 Apple Silicon 的可选本地 adapter，不进入基础依赖；其他平台可用保持相同 artifact/schema 的 ASR adapter 替换。

### 5. 快速开始

AGU 本地开发与服务固定使用 Python 3.12 的 `.venv`。当前候选源码树不含模型权重、数据集或比赛视频。旧 Git 记录仍有媒体和个人信息，详见[发布前验收](docs/workflow-preflight-0.3.0.md)。

```bash
git clone <repository-url>
cd agu
python3.12 -m venv .venv
source .venv/bin/activate
uv sync --locked --all-extras
cp .env.example .env
```

如全量安装后缺少 OpenCV 跟踪器，运行 `uv sync --locked --all-extras --reinstall-package opencv-contrib-python-headless` 恢复共享的 cv2 模块。服务启动需要另行准备[本地权重](docs/checkpoints.md)。

公开检出可运行 `.venv/bin/python -m pytest --public-checkout -rs` 查看缺少哪些本地资产。完整回归使用默认 pytest。两个真实集锦诊断测试使用 `BASKETBALL_REAL_MATCH_DATA_DIR` 和 `BASKETBALL_REAL_MATCH_RAW_VIDEOS_DIR`。在前者指向的私有目录中用 `highlight_test_players.json` 保存事先选定的四个不同球员编号组成的 JSON 数组，首项用于分镜检查。编号必须与队伍目录中的 `highlight_<编号>.mov` 对应。请勿提交名单或录像。

启动服务：

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

检查服务：

```bash
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/ready
```

提交兼容分析任务：

```bash
curl -X POST http://127.0.0.1:8765/api/v1/analysis/run \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "/absolute/path/to/game.mp4",
    "generate_video": false,
    "vlm_mode": "off"
  }'
```

查询状态：

```bash
curl http://127.0.0.1:8765/api/v1/analysis/status/<task_id>
```

使用 CLI：

```bash
python -m app.cli analyze /absolute/path/to/game.mp4 --preset fast --no-wait
python -m app.cli status <task_id>
python -m app.cli report \
  --analysis-json analysis_outputs/<task_id>.json \
  --video /absolute/path/to/game.mp4 \
  --output-dir analysis_outputs/<task_id>-report \
  --max-players 18 \
  --include-event-candidate-players
```

`report` 生成的每球员 Markdown、`index.md` 和 `roster-summary.json` 会同时保留
`shot_attempts`、`point_candidate_count`、`statistics.status`、
`estimated_fields` 与 `candidate_fields`。这些字段用于审计 action-proxy 的边界；
它们不会把投篮动作自动升级为命中、得分或正式 box score。
`statistics.event_candidate_counts` 另外记录按球员归属的篮板/盖帽/抢断候选，
但它只是事件归属证据，可能在局部轨迹间重叠，不会改变正式统计字段。
`statistics.event_candidate_details` 进一步保留候选事件的帧区间、分段、事件置信度、
rank-1 owner 分数和证据，便于从 Markdown 或 roster JSON 回看候选归属；它仍是候选证据，
不会把候选升级为正式技术统计。
当设置 `--max-players` 时，`--include-event-candidate-players` 会在容量允许时
优先保留带有这些事件候选的匿名轨迹，并在 `summary.json` 中记录仍被截断的候选。

`status` 默认输出紧凑摘要，其中 `players[]` 会列出每位球员的身份候选、动作计数、
审查计数和统计审计字段；`merged_players[]` 单独表示已确认合并视图。CLI 不输出原始
`records[]` 或 VLM 原始响应，便于直接查看结果并保持输出可控。
当结果包含 `long_video.event_candidates[]` 时，`status` 会把每条候选映射到
rank-1 owner，并在 `statistics.event_candidate_details` 中保留帧区间、分段、状态、
owner 分数和有界证据；每位球员最多输出 12 条候选、每条最多 6 条 evidence。
需要查看完整匿名 global-track 统计时，可省略 `--max-players` 并加入
`--summary-only`；该模式只写 Markdown/roster JSON，不提取截图、contact sheet 或证据视频。

请求中的未知字段或不支持的 VLM 枚举值会在创建任务前返回 `422`。VLM 使用
`vlm_mode`（`off`、`low-confidence` 或 `always`）控制；不要使用未纳入契约的
`vlm_enabled` 字段。

CLI 预设：

- `fast`：关闭 VLM，降低跟踪分辨率和采样频率，适合冒烟。
- `accurate`：提高跟踪频率和分辨率，启用 BoT-SORT/ReID、分段审核和记分牌抽检。
- `vlm-full`：在 `accurate` 基础上对所有候选启用 VLM 审核和身份合并。

### 6. API 契约

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/health` | 存活检查。 |
| `GET` | `/ready` | 模型和服务就绪检查。 |
| `POST` | `/api/v1/analysis/run` | 创建分析任务。 |
| `GET` | `/api/v1/analysis/status/{task_id}` | 查询任务状态和结果。 |
| `POST` | `/api/v1/analysis/tasks` | 创建任务的兼容别名。 |
| `GET` | `/api/v1/analysis/tasks/{task_id}` | 查询任务的兼容别名。 |
| `GET` | `/api/v1/analysis/tasks/{task_id}/result` | 读取完成结果。 |
| `POST` | `/api/v1/analysis/tasks/{task_id}/cancel` | 协作式取消任务。 |
| `POST` | `/api/v1/analysis/tasks/{task_id}/retry` | 重试失败或已取消任务。 |

`video_path` 必填且必须位于配置允许的根目录中。常用默认值：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `generate_video` | `true` | 生成标注视频。 |
| `vlm_mode` | `low-confidence` | 仅审核低置信度候选；也支持 `off`、`always`。 |
| `enable_box_score` | `false` | 生成官方技术统计（Box Score，PTS/FGM/FGA/3PM/REB/AST/BLK/STL/TO）。 |
| `box_score_ruleset` | `conservative-amateur-v1` | 技术统计规则集（`fiba`、`nba`、`streetball`）。 |
| `box_score_min_confidence` | `0.75` | 技术统计事件最低置信度阈值。 |
| `segmented_analysis` | `true` | 启用分段处理。 |
| `segment_duration_sec` | `15` | 分段长度。 |
| `segment_overlap_sec` | `2` | 相邻分段重叠。 |
| `vlm_audit` | `true` | 启用任务级 VLM 抽检。 |
| `scoreboard_audit` | `false` | 默认不启用记分牌抽检。 |

完整请求、响应和任务状态说明见 [`docs/api.md`](docs/api.md)。任务注册表当前位于单个服务进程内；重启会丢失任务状态，多实例部署需要外部持久化和调度层。

### 7. 原片官方统计工作流

以下命令生成的包建议写入未纳入 Git 的输出目录。示例路径需要替换为本机实际文件。

```bash
# 1. 原片感知
python -m scripts.run_official_perception \
  --video /absolute/path/to/game.mp4 \
  --model /absolute/path/to/detector.pt \
  --track-players \
  --output analysis_outputs/game/perception.json

# 2. 姿态
python -m scripts.run_official_pose \
  --video /absolute/path/to/game.mp4 \
  --model /absolute/path/to/pose.pt \
  --output analysis_outputs/game/pose.json

# 3. 身份图
python -m scripts.build_official_identity_graph \
  --perception analysis_outputs/game/perception.json \
  --video /absolute/path/to/game.mp4 \
  --face-gallery analysis_outputs/game/face_gallery.json \
  --output analysis_outputs/game/identity_graph.json

# 4. 只从原片产物生成候选
python -m scripts.build_official_event_candidates \
  --perception analysis_outputs/game/perception.json \
  --pose analysis_outputs/game/pose.json \
  --identity-graph analysis_outputs/game/identity_graph.json \
  --video /absolute/path/to/game.mp4 \
  --game-id game_a \
  --require-face-gallery-identity \
  --output analysis_outputs/game/candidates.json

# 4b. 可选：只在候选窗口运行 YOLO11 姿态，避免整场重复计算
python -m scripts.run_official_pose_windows \
  --candidate-bundle analysis_outputs/game/candidates.json \
  --video /absolute/path/to/game.mp4 \
  --model model_checkpoints/yolo11n-pose.pt \
  --output analysis_outputs/game/pose_windows.json

# 4c. 可选：用冻结的传统真实投篮模型过滤误报，再重建候选
python -m scripts.build_official_event_candidates \
  --perception analysis_outputs/game/perception.json \
  --pose analysis_outputs/game/pose_windows.json \
  --shot-validity-model model_checkpoints/shot_validity.json \
  --video /absolute/path/to/game.mp4 --game-id game_a \
  --output analysis_outputs/game/candidates_gated.json

# 4d. 可选：用冻结的全事件窗口 R(2+1)D 时序头做第二级高精度过滤
python -m scripts.apply_shot_validity_temporal_model \
  --candidate-bundle analysis_outputs/game/candidates_gated.json \
  --video /absolute/path/to/game.mp4 \
  --model model_checkpoints/shot_validity_temporal.json \
  --backbone-checkpoint model_checkpoints/r2plus1d_18-kinetics400.pth \
  --output analysis_outputs/game/candidates_temporal_gated.json

# 5. 可选：从原片广播记分牌提取稳定增量并绑定唯一候选
python -m scripts.run_official_scoreboard_evidence \
  --candidate-bundle analysis_outputs/game/candidates.json \
  --video /absolute/path/to/game.mp4 \
  --team-id HOME --team-id AWAY \
  --sample-interval-sec 2 \
  --cache analysis_outputs/game/scoreboard.cache.json \
  --evidence-output analysis_outputs/game/scoreboard.json \
  --output analysis_outputs/game/candidates_with_scoreboard.json

# 5b. 可选：从同一原片音轨提取动作/名单姓名候选
# audio_roster.json 必须是预先封存的 agu.audio-roster.v1 注册资产；
# 可先用 scripts.build_audio_roster 从 benchmark_answers_included=false 的注册清单确定性生成。
# 重复传入 --candidate-action 可限制“未匹配到视觉候选”的语音补充类型。
# 每条语音提及只绑定到时间上最匹配的一个同类视觉候选，避免重复放大事件。
# 投篮命中/未中措辞仅保存为 speech_shot_outcome_candidate 证据；
# ASR 不会改写 outcome/status/primary_player_id，仍需视觉、因果和身份确认。
# Apple Silicon adapter: .venv/bin/python -m pip install -e '.[audio-mlx]'
python -m scripts.run_official_audio_evidence \
  --enable \
  --model /absolute/path/or/reviewed-model-repository \
  --candidate-bundle analysis_outputs/game/candidates_with_scoreboard.json \
  --video /absolute/path/to/game.mp4 \
  --roster analysis_outputs/game/audio_roster.json \
  --transcript-cache analysis_outputs/game/audio_transcript.json \
  --candidate-action assist --candidate-action block \
  --candidate-action foul --candidate-action steal \
  --candidate-action turnover \
  --evidence-output analysis_outputs/game/audio_evidence.json \
  --output analysis_outputs/game/candidates_with_audio.json

# Codex 离线复核只能封存为 runtime_consumable=false 的开发评估资产；
# scripts.seal_audio_action_review 会校验 bundle 哈希及逐候选完整覆盖，不能作为运行时答案。

# 6. AGU 自主统计；可选本地 VLM 两阶段审核
python -m scripts.run_official_autonomous_inference \
  --candidate-bundle analysis_outputs/game/candidates_with_audio.json \
  --video /absolute/path/to/game.mp4 \
  --two-pass-vlm \
  --output analysis_outputs/game/official_bundle.json

# 语义审核同时要求当前连续直播回合。回放、集锦、中场/演播室、广告或比赛暂停画面
# 即使包含清晰投篮和已注册人脸，也会被拒绝，不能进入正式技术统计。

# 只校准干净原片的事件语义，不执行第二次球员身份 VLM 调用
# 可选 --rim-detail-inset 使用传统篮筐检测生成同帧放大窗；结果仍需冻结后验收
python -m scripts.run_official_autonomous_inference \
  --candidate-bundle analysis_outputs/game/candidates.json \
  --video /absolute/path/to/game.mp4 \
  --semantic-only-vlm \
  --output analysis_outputs/game/semantic_bundle.json

# 7. 冻结后独立验收
python -m scripts.evaluate_official_bundle \
  --bundle analysis_outputs/game/official_bundle.json \
  --truth /absolute/path/to/sealed_truth.csv \
  --fps 30 \
  --require-agu-autonomous \
  --output analysis_outputs/game/evaluation.json
```

`BASKETBALL_OFFICIAL_STATS_ENABLED` 等官方统计配置目前用于实验能力和脚本默认值，不会自动把官方统计包接入 `/analysis/run`。在 API 正式切换前，兼容链路和官方链路必须保持明确区分。

配置 `BASKETBALL_FACE_GALLERY_PATH` 后，分段长视频 `/analysis/run` 会在
全部片段特征收集完成后执行哈希封存的人脸图库匹配。只有达到配置的人脸模型采样数、质量、相似度和 margin 门槛的直接匹配才会得到注册
`global_player_id`；同片段冲突、模型不一致和未匹配轨迹会保持匿名，不能通过身体 ReID 或连续性继承注册身份。
如果需要返回姓名，另配置与 gallery 同源 manifest hash 绑定的
`BASKETBALL_FACE_GALLERY_ROSTER_PATH`。单张合影可以通过
`--single-image-bootstrap` 生成 review-only 初始库，但必须显式设置
`BASKETBALL_FACE_GALLERY_ALLOW_SINGLE_IMAGE_BOOTSTRAP=true` 才会启用；它不
放宽视频查询的至少两个稳定人脸样本门槛，也不能替代独立多视角登记和
20 known/20 unknown 的准确率验收。

严格首轮后，如需人工查看被拒识轨迹的候选姓名，可运行离线复核报告：
`.venv/bin/python scripts/build_face_gallery_candidate_review.py`。该报告只
输出匿名轨迹的候选相似度、时间段、采样框和拒识原因，始终标记为
`review_only=true`，不会修改运行时 gallery 或自动绑定身份。
人工逐条填写决策模板后，可用
`.venv/bin/python scripts/seal_face_gallery_candidate_decisions.py` 封存
确认/拒绝/未决结果；该封存结果仍是 `target_video_review_only`，不会直接
成为正式 enrollment 或 held-out 评估数据。
当人工决策已经完整封存后，可用
`.venv/bin/python scripts/build_face_gallery_from_review_decisions.py` 生成
版本化的目标视频 review-only gallery。该命令会校验首轮 gallery、候选复核、
决策清单、roster、视频路径和模型 ID 的 hash 绑定，只提取 `confirmed` 观察，
并要求每个输出球员至少有两个可靠目标视频样本；`rejected`/`unresolved`、
未找到人脸或样本不足的条目保持不入库。产物固定为
`benchmark_disjoint=false`、`review_only=true`、`runtime_consumable=false`，
可用于离线二遍诊断证据，但不能直接开启生产身份识别，也不能作为 held-out
准确率数据。目标视频 gallery 不覆盖首轮 gallery；正式发布仍需独立多视角登记、
rights/consent ledger 和 held-out 门禁。

示例（模型文件仍必须是本机已有的 YuNet/SFace ONNX）：

```bash
.venv/bin/python scripts/build_face_gallery_from_review_decisions.py \
  --base-gallery analysis_outputs/task0274/face-gallery.json \
  --candidate-review analysis_outputs/task0274/candidate-review.json \
  --decisions analysis_outputs/task0274/candidate-decisions.sealed.json \
  --roster analysis_outputs/task0274/face-display-roster.json \
  --video "$HOME/Movies/game.mov" \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --output analysis_outputs/task0274/face-gallery-review-v2.json
```

生成 review gallery 后，可用首轮缓存特征执行离线二遍诊断，不必重新跑
视频检测：

```bash
.venv/bin/python scripts/run_face_gallery_review_second_pass.py \
  --analysis-status analysis_outputs/task0274/first-pass-status.json \
  --review-gallery analysis_outputs/task0274/face-gallery-review-v2.json \
  --roster analysis_outputs/task0274/face-display-roster.json \
  --video "$HOME/Movies/game.mov" \
  --output analysis_outputs/task0274/second-pass-review-report.json
```

该报告只输出姓名、时间段、匹配置信度和拒识原因，不包含人脸 embedding；
它是 review-only 诊断凭证，不能替代正式的独立 held-out 评估。

如果需要逐条查看目标视频画面，可生成完全离线的静态复核包：
`.venv/bin/python scripts/build_face_gallery_review_pack.py`。打开输出目录
中的 `index.html`，审核后下载决策 JSON，再交给上述 hash 封存命令；该页面
不发起外部网络请求，也不会自动写入 gallery。输出同时包含
`manifest.webmanifest` 和 `service-worker.js`，可在本地 HTTP 服务下安装为
离线 PWA。默认只监听本机；如需手机在可信局域网查看，运行：

```bash
.venv/bin/python scripts/serve_face_gallery_review_pack.py \
  --pack-dir analysis_outputs/task0274/review-pack \
  --host 0.0.0.0 --port 8766 --allow-lan
```

手机访问运行机器的局域网 IP；该服务无鉴权，只能在可信私网使用。长视频降采样跟踪时，复核包会使用
候选记录中的全局时间戳重新定位源视频帧，避免采样序号造成框位偏移。

人脸源图、crop、gallery、复核包、结果和日志的保留/删除/日志脱敏规则由
`agu.face-identity-retention-policy.v1` 统一描述。先从
`docs/specs/TASK-0274-face-identity-delivery-plan/retention-policy.template.json`
封存，再运行 `scripts.audit_face_identity_retention_policy.py`；模板默认是
`proposed`，需要业务负责人确认后才可改为 `active`。校验和封存脚本只生成审计
凭证，不会删除文件，也不等同于已取得人脸数据授权。

`facenet_pytorch` 仅是显式 opt-in 的本地实验后端，不属于 AGU 基础依赖，AGU
不会自动下载或再分发其 Python 包/权重；启用前必须单独审核包和权重许可，并用
相同的 `--face-backend`、检测器和识别器路径重建 gallery 与 query。默认仍为
YuNet + SFace，FaceNet 的质量阈值需要完成独立开发校准后才能考虑提升为默认。

RF-DETR 离线候选筛查也不会自动接入 API；显式选择
`transformers_rfdetr` backend 时，模型路径必须是本地目录。

### 8. 人脸名单、识别与去重

身份流程以审核过的人脸名单为准：先从非验收片段生成候选，再审核、建库，最后由身份图把轨迹绑定到稳定球员 ID。

```bash
# 1. 从与验收比赛隔离的视频生成候选
python -m scripts.build_face_enrollment_candidates \
  --video /absolute/path/to/enrollment.mp4 \
  --output-dir analysis_outputs/faces/crops \
  --manifest analysis_outputs/faces/candidates.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --benchmark-disjoint

# 目标比赛视频只生成匿名复核候选，不得作为 enrollment 或准确率验证集
python -m scripts.build_face_enrollment_candidates \
  --video /absolute/path/to/target.mov \
  --output-dir analysis_outputs/target_face_review/crops \
  --manifest analysis_outputs/target_face_review/candidates.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --target-video-review-only

# 可从目标清单选择少量高支持簇供人工复核；输出仍不能进入 enrollment
python -m scripts.select_face_enrollment_candidates \
  --candidates analysis_outputs/target_face_review/candidates.json \
  --cluster-id face-cluster-0001 \
  --cluster-id face-cluster-0002 \
  --output analysis_outputs/target_face_review/review_subset.json

# 封存穷举的匿名复核/合并决定；不会生成 person_id 或可运行时图库
python -m scripts.record_target_face_review \
  --candidates analysis_outputs/target_face_review/review_subset.json \
  --decisions /absolute/path/to/target_face_review_decisions.json \
  --output analysis_outputs/target_face_review/review.json

# 可选：对目标视频匿名簇生成跨簇相似度审查线索；不会自动合并或命名
python -m scripts.build_target_face_cross_cluster_review \
  --candidates analysis_outputs/target_face_review/candidates.json \
  --output analysis_outputs/target_face_review/cross_cluster_review.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --minimum-similarity 0.55 \
  --top-k-per-cluster 10

# 可选：从大清单生成哈希绑定的审核子集，避免把未查看的聚类声明为已审核
python -m scripts.select_face_enrollment_candidates \
  --candidates analysis_outputs/faces/candidates.json \
  --cluster-id face-cluster-0001 \
  --cluster-id face-cluster-0002 \
  --output analysis_outputs/faces/review_subset.json

# 2. 应用人工或 Codex 审核决定
python -m scripts.approve_face_enrollment_candidates \
  --candidates analysis_outputs/faces/review_subset.json \
  --decisions /absolute/path/to/decisions.json \
  --output analysis_outputs/faces/approved.json

# 3. 构建可复用多模板人脸库
python -m scripts.build_face_gallery \
  --manifest analysis_outputs/faces/approved.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --output analysis_outputs/game/face_gallery.json

# 4. 可选：把独立注册期的“人-队-号码”标注附加到人脸库
# 标注必须使用 agu.face-jersey-annotation.v1、哈希封存且不含本场事件/统计答案
python -m scripts.attach_face_jersey_annotations \
  --face-gallery analysis_outputs/game/face_gallery.json \
  --jersey-annotations /absolute/path/to/face_jersey_annotations.json \
  --output analysis_outputs/game/face_gallery_with_jersey.json

# 5. 必须通过名单覆盖门禁后才能读取验收原片
python -m scripts.check_face_gallery_coverage \
  --gallery analysis_outputs/game/face_gallery_with_jersey.json \
  --roster /absolute/path/to/active_roster.json \
  --minimum-coverage 0.95 \
  --output analysis_outputs/game/face_gallery_coverage.json

# 7. Final release gate: independent enrollment/held-out sources, completed
# rights/label attestation, and an accepted held-out evaluation are required.
.venv/bin/python -m scripts.audit_face_gallery_release_gate \
  --gallery analysis_outputs/game/face_gallery_with_jersey.json \
  --roster /absolute/path/to/face-display-roster.json \
  --readiness-report analysis_outputs/game/face_identity_data_readiness.json \
  --evaluation-report analysis_outputs/game/face_gallery_evaluation.json \
  --output analysis_outputs/game/face_gallery_release_gate.json
```

The release-gate command exits non-zero and keeps
`runtime_promotion_allowed=false` until every check passes. Its receipt is an
audit artifact; it does not mutate a gallery or enable the API. In particular,
the current single-image bootstrap and any target-video-derived review asset
must remain review-only.

拿到与验收比赛隔离的已标注查询集后，使用哈希绑定的离线评估器量化人脸识别门禁：

先将独立查询 crop 清单（`agu.face-gallery-query-manifest.v1`）构建为
与图库和源清单绑定的 query artifact：

```bash
python -m scripts.build_face_gallery_queries \
  --manifest analysis_outputs/game/heldout_face_query_manifest.json \
  --gallery analysis_outputs/game/face_gallery.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --output analysis_outputs/game/heldout_face_queries.json
```

manifest 中每个 query 至少提供两个 crop、每个 crop 的 SHA-256、已知球员 ID
或 `null`（未知人员），并声明 `evaluation_split=development` 或 `heldout`；构建器会复用本地
YuNet/SFace adapter，在文件内容、图库 hash、模型不一致，或查询 crop SHA 已出现在图库入库样本
中时拒绝生成 artifact；当 gallery 与 query 的 source manifest hash 都有效且相同，也会拒绝。
查询标签必须来自独立审核来源；标记为
`identity_verified=false` 的 Wikimedia 候选不能直接作为 held-out 真值。默认按 `heldout`
处理，校准命令只接受显式 `development` artifact。对于整图中脸部较小的参考图，manifest sample
可附带 `[x1, y1, x2, y2]` bbox；构建器会在 embedding 前裁剪并保留原图 SHA-256。
图库加载器还会校验入库样本 SHA-256 格式，并拒绝不同球员之间重复的样本 hash，防止旧图库
复用同一张脸图却伪装成独立身份证据。

如果需要调整相似度和 margin，只能在独立 development split 上校准：

```bash
python -m scripts.calibrate_face_gallery \
  --gallery analysis_outputs/game/face_gallery.json \
  --queries analysis_outputs/game/development_face_queries.json \
  --output analysis_outputs/game/face_gallery_calibration.json
```

校准结果带有 `calibration_only=true` 和 `runtime_promotion_allowed=false`，不会自动修改
AGU 运行时配置；最终 held-out split 必须使用固定参数重新评估。

```bash
python -m scripts.evaluate_face_gallery \
  --gallery analysis_outputs/game/face_gallery.json \
  --queries analysis_outputs/game/heldout_face_queries.json \
  --readiness-report analysis_outputs/game/face_identity_data_readiness.json \
  --minimum-known-recall 0.80 \
  --maximum-false-accept-rate 0.05 \
  --minimum-known-queries 20 \
  --minimum-unknown-queries 20 \
  --minimum-known-queries-per-person 2 \
  --output analysis_outputs/game/face_gallery_evaluation.json
```

查询集必须使用 `agu.face-gallery-query.v1`、声明
`benchmark_disjoint=true`，同时包含已知球员和未知人员样本，并绑定图库 hash、查询清单 hash
和自身 artifact hash。默认至少需要 20 个已知查询和 20 个未知查询；评估器只有在已知召回率和未知误接受率都达标、且不存在模型不一致时返回退出码 `0`；退出码 `2`
表示门禁未通过；同时要求图库中的每位球员默认至少有 2 个 known 查询，避免少数球员样本掩盖名单覆盖缺口。当前本地视频/现有图库不是 held-out 基准，不能用来产生准确率结论。

正式 `heldout` 评估还必须提供上面的 readiness report。评估器会验证报告自身的 SHA-256、`data_readiness_only`/禁止 runtime 晋级标记、enrollment 源哈希与图库一致、held-out 源哈希与 query artifact 一致，以及查询数量和逐球员覆盖门禁；缺少报告或任一绑定不一致会在推理评估前失败。`development` 校准不要求该报告。

在正式构建图库或运行 held-out 推理前，可用 readiness audit 检查权利声明、独立源清单、样本 SHA-256 不重叠、盲态标签和每位球员查询覆盖。它要求一个外部维护并哈希封存的
`agu.face-identity-rights-ledger.v1`：`enrollment` 与 `heldout` 两条记录都必须声明
`rights_cleared=true`、`rights_basis`、`identity_labels_verified=true` 和
`label_provenance=independent_reviewer`；`heldout` 还必须声明
`labels_sealed_before_inference=true`。该 ledger 是审计输入，不是 AGU 对版权或身份事实的独立法律认证；审计只返回
`data_readiness_only`，永不允许运行时晋级。

```bash
./.venv/bin/python -m scripts.audit_face_identity_data_readiness \
  --enrollment-manifest /absolute/path/to/rights_cleared_enrollment.json \
  --heldout-query-manifest /absolute/path/to/heldout_face_query_manifest.json \
  --rights-ledger /absolute/path/to/face_identity_rights_ledger.json \
  --enrollment-source-manifest-sha256 <64-hex-enrollment-source-sha> \
  --output analysis_outputs/game/face_identity_data_readiness.json
```

审计退出码 `0` 只表示数据具备进入正式评估门禁的结构条件；退出码 `2` 表示缺失授权、独立性、盲态或覆盖条件。目标比赛视频的匿名候选清单不符合 enrollment schema，会被明确拒绝。

验收比赛本身不得用于补录该比赛缺失的球员人脸；否则会破坏独立验收。球衣号码只能作为人脸名单内的注册属性：运行时仍由 AGU OCR/VLM 从原片读取，并要求同队、分区一致和置信度门禁后才能传播该人脸身份。无法严格匹配时应保留 `unknown`，不能用球衣颜色、轨迹顺序或 Codex 猜测代替身份真值。

### 9. Codex 辅助标注防泄漏

Codex 可以替代人工完成框选、动作和人脸候选标注，但只能产出训练资产。所有训练资产在使用前必须封存为带来源和哈希的清单，并声明隔离的验收包：

```bash
python -m scripts.seal_training_annotation_manifest \
  --producer codex \
  --source-video /absolute/path/to/training_game.mp4 \
  --annotation /absolute/path/to/annotations.json \
  --task-type action_owner \
  --benchmark-bundle /absolute/path/to/sealed_benchmark.json \
  --output analysis_outputs/training/manifest.json
```

训练示例：

所有本地训练都应通过资源守卫启动。默认每 5 秒记录整机 CPU、内存、可用内存和
训练进程树 RSS；CPU 高于 95%、内存高于 90% 或可用内存低于 2 GiB 连续 3 次时，
守卫只终止自己启动的训练进程组并返回退出码 75。日志为可追溯 JSONL：

```bash
python scripts/run_guarded_training.py \
  --log analysis_outputs/training/resource-monitor.jsonl \
  -- python -m scripts.train_action_owner_model \
    --manifest analysis_outputs/training/manifest.json \
    --annotations /absolute/path/to/action_owner_annotations.json \
    --model-type extra_trees \
    --output model_checkpoints/action_owner.json
```

阈值可按机器能力下调，但不得以直接运行训练脚本的方式绕过监控。一次瞬时峰值会自动
复位，不会触发误杀；关键采样失败则 fail-closed，中止训练而不是无保护继续。

其他训练入口参数如下（实际执行时同样放在守卫的 `--` 之后）：

```bash
python -m scripts.train_action_owner_model \
  --manifest analysis_outputs/training/manifest.json \
  --annotations /absolute/path/to/action_owner_annotations.json \
  --model-type extra_trees \
  --output model_checkpoints/action_owner.json

# 真实投篮标签模板先导出 event_present=null，由 Codex/人工只看训练原片填写
python -m scripts.export_shot_validity_annotations \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
  --output analysis_outputs/training/game_a_shot_labels.json

# manifest 的 task-type 必须为 shot_validity；至少两场训练比赛并逐比赛留一校准
python -m scripts.train_shot_validity_model \
  --manifest analysis_outputs/training/shot_manifest.json \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
                     analysis_outputs/training/game_b_candidates.json \
  --annotations analysis_outputs/training/game_a_shot_labels.json \
                analysis_outputs/training/game_b_shot_labels.json \
  --minimum-precision 0.95 \
  --output model_checkpoints/shot_validity.json

# 全事件窗口时序方案：先从训练原片提取冻结骨干特征，再训练轻量传统分类头
python -m scripts.extract_shot_validity_temporal_embeddings \
  --manifest analysis_outputs/training/shot_manifest.json \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
  --candidate-bundle analysis_outputs/training/game_b_candidates.json \
  --annotation analysis_outputs/training/game_a_shot_labels.json \
  --annotation analysis_outputs/training/game_b_shot_labels.json \
  --video /absolute/path/to/training_game_a.mp4 \
  --video /absolute/path/to/training_game_b.mp4 \
  --backbone-checkpoint model_checkpoints/r2plus1d_18-kinetics400.pth \
  --output analysis_outputs/training/shot_temporal_embeddings.json

python -m scripts.train_shot_validity_temporal_model \
  --embeddings analysis_outputs/training/shot_temporal_embeddings.json \
  --minimum-precision 0.95 \
  --minimum-per-video-recall 0.85 \
  --output model_checkpoints/shot_validity_temporal.json

# 冻结特征不足时，可端到端微调末层；每个 bundle/annotation/video 参数需成对重复
python -m scripts.train_shot_validity_r2plus1d \
  --manifest analysis_outputs/training/shot_manifest.json \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
  --candidate-bundle analysis_outputs/training/game_b_candidates.json \
  --annotation analysis_outputs/training/game_a_shot_labels.json \
  --annotation analysis_outputs/training/game_b_shot_labels.json \
  --video /absolute/path/to/training_game_a.mp4 \
  --video /absolute/path/to/training_game_b.mp4 \
  --backbone-checkpoint /absolute/path/to/r2plus1d_checkpoint.pt \
  --checkpoint-output model_checkpoints/shot_validity_r2plus1d.pt \
  --metadata-output analysis_outputs/training/shot_validity_r2plus1d.json
```

禁止把高光、投丢、失误剪辑、CSV 技术统计、Codex 判断或验收真值作为运行时特征、提示词答案或回填规则。

### 10. 配置

配置统一由 `app/config.py` 的 `Settings` 读取，环境变量前缀为 `BASKETBALL_`。新增或修改变量时必须同步 `.env.example` 和相关文档。

主要配置组：

- v3 动作模型、类别映射、序列长度、步长和批量大小；
- 检测器、跟踪器、ReID、姿态和球员身份模型；
- YuNet/SFace 或可选 FaceNet/VGGFace2 模型路径、人脸库和身份阈值；
- Ollama 地址、VLM 模型、超时、审核和缓存；
- 可选原片 ASR 开关、模型和语言；
- 官方感知、候选、所有权模型、融合和质量阈值；
- 输入允许根目录、上传目录、JSON/视频输出目录；
- 服务主机、端口、日志级别和并发数。

完整变量、默认值和注释以 [`.env.example`](.env.example) 为准。不要提交 `.env`、密钥、个人绝对路径、比赛数据、模型权重或生成结果。

无 Apple 路线的离线合成资源探针使用
`BASKETBALL_EVAL_PROBE_PODMAN_EXECUTABLE`（可信 Podman/本机 profile 封装的绝对路径）、
`BASKETBALL_EVAL_PROBE_IMAGE_ID`（已加载、经管理员核验的 `sha256:<64位小写hex>`
BusyBox/Alpine 兼容镜像 ID），以及可选的 `BASKETBALL_EVAL_PROBE_REPORT_PATH`
（父目录须存在，报告仅创建新文件，不覆盖）。三项默认空；前两项缺失拒绝执行。
设置后运行 `.venv/bin/python -m scripts.probe_noapple_runner`；不自动拉取镜像。
报告只反映容器资源限制，不能证明 VM 挂载/标签隔离、人员独立或正式验收通过，
也不会接入 `/analysis/run`。详见 [T2 资源探针](docs/specs/TASK-0276-noapple-evidence-plan/t2-resource-probe.md)。

VM／只读输入合成探针另需 `BASKETBALL_EVAL_PROBE_MACHINE_NAME`（运行中的 Podman
Machine 名称）及 `BASKETBALL_EVAL_PROBE_SCRATCH_ROOT`（已存在、不含 symlink 的绝对
暂存目录）；两项默认空。沿用上述 executable/image/report 配置，运行
`.venv/bin/python -m scripts.probe_noapple_isolation`。它仅创建随机合成文件，不传入
实际媒体/真值；创建应答不确定或清理失败时保留核对信息，不自动处理未知对象。
报告不是完整隔离证明或运行授权，详见 [T2 隔离探针](docs/specs/TASK-0276-noapple-evidence-plan/t2-isolation-probe.md)。

网络合成探针使用 `.venv/bin/python -m scripts.probe_noapple_network`；须显式配置
`BASKETBALL_EVAL_NETWORK_PROBE_ENABLED=true`、`BASKETBALL_EVAL_NETWORK_CURL_IMAGE_ID`
和 `BASKETBALL_EVAL_NETWORK_SOCAT_IMAGE_ID`（已加载、核验的不可变 image ID，默认空），
并设置上述可信 executable、machine 和必填的新 report 绝对路径。默认关闭，不拉镜像。
固定验证 IPv4/IPv6 loopback TCP、VM 私有 IPv4 TCP/UDP 的正控→负控→正控；
VM 地址从运行中虚拟机读取，临时端口随机选择，不接收任意 URL/命令。
只有可信合成正控/监听器共享 VM 或合成服务端网络；负控始终保持原始 network=none、
零挂载与安全选项，均不覆盖 SELinux 标签。报告保留逐对象 inspection、退出、响应、
清理前日志及清理状态，失败亦保留；创建回执不确定必须人工核对。
运行环境、配置父目录、VM 管理员与镜像仍需可信；该工具不是恶意管理员防护或断电恢复台账。
不覆盖 pathname/abstract Unix、DNS 或所有出口，也不替代独立数据/准确率/正式验收；
`production_capability` 与 `p2n_ready` 永远为 false。
详见 [网络诊断契约](docs/specs/TASK-0276-noapple-evidence-plan/t2-network-probe-contract.md)。

### 11. 模型训练与 v3 契约

通用动作模型可使用：

```bash
python train_mac.py
```

兼容训练入口仍保留 `train.py`、`dataset.py` 和 `scripts/` 下的数据工具。除非训练、推理和回归测试同时更新，否则必须保持 v3 预处理契约：帧序列、空间变换、归一化、类别映射与 checkpoint 加载方式一致。

训练数据、预训练权重和第三方数据集的许可证必须单独核验；代码开源不代表所有模型权重或数据自动获得相同许可。

### 12. 目录结构

```text
app/
  main.py                  FastAPI 入口与生命周期
  config.py                BASKETBALL_ 配置
  cli.py                   analyze/status/cancel/retry/report/evaluate/plugins
  analysis/                跟踪、身份、推理、融合、VLM、任务编排
  models/                  R(2+1)D 与 v3 预处理
  video/                   标注视频输出
scripts/                   官方统计、标注、训练和评估工具
tests/                     pytest 回归测试
docs/
  api.md                   API 契约
  harness/                 工作流、验收门禁和任务记录
examples/                  轻量示例资源
dataset/                   本地数据（不提交大文件）
model_checkpoints/         本地权重（不提交）
analysis_outputs/          结构化分析产物（不提交）
output_videos/             生成视频（不提交）
```

### 13. 测试与验收

```bash
# 全量回归
pytest

# 按变更范围选择
pytest tests/test_inference.py
pytest tests/test_official_event_candidates.py tests/test_official_autonomous_inference.py

# 仓库门禁
bash scripts/codex_harness.sh verify --scope working-tree
```

服务代码或 API 文档变更还应执行 [`docs/harness/LOCAL-SERVICE-CURL-HOOK.md`](docs/harness/LOCAL-SERVICE-CURL-HOOK.md)：启动服务、检查 `/health` 和 `/ready`、提交轻量任务并查询状态。

官方技术统计的最终验收要求：

- 训练/调参与验收比赛严格隔离；
- 模型、阈值、名单和配置在验收前冻结；
- 至少两场完整、逐球员、六项统计的独立真值；
- 事件定位、身份归属和逐球员统计均有独立指标；
- 最终正确率不低于 95%，且结果来自 AGU 自主推理。

### 14. 文档、贡献与安全

- API：[`docs/api.md`](docs/api.md)
- 本地验收：[`docs/harness/LOCAL-SERVICE-CURL-HOOK.md`](docs/harness/LOCAL-SERVICE-CURL-HOOK.md)
- 开发工作流：[`docs/harness/WORKFLOW.md`](docs/harness/WORKFLOW.md)
- 当前任务状态：[`docs/harness/TASK-BOARD.md`](docs/harness/TASK-BOARD.md)
- 发布记录：[`CHANGELOG.md`](CHANGELOG.md)
- 安全策略：[`SECURITY.md`](SECURITY.md)

提交前请使用小而清晰的变更、补充对应测试并说明模型、checkpoint、预处理和 API 影响。发现安全问题时请按 `SECURITY.md` 私下报告，不要在公开 issue 中提交密钥、私人视频或身份数据。

---

<a id="english"></a>

## English

### 1. Project purpose

AGU aims to identify players, actions, and box-score events autonomously from raw game footage and produce auditable structured results. For the autonomous benchmark, runtime answers must come from AGU's own conventional models and local VLMs. Codex or human-authored statistics must never be injected into inference.

The core CLI supports Python 3.10 and later. TOML profiles use the tomli backport on Python 3.10 and the standard library on newer versions.

For assisted review with Astra 6.3 in Codex, install the Python 3.12 `codex` extra. Build a [local Codex plugin](docs/codex-workflow.md) or run `agu-workflow local` with `BASKETBALL_MEDIA_ROOT` and `BASKETBALL_WORKFLOW_ROOT`. The session model interprets the available images, clips and audio. AGU tracks source frames, identity revisions and the supporting evidence. The optional `ocr` extra enables scoreboard suggestions.

- Start with `review_summary` and inspect one question with `next_review` or `score_gap_review`. Use `save_checkpoint` for unscored drafts. After interruption, check `review_receipt` and `resume_review` before retrying.
- Use `export_review` for a private HTML, CSV and JSON bundle. To compare an existing ledger without modifying it, run `.venv/bin/python -B scripts/verify_workflow_copy.py GAME NEW_OUTPUT` in the configured environment. Sampled frames cannot certify full coverage. Assisted reviews stay separate from independent model evaluation.

The opt-in `agu-workflow handoff` server requires BASKETBALL_HANDOFF_URL, BASKETBALL_HANDOFF_ENVIRONMENT and BASKETBALL_HANDOFF_TOKEN. The [separate operator package](integrations/cloudbase/README.md) requires deployment and explicit permission for publication and rollback. FastAPI does not publish results.

The autonomous benchmark limits Codex to two isolated roles.

- Before training: assist with boxes, action labels, and face-candidate review, producing traceable annotations kept disjoint from benchmark games.
- After model freeze: audit independent raw-footage results, attribute errors, and produce acceptance reports without supplying answers to inference.

AGU provides only the analysis engine and stable responses. Unified authentication, rate limiting, cross-service aggregation, and the BFF/API gateway belong to the external `visual_coach` project.

### 2. Current capabilities and truth boundary

| Item | Status | Notes |
| --- | --- | --- |
| Asynchronous FastAPI analysis | Available | Create, query, cancel, retry, and read results; task state is process-local memory. |
| v3 action-classification path | Available for compatibility | R(2+1)D emits proxy actions; `action_proxy` is not an official box score. |
| Tracking, pose, identity, and VLM review | Available/configurable | Backends and local model paths are configurable; weights are not distributed. |
| Raw-only official-statistics pipeline | Implemented, experimental | Perception, pose, identity graph, candidates, autonomous inference, and evaluation are separate scripts; not in the default API response. |
| Face-list recognition and deduplication | Implemented, cross-game validation in progress | Supports YuNet + SFace multi-prototype galleries, reviewed manifests, identity graphs, and strict roster constraints; LAL–BOS is frozen at 19/19, while ATL–CHI has 21/23 entries and 19/23 pass the strict quality gate. |
| Codex annotation firewall | Implemented | Training manifests record sources, task types, benchmark bundles, and benchmark-disjoint checks. |
| Temporal real-shot gate | Implemented, not promoted | End-to-end game-held-out fine-tuning ran on 118 windows from four games; neither Kinetics nor SpaceJam initialization met per-game P≥0.95/R≥0.85, so the weights remain non-runtime. |
| Independent full-game statistics | Not achieved | The project cannot yet claim reliable unattended official statistics for a complete game. |
| Final accuracy ≥ 95% | Not demonstrated | Team made-value component F1 is `0.8600`/`0.9703` on two games, but this is not a player six-stat result; only one LAL scoring event and no ATL scoring event contains a unique named candidate after identity mapping. |

Final accuracy means evaluation on independent games after freeze. It is not training accuracy, isolated action-classification accuracy, or a result corrected by humans or Codex. Lower internal gates are integration aids only and do not replace the 95% product acceptance gate.

### 3. Two analysis paths

#### 3.1 Stable compatibility path

```text
video
  -> player detection and tracking
  -> v3 R(2+1)D action classification
  -> optional identity merge / pose / scoreboard review / VLM audit
  -> AnalysisResponse + JSON + optional annotated video
```

This path preserves the existing API and integrations. Its `action_proxy` output is not equivalent to official makes, rebounds, assists, steals, or blocks.

#### 3.2 Raw-only official-statistics path

```text
independent raw game
  -> perception bundle (players, ball, rim, tracks)
  -> pose bundle
  -> reviewed face roster + identity graph
  -> raw-only event candidates
  -> optional stable broadcast-score deltas / raw-commentary ASR candidates
  -> AGU two-stage autonomous inference (conventional models + optional local VLM)
  -> official-statistics bundle
  -> post-freeze comparison with independent truth
```

The current statistics schema covers:

- two-point and three-point makes/attempts;
- offensive and defensive rebounds;
- assists, steals, and blocks.

Highlight, miss, and turnover clips plus existing CSV statistics may be used only for training reference, error analysis, or post-freeze evaluation. The official inference entry point consumes raw-footage candidates and does not read those answer assets.

### 4. Open-source capabilities and AGU boundaries

AGU prefers adapters, configuration, and feature flags around open-source components:

- video IO: OpenCV and FFmpeg;
- detection and tracking: Ultralytics YOLO, optional offline Transformers
  RF-DETR, ByteTrack, and BoT-SORT;
- pose: configurable local pose models;
- face recognition: OpenCV YuNet + SFace, with an explicit opt-in local FaceNet/VGGFace2 research adapter;
- action recognition: PyTorch R(2+1)D;
- VLM: local Ollama-compatible models;
- raw audio: optional MLX Whisper adapter (candidate evidence only);
- API: FastAPI and Pydantic.

Deployers must review Ultralytics AGPL/commercial licensing for their use. The repository does not bind the workflow to hosted services, secrets, fixed model paths, or one GPU environment; CPU, MPS, CUDA, and offline paths are configuration choices. RTMDet and RTMPose are candidate alternatives, not currently bundled adapters.

The experimental RF-DETR adapter is disabled by default. Enable it only with
`BASKETBALL_OFFICIAL_DETECTOR_BACKEND=transformers_rfdetr` and a previously
downloaded local Transformers directory in
`BASKETBALL_OFFICIAL_DETECTOR_MODEL_PATH`; loading is forced offline. It is
currently a candidate proposer only and has not passed the 0.85 precision gate.

[MLX Examples/`mlx-whisper`](https://github.com/ml-explore/mlx-examples) code uses the MIT license. AGU neither selects default ASR weights nor redistributes them; enabling the adapter requires an explicit local path or model repository plus a license review for those weights. This Apple-Silicon backend remains optional and outside base dependencies. Other platforms can provide a replaceable ASR adapter with the same artifact/schema contract.

### 5. Quick start

AGU local development and services use the Python 3.12 `.venv` exclusively. Model weights, datasets, and game footage are not included.

```bash
git clone <repository-url>
cd agu
python3.12 -m venv .venv
source .venv/bin/activate
uv sync --locked --all-extras
cp .env.example .env
```

Start the service:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Check service health:

```bash
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/ready
```

Submit a compatibility analysis task:

```bash
curl -X POST http://127.0.0.1:8765/api/v1/analysis/run \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "/absolute/path/to/game.mp4",
    "generate_video": false,
    "vlm_mode": "off"
  }'
```

Query its status:

```bash
curl http://127.0.0.1:8765/api/v1/analysis/status/<task_id>
```

Use the CLI:

```bash
python -m app.cli analyze /absolute/path/to/game.mp4 --preset fast --no-wait
python -m app.cli status <task_id>
python -m app.cli report \
  --analysis-json analysis_outputs/<task_id>.json \
  --video /absolute/path/to/game.mp4 \
  --output-dir analysis_outputs/<task_id>-report \
  --max-players 18 \
  --include-event-candidate-players
```

The generated per-player Markdown, `index.md`, and `roster-summary.json` retain
`shot_attempts`, `point_candidate_count`, `statistics.status`,
`estimated_fields`, and `candidate_fields`. These fields make the
action-proxy boundary auditable; they do not promote a shooting action into a
made shot, points, or an official box score.
`statistics.event_candidate_counts` separately records per-player block,
rebound, and steal candidates; it is actor-attribution evidence only, may
overlap across local tracks, and does not change official statistic fields.
`statistics.event_candidate_details` additionally retains each candidate's
frame range, segment, event confidence, rank-1 owner score, and evidence for
Markdown or roster-JSON audit. It remains candidate evidence and is not an
official statistic.
The default CLI `status` summary maps top-level `long_video.event_candidates[]`
to each rank-1 owner using the same bounded detail view: at most 12 candidates
per player and 6 evidence items per candidate.
With `--max-players`, `--include-event-candidate-players` keeps event-candidate
owners in the bounded roster when capacity allows and records omitted owners in
`summary.json`.

Unknown request fields and unsupported VLM enum values are rejected with `422`
before a task is created. Use `vlm_mode` (`off`, `low-confidence`, or `always`)
to control VLM behavior; `vlm_enabled` is not part of the API contract.

CLI presets:

- `fast`: disables VLM and lowers tracking resolution and sampling for smoke tests.
- `accurate`: increases tracking frequency and resolution and enables BoT-SORT/ReID, segmented audit, and scoreboard sampling.
- `vlm-full`: adds all-candidate VLM review and identity merging to `accurate`.

### 6. API contract

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness check. |
| `GET` | `/ready` | Model and service readiness. |
| `POST` | `/api/v1/analysis/run` | Create an analysis task. |
| `GET` | `/api/v1/analysis/status/{task_id}` | Read task status and result. |
| `POST` | `/api/v1/analysis/tasks` | Compatibility alias for task creation. |
| `GET` | `/api/v1/analysis/tasks/{task_id}` | Compatibility alias for task status. |
| `GET` | `/api/v1/analysis/tasks/{task_id}/result` | Read a completed result. |
| `POST` | `/api/v1/analysis/tasks/{task_id}/cancel` | Cooperatively cancel a task. |
| `POST` | `/api/v1/analysis/tasks/{task_id}/retry` | Retry a failed or cancelled task. |

`video_path` is required and must be under a configured allowed root. Common defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `generate_video` | `true` | Generate an annotated video. |
| `vlm_mode` | `low-confidence` | Review low-confidence candidates; `off` and `always` are also supported. |
| `enable_box_score` | `false` | Generate official technical statistics (Box Score with PTS/FGM/FGA/3PM/REB/AST/BLK/STL/TO). |
| `box_score_ruleset` | `conservative-amateur-v1` | Technical statistics ruleset (`fiba`, `nba`, `streetball`). |
| `box_score_min_confidence` | `0.75` | Minimum confidence threshold for box score events. |
| `segmented_analysis` | `true` | Enable segmented processing. |
| `segment_duration_sec` | `15` | Segment duration. |
| `segment_overlap_sec` | `2` | Adjacent-segment overlap. |
| `vlm_audit` | `true` | Enable task-level VLM sampling. |
| `scoreboard_audit` | `false` | Scoreboard sampling is disabled by default. |

See [`docs/api.md`](docs/api.md) for full requests, responses, and task states. The task registry is currently local to one service process; restarts lose task state, and multi-instance deployments require an external persistence and scheduling layer.

### 7. Raw-only official-statistics workflow

Write generated bundles to an ignored output directory. Replace all example paths with local files.

```bash
# 1. Raw-footage perception
python -m scripts.run_official_perception \
  --video /absolute/path/to/game.mp4 \
  --model /absolute/path/to/detector.pt \
  --track-players \
  --output analysis_outputs/game/perception.json

# 2. Pose
python -m scripts.run_official_pose \
  --video /absolute/path/to/game.mp4 \
  --model /absolute/path/to/pose.pt \
  --output analysis_outputs/game/pose.json

# 3. Identity graph
python -m scripts.build_official_identity_graph \
  --perception analysis_outputs/game/perception.json \
  --video /absolute/path/to/game.mp4 \
  --face-gallery analysis_outputs/game/face_gallery.json \
  --output analysis_outputs/game/identity_graph.json

# 4. Candidates derived only from raw-footage artifacts
python -m scripts.build_official_event_candidates \
  --perception analysis_outputs/game/perception.json \
  --pose analysis_outputs/game/pose.json \
  --identity-graph analysis_outputs/game/identity_graph.json \
  --video /absolute/path/to/game.mp4 \
  --game-id game_a \
  --require-face-gallery-identity \
  --output analysis_outputs/game/candidates.json

# 4b. Optional: run YOLO11 pose only inside candidate windows
python -m scripts.run_official_pose_windows \
  --candidate-bundle analysis_outputs/game/candidates.json \
  --video /absolute/path/to/game.mp4 \
  --model model_checkpoints/yolo11n-pose.pt \
  --output analysis_outputs/game/pose_windows.json

# 4c. Optional: rebuild candidates through a frozen traditional real-shot gate
python -m scripts.build_official_event_candidates \
  --perception analysis_outputs/game/perception.json \
  --pose analysis_outputs/game/pose_windows.json \
  --shot-validity-model model_checkpoints/shot_validity.json \
  --video /absolute/path/to/game.mp4 --game-id game_a \
  --output analysis_outputs/game/candidates_gated.json

# 4d. Optional: apply the frozen full-window R(2+1)D temporal head
python -m scripts.apply_shot_validity_temporal_model \
  --candidate-bundle analysis_outputs/game/candidates_gated.json \
  --video /absolute/path/to/game.mp4 \
  --model model_checkpoints/shot_validity_temporal.json \
  --backbone-checkpoint model_checkpoints/r2plus1d_18-kinetics400.pth \
  --output analysis_outputs/game/candidates_temporal_gated.json

# 5. Optional: extract stable raw-broadcast score deltas and bind unique candidates
python -m scripts.run_official_scoreboard_evidence \
  --candidate-bundle analysis_outputs/game/candidates.json \
  --video /absolute/path/to/game.mp4 \
  --team-id HOME --team-id AWAY \
  --sample-interval-sec 2 \
  --cache analysis_outputs/game/scoreboard.cache.json \
  --evidence-output analysis_outputs/game/scoreboard.json \
  --output analysis_outputs/game/candidates_with_scoreboard.json

# 5b. Optional: extract action/name candidates from the same raw audio track
# audio_roster.json must be a pre-sealed agu.audio-roster.v1 registration asset.
# It can be deterministically built with scripts.build_audio_roster from a
# registration manifest whose benchmark_answers_included field is false.
# Repeat --candidate-action to limit speech-only additions that have no matching
# visual candidate. Each speech mention attaches only to the best temporal
# overlap of the same action, preventing one mention from amplifying duplicates.
# Shot-result wording is stored only as speech_shot_outcome_candidate evidence;
# ASR never changes outcome, status, or primary_player_id.
# Apple Silicon adapter: .venv/bin/python -m pip install -e '.[audio-mlx]'
python -m scripts.run_official_audio_evidence \
  --enable \
  --model /absolute/path/or/reviewed-model-repository \
  --candidate-bundle analysis_outputs/game/candidates_with_scoreboard.json \
  --video /absolute/path/to/game.mp4 \
  --roster analysis_outputs/game/audio_roster.json \
  --transcript-cache analysis_outputs/game/audio_transcript.json \
  --candidate-action assist --candidate-action block \
  --candidate-action foul --candidate-action steal \
  --candidate-action turnover \
  --evidence-output analysis_outputs/game/audio_evidence.json \
  --output analysis_outputs/game/candidates_with_audio.json

# Offline Codex review may only be sealed as a runtime_consumable=false
# development-evaluation artifact. scripts.seal_audio_action_review verifies
# the bundle hash and exact candidate coverage; it is never a runtime answer.

# 6. AGU autonomous statistics with optional two-pass local VLM review
python -m scripts.run_official_autonomous_inference \
  --candidate-bundle analysis_outputs/game/candidates_with_audio.json \
  --video /absolute/path/to/game.mp4 \
  --two-pass-vlm \
  --output analysis_outputs/game/official_bundle.json

# Semantic review also requires the current continuous live possession. Replays,
# highlight packages, halftime/studio footage, commercials, and game breaks are
# rejected even when a shot and an enrolled face are clearly visible.

# Calibrate clean-frame event semantics without a second actor-identity VLM call
# Optional --rim-detail-inset adds a same-frame crop from traditional rim detections; post-freeze acceptance remains required
python -m scripts.run_official_autonomous_inference \
  --candidate-bundle analysis_outputs/game/candidates.json \
  --video /absolute/path/to/game.mp4 \
  --semantic-only-vlm \
  --output analysis_outputs/game/semantic_bundle.json

# 7. Independent post-freeze acceptance
python -m scripts.evaluate_official_bundle \
  --bundle analysis_outputs/game/official_bundle.json \
  --truth /absolute/path/to/sealed_truth.csv \
  --fps 30 \
  --require-agu-autonomous \
  --output analysis_outputs/game/evaluation.json
```

Official-statistics settings such as `BASKETBALL_OFFICIAL_STATS_ENABLED` currently support experimental capabilities and script defaults. They do not automatically attach the official bundle to `/analysis/run`; keep compatibility and official outputs distinct until the API is deliberately integrated.

When `BASKETBALL_FACE_GALLERY_PATH` is configured, segmented `/analysis/run`
applies the hash-sealed face gallery after collecting all segment features. Only
direct matches from the configured face model that pass sample-count, quality, similarity, and margin
gates receive a registered `global_player_id`; collisions, model mismatches,
and unmatched tracks remain anonymous and cannot inherit a registered identity
through body ReID or continuity.
A multi-sample asset carrying `review_only=true` is rejected for runtime
identity; the single-image bootstrap remains available only as an explicit
diagnostic opt-in and cannot be made production-consumable by configuration
alone.

`facenet_pytorch` is an explicit local research opt-in, not an AGU base
dependency. AGU does not download or redistribute its package or weights;
review their licenses before use, and rebuild enrollment/query artifacts with
the same `--face-backend`, detector, and recognizer paths. YuNet + SFace remains
the default until the FaceNet quality scale has an independent development
calibration.

The offline RF-DETR candidate screen is likewise not attached to the API.
Selecting the `transformers_rfdetr` backend requires an explicit local model
directory.

### 8. Face roster, recognition, and deduplication

Identity is based on an approved face roster: generate candidates from non-benchmark footage, review them, build a gallery, and let the identity graph bind tracks to stable player IDs.

```bash
# 1. Generate candidates from benchmark-disjoint footage
python -m scripts.build_face_enrollment_candidates \
  --video /absolute/path/to/enrollment.mp4 \
  --output-dir analysis_outputs/faces/crops \
  --manifest analysis_outputs/faces/candidates.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --benchmark-disjoint

# A target game can only produce anonymous review candidates; it is not enrollment or an accuracy split.
python -m scripts.build_face_enrollment_candidates \
  --video /absolute/path/to/target.mov \
  --output-dir analysis_outputs/target_face_review/crops \
  --manifest analysis_outputs/target_face_review/candidates.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --target-video-review-only

# A target manifest may be reduced to an explicit human-review subset; it still cannot enter enrollment.
python -m scripts.select_face_enrollment_candidates \
  --candidates analysis_outputs/target_face_review/candidates.json \
  --cluster-id face-cluster-0001 \
  --cluster-id face-cluster-0002 \
  --output analysis_outputs/target_face_review/review_subset.json

# Seal exhaustive anonymous review/merge decisions; this never creates person_id or a runtime gallery.
python -m scripts.record_target_face_review \
  --candidates analysis_outputs/target_face_review/review_subset.json \
  --decisions /absolute/path/to/target_face_review_decisions.json \
  --output analysis_outputs/target_face_review/review.json

# Optional: create a hash-bound review subset without claiming unseen clusters were reviewed
python -m scripts.select_face_enrollment_candidates \
  --candidates analysis_outputs/faces/candidates.json \
  --cluster-id face-cluster-0001 \
  --cluster-id face-cluster-0002 \
  --output analysis_outputs/faces/review_subset.json

# 2. Apply human or Codex review decisions
python -m scripts.approve_face_enrollment_candidates \
  --candidates analysis_outputs/faces/review_subset.json \
  --decisions /absolute/path/to/decisions.json \
  --output analysis_outputs/faces/approved.json

# 3. Convert a user-annotated group photo into a hash-bound face list and local name roster
.venv/bin/python -m scripts.build_annotated_face_list_from_image \
  --annotations /absolute/path/to/annotated-roster-image.json \
  --output-manifest analysis_outputs/faces/annotated-face-list.json \
  --output-roster analysis_outputs/faces/face-display-roster.json \
  --crop-dir analysis_outputs/faces/crops

# A single annotated image is an explicit review-only bootstrap. It is not a
# substitute for independent multi-view enrollment samples.
.venv/bin/python -m scripts.build_face_gallery \
  --manifest analysis_outputs/faces/annotated-face-list.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --single-image-bootstrap \
  --output analysis_outputs/game/face_gallery_bootstrap.json

# 4. Build a reusable multi-prototype face gallery
python -m scripts.build_face_gallery \
  --manifest analysis_outputs/faces/approved.json \
  --detector-model /absolute/path/to/face_detection_yunet.onnx \
  --recognizer-model /absolute/path/to/face_recognition_sface.onnx \
  --output analysis_outputs/game/face_gallery.json

# 5. Optional: attach benchmark-disjoint person/team/number enrollment labels
# The agu.face-jersey-annotation.v1 input must be hash sealed and contain no event/stat answers
python -m scripts.attach_face_jersey_annotations \
  --face-gallery analysis_outputs/game/face_gallery.json \
  --jersey-annotations /absolute/path/to/face_jersey_annotations.json \
  --output analysis_outputs/game/face_gallery_with_jersey.json

# 6. Require roster coverage before opening benchmark footage
python -m scripts.check_face_gallery_coverage \
  --gallery analysis_outputs/game/face_gallery_with_jersey.json \
  --roster /absolute/path/to/active_roster.json \
  --minimum-coverage 0.95 \
  --output analysis_outputs/game/face_gallery_coverage.json
```

Do not enroll missing players from the benchmark game itself; doing so breaks independent acceptance. A jersey number is only a registered attribute of a face-roster entry: at runtime AGU must read it from the raw video and pass same-team, partition-consensus, and confidence gates before propagating that face identity. A failed strict match must remain `unknown`. Jersey color, track order, or a Codex guess cannot replace identity truth.

Benchmark-disjoint MOT data can also train the anonymous body-ReID backbone. Use
`dataset_track` only when the upstream dataset explicitly keeps track IDs stable
across the selected sequences; otherwise keep the safer `sequence_track` default.

```bash
python scripts/prepare_mot_reid_dataset.py \
  --catalog analysis_outputs/training/teamtrack_catalog.json \
  --dataset-root dataset/public_sources/teamtrack \
  --output-root dataset/public_sources/teamtrack/reid_crops \
  --manifest analysis_outputs/training/teamtrack_reid.json \
  --identity-scope dataset_track

python scripts/train_reid_model.py \
  --manifest analysis_outputs/training/teamtrack_reid.json \
  --crop-root dataset/public_sources/teamtrack/reid_crops \
  --validation-sequence Q4_side_60-90 \
  --minimum-validation-top1 0.85 \
  --output model_checkpoints/reid/teamtrack_mobilenet_v3_small.pt
```

The trainer rejects a checkpoint that does not beat the ImageNet retrieval
baseline or the configured held-out Top-1 gate. Pass an accepted checkpoint path
through `identity_embedding_weights`; the runtime loads only its visual feature
state and hash-bound provenance, never its anonymous training class labels.

### 9. Codex-assisted annotation firewall

Codex may replace manual labor for boxes, actions, and face-candidate annotations, but may produce training assets only. Before use, seal every asset into a source- and hash-aware manifest that names its disjoint benchmark bundle:

```bash
python -m scripts.seal_training_annotation_manifest \
  --producer codex \
  --source-video /absolute/path/to/training_game.mp4 \
  --annotation /absolute/path/to/annotations.json \
  --task-type action_owner \
  --benchmark-bundle /absolute/path/to/sealed_benchmark.json \
  --output analysis_outputs/training/manifest.json
```

Training example:

Run every local training command through the resource guard. By default it
records host CPU, memory, available memory, and supervised process-tree RSS
every five seconds. Three consecutive samples above 95% CPU, above 90% memory,
or below 2 GiB available memory terminate only the supervised training process
group and return exit code 75:

```bash
python scripts/run_guarded_training.py \
  --log analysis_outputs/training/resource-monitor.jsonl \
  -- python -m scripts.train_action_owner_model \
    --manifest analysis_outputs/training/manifest.json \
    --annotations /absolute/path/to/action_owner_annotations.json \
    --model-type extra_trees \
    --output model_checkpoints/action_owner.json
```

The JSONL log is part of the training evidence. Limits may be lowered for a
smaller machine, but training must not bypass the monitor. A recovered transient
resets the breach counter; an unavailable critical sampler fails closed instead
of continuing unprotected.

The remaining commands below show trainer-specific arguments; place the actual
command after the guard's `--` separator.

```bash
python -m scripts.train_action_owner_model \
  --manifest analysis_outputs/training/manifest.json \
  --annotations /absolute/path/to/action_owner_annotations.json \
  --model-type extra_trees \
  --output model_checkpoints/action_owner.json

# Export event_present=null first; Codex/humans label only the training footage
python -m scripts.export_shot_validity_annotations \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
  --output analysis_outputs/training/game_a_shot_labels.json

# The manifest task type must be shot_validity; calibration leaves out one game
python -m scripts.train_shot_validity_model \
  --manifest analysis_outputs/training/shot_manifest.json \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
                     analysis_outputs/training/game_b_candidates.json \
  --annotations analysis_outputs/training/game_a_shot_labels.json \
                analysis_outputs/training/game_b_shot_labels.json \
  --minimum-precision 0.95 \
  --output model_checkpoints/shot_validity.json

# Full-window temporal path: extract frozen-backbone features from training raw
# footage, then fit a lightweight traditional classifier head.
python -m scripts.extract_shot_validity_temporal_embeddings \
  --manifest analysis_outputs/training/shot_manifest.json \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
  --candidate-bundle analysis_outputs/training/game_b_candidates.json \
  --annotation analysis_outputs/training/game_a_shot_labels.json \
  --annotation analysis_outputs/training/game_b_shot_labels.json \
  --video /absolute/path/to/training_game_a.mp4 \
  --video /absolute/path/to/training_game_b.mp4 \
  --backbone-checkpoint model_checkpoints/r2plus1d_18-kinetics400.pth \
  --output analysis_outputs/training/shot_temporal_embeddings.json

python -m scripts.train_shot_validity_temporal_model \
  --embeddings analysis_outputs/training/shot_temporal_embeddings.json \
  --minimum-precision 0.95 \
  --minimum-per-video-recall 0.85 \
  --output model_checkpoints/shot_validity_temporal.json

# When frozen features are insufficient, fine-tune late layers end to end.
# Repeat bundle/annotation/video arguments as aligned triples.
python -m scripts.train_shot_validity_r2plus1d \
  --manifest analysis_outputs/training/shot_manifest.json \
  --candidate-bundle analysis_outputs/training/game_a_candidates.json \
  --candidate-bundle analysis_outputs/training/game_b_candidates.json \
  --annotation analysis_outputs/training/game_a_shot_labels.json \
  --annotation analysis_outputs/training/game_b_shot_labels.json \
  --video /absolute/path/to/training_game_a.mp4 \
  --video /absolute/path/to/training_game_b.mp4 \
  --backbone-checkpoint /absolute/path/to/r2plus1d_checkpoint.pt \
  --checkpoint-output model_checkpoints/shot_validity_r2plus1d.pt \
  --metadata-output analysis_outputs/training/shot_validity_r2plus1d.json
```

Highlight, miss, or turnover clips, CSV box scores, Codex judgments, and benchmark truth must never become runtime features, prompt answers, or correction rules.

### 10. Configuration

`app/config.py` owns configuration through `Settings`, using the `BASKETBALL_` environment prefix. New or changed variables must also update `.env.example` and relevant documentation.

Main groups include:

- v3 action model, class mapping, sequence length, stride, and batch size;
- detector, tracker, ReID, pose, and player-identity models;
- YuNet/SFace or optional FaceNet/VGGFace2 paths, face gallery, identity sampling budget, and identity thresholds;
- Ollama URL, VLM model, timeout, audit, and cache;
- optional raw-audio ASR enablement, model, and language;
- official perception, candidates, ownership models, fusion, and quality gates;
- allowed input roots, upload directory, JSON output, and video output;
- server host, port, logging, and concurrency.

Use [`.env.example`](.env.example) as the complete annotated source of variables and defaults. Never commit `.env`, secrets, personal absolute paths, game data, model weights, or generated outputs.

### 11. Model training and the v3 contract

Train the general action model with:

```bash
python train_mac.py
```

Compatibility entry points remain in `train.py`, `dataset.py`, and data tools under `scripts/`. Preserve the v3 preprocessing contract—frame sequence, spatial transforms, normalization, class mapping, and checkpoint loading—unless training, inference, and regression tests change together.

Licenses for training data, pretrained weights, and third-party datasets require separate review. Open-source code does not automatically grant identical rights to every weight or dataset.

### 12. Repository layout

```text
app/
  main.py                  FastAPI entry point and lifecycle
  config.py                BASKETBALL_ configuration
  cli.py                   analyze/status/cancel/retry/report/evaluate/plugins
  analysis/                tracking, identity, inference, fusion, VLM, tasks
  models/                  R(2+1)D and v3 preprocessing
  video/                   annotated-video output
scripts/                   official statistics, annotation, training, evaluation
tests/                     pytest regression tests
docs/
  api.md                   API contract
  harness/                 workflows, verification gates, task records
examples/                  lightweight example assets
dataset/                   local data; do not commit large files
model_checkpoints/         local weights; do not commit
analysis_outputs/          structured generated artifacts; do not commit
output_videos/             generated videos; do not commit
```

### 13. Tests and acceptance

```bash
# Full regression suite
pytest

# Examples selected by change scope
pytest tests/test_inference.py
pytest tests/test_official_event_candidates.py tests/test_official_autonomous_inference.py

# Repository gate
bash scripts/codex_harness.sh verify --scope working-tree
```

Service-code or API-documentation changes should also run [`docs/harness/LOCAL-SERVICE-CURL-HOOK.md`](docs/harness/LOCAL-SERVICE-CURL-HOOK.md): start the service, check `/health` and `/ready`, submit a lightweight task, and query its status.

Final official-statistics acceptance requires:

- strict separation of training/tuning games and benchmark games;
- frozen models, thresholds, rosters, and configuration before evaluation;
- at least two complete independent truth sets with all six per-player statistic groups;
- separate metrics for localization, identity ownership, and per-player totals;
- final accuracy of at least 95%, produced by AGU-autonomous inference.

### 14. Documentation, contribution, and security

- API: [`docs/api.md`](docs/api.md)
- Local verification: [`docs/harness/LOCAL-SERVICE-CURL-HOOK.md`](docs/harness/LOCAL-SERVICE-CURL-HOOK.md)
- Development workflow: [`docs/harness/WORKFLOW.md`](docs/harness/WORKFLOW.md)
- Current task state: [`docs/harness/TASK-BOARD.md`](docs/harness/TASK-BOARD.md)
- Releases: [`CHANGELOG.md`](CHANGELOG.md)
- Security policy: [`SECURITY.md`](SECURITY.md)

Keep contributions small and explicit, add tests, and document model, checkpoint, preprocessing, and API effects. Report vulnerabilities privately through `SECURITY.md`; do not place secrets, private footage, or identity data in public issues.
