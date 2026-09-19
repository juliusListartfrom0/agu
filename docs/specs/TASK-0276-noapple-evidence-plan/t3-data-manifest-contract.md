# T3：独立数据清单声明校验（部分实现）

日期：2026-09-06。T3 **未完成**；已实现清单结构校验，尚无真实独立数据交接、
权利核实、近重复检查、文件名/EXIF 泄漏检查或真值封存签收。

## W1/W2/W3：范围与前置条件

T1 策略完成后，T3 的声明校验可与 T2 环境准备并行。当前 shell 未发现 Podman、Docker、
Colima、Lima 或 QEMU CLI；机器为 16 GiB Apple Silicon，项目盘约有 894 GiB 空闲。
已向用户询问本机 VM/现有 Linux 环境和独立人员代号，未替用户指定人选或安装软件。

实现 `app/analysis/evidence_manifest.py`，复用现有 Pydantic 和 T1 策略 parser，
不增加依赖，不修改旧门禁。AGU 自研边界限于来源划分、声明计数与策略绑定约束。
这些领域规则不由通用 JSON/模型库提供；真实去重、媒体扫描、权利和人员核实仍须独立流程。
不把 `rights_record_sha256` 等字段的格式正确当成权利证明。

## 交接模板与用途

使用 [data-handoff.template.json](data-handoff.template.json)。模板故意包含空 hash、
空来源、零样本量和无效片段范围，必须拒绝，不能原样用作正式数据。
由数据保管人替换真实的**匿名 ID 和摘要**，不由开发模型编造已签收记录。
这是保管/评分侧清单，**整个文件不能交给预测 worker**；它包含划分关系和支持量。
配套的无标签 Worker 盲测投影（`agu.noapple-worker-input.v1` 及 `project_noapple_worker_input`）
已实现：彻底过滤 `train`/`dev` 资产，剥离全部真值计数、分划关系、近重复组及来源元数据，
仅保留 `enrollment` 图片底库与 `heldout` 待测切片并与原清单 SHA-256 强绑定。

交付顺序：

1. 确认独立保管人与评分人、runner 管理员，以及实际 Linux 环境。
2. 冻结 T1 策略字节和 hash；由保管人整理权利 ledger、去重报告和数据协议。
   不把盲测标签、真实姓名、联系方式、原图或 embeddings 上传到开发对话/Git/Wiki。
3. 填资产清单：每份资产对应唯一 `asset_id`、split、source/production/session ID、
   original-source/content SHA、近重复分组和权利记录摘要。原始内容与文件映射另行受控保管。
4. 独立冻结并带盐封存真值，记录 `truth_commitment_sha256`；盐与答案留在保管人侧。
   汇总 known/unknown 和逐人支持量；这些只是待核实声明，不自动计入最终成绩。
5. 将完整文档序列化为排序 key、无多余空白的 UTF-8 JSON，双方从独立通道确认文件 hash。
   即便结构通过，也必须完成真实文件绑定、独立审查和精确运行授权才能进入盲测。

## 校验规则

- 调用 `parse_noapple_data_manifest(raw, expected_sha256=..., policy_raw=...,
  expected_policy_sha256=...)`，先重新校验 T1 策略字节和其独立冻结的摘要。
- 清单 bytes 最多 1 MiB，资产最多 2048 个；strict、closed、frozen 模型。
  超大集合先修订/审查协议，不能静默截断来“通过”。
- `policy_sha256` 和 `custodian_id` 必须绑定 T1 策略；必须声明权利 ledger、去重审查、
  真值承诺的摘要。顶层/嵌套未知字段、标签字段和路径字段一律拒绝。
- source、production、session、原始来源 SHA 或近重复组的任一相同值不得跨
  train/dev/enrollment/heldout。即使改了文件名或转码后的 content hash，已声明的
  原始来源仍不可跨集合。此版本采取保守的全 split 隔离；不能把同一来源拆成相邻帧作弊。
- asset ID 和 content hash 不得重复。视频范围采用相对于原始来源的半开区间
  `[start_ms, end_ms)`；同一原始 SHA 的视频片段不得重叠，相接端点可以。图片区间必须 null。
- enrollment/heldout 均须存在；held-out production 集合必须**恰好覆盖**冻结清单，
  无缺漏、附加或重复来源。清单不能在看分数后删减；T4 仍需比对独立数据协议的真实内容。
- known/unknown 声明满足策略下限，逐人已知数无重复人员且总和一致；
  `max(known_queries_min, 人数×known_queries_per_person_min)` 和逐人下限均检查。
  最终评分仍须从真实 query/truth 重算，不能拿声明计数替代。
- 拒绝重复 JSON key、非 canonical 字节、字符串冒充整数和 hash 漂移。
  成功返回类型固定为 `data_manifest_declaration_only`，不是数据准入或生产授权。

## W4/W5：安全边界与未完成项

字节 hash 由可信调用方事先获得，不以“自己对输入算一个 hash”证明真实性。
匿名 ID 并不自动排除答案编码；本模块不检查 EXIF、文件内容、语义文件名或实际近重复。
如果保管人将同一比赛错误地声明成不同 ID/hash，或伪造权利/计数，本模块不能识别其真实
来源。T3 必须独立验证这些引用与原始文件后才能完成，不能把当前通过的 fixtures 当实测。

逐人声明必须另与封存的登记名册核对，当前 parser 不读取真实名册或 query/truth。
少报登记人、伪造 query 数或改写来源名称不能因此变成可信数据。
直接调用 Pydantic model 只检查模型自身；策略绑定入口是 `parse_noapple_data_manifest`，
即便该入口成功也不能代替实际数据准入。

元数据缺省值不自动填为 verified；无文件读取、外部请求、模型执行或授权写入。
T4 精确授权及 T5 预测运行仍未实现，不以该模块绕过前置条件。
事件类别/连续时长/正负支持量和 VLM 真实覆盖协议仍待冻结；不以身份样本下限替代事件支持量。

## W4：Worker 盲测输入投影规格（agu.noapple-worker-input.v1）

- 投影函数：`project_noapple_worker_input(manifest, expected_manifest_sha256=...)`。
- 资产分离：
  - `enrollment_assets`：仅保留 `split == "enrollment"` 资产，强制 `media_kind == "image"`，仅含 `asset_id`、`content_sha256`、`media_kind`。
  - `query_assets`：仅保留 `split == "heldout"` 资产，包含 `asset_id`、`content_sha256`、`media_kind`、`start_ms`、`end_ms`。
- 彻底剔除：
  - `train` 与 `dev` 资产完全过滤；
  - 彻底剔除 `split` 标签、`source_id`、`production_id`、`session_id`、`near_duplicate_group`、`original_source_sha256`、`rights_record_sha256`；
  - 彻底剔除真值支持量 `identity_support`、`truth_commitment_sha256`、`dedup_review_sha256`、`rights_ledger_sha256`、`custodian_id`、`policy_sha256`；
  - 校验顶层与资产层无重复 ID、无重复内容哈希，严格 canonical JSON 序列化并绑定原清单 SHA-256。
- 解析函数：`parse_noapple_worker_input(raw, expected_sha256=..., expected_manifest_sha256=...)`。

## W6：验证记录

RED：模块缺失导致测试失败。首次实现还暴露了 fixture 跨测试包导入问题，改为
独立本地 fixture 后通过，没有增加 suppress/skip。新增声明校验与 T1/身份 evaluator
聚焦组合 `136 passed`；新模块 Ruff 与 mypy 通过。

Worker 盲测输入投影补充增量验证（2026-09-13）：
- `tests/test_noapple_data_manifest.py` 增至 58 项测试（0.15s 全部通过）；
- 覆盖：无标签数据投影脱敏、真值完全剥离、dev/train 剔除、规范 JSON 序列化、
  hash 篡改/漂移拒绝、非规范空白拒绝、额外字段注入拒绝、重复资产/内容哈希拒绝、
  底库视频类型拒绝等负例。
- 431 项 noapple 关联全量测试通过；`scripts/verify_harness.py` 验证通过。

Wiki 上下文：`agu-current-state`、T1 日志与 ADR-001。没有变更 v3、依赖锁或正式身份门槛。
