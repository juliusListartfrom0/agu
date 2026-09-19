# T1：noapple-v1 策略定义契约

日期：2026-09-06。范围：T1 定义层；不是 P2N 隔离、P3N 授权或 P5N 验收实现。

## W1/W2：需求与方案

实现 `app/analysis/evidence_policy.py`，提供 `parse_noapple_policy(raw,
expected_sha256=...)`。入口只接收最大 32 KiB 的 canonical UTF-8 JSON bytes；
需要调用方提供事先冻结的 SHA-256。返回只读 `NoApplePolicyDefinition`，无文件读取、
进程执行、网络操作、身份认证、授权签发和生产状态修改。

复用现有 Pydantic 2 进行 strict/closed/frozen 字段校验，不新增依赖；采用
[严格模式](https://docs.pydantic.dev/latest/concepts/strict_mode/)和
[模型配置](https://docs.pydantic.dev/latest/concepts/models/)，不修改现有 API schemas。
JSON 字节摘要使用标准库；不能复用旧 TASK-0258 gate 作为新授权，因为两者证据语义不同。
AGU 只补领域约束、边界 parser 和测试，不自研验证框架或 OS 沙箱。

## 必填字段与不变量

| 字段 | 约束 |
| --- | --- |
| `schema_version` / `policy_id` | `agu.noapple-evidence-policy.v1` / `noapple-v1` |
| `evidence_class` | 仅 `policy_definition_only`，不接受 passed/authorized 等状态 |
| `threat_model` | `trusted_linux_runner_not_kernel_attestation` |
| `roles` | developer、data_custodian、runner_operator、scorer、reviewer 五个逻辑角色 |
| `independence_record_sha256`、`data_protocol_sha256`、`vlm_protocol_sha256` | 必须为 64 位小写十六进制摘要；只校验引用形状，不声称内容已读取或签收 |
| `event_precision_min` / `event_recall_min` | 有限数，均在 `[0.85, 1]`；可收紧，不可降低 |
| `identity_known_recall_min` / `identity_unknown_far_max` | 分别为 `[0.80, 1]` / `[0, 0.05]` |
| `known_queries_min` / `unknown_queries_min` | 严格整数，分别至少 20 |
| `known_queries_per_person_min` | 严格整数，至少 2；最终 known 下限取总量下限和人数×逐人下限的较大值 |
| `source_scope` | `every_required_production`，不接受 pooled 替代 |
| `truth_access` | `scorer_only_after_predictions_sealed` |
| `vlm_review` | `independent_required`，不能 optional |

角色 ID 使用有限长度、小写 ASCII opaque 标识，不收集真实姓名或联系方式。
开发者与运行器管理员均不能兼任真值保管、独立评分和独立复核角色；两者也不能相同。
独立保管人可兼任评分/复核。这是声明结构约束，**不同 ID 不证明不同人员**，真实角色
身份、权限和无串通性仍需 T3/T4 独立复核与证据。模型不会自动指定真实人员。

所有字段必填，顶层和嵌套未知字段拒绝；字符串转数字、布尔值充当整数、NaN/Infinity、
重复 JSON key、非 canonical 编码、错误 digest、超大输入均拒绝。分数边界与输入字节上限
是该策略的安全/验收不变量，不是环境特定端口、路径或模型配置，不增加环境变量。

## 信任和集成边界

- `expected_sha256` 必须来自未来可信调用方的冻结记录；从同一不可信 payload 现算 hash
  只能证明自洽，不能证明真实来源。测试使用合成摘要，不是独立数据证明。
- JSON 反序列化成功、引用摘要格式正确、角色 ID 不同都不能说明证据通过。
  T2/T3/T4 仍须实测隔离、读取/验证实际引用和独立签收；本模块不会返回运行许可证。
- 不通过直接构造/`model_construct`/未校验 `model_copy` 在未来绕过 parser。
  类型实例或 `isinstance` 不是安全凭证；每个外部边界都需重新校验原始绑定字节。
- 新策略不冒充旧 candidate gate：回归测试将合法新定义交给旧 validator，必须拒绝。
  旧 TASK-0258 校验器、sealed receipt 和生产执行入口没有更改。
- 不接入当前 `/analysis/run`，不实现发行批准；无外部 runner 时继续保持未就绪。

## W3/W4/W5：实现和审查

范围只包含定义模块、测试和跟踪文档，符合无 Apple 路线的本地实现范围。
已针对降低门槛、身份混同、JSON 歧义、hash 漂移、元数据伪造授权和新旧 gate 混用
做反例测试。独立 exact-SHA 实现审查仍属于后续 T4，当前自查不替代独立审查。
参考 Wiki `agu-current-state` 的 no-Apple 更新与 ADR-001；未改变 v3 或依赖锁。

## W6：验证

RED：新增测试首次运行因模块缺失而失败。初始实现后 31 个定义层测试通过；扩展
边界测试后，新策略 + 旧 TASK-0258 gate/artifact 聚焦组合为 `100 passed`。
新模块的 Ruff 和 mypy 已通过。

最终 `.venv/bin/python -m pytest -q`：`2390 passed, 5 skipped, 15 warnings`，
76.49 秒；未新增 skip，警告类别与迁移基线一致。`uv sync --locked --all-extras --check`
确认无需依赖变更。新模块/测试 Ruff、格式检查及 `git diff --check` 通过。

本地运行 hook：`.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8765`；
curl `/health`、`/ready` 均 HTTP 200；向 `/api/v1/analysis/run` 提交
`examples/lebron_shoots.mp4`（VLM off、不生成视频、不分段、60 帧），状态查询达到
`completed`、100%、`error=null`、44 条记录、三个 pipeline stage completed。
临时服务已停止。README/API 的现有入口、参数和 v3 契约没有变化。

Harness 结构检查通过。Wiki 已同步当前状态与日志；lint 仍有原有的两项未知标签错误
和八项警告，未改动无关页面，不将 Wiki lint 记为通过。
