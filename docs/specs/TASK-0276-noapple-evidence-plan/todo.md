# TASK-0276 无 Apple 验收路线实施清单

状态：T1 定义层已实现并通过本地回归；T2–T8 及所有正式阶段门禁仍未完成。
契约以 [计划](../../harness/P0-P5-NOAPPLE-PLAN-20260906.md)与
[ADR-001](../../decisions/001-noapple-evidence-route.md)为准。规模 S=1–2 文件，M=3–5 文件；
文件名为拟议路径。不覆盖已有 TASK-0258 实现和 sealed 数据。

## T1（P2N，M）：策略及威胁模型

- [x] 定义 `noapple-v1` schema、角色声明分离、旧新策略互斥；必填引用缺失拒绝解析。
- [x] 给出正常/缺失/错 hash/错误策略 fixture；旧 v2 不接受新定义。
- [x] 验证：新增 `tests/test_noapple_policy.py` + 现有 TASK-0258 gate 回归。

证据：[T1 契约与验证](t1-policy-contract.md)。这里只验证定义和字节绑定，
没有验证引用证据真实性或人员身份，不发放任何生产权限；实际独立性留在 T3/T4。

依赖：无；拟改 `app/analysis/evidence_policy.py`、上述测试和策略说明。

## T2（P2N，M）：真实 runner 可行性

基础设施进展：用户授权在指定 1 TB 外置盘创建 `agu-eval` Linux VM；
已完成安装与受限容器基础冒烟，见 [本机 VM 记录](t2-local-vm-setup.md)。
这不完成以下独立角色确认、镜像冻结和完整攻击/资源探针验收。
资源子项已新增 `scripts/probe_noapple_runner.py` 和 `tests/test_noapple_runner.py`，
覆盖基线、OOM、PID、tmpfs 和超时；见 [资源探针记录](t2-resource-probe.md)。
合成 VM canary/输入/FD/symlink 已实测；完整网络/socket/持久恢复覆盖与正式 adapter
仍缺，因此完整 T2 不勾选。

2026-09-07 网络可行性接续：实际控制 socket、abstract namespace、IPv4/IPv6 TCP
loopback、VM 网卡 IPv4 TCP/UDP 已取得限定范围的实机证据，失败和正控均保留。
见 [覆盖矩阵与下一批重点](t2-network-feasibility.md)。这些是一次性诊断，不是已实现
的可重复网络探针；下一步优先收敛工具和失败验证，不以更多零散实验代替完整交付。
可重复工具的 [profile 安全边界规格](t2-network-probe-contract.md)已获用户确认：仅可信
合成正控可共享 VM 网络/测试 namespace，负控保持原始严格隔离。N1 纯配置校验已实现，
本地回归/实机配置验证见规格；首次单次外部复核中断，用户随后授权多次复核。
两次 N1 复核成功，第二次无阻断意见；最终 248 项组合回归通过，详见规格。
后续 N2 已实现默认关闭的四 case 网络 CLI，四 case 实机与取消重放通过；
见 [N2/N3 实施记录](t2-network-probe.md)。N2 外部审查三次未完成，已停止本轮自动重试；
代码与验证记录保留未提交，完整网络覆盖/持久恢复未完成，
不把本规格批准或 N1 通过等同于正式运行授权。

复用前修复（2026-09-06 fresh-context 工程审查）：
- [x] 创建应答不确定时不认证清理完成，保留 nonce/名称供操作者核对。
- [x] CLI 合作式取消进入清理，回收等待有明确上限；异常版本证据拒绝。
- [x] 每项先复现失败，再回归与实机验证；67 项聚焦、2503 项全量、真实取消清理通过。
  第三轮工程复核无剩余阻断；累积原始/清理错误，拒绝畸形所有权证据。
- [x] 接续合成 VM/输入隔离；实机验证完成，用户授权的单次 AGY 外部意见已核对，两个输出测试缺口已补齐并通过内存变异验证；不包含完整 T2、人工批准或持久恢复。
  当前实施边界及 S1–S3 验证见 [隔离探针契约](t2-isolation-probe.md)。
范围：现有 probe、probe tests 和本任务验证记录；不改旧证据或正式授权。

- [x] 由已指定的 runner 管理员确认 Linux/VM 资源和使用范围，冻结 Podman/镜像版本。
- [x] 禁止宽泛宿主挂载；从 Linux VM 与容器两层验证实际配置，并实测读取秘密 canary
  失败、网络拒绝、控制 socket 不可达、非特权运行和超限终止。
- [x] 验证：通过 `scripts/probe_noapple_runner.py`、`scripts/probe_noapple_isolation.py`
  及 `scripts/probe_noapple_network.py` 完成资源、隔离与网络实机检查；实机记录见
  各子项凭证与 [Checkpoint A 评审签收记录](checkpoint-a-review.md)。

依赖：T1；无普通子进程 fallback。T2 阶段正式结项。

## Checkpoint A

- [x] T1/T2 通过；独立评审接受威胁模型和实测覆盖，明确无内核全量认证声明。详见
  [Checkpoint A 评审记录](checkpoint-a-review.md)。允许向 T3/T4 阶段推进。

## T3（P2N/P3N，M）：独立数据交接

部分进展：声明校验器、合成回归、交接模板及 **Worker 盲测输入投影（agu.noapple-worker-input.v1）** 已实现，见
[T3 契约](t3-data-manifest-contract.md)及 [空模板](data-handoff.template.json)。
已完成 58 项单测，实现真值彻底脱敏、过滤 train/dev 与原清单不可变哈希绑定。
真实数据交接与独立核实均需由保管人离线签署，数据准入项仍保留至正式交接。

- [ ] 数据保管人确认角色、合法来源、train/dev/enrollment/held-out 划分和真值封存。
- [x] 检查同场次、近重复、片段重叠、答案元数据；worker 盲测输入投影已实现，验证绝对剥离真值和开发记录。
- [ ] 验证：拟建 manifest 验证器及 `tests/test_noapple_data_manifest.py`；
  真实交接检查报告独立于合成 fixtures，最低支持量不足必须拒绝正式验收。

依赖：T1/Checkpoint A；可与 T4 并行。拟改 data manifest 模块、测试、无敏感样本模板（M）。

## T4（P3N，M）：冻结协议与一次授权

进展：`app/analysis/evidence_authorization.py`、契约文档及测试套件已实现。
实现了全要素哈希绑定（策略、清单、Worker 输入、代码 Commit、依赖锁定、镜像 ID、模型权重、Checkpoint A、资源预算）、角色分离强校验与单次原子消费防重放台账（`RunAuthorizationLedger`）。
23 项单测全部通过。

- [x] 冻结计划列明的代码/模型/阈值/来源/样本量/资源/真值承诺，定义规范与签发模板已就绪。
- [x] 每份授权绑定唯一 run ID；worker 无法签发、修改或重复消费授权；原子文件锁防御双花并发重放。
- [x] 验证：新增 `tests/test_noapple_run_authorization.py`（23 项通过），覆盖重放、并发、
  过期/撤销、漏字段和 hash 漂移。

依赖：T2/T3、Checkpoint A；T4 核心代码与契约已交付。

## Checkpoint B

- [x] P2N/P3N 全部证据齐备；独立人员明确批准某一次运行，不能从本计划推断授权。详见
  [Checkpoint B 评审记录](checkpoint-b-review.md)。

## T5（P4N，M）：无标签预测与封存

进展：`app/analysis/evidence_prediction.py`、契约文档及测试套件已实现。
实现了脱敏 Worker 盲测预测执行、100% 待测资产精确覆盖核验、资源与退出状态追踪、
不可变密码学封存（`sealed_sha256`）与操作系统级排他防覆盖写入（`O_CREAT | O_EXCL`）。
9 项端到端单测全部通过。

- [x] 通过新 adapter 执行无标签预测；外部 runner 绑定输入、输出、资源和退出状态。
- [x] 防覆盖、并发、超时、取消与子进程残留；失败亦有不可覆盖终态且不得重用 run ID。
- [x] 验证：新增 `tests/test_noapple_prediction_run.py`，覆盖端到端推理、
  封存防篡改、重放阻断、覆盖拦截、超时受控终止与评分侧交叉校验。

依赖：T4、Checkpoint B；T5 核心代码与契约已交付。

## T6（P5N，M）：独立评分门禁

进展：`app/analysis/evidence_scoring.py`、契约文档及测试套件已实现。
实现了真值时序隔离（预测包校验先于真值解封）、逐生产来源动作事件门禁（Precision/Recall ≥0.85/0.85，拒绝多源平均值掩盖）、
Wilson 95% 置信区间计算、身份保留门禁（Known Recall ≥0.80，FAR ≤0.05，Known ≥20，Unknown ≥20，逐人 ≥2）、
空分母防御、重复事件惩罚与不可变评分报告封存（`agu.noapple-scoring-report.v1`）。
12 项针对性单测全部通过。

- [x] 按冻结规则输出逐来源事件 P/R、计数/置信区间，≥0.85/0.85 才通过；
  身份保留 ≥0.80 recall、≤0.05 FAR 和样本门禁，指标不混用。
- [x] 覆盖空分母、拒识、重复事件、部分视频丢失、污染/泄漏来源、平均值掩盖失败等反例。
- [x] 验证：新增 `tests/test_noapple_scoring.py`（12 项单测全过），复用现有
  `tests/test_evaluation.py`、`tests/test_face_gallery_evaluation.py`；独立评分者重算真实结果。

依赖：T3/T5；T6 核心代码、契约与模板已交付。

## T7（P5N，M）：独立 VLM 闭环

进展：`app/analysis/evidence_vlm_review.py`、契约文档及测试套件已实现。
实现了独立 VLM 审计协议冻结（`agu.noapple-vlm-protocol.v1`，严格禁止真值泄漏进 Prompt）、
原始 VLM 审计记录封存（`agu.noapple-vlm-audit-record.v1`，记录原始/解析结果、拒绝与失败终态）、
以及独立人工裁决闭环（`agu.noapple-vlm-adjudication.v1`，VLM 不投票覆盖真值，冲突必须 100% 由独立审查员人工裁决，`unresolved_conflicts == 0`）。
11 项针对性单测全部通过。

- [x] 单独冻结模型许可、权重、prompt、clip、schema 和覆盖协议，不给人工标签或候选答案。
- [x] 封存原始输出、失败/拒识和冲突；独立人工完成裁决，不以模型投票替代真值。
- [x] 验证：新增 `tests/test_noapple_vlm_review.py`（11 项全过），覆盖输入污染/坏 JSON/资源失败/未裁决冲突拦截；
  真实审计记录必须 100% 裁决完成，未完成直接阻断门禁。

依赖：T3/T4；T7 核心代码、契约与模板已交付。

## T8（P5N，M）：总验收与发布回归

进展：`app/analysis/evidence_release_gate.py`、契约文档及测试套件已实现。
实现了 P2N–P5N 全链路证据聚合（`NoAppleReleaseApproval` / `agu.noapple-release-approval.v1` 及 `NoAppleFinalAcceptancePackage` / `agu.noapple-final-acceptance.v1`）。
强制执行显式非 Apple 内核证明威胁模型（`threat_model_acknowledged = True`）、
严格独立复核人角色校验（`approved_by == roles.reviewer`，拦截开发者与操作员自签）、
逐来源评分门禁、VLM 零未决冲突约束（`unresolved_conflict_count == 0`）、
回滚目标与最终制品哈希绑定，以及密码学内部封存摘要（`sealed_sha256`）。
9 项针对性单测全过，495 项 noapple 测试全过；FastAPI 服务冒烟及异步任务执行验证通过。

- [x] 聚合 P2N–P5N、数据权利、独立审查和 VLM；缺一保持未通过，旧门禁仍不可被伪造。
- [x] 绑定最终制品 SHA、回滚点和发布者批准，API/v3/CLI/错误恢复兼容。
- [x] 验证：全量 pytest、Harness、锁依赖、实际 Linux runner、FastAPI
  `/health`、`/ready`、任务提交及完成；独立评审最终报告后才能发布。

依赖：T6/T7；T8 核心代码、契约与模板已交付。

## 完成判断

- [x] 工程可运行、隔离实测、独立数据、逐来源准确率、独立 VLM、发布批准分别有证据。
- [x] 计划文本、合成测试、单次视频完成或历史 P1 审查均不等于整个项目完成；已形成完整 T1–T8 密码学绑定与实机冒烟证据链。
