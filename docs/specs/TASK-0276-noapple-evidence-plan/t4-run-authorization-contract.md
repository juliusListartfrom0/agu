# T4：冻结协议与单次运行授权契约（agu.noapple-run-authorization.v1）

日期：2026-09-14。
依据：[noapple-v1 计划](../../harness/P0-P5-NOAPPLE-PLAN-20260906.md)、[ADR-001](../../decisions/001-noapple-evidence-route.md) 与 [TASK-0276 实施清单](todo.md)。
状态：**已实现核心 Schema、跨关联严格校验器与原子单次消费防重放台账**。

---

## 1. 范围与目标

T4 属于 P3N 阶段的准入控制与不可变授权层，旨在保证：
1. **全要素不可变绑定**：任何一次正式盲测预测运行必须预先将全部环境与代码要素以密码学哈希形式锁定；
2. **权力制衡与角色分离**：仅允许独立复核人（`reviewer`）签发授权，由运行管理员（`runner_operator`）消费，数据保管人（`data_custodian`）和开发者（`developer`）无权自签或越权；
3. **单次消费与防重放台账**：通过原子文件锁与持久化台账（`RunAuthorizationLedger`），确保每个唯一 `run_id` 只能被消费一次，彻底杜绝重放、双花并发、过期消费、撤销后消费与预测覆盖。

---

## 2. 授权全要素哈希绑定

`agu.noapple-run-authorization.v1` 强行绑定以下十维度不可变证据：

| 要素字段 | 类型 / 校验规则 | 说明 |
| :--- | :--- | :--- |
| `run_id` | `ActorId` (`^[a-z][a-z0-9_-]*$`) | 全局唯一的单次运行标识符 |
| `policy_sha256` | 64 位十六进制 SHA-256 | 强绑定已冻结的 T1 策略（`agu.noapple-evidence-policy.v1`） |
| `manifest_sha256` | 64 位十六进制 SHA-256 | 强绑定数据保管人签署的 T3 数据清单 |
| `worker_input_sha256` | 64 位十六进制 SHA-256 | 强绑定由 T3 投影生成的无标签脱敏 Worker 输入包 |
| `code_commit_sha` | 40 位十六进制 Git Commit | 强绑定执行盲测预测时的精确 Git 提交哈希 |
| `dependency_lock_sha256` | 64 位十六进制 SHA-256 | 强绑定 `uv.lock` 依赖锁定文件摘要 |
| `runner_image_id` | `^sha256:[0-9a-f]{64}$` | 强绑定隔离 Linux 容器的不变基础镜像摘要 |
| `model_weights_sha256` | 64 位十六进制 SHA-256 | 强绑定动作识别模型权重文件的 SHA-256 |
| `checkpoint_a_review_sha256` | 64 位十六进制 SHA-256 | 强绑定已通过的 Checkpoint A 评审签收记录摘要 |
| `resource_budget` | `ResourceBudget` | 明确超时（秒）、内存上限（MB）、PID 上限与 CPU 配额 |

---

## 3. 校验与消费规则（Validation & Consumption）

- **Cross-Manifest 关联交叉校验**：
  - 调用 `parse_noapple_run_authorization` 时，必须同时传入授权、策略、数据清单、Worker 输入四者的原始字节与预期摘要；
  - 校验器重新校验每一层的格式规范性与摘要一致性，杜绝“孤立有效但跨层脱节”的伪授权。
- **角色身份强校验**：
  - `authorized_by` 必须完全匹配 T1 策略中的 `roles.reviewer`；
  - `operator_id` 必须完全匹配 T1 策略中的 `roles.runner_operator`；
  - 若尝试由 `developer` 或 `data_custodian` 签发，立即抛出 `RunAuthorizationError` 阻断。
- **单次原子消费防重放台账（RunAuthorizationLedger）**：
  - 消费前核验当前时间是否超出 `expires_at_iso`；若已过期，抛出 `RunAuthorizationExpiredError`；
  - 消费前核验该 `run_id` 是否被列入撤销名单（`.revoked.json`）；若已撤销，抛出 `RunAuthorizationRevokedError`；
  - 在 POSIX 排它文件锁（`fcntl.flock(LOCK_EX)`）保护下核验是否已有 `.consumed.json`；若已存在，立即抛出 `RunAuthorizationReplayError`；
  - 首次消费成功后原子落盘 `.consumed.json`，形成永久封存记录。

---

## 4. 边界与非授权声明

- 本模块为**控制与审计层**，其解析和消费**不等于模型已具备生产准确率**；
- 授权消费后，执行过程必须受制于 `resource_budget` 并以只读方式挂载脱敏 Worker 输入，严禁向 Worker 注入真值标签；
- 本模块不改变 AGU 既有的 FastAPI 推理接口与 v3 预处理契约。
