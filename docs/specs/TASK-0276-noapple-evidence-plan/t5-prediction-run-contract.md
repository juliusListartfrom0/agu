# T5：无标签预测执行与密码学封存契约（agu.noapple-prediction-record.v1）

日期：2026-09-14。
依据：[noapple-v1 计划](../../harness/P0-P5-NOAPPLE-PLAN-20260906.md)、[ADR-001](../../decisions/001-noapple-evidence-route.md) 与 [TASK-0276 实施清单](todo.md)。
状态：**已实现无标签预测运行适配器、精确覆盖校验与预测结果排他封存机制**。

---

## 1. 范围与目标

T5 属于 P4N 受控推理执行阶段，旨在提供不可篡改、防覆盖、防重跑的端到端盲测推理流程：
1. **授权前置与原子核销**：必须在推理开始前，在 `RunAuthorizationLedger` 中成功核销 T4 授权；已消费、已过期或已撤销的授权立即阻断；
2. **纯净脱敏盲测执行**：推理进程只接收 T3 投影的 `NoAppleWorkerInputManifest`，绝不注入真值、标签、近重复或开发集合；
3. **待测切片 100% 覆盖**：严格校验预测结果与输入清单中待测切片（`query_assets`）的绝对一对一匹配；
4. **结果密码学封存与防覆盖写入**：将推理输出（事件候选、人脸跟踪与匹配结果）、资源消耗（耗时、内存、退出码）封装为 Canonical JSON 并计算 `sealed_sha256`；通过操作系统级排他创建（`O_CREAT | O_EXCL`）落盘，确保无法覆盖已存在的结果。

---

## 2. 核心数据结构与契约

### 预测封存记录（agu.noapple-prediction-record.v1）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `run_id` | `ActorId` | 强绑定本次授权的单次运行标识 |
| `auth_sha256` | 64 位 SHA-256 | 强绑定消费的 T4 运行授权哈希 |
| `worker_input_sha256` | 64 位 SHA-256 | 强绑定消费的 T3 盲测输入包哈希 |
| `predictions` | `tuple[AssetPrediction, ...]` | 逐待测资产的预测结果（按 `asset_id` 字典序排序） |
| `resource_usage` | `PredictionResourceUsage` | 运行资源消耗（耗时、峰值内存、退出码、状态） |
| `sealed_at_iso` | ISO 8601 UTC | 封存时间戳 |
| `sealed_sha256` | 64 位 SHA-256 | 对封存内容（不含自身的 Canonical JSON）计算的 SHA-256 摘要 |

---

## 3. 执行生命周期与安全红线

```mermaid
sequenceDiagram
    participant O as 操作人 (Operator)
    participant L as 授权台账 (Ledger)
    participant W as 预测 Worker
    participant S as 封存器 (Sealer)
    participant D as 磁盘存储 (Disk)

    O->>L: 提交授权进行原子消费 (consume)
    alt 授权无效/已消费/已过期
        L-->>O: 抛出 RunAuthorizationError 拒绝执行
    else 授权有效且首次消费
        L->>L: 写入 <run_id>.consumed.json
        L-->>O: 消费成功
        O->>W: 启动盲测推理 (仅传入 worker_input)
        W->>W: 执行事件检测与人脸跟踪
        W-->>S: 返回原始预测结果
        S->>S: 校验资产 100% 覆盖并计算 sealed_sha256
        S->>D: 排他写入 <run_id>.sealed.json (O_CREAT | O_EXCL)
        D-->>O: 封存完成，返回 sealed_sha256
    end
```

- **失败留痕与不可重用**：即使推理因超时或异常失败，`run_id` 也已被核销，无法使用相同 `run_id` 再次运行；
- **防覆盖保护**：若目标输出文件已存在，`run_noapple_prediction_task` 立即抛出 `PredictionOverwriteError`，防止覆盖历史凭据；
- **真值时序隔离**：评分器（T6）在调用评测前，必须通过 `verify_noapple_sealed_predictions` 核验预测封存包的完整性与哈希一致性，之后才允许比对真值承诺。
