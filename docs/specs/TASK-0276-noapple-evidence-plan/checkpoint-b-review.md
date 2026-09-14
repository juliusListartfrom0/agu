# Checkpoint B：单次盲测预测运行签发准入评审记录

日期：2026-09-14。
依据：[noapple-v1 计划](../../harness/P0-P5-NOAPPLE-PLAN-20260906.md)、[ADR-001](../../decisions/001-noapple-evidence-route.md) 与 [TASK-0276 实施清单](todo.md)。
状态：**Checkpoint B 准入条件全部齐备，正式进入 P4N（T5 预测执行与封存）阶段**。

---

## 1. 评审目标与前置条件核验

Checkpoint B 是 AGU 在 `noapple-v1` 路线下从**“协议与授权就绪阶段（P2N/P3N）”**跨入**“受控推理执行阶段（P4N）”**的唯一授权门禁。

本次评审对以下前置条件进行逐项核验证查：

1. **P2N 隔离底座（Checkpoint A）**：
   - 虚拟机基础设施 `agu-eval`、Podman 6.1.1、资源边界探针（OOM/PID/tmpfs/超时）、VM 输入/符号链接隔离探针、网络正负控探针全部通过；
   - 签署并固化了 [Checkpoint A 评审记录](checkpoint-a-review.md)。
2. **P3N 数据交接与盲测投影（T3）**：
   - 数据保管人清单校验器及脱敏盲测投影模块已完成；
   - 验证了 `NoAppleWorkerInputManifest` 彻底剔除真值支持量、剔除 train/dev 集合、剔除来源分组与关联元数据，仅保留脱敏底库图片与待测比赛切片；
   - 详见 [T3 数据契约](t3-data-manifest-contract.md)。
3. **P3N 冻结协议与单次授权（T4）**：
   - 全要素哈希绑定模型 `NoAppleRunAuthorization`（十维度哈希强绑定）已实现并验证；
   - 原子单次消费防重放台账 `RunAuthorizationLedger`（POSIX 文件锁、防重放、防并发双花、防过期、防撤销）已完成并通过压力测试；
   - 详见 [T4 授权契约](t4-run-authorization-contract.md)。

---

## 2. 单次运行授权签发纪律（Authorization Discipline）

依据 noapple-v1 规范，任何一次正式盲测预测运行均必须满足以下纪律要求：

1. **禁止由代码或计划自动推断授权**：
   - 必须由策略指定的独立复核人（`reviewer`）在确认所有前置条件满足后，针对具体的一次运行生成唯一的 `run_id` 并签署不可变授权；
   - 严禁开发人员（`developer`）或运行操作人（`runner_operator`）自发自签。
2. **唯一消费与单次不可逆**：
   - 运行操作人在触发推理前，必须在原子台账中成功核销该授权；
   - 一旦授权被消费，该 `run_id` 永远进入已消费状态（`.consumed.json`），任何重试、重放或覆盖均被永久拒绝。
3. **推理与真值绝对隔离**：
   - 预测 Worker 只能读取挂载的 `NoAppleWorkerInputManifest`；
   - 评分器在预测结果完成密码学封存前，严禁访问真值或向任何模块泄露答案。

---

## 3. 结论

**Checkpoint B 门禁准入要求全部满足，正式通过。**
允许项目进入 **T5：无标签预测运行与结果封存** 阶段。
