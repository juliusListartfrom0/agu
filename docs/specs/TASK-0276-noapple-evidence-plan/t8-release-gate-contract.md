# T8：noapple-v1 总验收与发布门禁契约

日期：2026-09-14。范围：T8 独立发布门禁（P5N）规范、证据聚合与最终验收（Final Acceptance）契约。

## 1. 目标与背景

在 `noapple-v1` 证据体系中，**T8 总验收与发布门禁（P5N）** 聚合所有前序阶段的密码学证据与物理实测凭证，形成一个完备闭环、不可篡改且 Fail-Closed 的最终验收制品包：
1. **全链路凭证聚合（Full-Chain Evidence Aggregation）**：
   - 策略规范：`NoApplePolicyDefinition`（T1，`agu.noapple-evidence-policy.v1`）；
   - 环境与隔离审查：`checkpoint_a_review_sha256`（T2 实测凭证、资源配额与网络探针）；
   - 数据交接与盲测输入：`NoAppleDataManifest`（T3，`data_custodian` 签名）与 `NoAppleWorkerInputManifest`（Worker 盲测输入）；
   - 一次性运行授权：`NoAppleRunAuthorization`（T4，`roles.reviewer` 签发，全要素哈希绑定）；
   - 一次性授权审查：`checkpoint_b_review_sha256`（Checkpoint B 独立授权审查）；
   - 盲测预测记录：`NoApplePredictionRecord`（T5，Worker 盲测无标签推理封存）；
   - 独立真值与评分报告：`NoAppleTruthCommitment` 与 `NoAppleScoringReport`（T6，`roles.scorer` 评分，逐生产来源事件 P/R $\ge 0.85/0.85$、身份保留与 Wilson 置信区间）；
   - 独立 VLM 闭环与裁决：`NoAppleVlmProtocol` 与 `NoAppleVlmAdjudicationReport`（T7，100% 冲突人工裁决，`unresolved_conflict_count == 0`）；
   - 数据合规与权利台账：`rights_ledger_sha256`（法律与授权台账哈希）；
   - 最终交付制品与回滚点：`final_artifact_sha256` 与 `rollback_target`。
2. **显式非 Apple 内核证明威胁模型（Threat Model Non-Attestation Explicit）**：
   - 依据 ADR-001，发布声明必须显式确认 `threat_model_acknowledged = true`，明确声明依赖的是 Linux VM 隔离与容器边界，而非 macOS 内核级 Endpoint Security 证明；不防御恶意宿主管理员或被攻破的宿主内核。
3. **角色分离与越权拦截（Strict Role Separation）**：
   - 发布批准（`NoAppleReleaseApproval`）必须由独立复核员（`roles.reviewer`）签发；
   - 开发者（`roles.developer`）与运行操作员（`roles.runner_operator`）自签发布直接硬拒绝。
4. **绝对 Fail-Closed 门禁（Fail-Closed Gate Enforcement）**：
   - 任何环节哈希不匹配、门禁未达标、有未裁决 VLM 冲突、缺少回滚目标或决策非 `"approved"`，整个发布包立即置 `release_passed = False` 并阻断发布。

---

## 2. 核心架构与 Schema 规范

### 2.1 发布批准声明 Schema (`agu.noapple-release-approval.v1`)

```json
{
  "schema_version": "agu.noapple-release-approval.v1",
  "evidence_class": "release_approval_declaration",
  "approval_id": "appr-20260914-001",
  "policy_sha256": "...",
  "checkpoint_a_review_sha256": "...",
  "checkpoint_b_review_sha256": "...",
  "manifest_sha256": "...",
  "worker_input_sha256": "...",
  "authorization_sha256": "...",
  "prediction_record_sha256": "...",
  "truth_commitment_sha256": "...",
  "scoring_report_sha256": "...",
  "vlm_protocol_sha256": "...",
  "vlm_adjudication_sha256": "...",
  "rights_ledger_sha256": "...",
  "final_artifact_sha256": "...",
  "rollback_target": "commit-a45180f80a410acf264b89b3e04153a43f688c71",
  "approved_by": "independent-reviewer-alice",
  "created_at_utc": "2026-09-14T15:00:00Z",
  "threat_model_acknowledged": true,
  "release_decision": "approved"
}
```

### 2.2 最终验收制品包 Schema (`agu.noapple-final-acceptance.v1`)

```json
{
  "schema_version": "agu.noapple-final-acceptance.v1",
  "evidence_class": "final_acceptance_package",
  "package_id": "acceptance-pkg-20260914-001",
  "policy_sha256": "...",
  "manifest_sha256": "...",
  "worker_input_sha256": "...",
  "authorization_sha256": "...",
  "prediction_record_sha256": "...",
  "truth_commitment_sha256": "...",
  "scoring_report_sha256": "...",
  "vlm_protocol_sha256": "...",
  "vlm_adjudication_sha256": "...",
  "checkpoint_a_review_sha256": "...",
  "checkpoint_b_review_sha256": "...",
  "rights_ledger_sha256": "...",
  "final_artifact_sha256": "...",
  "rollback_target": "commit-a45180f80a410acf264b89b3e04153a43f688c71",
  "approval_sha256": "...",
  "approved_by": "independent-reviewer-alice",
  "created_at_utc": "2026-09-14T15:00:00Z",
  "threat_model": "trusted_linux_runner_not_kernel_attestation",
  "gate_checks": [
    {"check_name": "policy_validity", "passed": true, "details": "policy noapple-v1 validated"},
    {"check_name": "scoring_gate", "passed": true, "details": "scoring gate_passed=True"},
    {"check_name": "vlm_adjudication_gate", "passed": true, "details": "vlm gate_passed=True, unresolved=0"},
    {"check_name": "rights_ledger_clearance", "passed": true, "details": "rights ledger digest verified"},
    {"check_name": "final_artifact_binding", "passed": true, "details": "final artifact digest bound"},
    {"check_name": "release_approval_validity", "passed": true, "details": "approved_by=independent-reviewer-alice, decision=approved"}
  ],
  "release_passed": true,
  "sealed_sha256": "..."
}
```

---

## 3. 门禁验证与安全约束

1. **不可伪造旧平台凭据（TASK-0258 Isolation Guard）**：
   - `noapple-v1` 属于独立的非 Apple 证明路线，绝不能生成或放松历史 `TASK-0258` 的 v2 capability 证书，`task0258_v2_capabilities.py` 中 `production_capability` 与 `p2n_ready` 保持不受污染。
2. **多源真实数据完整性（Multi-Source Integrity）**：
   - 依赖的评分报告必须来自所有必需的 production 来源，逐来源事件 P/R 均 $\ge 0.85/0.85$，身份召回 $\ge 0.80$，FAR $\le 0.05$。
3. **零未决冲突约束（Zero Unresolved Conflicts）**：
   - 独立 VLM 裁决报告中的 `unresolved_conflict_count` 必须严格等于 0；任何遗留未决分歧直接造成发布失败。
4. **回滚点与制品绑定（Rollback & Artifact Binding）**：
   - 必须提供有效的 `final_artifact_sha256`（模型权重、Docker 镜像或发布代码归档）与可审计的 `rollback_target`（Git commit 或发布标签）。
