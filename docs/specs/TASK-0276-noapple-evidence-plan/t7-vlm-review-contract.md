# T7：noapple-v1 独立 VLM 闭环与冲突裁决契约

日期：2026-09-14。范围：T7 独立 VLM 视觉复核与冲突对账裁决（P5N）规范与实现。

## 1. 目标与背景

在 `noapple-v1` 证据体系中，**T7 独立 VLM 闭环（P5N）** 建立跨模型、跨架构的无偏独立视觉复核机制：
1. **协议独立冻结与零真值注入（Zero-Label VLM Protocol）**：
   - 依据策略中的 `vlm_protocol_sha256` 与 `vlm_review = "independent_required"`，预先冻结 VLM 模型许可证（SPDX）、模型权重哈希、抽帧采样策略（Keyframes/Resolution）及提示词模板（Prompt Template）。
   - **禁止诱导提示词**：Prompt 模板严禁包含任何真实标注标签占位符（如 `ground_truth`, `gt_action`, `correct_label`）或候选动作选项暗示，强制 VLM 针对无标签视觉片段实施完全独立的盲审。
2. **原始输出与异常留痕（Immutable Raw Output Sealing）**：
   - 封存 VLM 每次推理的原始 Prompt、原始响应文本、结构化解析输出及运行终态（`success`、`refused`、`parse_error`、`timeout`、`oom`），生成密码学不可变的审计记录（`agu.noapple-vlm-audit-record.v1`）。
3. **模型投票替代真值禁令（No Model Voting Over Truth）**：
   - **VLM 决不能作为真值来源自动覆盖主模型预测**：VLM 仅作为盲审对账工具发现分歧项；
   - 任何模型与 VLM 的动作不一致、VLM 拒识、格式解析失败或资源超时，均显式标定为冲突事件（`conflict_detected = True`）；
   - 所有冲突事件必须由策略声明的独立复核人（`roles.reviewer`）完成人工事实裁决（`human_adjudication`）。存在任何未决冲突（`unresolved_conflicts > 0`）时，VLM 门禁直接硬拒绝（`gate_passed = False`）。

---

## 2. 核心架构与 Schema 规范

### 2.1 VLM 协议 Schema (`agu.noapple-vlm-protocol.v1`)

```json
{
  "schema_version": "agu.noapple-vlm-protocol.v1",
  "evidence_class": "vlm_protocol_definition_only",
  "model_name": "Qwen2.5-VL-7B-Instruct",
  "model_weights_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "license_spdx": "Apache-2.0",
  "prompt_template": "Describe the primary basketball action occurring in this video clip. Output a JSON object with 'action', 'confidence', and 'rationale'.",
  "clip_sampling": {
    "max_frames": 5,
    "target_fps": 30.0,
    "resolution_width": 384,
    "resolution_height": 384
  },
  "audited_productions": ["production-chi-uta", "production-lal-bos"],
  "coverage_rate_min": 0.20
}
```

### 2.2 原始 VLM 审计记录 Schema (`agu.noapple-vlm-audit-record.v1`)

```json
{
  "schema_version": "agu.noapple-vlm-audit-record.v1",
  "evidence_class": "vlm_audit_record_only",
  "run_id": "run-vlm-001",
  "vlm_protocol_sha256": "...",
  "prediction_sha256": "...",
  "audit_items": [
    {
      "asset_id": "held-video-chi",
      "event_id": "chi-ev-0",
      "start_ms": 0,
      "end_ms": 500,
      "raw_prompt": "Describe the basketball action...",
      "raw_response": "{\"action\": \"shoot\", \"confidence\": 0.95, \"rationale\": \"Player shoots towards basket\"}",
      "parsed_response": {"action": "shoot", "confidence": 0.95},
      "vlm_status": "success",
      "observed_action": "shoot",
      "confidence": 0.95,
      "rationale": "Player shoots towards basket"
    }
  ],
  "sealed_at_iso": "2026-09-14T14:45:00Z",
  "sealed_sha256": "..."
}
```

### 2.3 冲突对账裁决报告 Schema (`agu.noapple-vlm-adjudication.v1`)

```json
{
  "schema_version": "agu.noapple-vlm-adjudication.v1",
  "evidence_class": "vlm_adjudication_report_only",
  "run_id": "run-vlm-001",
  "adjudicator_id": "reviewer-1",
  "vlm_protocol_sha256": "...",
  "prediction_sha256": "...",
  "vlm_audit_sha256": "...",
  "total_audited": 20,
  "conflict_count": 1,
  "resolved_conflict_count": 1,
  "unresolved_conflict_count": 0,
  "conflicts": [
    {
      "asset_id": "held-video-lal",
      "event_id": "lal-ev-1",
      "predicted_action": "pass",
      "predicted_confidence": 0.88,
      "vlm_status": "success",
      "vlm_observed_action": "dribble",
      "conflict_reason": "action_mismatch",
      "human_adjudication": "confirmed_model",
      "adjudication_notes": "Visual review confirms chest pass completed at t=1.2s; VLM misclassified preliminary dribble."
    }
  ],
  "gate_passed": true,
  "adjudicated_at_iso": "2026-09-14T15:00:00Z",
  "report_sha256": "..."
}
```

---

## 3. 边界防御与反例处理策略

| 反例场景 | 预期处理与防御机制 |
| :--- | :--- |
| **Prompt 包含真值诱导** | `NoAppleVlmProtocol` 校验阶段拦截，禁止包含 `ground_truth` 等诱导 Token |
| **未决冲突（未裁决）** | `unresolved_conflict_count > 0` 时，`gate_passed = False` 强行阻断门禁 |
| **输入切片污染** | 审计切片包含非 `heldout` 待测切片的外部资产时，封存阶段直接报错抛出 `VlmReviewExecutionError` |
| **格式错乱/坏 JSON** | 捕获为 `parse_error`，标记为必须由人工裁决的冲突项，不直接崩溃，亦不伪造通过 |
| **模型推理超时/资源拒绝** | 捕获为 `timeout` 或 `refused`，记录为 `resource_error` 冲突并要求人工核验 |
| **角色越权自裁** | `adjudicator_id` 与 `policy.roles.reviewer` 不匹配，或由开发者/运行员兼任时直接拒绝执行 |
| **报告哈希篡改** | 解析阶段强制核对内部 `report_sha256`，防范审计结果被事后篡改 |
