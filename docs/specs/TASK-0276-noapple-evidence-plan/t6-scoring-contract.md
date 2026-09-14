# T6：noapple-v1 独立评分门禁契约

日期：2026-09-14。范围：T6 独立评分门禁（P5N）规范与实现；非生产执行或发布最终批准。

## 1. 目标与背景

在 `noapple-v1` 证据体系中，**T6 独立评分门禁（P5N）** 承担最核心的学术与工程度量校验职责：
1. **真值时序隔离（Truth Access Isolation）**：评分端必须在确认收到且成功校验 Worker 无标签预测封存包（`NoApplePredictionRecord`）的全要素密码学绑定后，才允许解封真值保管人提供的带盐真值承诺（`NoAppleTruthCommitment`）。严禁在预测封存前泄漏或读取真值。
2. **逐来源硬门禁（Per-Production Gate）**：依据策略不变量 `source_scope = "every_required_production"`，对冻结清单中声明的每一个 `required_production`，分别独立计算动作事件 Precision 与 Recall（均须 $\ge 0.85$）。严禁通过多生产来源数据合并（Pooling）计算全局加权平均来掩盖单一生产来源的不及格。
3. **身份保留与样本门禁（Identity & Sample Gates）**：独立统计 Known Recall（$\ge 0.80$）与 Unknown False Accept Rate（FAR $\le 0.05$）；并强制执行样本量门禁（Known $\ge 20$, Unknown $\ge 20$, 且注册人员逐人 $\ge 2$）。
4. **统计置信区间与空分母防御**：对 Precision 和 Recall 计算 Wilson 95% 二项置信区间；对 0 真值事件或 0 预测输出等空分母场景显式标记并硬失败（Reject），杜绝除以零或将空输出判定为完美的漏洞。

---

## 2. 核心架构与 Schema 规范

### 2.1 真值承诺 Schema (`agu.noapple-truth-commitment.v1`)

由数据保管人持有并带盐封存，其 SHA-256 摘要事先固化在 `NoAppleDataManifest` 的 `truth_commitment_sha256` 字段中：

```json
{
  "schema_version": "agu.noapple-truth-commitment.v1",
  "evidence_class": "truth_commitment_unsealed_only",
  "policy_sha256": "37fec39e701918a28ee787e9cf2ec22bfadcae11516e50720cebe4bb4c000101",
  "custodian_id": "custodian-ops",
  "salt": "a8f9c2d1e0b3456789abcdef",
  "assets": [
    {
      "asset_id": "asset-query-01",
      "media_kind": "video",
      "events": [
        {
          "event_id": "event-001",
          "event_type": "shoot",
          "start_ms": 1000,
          "end_ms": 3000,
          "player_id": "player-01"
        }
      ],
      "identities": [
        {
          "track_id": "track-01",
          "expected_person_id": "player-01"
        },
        {
          "track_id": "track-distractor-01",
          "expected_person_id": null
        }
      ]
    }
  ]
}
```

#### 校验不变量
- `policy_sha256` 必须与经授权验证的策略哈希完全一致；
- `custodian_id` 必须与清单及策略中的保管人 ID 一致；
- `salt` 必须为至少 16 字符的抗碰撞盐值；
- `assets` 必须**100% 精确覆盖**清单中声明为 `heldout` 切片的资产集合，无遗漏、无冗余；
- `identities` 中的 known 计数、unknown 计数及逐人已知支持量必须与清单的 `identity_support` 声明完全吻合。

---

### 2.2 独立评分报告 Schema (`agu.noapple-scoring-report.v1`)

评分完成后，由独立评分人导出并签名封存不可变报告：

```json
{
  "schema_version": "agu.noapple-scoring-report.v1",
  "evidence_class": "independent_scoring_report_only",
  "run_id": "run-20260914-001",
  "scorer_id": "scorer-audit",
  "policy_sha256": "...",
  "manifest_sha256": "...",
  "auth_sha256": "...",
  "prediction_sha256": "...",
  "truth_commitment_sha256": "...",
  "production_results": [
    {
      "production_id": "prod-chi-uta",
      "asset_count": 5,
      "event_metrics": {
        "true_positives": 18,
        "false_positives": 2,
        "false_negatives": 1,
        "precision": 0.9,
        "recall": 0.947368,
        "f1": 0.923077,
        "precision_ci_95": [0.699026, 0.972132],
        "recall_ci_95": [0.753612, 0.990647],
        "has_empty_denominator": false,
        "passed": true
      },
      "passed": true
    }
  ],
  "overall_event_metrics": { ... },
  "identity_metrics": {
    "total_queries": 45,
    "known_queries": 25,
    "unknown_queries": 20,
    "correct_matches": 22,
    "false_accepts": 1,
    "true_rejects": 19,
    "missed_knowns": 2,
    "wrong_identities": 1,
    "known_recall": 0.88,
    "false_accept_rate": 0.05,
    "per_person": [ ... ],
    "has_empty_denominator": false,
    "sample_gate_passed": true,
    "threshold_passed": true,
    "passed": true
  },
  "gate_passed": true,
  "gate_details": {
    "all_productions_passed": true,
    "failed_productions": [],
    "identity_passed": true,
    "sample_gate_passed": true,
    "identity_threshold_passed": true,
    "overall_event_passed": true
  },
  "scored_at_iso": "2026-09-14T14:30:00Z",
  "report_sha256": "..."
}
```

---

## 3. 度量算法与异常判定规则

### 3.1 动作事件匹配（Event Matching）
- **时间中心与容差**：
  $$\text{center} = \lfloor \frac{\text{start\_ms} + \text{end\_ms}}{2} \rfloor$$
  若 $|\text{center}_{\text{pred}} - \text{center}_{\text{gt}}| \le \text{tolerance\_ms}$ 且 $\text{type}_{\text{pred}} == \text{type}_{\text{gt}}$，则视为有效候选匹配（默认 $\text{tolerance\_ms} = 1000\text{ms}$）。
- **贪心置信度去重**：
  预测事件按 `confidence` 从高到低排序。每个 GT 事件仅可被至多 1 个候选预测匹配（优先时间中心最接近者）。
  被匹配的预测计入 $TP$；未匹配的 GT 计入 $FN$；多余的预测（包括同一区间的重复多次预测）计入 $FP$。
- **逐来源判定**：
  $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}$$
  对于清单中每一个 `required_production`：
  若 $\text{Precision} < 0.85$ 或 $\text{Recall} < 0.85$ 或存在空分母，该生产来源直接标记 `passed = False`。
  **只要有任一生产来源未通过，整体门禁 `gate_passed` 即为 False**。

### 3.2 Wilson 95% 二项置信区间
对于 $n$ 次观测中命中 $k$ 次（$\hat{p} = k/n$，$z = 1.959964$）：
$$\text{CI}_{95} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
区间严格截断在 $[0.0, 1.0]$，并保留 6 位小数。

### 3.3 人脸身份度量与样本门禁
- **匹配分类**：
  - 若 GT `expected_person_id` 为已知人员：
    - 预测为相同人员：`correct` ($TP_{\text{id}}$)；
    - 预测为空：`missed_known`；
    - 预测为其他人员：`wrong_identity`。
  - 若 GT `expected_person_id` 为 None（未知人员/干扰项）：
    - 预测为空：`true_reject`；
    - 预测为任何人员：`false_accept` ($FP_{\text{id}}$)。
- **门禁指标**：
  $$\text{Known Recall} = \frac{\text{correct}}{\text{known\_count}} \ge 0.80$$
  $$\text{False Accept Rate (FAR)} = \frac{\text{false\_accept}}{\text{unknown\_count}} \le 0.05$$
- **样本量约束**：
  - $\text{known\_count} \ge \max(\text{known\_queries\_min}, \text{num\_people} \times \text{known\_queries\_per\_person\_min})$；
  - $\text{unknown\_count} \ge \text{unknown\_queries\_min}$；
  - 注册底库中的每一位人员，待测样本数均须 $\ge \text{known\_queries\_per\_person\_min}$（$\ge 2$）。

---

## 4. 边界防御与反例处理策略

| 反例场景 | 预期处理与防御机制 |
| :--- | :--- |
| **空分母（0 真实事件或 0 预测）** | `has_empty_denominator = True`，指标置为 0，该生产来源直接判定 `passed = False` |
| **重复事件预测** | 同一真值事件仅命中 1 个 TP，其余重复预测全部计为 FP，导致 Precision 严重受损并触发门禁拦截 |
| **视频切片遗漏** | 预测包缺少待测资产或真值缺少 heldout 资产时，抛出 `ScoringExecutionError` 阻断评分 |
| **来源污染或跨集合泄漏** | 预测包中出现不在 heldout 资产中的多余资产 ID 时，在验证阶段直接报错拦截 |
| **平均值掩盖失败** | 生产来源 A 达到 0.98，生产来源 B 为 0.75；即使加权平均 > 0.85，来源 B 亦一票否决整个门禁 |
| **样本量不足** | Known 样本不足 20 或某人仅有 1 个样本时，`sample_gate_passed = False` 拒绝放行 |
| **真值哈希篡改** | 解封真值与清单固化的 `truth_commitment_sha256` 不一致时，立即抛错终止 |
| **预测未封存或签名漂移** | 评分入口最先调用 `verify_noapple_sealed_predictions`，哈希漂移直接拦截在真值接触之前 |
| **角色越权（自审或混同）** | `scorer_id` 与策略声明不匹配，或由开发者/运行员兼任时，直接抛错拒绝评分 |
