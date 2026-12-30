---
name: agu-stat-audit
description: Reconcile an AGU event ledger, score gaps, disputed scoring and identities, player minutes or audit readiness. Use for 还差几分、剩余未决、统计对账、审核完成 and private report exports. Route raw video to agu-video-review.
---

# 核对篮球比赛账本

先读 `review_summary`，给出账本版本、已记分、终场对照、差额、实际覆盖和首要阻塞项。只有独立读到终场牌面时才传 final_score，顺序为主队、客队。每次涉及终场对照都传相同值。当前 `box_score` 中的 P 编号仅在该版本内有效，不作为账号 ID 或跨版本依据。旧版本的 `box_score` 和 `review_page` 可以在本地脚本中过滤，避免全量结果进入会话。

## 先核问题，再核全场

1. 得分争议先取 `score_gap_review`。看 before、after、known_makes、change、remaining 和接缝时间。按节和攻守方向校准牌面，检查回放、换边、计分延迟、罚球组和取消。两次读牌间缺片时列缺失范围、原片帧和可补材料。差额不生成事件，不拆给附近球员。计分表可以支持正式比分，不能证明录像中看到了动作。
2. `next_review` 可按 gap、pending、scoring、identity、unassigned、distance、outcome、duplicate、relationship、rotation、coverage 取证。先看高影响场景。多条待定动作可能对应同一现场。若一项缺证，可用 `note_review_task` 说明 waiting，继续其他项。用 include_deferred 查全部。标注只在本版生效，checked 不会清除 issues。
3. 用 `review_delta` 按需读少量 facts、history、windows、bindings 或 issues。跟进 next 到空，游标失效就从新摘要重定位。用 since 读指定版本后的变化。先查事件原片与版本，再按[原片技能](../agu-video-review/SKILL.md)独立复核。纯动作更正用 `revise_event`，撤销保留原 ID 和 void。身份更正用 `bind_actor`，同一人可有多条已证实轨迹。未绑定轨迹、未知球员、仅知球队分开列。
4. 用 links、checks、without_rebound、free_throws 和 sequences 检查助攻与命中、抢断与失误、盖帽与投失、篮板与首次控制。核对传球被断或投篮被封、死球、犯规与后续罚球、进攻方保留球权。自动分组和推定球权需回看。判罚按已确认规则编码，若取消且规则不算出手则保留 void 与判罚说明。不能凭旧说明文本批量改判。
5. 已确认投失但距离未知时只计总出手。球队有得分而身份未知时保留球队得分。分节核实已归人、未绑定、球队未归人、牌面与差额。缺失字段保留未知。阵容用 rotations 和赛钟核对，同片、同节、五位互异、无冲突且明确连续才累计。每队人时总和应为已分配赛钟的五倍。候选区间与未分配时长另列。
6. `export_review` 生成私有 HTML、CSV、JSON 与 SHA256SUMS。核对版本、摘要、独立复算差异、未审区间、证据位置、绑定及未决。旧报告未同步时从当前账本重新生成。完整性、分数对齐、个人归属、技术关系、计时、独立模型验收逐项报告。复算相同只验证算术与数据一致性。辅助结果固定 independent_acceptance_passed=false。未经明确授权不触发可选的 `agu-cloudbase-handoff` 交接。
