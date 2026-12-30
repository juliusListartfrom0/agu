---
name: agu-cloudbase-handoff
description: Prepare AGU basketball results for CloudBase, distinguish private draft sync from publication, and verify a requested release or rollback. Use for data handoff and release planning.
---

# CloudBase 比赛结果交接

先确认请求属于本地预览、私有草稿、正式发布或版本回退。核对当前工具、目标环境和已部署契约。独立交接服务默认关闭。先确认工具可见且云函数已部署并获授权。使用 find_matches 确认候选，match_roster 只读指定场次的候选 ID 与昵称，不能据此确认出场。save_private_draft 仅写私有草稿，preview_changes 只读。正式发布需完整覆盖证明、明确授权、当前预览摘要及唯一请求 ID。publish_game 超时先调 read_receipt。rollback_revision 必须另有明确授权。不要使用通用写入绕过限制。

## 区分复核、预览与发布

- 从同一版本的 `review_summary`、`review_delta` 与已校验的本地导出取最小差异。核对原片摘要、覆盖、分节、终场差额、未决、轨迹绑定和独立复算。等待补证、草稿未收尾、重审中或只有抽样的窗口不能作为审核完成依据。
- 不将本地证据包直接交给线上服务。报告中的 P 开头代号仅供本次导出内核对，不能当作项目 playerId。分开验证球队总分、实名归属、比赛详情与球员历史。出现同名、候选阵容、账号拼写差异或旧版本，先回到本地证据。
- 仅要求代码推送、复核或方案验证时，限于本地材料、合成测试和明确授权的代码仓。云端权限不能从模型能力、插件已安装或 Git 推送授权推导。

## 本地预览

- 读取有效修订和[统计复核结果](../agu-stat-audit/SKILL.md)。对照可见比赛、来源摘要和已确认球员，报告检索范围及疑似重复。区分已有比赛修订和新比赛。
- 列出比赛日期、分节比分、五项展示值、球员关联、出场状态、受影响行与原版本。保留未知、原有星级、队长、分队和 MVP。小程序工程可用时按其 basketball-results-handoff 技能验证展示契约。
- 未获写入授权时交付差异和未决项。仅获草稿授权时限定在私有空间。原片、脸部样本、凭据和本机路径留在授权边界内。

## 已授权的云端操作

- 写入前核对目标环境、比赛、版本、权限和幂等标识。保存草稿须验证实际版本与覆盖。草稿不影响正式战绩。未部署或契约不明时保留本地交接包，明确未写云端。
- 正式发布通过已核实的受控写入路径，同时维护 `matches.playerStats` 与 `player_match_stats`。保持 `played: false` 排除，避免新增重复索引。回退只恢复目标版本所变字段，若发生后续更改则重新核对。
- 超时或断线先按请求标识回读，版本冲突停止覆盖。区分提交成功、回读一致、展示验证三个结果。核对比赛详情、球员历史、匿名行及未参赛者。报告实际修改项、修订标识和未验证部分。
