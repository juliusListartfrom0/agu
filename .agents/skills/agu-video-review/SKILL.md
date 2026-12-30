---
name: agu-video-review
description: Review authorized basketball footage, resume an interrupted AGU session, identify players or extract possession evidence with Codex. Use for 看比赛录像、续看、找球员、核判罚. For ledger-only disputes use agu-stat-audit.
---

# 用原片复核一段比赛

先确认用户要盘点、判断某个动作、续跑还是复核整场。盘点只列清单。使用用户指定的模型，按当前工具实际支持的图像、声音和本地读片能力执行。把多个时点和不同来源的线索放在一起判断。先确认实际收到哪些帧、哪些声音、能否对应到原片。授权仅限本地时，不向会上传文件的工具传入路径、图像、声音或身份资料。

## 选择起点

- 已有场次先用 `review_summary` 核对 game、rules、manifest_sha256、revision、last_submission 和 latest_checkpoint。旧报告落后时从账本生成新报告。用 `resume_review` 回读一个草稿，按 previous 可回溯。请求号匹配当前草稿且租约有效时才拿回 claim。过期就按 source 和 start 重新领取，检查是否已有他人提交。不要重放整段会话或加载整批图片。
- 新场次用 `list_media`、`create_game` 和 `index_video`，给每片唯一 ordinal，按赛钟与原片划 period。核对字节、摘要、PTS、总帧及首尾。检查同动作重编码、练习、回放和集锦，排除时写 exclude_reason。来源不全、缺原始校验值或时钟不可信时写明范围。轮询 `index_status`，遇到 complete、failed 或 cancelled 停止轮询。失败时检查原片和目录，重启只补未登记作业。
- 用 `next_review` 每次取约 5 项。全场任务还要顺序补 `kind=coverage`，检查候选外时段。`claim_window` 返回空也可能因租约占用。已交窗口用 `reopen_completed_claim` 显式重审，旧版继续可查。工具缺失时先查当前插件版本，可在授权的本地进程中过滤旧版分页，保留原账本。

## 一次解决一个问题

1. 按原片半开帧区间 [start,stop) 先取一张 `evidence_preview`。优先挑动作前、动作中、结果和下一次控制。镜头移动时重新选 crop。用 `evidence_detail` 补连续画面或独立原声，长任务通过 job 查进度。检查 PTS、time_base、offset_seconds 和 recorded_samples。静音视频或音轨空洞不能证明没有哨声。`locate_frame` 输入从原片首帧起的秒数。
2. 先独立判断动作，再比对旧版。球是否离手、是否穿网、是否有效、哪队首先控制分别判断。对照裁判手势、哨声、计分延迟和后续发球，保留能推翻结论的反例。跨窗动作只登记在锚点所属主窗口。拍摄时间差不能直接换算成赛钟缺失。
3. 场上标记先按场次、球队和轨迹区分。记录号码可见帧、遮挡、换边、换衣和共现冲突。`identity_candidates` 比较球衣、时间与已有绑定。同号、单帧相似或名单匹配都不足以确认。独立确认后才 `bind_actor`，先查是否已绑定。不要重复登记照片或传递人脸向量。
4. 每个争议动作或约 30–60 秒比赛内容用 `save_checkpoint` 记录本批 viewed、crop、listened、facts、carry 和 next_frame。写明上一次控制与跨窗未完动作。首次 previous=0，后续传最新 checkpoint。每次新草稿用新 request_id，重试保持原号与正文。草稿不入账。主窗口提交前取 `evidence_clip` 的 SHA。
5. `submit_window` 传真实 origin、reviewer、reads、facts 和 expected_checkpoint。reads 只含实际判读的不同原片帧。漏看、遮挡未判或取片失败保留 uncertain。只有整窗逐帧覆盖且确无事件才用 empty。仅补帧或改少数动作可 `submit_patch`，同时核对 prior_submission 和全部非撤销事件版本。补丁保留 uncertain，禁止用样本数推定连续观看。

## 中断与交付

- 写入超时先用 `review_receipt` 查原 claim，再回读 `review_delta`。冲突时取新版本核对。切片失败先查心跳，不因摘要压缩或占用高就杀进程。用 `review_health` 区分作业进展和宿主信号。无宿主指标时控制每批图片和动作数量。接续只需场次、版本、草稿请求号和下一未判范围。
- 分开报告已解码、实际抽样、满足连续读帧声明、仍未覆盖和原片缺失。每项争议给出最短可定位片段与所缺证据。按[统计复核](../agu-stat-audit/SKILL.md)复算。自主模型盲测排除旧表和会话判断。默认只在本地交付，涉及同步或发布时先按可选的 `agu-cloudbase-handoff` 技能核定授权。
