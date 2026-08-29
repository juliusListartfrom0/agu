# TASK-0274 人脸身份识别交付清单

## P0：数据与安全边界

- [x] 已将更新标注图结构化为 17 个可登记唯一 `person_id`，并记录 `face-008=hand_not_person` 排除证据；Jacky/Daoyu/球星/科比/凯皇按用户补充位置入库，状态仍保留 `needs_review`。
- [ ] 确认每名球员的 `person_id`、display name、team/号码和授权/同意记录。
- [x] 已以合影建立 `single_image_bootstrap` 首版 gallery；17 个可登记 crop 均有 SHA-256，手部误检不入库。该 gallery 明确为 review-only，后续仍需每人 5–10 个独立补充样本。
- [ ] 建立登记集、目标视频、正式 held-out query 的来源隔离。
- [x] 已固化保留期限、相对删除路径、删除回执和日志脱敏规则的 hash-sealed policy contract；`retention-policy.template.json` 仍需业务负责人激活，未激活前不视为已满足授权/合规要求。

## P1：Gallery 生产

- [x] 生成 `agu.annotated-face-list.v1` 与独立 `agu.face-display-roster.v1`。
- [x] 生成 `agu.face-gallery.v1` 的单图 bootstrap 版本，锁定 YuNet/SFace 模型 ID、源 manifest hash 和 gallery SHA-256。
- [x] 完成重复 sample hash、模型一致性和 roster/gallery 源 hash 校验；当前可靠覆盖为 17/18，`face-008` 在 YuNet 0.60 安全阈值下无可用 embedding，已 fail-closed 保持 unknown/review_required。正式生产仍需补齐该头像、rights ledger 与独立 held-out gate。

## P2：真实视频识别

- [x] 使用 `BASKETBALL_FACE_GALLERY_PATH` 启用分段长视频识别。
- [x] 对 `/Users/ppt/Movies/2026-07-04 150151.mov` 执行严格首遍：只用合影 gallery，不回灌视频样本。
- [x] 输出 direct match、anchor propagation、unknown 三类结果；本轮 direct feature 8 条、anchor propagation 0 条，其他保持匿名或拒识。
- [x] 生成按球员的时间区间、置信度、框和拒识原因报告；报告只保留审计字段，不含 face embedding。
- [x] 生成匿名候选复核报告；当前 96 条拒识特征形成 15 个候选姓名组，仍标记 `review_only=true`，不自动晋升身份。
- [x] 生成逐轨迹人工决策模板 `analysis_outputs/task0274/candidate-decisions.template.json` 与 hash 封存命令；未填写前 96 条保持 `unresolved`。
- [x] 生成本地静态帧复核包 `analysis_outputs/task0274/review-pack/index.html`；仅展示证据并下载决策，不联网、不自动命名、不写入 gallery。
- [x] 修正长视频降采样跟踪下的复核帧对齐：优先使用候选框持久化的全局 `time_sec` 换算源视频帧，避免复核框落在错误位置；已重新生成 96 条复核证据。
- [x] 运行日志通过统一脱敏 helper 移除源路径、人脸 embedding、crop 和姓名值；策略审计与删除回执命令已提供，未执行真实删除。
- [x] 已实现 `scripts.build_face_gallery_from_review_decisions`：决策清单、首轮 gallery、候选复核、roster、视频和模型必须 hash/路径一致；只将 `confirmed` 且至少两条可靠样本的目标视频观察生成版本化 `review_only` gallery。
- [x] 已实现 `scripts.run_face_gallery_review_second_pass`：绑定首轮 gallery hash 与目标视频 SHA，复用缓存人脸特征生成不含 embedding 的姓名/时间段/拒识诊断报告。
- [ ] 对匿名高相似度候选完成人工复核后，运行上述构建器并执行第二遍离线诊断；产物仍不得直接晋升生产身份。
- [x] 复核包已生成 `manifest.webmanifest`/`service-worker.js`，并提供默认本机监听、显式 `--allow-lan` 的局域网 PWA 服务；不开发原生 iOS 签名包。

## P3：准确率门禁

- [ ] 封存独立已知/未知 query，避免目标视频回灌 gallery。
- [ ] 运行 `scripts.evaluate_face_gallery`，达到 20/20、每人至少 2 条、recall ≥ 0.80、false-accept ≤ 0.05。
- [ ] 通过后再做多机位、遮挡、镜头切换和长视频压力回放。
- [x] 已实现 `scripts.audit_face_gallery_release_gate`：未通过多样本、review-only、roster/source、权益就绪和 held-out 指标检查时，统一输出 `runtime_promotion_allowed=false`。

## Checkpoint

- [x] 无 Apple Developer Team、provisioning profile 或签名时，`.venv` CLI/FastAPI 可启动并完成一次任务。
- [x] 未通过独立验收时，产品状态保持 `review-only`，不对外宣称已完成球员识别。

## 本轮首遍结果

- 任务：`ae10fb92344a4713b6bb1a479d90cd58`，30 段、805.29 秒，运行约 491 秒。
- 直接命中：`Robert` 1 个时段、`高神` 4 个时段、`凯皇` 3 个时段；其余 14 名登记人本轮没有高质量直接人脸证据。
- 图库状态：17 人、`single_image_bootstrap`、`review_only=true`；`face-008` 手部误检继续排除。
- 证据文件：`analysis_outputs/task0274/first-pass-report.json`、`analysis_outputs/task0274/first-pass-status.json`。

## 数据就绪审计补充

- `analysis_outputs/task0274/data-readiness-audit.json` 已明确记录当前状态为 `ready=false`、`runtime_promotion_allowed=false`。
- 仓库中的历史多样本图库 `face_enrollment_candidates_july04_full` 来源清单包含目标 MOV 的 SHA-256；该图库属于目标视频回灌，已明确禁止用于 P3 或生产二遍。
- 当前合影图库与目标视频没有样本回灌，但仍缺 rights/consent ledger、多视角登记样本和独立 held-out query，因此正式准确率门禁不能通过。
- 已提供不含真实个人信息的 [rights-ledger.template.json](./rights-ledger.template.json)；填入真实授权、来源 hash 和标签复核记录后，再用 `scripts.audit_face_identity_data_readiness` 封存验证。
