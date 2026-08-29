# TASK-0274 人脸身份识别交付方案

## 1. 结论

不需要 Apple Developer 授权或签名。AGU 已有可复用的本地链路：人脸特征提取、哈希封存的 `agu.face-gallery.v1`、gallery 匹配、跨分段身份图和 API 输出。交付重点是把用户的“姓名标注”转成受控的身份登记集，并用独立比赛片段完成验收。

本次附件适合作为“单张合影初始 gallery + 人工确认标注”的输入，但还不是结构化名单。更新图已将此前重复的“球星”标签之一改为“Adam”，姓名唯一性阻塞已解除；图片中的姓名文字仍需和头像框一一绑定，并以唯一 `person_id` 封存。目标 MOV 是 805.29 秒的 1920×1080 视频，AGU 已有同视频的历史诊断记录，但历史 gallery 曾与该视频同源，不能把历史命中数当作独立准确率。

部署形态采用：

```text
本地文件/局域网上传
        ↓
AGU FastAPI（.venv，CPU 或可选 MPS）
        ↓
球员检测 → 跟踪 → 人脸采样/embedding → gallery 匹配
        ↓
跨分段身份图 → 时间区间/框/姓名映射/unknown
        ↓
JSON、CSV、可选标注视频、本机浏览器或 PWA
```

如果必须在 iPhone/iPad 上使用，使用浏览器/PWA 调用局域网 AGU；不要做原生 iOS 安装包。原生 iOS 分发本身无法绕过 Apple 的签名和授权边界。

## 2. 现有能力复用与边界

| 能力 | 现状 | 本方案处理 |
| --- | --- | --- |
| 人脸检测/识别 | `app/analysis/face_identity.py` 已有 YuNet + SFace，FaceNet/VGGFace2 为 opt-in adapter | 保持 SFace 为默认；先不训练新模型 |
| 图库 | `app/analysis/face_gallery.py` 已有多 prototype、SHA-256、模型一致性、阈值和 margin 校验 | 增加用户 roster 显示名的隔离映射，不把姓名硬编码进 embedding |
| 长视频 | `app/analysis/service.py` 已在分段收集特征后匹配 gallery，并区分 direct match 与 anchor propagation | 继续复用；只允许相邻分段有新的高质量人脸证据时传播 |
| 跟踪 | AGU 已有 YOLO + ByteTrack/BoT-SORT 路径 | 不新增独立跟踪器，避免两套 track ID |
| 球衣信息 | 可作为同队/号码一致性辅助 | 只能校验或筛选，不能单独给人命名 |
| VLM | 可做动作/画面审计 | 不让 VLM 生成最终身份；模型输出只能作为 review evidence |

### 2.1 开源方案检索结果

| 方案 | 作用 | 许可证/部署观察 | 对本项目的决定 |
| --- | --- | --- | --- |
| OpenCV YuNet + SFace | 人脸检测、对齐、embedding、图库匹配 | OpenCV Zoo 为检测器和识别器分别提供模型目录与 LICENSE；本地 ONNX、CPU 友好 | **首选**，AGU 已经集成，不新增服务 |
| DeepFace | 统一封装多种人脸模型和视频示例 | Python 封装为 MIT，但官方明确说明外部模型的许可证各不相同 | 只用于离线对照，不替换 AGU 主链路 |
| FaceNet / `facenet-pytorch` | 512 维人脸 embedding | 代码与预训练权重/训练数据条款需分开审查；AGU 已有 opt-in adapter | 作为第二后端实验，不能默认推广 |
| CompreFace | Docker 化 REST 人脸识别服务 | 服务代码 Apache-2.0，适合独立部署，但引入 Docker、数据库和服务边界 | 不直接嵌入 AGU；若以后多项目共享，再做 adapter |
| FastReID | 全身/局部行人 ReID、遮挡和跨镜头补充 | 官方仓库 Apache-2.0；具体 checkpoint 和训练数据仍需单独审查 | 作为“脸不可见时的候选检索”，不能单独决定姓名 |
| GIF / Global ID Fusion | 面向体育广播的跨镜头全局 ID、ReID 和全局 linking | 官方仓库仍写明代码将逐步发布，依赖 CUDA/YOLOX/OC-SORT，数据访问也需单独确认 | 作为研究参考，不作为本次低风险落地依赖 |

开源能力评估结论：本次不需要重新开发基础人脸模型，也不需要 Apple 平台能力。AGU 自研/封装部分应集中在“标注图解析、唯一身份映射、hash 封存、视频时序聚合、拒识和审计输出”。OpenCV Zoo 的 [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 和 [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) 适合作为默认路径；[DeepFace](https://github.com/serengil/deepface) 虽然封装代码是 MIT，但其官方 README 也提醒外部模型条款需要分别核查；[CompreFace](https://github.com/exadel-inc/CompreFace) 适合作为独立 REST 服务而不是 AGU 内部依赖；[FastReID](https://github.com/JDAI-CV/fast-reid) 适合作为全身 ReID 候选生成器。GIF 的[官方仓库](https://github.com/Wojak27/GIF)明确面向体育身份连续性，但当前仍是研究代码路线，不宜直接承诺可生产集成。

## 3. 数据与身份登记流程

### 阶段 A：登记素材准备

建议的本地 roster 映射单独保存，gallery 只保存伪匿名 `person_id`：

```json
{
  "person_id": "player_001",
  "display_name": "姓名",
  "team_id": "team_a",
  "jersey_number": "23",
  "consent_ref": "local-ledger-001",
  "retention_until": "YYYY-MM-DD"
}
```

人脸样本建议覆盖正脸、轻微侧脸、不同灯光/距离和比赛状态；去掉重复帧、遮挡严重帧和无法确认归属的 crop。每个样本保存内容 SHA-256，原始人脸图片与姓名映射只留在本地受控目录。

本次图片处理建议增加一个一次性人工校准页面：显示原图、自动检测到的头像框和 OCR 候选文字，用户点击“头像框 → 姓名”完成确认。OCR 只负责提议文字，不能负责最终绑定；仍需检查中文姓名和文字偏离头像的情况。

### 阶段 B：构建 gallery

1. 从独立登记视频或图片抽取匿名 face candidates。
2. 人工确认 cluster 与姓名的一一对应关系。
3. 生成 `agu.annotated-face-list.v1`，要求 `benchmark_disjoint=true`。
4. 使用 `scripts.build_face_gallery` 生成 `agu.face-gallery.v1`。
5. 运行 roster coverage、样本 hash 唯一性、模型 ID、源文件 hash 和权限台账检查。
6. 另生成 `person_id → display_name` 的本地 roster 映射；服务返回 `person_id`，本地报告层再解析姓名，避免在日志中泄漏姓名。

现有目标视频匿名候选流程只能帮助发现“可能是同一人”的 cluster，不能直接晋升为 gallery。这样可避免目标视频自我注册造成看似很高、实际上泄漏的准确率。

### 阶段 C：比赛视频识别

1. 对视频做分段和采样，复用现有球员检测与跟踪。
2. 对每条球员 track 的上半身 crop 进行多帧人脸检测和 embedding。
3. 丢弃单帧、低质量、互相不一致的 face evidence；至少两个稳定样本才进入匹配。
4. 与 gallery 的多 prototype 做 cosine 比较，同时检查质量、相似度、runner-up margin、同队过滤和同段重复占用。
5. 通过的结果标记为 `face_gallery_direct_v1`；相邻分段只有新的同模型高质量人脸证据时才允许 `face_gallery_anchor_propagation_v1`。
6. 失败结果保留 `unknown` 及 `rejected_quality`、`rejected_threshold`、`rejected_model_mismatch`、`rejected_collision` 等原因。
7. 以时间区间聚合一个球员的出现记录，输出 JSON/CSV；需要时再生成带框标注视频。

正式发布前运行 `scripts.audit_face_gallery_release_gate`。该门禁要求
gallery 为非 review-only 的多样本版本、display roster 与 gallery 源 hash
和 person_id 完全一致、权益/数据就绪报告绑定同一登记源、以及独立
held-out evaluator 明确接受；门禁 receipt 只作为审计凭证，不会自动改写
运行时配置。任何 target-video review 或单图 bootstrap 都会 fail closed。

针对本次单图输入采用两遍策略：

1. **严格首遍**：只使用标注合影生成的 gallery，跑完整 MOV，输出确定命中、拒识和匿名候选，不使用比赛视频更新图库。
2. **人工复核后二遍**：对首遍的高相似度匿名候选做 review；只有用户明确确认后，才通过 `scripts.build_face_gallery_from_review_decisions` 将确认过的比赛帧生成新版本 review-only gallery，再用 `scripts.run_face_gallery_review_second_pass` 复用首轮缓存特征生成离线诊断报告。构建器绑定首轮 gallery、候选复核、决策清单、roster、视频 hash 和模型 ID，只消费 `confirmed` 观察且每人至少两个可靠样本。新 gallery 和诊断报告必须保留版本号、源视频 hash 和变更记录，不能覆盖首轮证据，也不能绕过 benchmark-disjoint/held-out 门禁晋升生产。

## 4. 开源能力评估

- **默认：OpenCV YuNet + SFace**。AGU 已经封装，适合本地离线、CPU/MPS 可配置和模型路径外置。OpenCV Zoo 的 YuNet/SFace demo 与模型目录提供单独的 LICENSE 文件；模型发布前仍需把代码、模型权重和训练数据条款分别登记，不把“代码开源”直接等同于“权重可任意再分发”。OpenCV 的模型报告说明其模型收集时考虑了可用许可证，但 AGU 仍以具体模型目录的当前条款为准。
- **可选：FaceNet/VGGFace2**。AGU 已有显式 opt-in 的 `facenet_pytorch` adapter，但其预训练权重来自 VGGFace2/CASIA-Webface，且不应由 AGU 自动下载或随仓库再分发；仅在确认包、权重和数据条款后用于本地对照。它不能因为开发集分数高就直接替换默认后端。
- **不作为默认：InsightFace 公共预训练模型**。官方说明代码与预训练模型条款不同，公共模型通常限非商业研究；如果 AGU 面向开源/商业发布，除非拿到额外模型授权，否则不纳入默认交付。
- **跟踪/视频 IO**：继续复用 AGU 现有 YOLO、ByteTrack/BoT-SORT、OpenCV 和本地视频路径策略，不为人脸功能再引入新的重型服务。
- **自研边界**：AGU 自研的是 schema、权限/来源台账、hash 封存、阈值与拒识策略、跨分段身份图和可审计输出；不自研基础检测/识别网络。

## 5. 实施任务与依赖

### M1：数据契约与安全边界（先做）

- 固定 roster、annotated face list、rights ledger、gallery、query artifact 的字段和 hash 关系。
- 增加姓名映射隔离、保留/删除机制、敏感字段脱敏日志规则。当前已提供
  `agu.face-identity-retention-policy.v1`、模板和校验/封存脚本；策略默认是
  `proposed`，必须由业务负责人确认后改为 `active`，AGU 不把模板存在视为授权完成。
- 输入视频限制大小、格式、路径根目录；禁止任意 URL、任意路径和第三方人脸上传。

验收：伪造 hash、重复样本、同源 query、缺权限台账、路径越界均 fail closed；日志不得包含
embedding、crop、姓名或源路径；删除 roster 后报告无法解析姓名但仍可保留匿名统计。

策略封存与审计：

```bash
.venv/bin/python scripts/seal_face_identity_retention_policy.py \
  --input docs/specs/TASK-0274-face-identity-delivery-plan/retention-policy.template.json \
  --output analysis_outputs/face_identity/retention-policy.json
.venv/bin/python scripts/audit_face_identity_retention_policy.py \
  --policy analysis_outputs/face_identity/retention-policy.json \
  --output analysis_outputs/face_identity/retention-policy-audit.json
```

封存命令只写 hash，不执行删除；实际删除应由受控运维流程按相对路径移动到回收区、
保留删除回执后再清理。当前模板状态为 `proposed`，所以审计会保留
`policy_requires_owner_activation`，不会伪造“已合规”结论。

### M2：登记与 gallery 生产

- 新增“标注图 → 头像 bbox/姓名映射”的人工确认步骤，输出 `agu.annotated-roster-image.v1`，再转换为现有 `agu.annotated-face-list.v1`。
- 复用 `scripts.build_face_enrollment_candidates`、审核脚本和 `scripts.build_face_gallery`。
- 完成每人多场景样本与 roster coverage。
- 生成 gallery 和 roster manifest，锁定模型路径/模型 ID/阈值版本。

验收：首遍单图 gallery 每个确认头像至少有一个有效 embedding；增强版 gallery 每人至少 10 个推荐样本、至少 2 个独立场景；gallery 可加载，所有样本 hash 唯一，模型 ID 一致。

### M3：比赛视频批处理和姓名输出

- 复用 `/api/v1/analysis/run` 的 `segmented_analysis=true` 与 `BASKETBALL_FACE_GALLERY_PATH`。
- 保持 direct match、anchor propagation、anonymous 三类身份来源可区分。
- 增加本地报告层将 `person_id` 映射为 display name，并输出时间区间/框/置信度/拒识原因。

验收：同一球员跨分段不重复命名；同段两条 track 争用同一人时至少一条被拒；未见清晰人脸的球员保持 unknown。

### M4：独立准确率验收

- 从独立比赛视频抽取已知/未知 query，隐藏标签后封存。
- 运行 `scripts.evaluate_face_gallery`，不在 held-out 上调阈值。
- 通过后再进行长视频压力、不同机位和遮挡场景验收。

验收：达到仓库默认 `20 known + 20 unknown`、每人至少 2 个 query、known recall ≥ 0.80、false-accept ≤ 0.05；若未达到，交付为 review-only，不宣称“已准确识别”。

### M5：无 Apple 签名部署

- 首选 `127.0.0.1` FastAPI + 本地浏览器；复核包自带 manifest/service worker，需要手机查看时使用显式 `--allow-lan` 的局域网网页/PWA 服务，不开发原生 iOS 包。
- 批处理使用 `.venv/bin/python` 和 CLI；服务器可迁移到 Linux/NVIDIA，不绑定 Apple 框架。
- Mac 上不制作原生 app bundle；从 Terminal 启动服务即可。

验收：无 Developer Team、无 provisioning profile、无 code signing 时，健康检查、任务创建、任务查询、完整批处理仍可运行。

## 6. 风险与控制

| 风险 | 控制 |
| --- | --- |
| 小脸、背身、遮挡、镜头切换导致漏识别 | 多帧采样、分段重叠、gallery 多 prototype；无面部证据就 unknown |
| 两名球员外观相似或阈值过松造成误认 | runner-up margin、同队过滤、同段冲突、未知类 query；优先控制 false accept |
| 目标视频自我注册造成数据泄漏 | target-video review-only 模式与 benchmark-disjoint gate |
| 姓名/人脸数据泄露 | 姓名映射与 embedding 分离、最小权限、加密磁盘/访问控制、TTL、删除/导出路径、禁止日志和第三方发送 |
| 模型权重许可证不清 | 默认使用已审计的 OpenCV 路径；FaceNet/InsightFace 保持 opt-in 或拒绝，发布前做逐权重清单 |
| 用户期待“所有画面都能识别” | 报告 direct/propagated/unknown 三类结果和证据；先做独立验收再承诺准确率 |
| 想做原生 iOS 客户端 | 改用浏览器/PWA；原生 iOS 分发无法绕开 Apple 签名边界 |

## 7. 当前 AGU 基线与交付判断

当前代码已经完成 gallery 接入和长视频身份图 wiring，但现有运行记录只能证明本地链路与拒识逻辑，不代表独立真实比赛准确率。正式交付前必须补齐：

1. 用户授权的、与目标比赛独立的登记集；
2. 每人多场景样本与姓名映射台账；
3. 独立已知/未知 query 与隐藏标签；
4. model/weight/license 清单；
5. 通过默认准确率门槛后的真实视频回放。

## 参考上下文

- AGU Wiki：`agu-face-gallery-long-video-2026-08-22`、`agu-full-gallery-vlm-run-2026-08-22`、`agu`。
- 代码：`app/analysis/face_identity.py`、`app/analysis/face_gallery.py`、`app/analysis/service.py`、`app/config.py`。
- 文档：`README.md`、`docs/api.md`、`docs/harness/WORKFLOW.md`。
- OpenCV Zoo：[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)。
- FaceNet PyTorch：[官方仓库](https://github.com/timesler/facenet-pytorch)。
- InsightFace：[官方许可说明](https://github.com/deepinsight/insightface/blob/master/server/LICENSING.md)。
