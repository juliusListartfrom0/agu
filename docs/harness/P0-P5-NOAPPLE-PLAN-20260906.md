# AGU 无 Apple 授权依赖后续计划（noapple-v1）

日期：2026-09-06。状态：**T1 定义层已实现；P2N–P5N 尚未通过验收**。
用户授权：允许重拟无 Apple 授权依赖路线，同时保留独立数据和准确率验收要求。
决策依据：[ADR-001](../decisions/001-noapple-evidence-route.md)。
任务唯一执行清单：[TASK-0276 todo](../specs/TASK-0276-noapple-evidence-plan/todo.md)。

## 1. 范围和历史边界

- P0 的仓库整理、Python 3.12 迁移及本地验证成果保留；P1 sealed 审查只覆盖
  `46c35e6`，不自动覆盖本次或未来实现。完整计划仍未完成。
- [原计划](P0-P5-EXECUTION-PLAN.md)及其 sealed 证据保持原义。
  旧 P2 平台门禁不标绿；旧 P3/P4 不因本计划而获得执行权限。
- 本路线不申请 Apple Developer 账号、entitlement、证书、provisioning profile、
  系统扩展或原生 App 签名；不要求关闭 SIP 或提升 Mac 安全权限。
- AGU 仍是 Python/FastAPI 分析组件；本机唯一 `.venv` 使用 Python 3.12。
  Linux 镜像在自己的项目根创建 `.venv`，不复制 Mac 二进制环境，不引入 Rust/BFF。
- 本文件最初交付规划；后续 T1 已实现的字段见
  [策略契约](../specs/TASK-0276-noapple-evidence-plan/t1-policy-contract.md)。
  后续已增加 [T2 合成资源探针](../specs/TASK-0276-noapple-evidence-plan/t2-resource-probe.md)。
  正式运行器、授权和评分文件仍属拟建，不代表当前 API 已支持。

## 2. 新旧阶段对应

| 阶段 | 新路线交付 | 完成证据 |
| --- | --- | --- |
| P2N 隔离与独立性 | 受控 Linux runner、隔离配置、无标签输入、独立保管真值 | 真实隔离攻击测试、受信任运行器报告、输入/镜像/配置摘要、独立审查 |
| P3N 冻结与单次授权 | 固定代码、模型、数据划分、阈值、匹配规则、run ID 和操作预算 | 独立复核后的精确 hash 授权；先封存且不可由 worker 修改 |
| P4N 一次受控执行 | 无标签推理 → 封存预测 → 独立评分 | 唯一成功或失败终态、所有必要产物的 hash 与真实运行资源记录 |
| P5N 产品验收 | 合法独立数据、事件与身份各自达标、独立 VLM、服务回归 | 逐来源/逐能力报告；全部门禁通过后另行批准发布 |

顺序：P2N → P3N → P4N → P5N。独立数据收集可与 P2N 并行，但不能在数据不足时
用模拟输入替代正式验收。所有阶段都有自己的版本号、审查及回滚点。

## 3. 可复用开源能力评估

以下为 2026-09-06 一手文档核对；实现前再冻结实际版本、制品摘要和许可证清单。

| 能力 | 选择与许可证 | AGU 用法与 fallback |
| --- | --- | --- |
| Linux OCI 运行器 | [Podman](https://podman.io/docs/installation)，[Apache-2.0](https://github.com/podman-container-tools/podman/blob/main/LICENSE) | 首选；Mac 通过 Linux VM 运行。若不可用，改用受控 Linux 主机；否则正式验收受阻 |
| Mac Linux 环境备选 | [Colima](https://github.com/abiosoft/colima)，MIT | 仅替换 runner adapter；不要求 Docker Desktop 订阅，不自动切换或安装 |
| 低层 Linux 沙箱 | [bubblewrap](https://github.com/containers/bubblewrap)，LGPL-2.1 项目 | 暂不选为首版；上游明确安全性取决于调用方策略，不能单独当成安全证明 |
| 编排、校验、评分 | 仓库现有 Python、Pydantic、pytest、hash/原子发布工具 | 复用经审查的通用机制，保留现有许可证；新策略使用新命名空间，不松绑旧授权 |
| 感知与独立 VLM | 保留现有 detector/tracker/模型 adapter | 不因换平台重写模型；代码、权重、训练数据及媒体权利分别审查，不因仓库开源推断权重可商用 |

Podman 的只读根、网络模式、capabilities、seccomp 和 no-new-privileges 由其
[运行文档](https://docs.podman.io/en/latest/markdown/podman-run.1.html)提供。
特别注意：Podman Machine 的默认宿主目录挂载可能包含用户主目录；必须显式消除
宽泛共享，并检查实际挂载，不可只看容器命令。
见 [Machine 初始化文档](https://docs.podman.io/en/latest/markdown/podman-machine-init.1.html)。

最初规划时 shell 未找到 `podman`、`colima`、`limactl`，当轮未安装 VM。
后续用户授权创建本机 VM；实际状态见 T2 记录，不回写最初规划为当时已可用。

## 4. P2N：隔离与信任模型

1. **角色分离**：开发者可见 train/dev；独立保管人掌握 held-out 真值及标签承诺；
   runner 管理员管理冻结镜像和运行记录；评分者在预测封存后比较真值。
   独立评审者不得兼任本轮模型/阈值调参者。用户可任命人员，不由模型虚构身份。
2. **双重最小挂载**：VM 和容器都只接收冻结镜像、模型、无标签查询包及有限输出区；
   禁止宿主主目录、项目全仓、.env、聊天记录、标签、开发缓存和运行器控制 socket。
   真值不进入预测 VM；清除文件名、EXIF、路径、附带 JSON 中的答案泄漏。
3. **执行限制**：Linux 非特权用户、只读根、只读输入、禁网、移除 capabilities、
   no-new-privileges、审查后的 seccomp；固定私有临时区、输出区、超时、PID/内存/磁盘限额。
   CPU 为验收基线，Linux VM 不假定支持 Mac MPS；GPU 后端需单独冻结与验证。
4. **证据限制**：管理员在 worker 外记录镜像、挂载、隔离设置、退出码、资源限制和
   输入/输出摘要；真值 hash 用带独立保管随机盐的承诺或封存容器，避免低熵标签猜测。
   SHA-256 证明字节绑定，不证明作者独立；需保管人可验证的确认或独立控制的签名密钥。
   该签名是普通证据签名，不是 Apple 代码签名，worker 不得访问密钥。
5. **真实反例测试**：读取宿主秘密 canary、真值路径、越界 symlink、继承 FD、网络、
   控制 socket、修改输入/策略、残留子进程、资源超限均应拒绝或使本轮失败。
   worker 自报 `isolated=true`、仅 hash 匹配或单元测试通过都不能替代这些真实测试。

信任边界是受控宿主/VM/运行器管理员；不声称抵抗管理员串通、未知内核逃逸或提供
逐 syscall 的外部认证。若实际挂载、日志来源、角色分离或资源限制无法验证，P2N 不通过；
不得默默退化成 Python 子进程正式验收。

## 5. 独立数据和提交方式

先交一个**无敏感样本的清单**，确认路径和角色后再由保管人传输必要原件；不把盲测
答案贴到开发对话里，也不把媒体、姓名或生物特征放进 Git/Wiki。以下是交接内容，
不是已实现的新 JSON schema：

- `rights-ledger`：每个来源的 owner/source ID、来源说明、使用依据、允许用途、
  保留期限、删除责任人、媒体 hash；无法确认权利时保持不可用于正式验收。
- `split-manifest`：train/dev/enrollment/held-out 的 source/game/session ID 和
  文件 hash。以完整比赛/制作来源/采集场次分组，检查同场、转码、近重复和重叠片段；
  不用随机相邻帧制造独立测试。身份登记和查询可以是相同人员，但必须不同采集场次。
- `human-decisions`：由真实复核者填写样本 ID、决策（含 unknown/uncertain）、
  reviewer ID、时间、所依据素材 hash、版本和封存确认；冲突需独立复核。
  工具可以验证封存，不能代替人填写标签。开发视频人工纠正只能进入 development/review。
- `held-out-query`：独立比赛的连续原始视频，含正例、困难负例、遮挡、未知人员；
  模型只得到匿名查询和允许的登记集。真值及盐由保管人单独保留。
- `truth-seal`：预测前冻结真值版本/承诺/覆盖范围。预测封存后评分者获得真值；
  不能把 VLM 输出、自动检测结果或模型生成的人工标签当作独立真值。

身份沿用已有最低样本门禁：known ≥20、unknown ≥20、每位登记人 known query ≥2；
因此 known 实际下限为 `max(20, 2 × 登记人数)`。这是可运行下限，不代表充分统计效力。
登记建议每人 5–10 张有效独立样本且覆盖不同姿态/场次；不从 held-out 回灌登记图库。
正式事件样本数、连续标注时长、来源数量和各类正负支持量须在看预测前写入协议；
不够就报告样本不足，不能声称达到产品级准确率。

## 6. P3N–P4N：冻结、执行和重跑纪律

P3N 绑定 code SHA、依赖锁、镜像 digest、模型/权重 SHA、数据 split 和真值承诺、
预处理 v3、设备、种子、阈值、事件类别/匹配时间容差、评分代码、来源清单、样本量、
单次 run ID、资源预算、操作清单、输出目的地及 P2N/独立审查 receipt。
阈值只从 train/dev 选定。新策略实现须先取得 exact-SHA 独立 Critical=0/Required=0 审查。

P4N 严格执行：校验授权 → 无标签预测 → 外部封存预测摘要 → 独立评分 →
发布一个不可覆盖的成功/失败终态。每次 run 仅消费一次；失败也留痕，不得覆盖旧终态。
输入和策略不变的技术重试也需新的明确授权并关联旧失败；看过分数再调参会污染该 held-out，
后续需新独立留出集。新报告命名空间为 `noapple-v1`，不写入旧 `verified_result_v2`。

## 7. P5N：保留的验收门槛

- **事件检测**：每个必需 production/source 的 precision ≥0.85 **且** recall ≥0.85；
  若按事件类型发布，还需预先定义相应逐类别门禁。先冻结匹配规则；TP/FP/FN、支持量、
  各来源结果及置信区间全部报告。汇总平均不能抵消某一来源失败。
- **拒绝与漏报**：本应检出的正例被拒绝/unknown 计入 recall 分母；排除项必须在
  预测前由独立标注确定并报告。分母为零或证据不足为不可计算/未通过，不算 100%。
- **身份识别**：独立于事件评分，保留 known recall ≥0.80、unknown false-accept rate
  ≤0.05 及已有样本量门禁，同时报告错误命名、precision、coverage 和逐人指标。
  直接身份 precision ≥0.95 仍是产品强化目标，需上线前冻结为正式规则，不能谎称
  当前 evaluator 已强制执行。传播匹配和直接匹配分列，不能用高事件准确率代替身份准确率。
- **独立 VLM**：独立于候选生成、阈值调参和人工真值；冻结模型、权重、prompt、
  clip 采样、JSON schema、覆盖清单及冲突裁决规则。预测之前不给标签或候选答案，
  冲突由独立人工按原始视频裁决。无模型、资源不足、输出不合法或闭环缺失均保持未通过。
- **产品回归**：API/schema/v3/CLI、异步查询、长视频资源限制及失败恢复通过；
  测试集通过与真实数据准确率通过分别记录。全部证据齐备后再签发发布批准，
  不能单靠 `noapple` 配置或一次成功任务自动启用生产。

## 8. AGU 自研/封装边界与配置

只自研领域协议、已有来源/人工决策的验证、runner adapter、一次性 run ledger、
独立评分和发布门禁；现成 OCI 工具不懂 AGU 的来源、阈值与 receipt 契约，因此需要
薄封装，而不是自研内核/虚拟机。新代码按项目 Python 组织，不把外部 CLI 细节渗入分析服务。

拟议配置通过 `app/config.py` 的 `BASKETBALL_` 统一读取：`EVIDENCE_POLICY`、
`EVAL_RUNNER_BACKEND`、`EVAL_IMAGE_DIGEST`、`EVAL_INPUT_ROOT`、`EVAL_OUTPUT_ROOT`、
`EVAL_TIMEOUT_SECONDS`、`EVAL_MEMORY_MB`、`EVAL_PIDS_LIMIT`。正式启用时需同时更新
`.env.example`、README/API；密钥位置和评分侧真值配置不得传入预测 worker。
默认不启用正式验收；没有 provider、权利、数据或授权时 fail closed。

## 9. 执行和验证安排

先完成协议与小型无模型隔离验证，再构建数据交接/冻结入口，之后才安排正式推理。
不在方案阶段承诺训练成功或产品准确率；工期受独立人员、数据量和 Linux 资源约束。
按 [任务清单](../specs/TASK-0276-noapple-evidence-plan/todo.md)拆分小批次，每批独立分支、
审查和验证；push、merge 和正式数据运行不由本次重拟自动触发。

现有回归命令：`.venv/bin/python scripts/verify_harness.py`；实现阶段按影响运行
`.venv/bin/python -m pytest` 及 `docs/harness/LOCAL-SERVICE-CURL-HOOK.md`。
新增隔离验收必须在真实 Linux runner 上测试；缺环境应明确失败/受阻，不能 skip 后标绿。

Wiki 上下文：`agu-current-state`、`agu-roadmap-and-stage1-face-identity-2026-08-29`、
迁移日志；当前代码及 sealed repo 记录优先于 Wiki 的历史推断。

## 10. 本轮规划验证

- Harness 结构检查和 `git diff --check` 通过；三个新增文档的七个相对链接可解析。
- 仅规划/导航变更，未改 README/API/config/runtime；不重复完整 pytest 或服务 curl。
  该规划轮次没有验证新 Linux runner；实现状态以任务清单为准。
- Wiki hook 已更新当前状态、导航和日志；lint 仍有原有的两项未知标签错误与八项警告，
  无关页面未整改，不将 Wiki lint 描述为通过。
