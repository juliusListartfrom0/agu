# T2 合成 VM／输入隔离探针

## W1–W3：范围、依据与进入条件

沿用已授权 noapple-v1 计划和外置盘 VM；上下文来自 Wiki `agu-current-state`、
TASK-0276 todo 与 `t2-resource-probe.md`。本批验证原计划的 VM/输入/越界路径子项，
不是将完整 T2 重定义成子项。可信本机管理员、可信 Podman profile/镜像和内核是前提。
不读取用户媒体/真值，不自填独立角色，不申请 Apple 账号/entitlement 或更改系统权限。

可复用开源能力评估：已有 Podman 6.1.1（Apache-2.0）负责 VM、SSH、OCI 挂载和
进程隔离；现有 Alpine/BusyBox 镜像只执行固定合成 shell 负载。无新增依赖或权重。
AGU 自研/封装边界：仅编排合成文件、严格检查实际挂载/输出/摘要和清理，复用现有
资源探针的 bounded command / cancellation / ownership helpers；不是新的沙箱实现。
Podman 不可用或证据畸形必须失败，不能改为宿主执行攻击负载或放宽既有零挂载资源校验。

验收条件：

1. 宿主生成的小型合成 canary 确实可读；VM 实际无 virtiofs/9p、配置 Mounts 为空，
   无 USB 直通，VM 无法读取该宿主路径。用实际继承 FD 测试验证命令 helper 关闭该 FD。
2. VM 中独占生成输入、策略、外部 canary 和指向它的 symlink；只把输入目录绑定到
   `/input`，必须精确只读挂载。负载能读输入/策略，不能改写/新建/删除它们，也不能
   读取 VM 外部 canary、越界 symlink 或目录穿越；前后外部 SHA-256 必须一致。
3. 每步有限时/输出上限；正常取消清理，未确认远端创建时保留精确核对信息。
   先认证对象/目录归属再清理；不递归删除未知树，不覆盖历史报告。任何失败均不得准入。

程序只记录受测路径的隔离，不证明所有秘密路径都安全。控制 socket 连接攻击、
完整网络攻击、SIGKILL/宿主崩溃持久恢复、seccomp 规则独立审查和人员独立性仍需后续。
不得以“不存在的 socket 连接失败”或未经正控的读取失败充当完整攻击证据。

## 实施分步与验证

- S1（依赖上轮资源 helper）：新 `scripts/probe_noapple_isolation.py` 与
  `tests/test_noapple_isolation.py`，先 RED：错误 VM 状态/共享挂载、畸形容器挂载、
  错误所有权、失败输出与不确定清理；再实现纯校验与编排。
- S2（依赖 S1）：Settings 增加默认空的 `eval_probe_machine_name` 和
  `eval_probe_scratch_root`，同步 `.env.example`、README/API；复用已有 executable、
  image ID 和新文件 report path。scratch root 必须为操作者指定的已存在目录。
- S3（依赖 S2）：指定外置盘/运行中 VM 的真实合成验证，保留失败记录；
  fresh-context 工程复核、聚焦 pytest、全量 pytest、Ruff/mypy/Harness 和服务 curl hook。
  只有以上证据齐备才勾选这个子项，完整 T2 和 Checkpoint A 仍未完成。

预期命令：`.venv/bin/python -m scripts.probe_noapple_isolation`，无配置时失败。
JSON 为独立 `agu.noapple-isolation-probe.v1` 合成诊断；无论结果如何，
`production_capability=false`、`p2n_ready=false`。不是数据运行授权或持久运行台账。

官方依据：[Podman run](https://docs.podman.io/en/latest/markdown/podman-run.1.html)。
远程 bind 源在 VM 而非 Mac；因此合成输入在 VM 内新建，不共享或复制宿主项目。

## W4–W5：实现、失败与工程复核

默认空配置拒绝运行。宿主 scratch 只创建本轮随机目录和一个合成文件；VM 在
root-owned sticky `/var/tmp` 下独占创建 0700 父目录，输入叶目录 0777、两个文件
0666，使只读拒绝不能仅靠 Unix 文件权限解释。挂载使用 SELinux private relabel，
仅针对本次新建输入树；不 relabel 系统文件，不关闭 SELinux。

Podman `--mount` 返回的完整 Binds 与 Mounts 都需精确匹配。其默认 rbind 仅用于
本轮新建、由可信控制器掌握且无额外子挂载的合成目录；本脚本不支持任意现成输入树。
独立校验完唯一 bind 后，在副本上复用原资源检查；原始证据保留，原零挂载校验不变。

实机失败记录全部保留，未覆盖：

- attempt01–02 暴露初版对 Binds/rbind 表示的错误假设；加入实机字段并先复现测试。
- attempt03–04 的负载实际输出 `BASELINE_PASS / ISOLATION_PASS`，但后置校验失败：
  Podman 6.1.1 应用私有标签后会消耗 `Z`。启动前仍要求 Z；仅启动后的同一容器可接受
  已消耗状态，ro、源/目标和其他选项仍精确匹配。依据
  [6.1.1 上游处理代码](https://raw.githubusercontent.com/podman-container-tools/podman/v6.1.1/libpod/container_internal_common.go)。
- 初次 fresh-context 工程审查提出三项有效问题，均补失败回归后修复：报告目的地在
  远端执行前 O_EXCL 预留，写入/flush 失败仍打印核对信息；findmnt 改为严格 JSON
  库存和本地/pseudo FS 白名单，拒绝未知/共享文件系统；宿主只 unlink 已知合成文件
  再 rmdir，遇到意外子项保留并报错，未使用递归删除。

这是自动延续任务，按 doubt 技能跳过外部跨模型 CLI；工程复核不替代独立人工角色、
sealed 决策或精确 SHA 发布批准。第二轮又指出输出阶段取消、close 失败留下 passed
文件、stdout 失败丢唯一副本的问题，均先 RED 复现再修复。第三轮最后指出 stdout
缺失或关闭时未走 stderr 备用路径；主实现已补两项 RED/GREEN 回归，并实测启动时
关闭 stdout 可保留 stderr 诊断。按 doubt-driven-development 三轮上限，不开启
第四轮自动复核；最终小修复尚无独立确认，本批工程复核不标为关闭。

## W6：实机回执与剩余范围

`isolation-probe-attempt05.json` 六项检查通过，退出 0；宿主合成目录、VM 合成目录、
容器清理均已核对。脚本 SHA-256：
`d5da233014df229611177bec62c4e6c23c2d340dcc7d6f5dbb1894c551a0bb3d`；报告 SHA-256：
`991e8f07d88235a88682d0ea7d885805e08e745dad004e0eccdec80f745df641`。

`isolation-probe-cancel01.json` 为受控信号注入：在真实容器创建、检查之后、start
命令之前发送 SIGTERM，未 stub 引擎/inspection。CLI 退出 1，正确记录取消失败，
三层合成对象均清理；它不证明运行中推理取消或 SIGKILL 恢复。
报告 SHA-256：`acfe1172044a80aab704cc2f3fba6b30524ff46e247e730682bda7b321c79f9f`。
原始回执只留在指定外置盘诊断目录，不把本机路径/数据写入 Wiki 或 Git。

本 CLI 的报告路径在运行前 O_EXCL 预留空文件；报告先写同目录私有 `.partial`
临时文件、flush/fsync、成功 close，最后只替换身份/大小仍匹配的本次空预留文件。
不覆盖运行前已有报告。可信配置父目录与管理员是前提，不声称抵抗同 UID 恶意路径交换。
失败保留空预留和 partial 路径供核对，partial 不是可消费报告；不通过重写历史文件掩盖失败。
取消保护持续至最终输出：工作和清理结束后的晚到信号不打断已完成结果的投递。
stdout write/flush 失败时尝试 stderr 完整诊断；CLI 退出非零，不改写已发布的检查事实。
因此消费者必须区分报告测试结果与 CLI 传输成功，不能仅靠退出码推断隔离失败原因。
不宣称断电耐久性、操作系统 I/O 挂起或双输出通道同时失败仍可恢复；完整持久台账仍待 T2/T5。
保持全计划中的独立数据、逐来源准确率、VLM、完整 socket/network 探针、持久恢复和
正式单次授权要求。此子项通过不等于 T2 / P2N 通过，更不等于产品准确率达标。

收尾修复后的实机复验：`isolation-probe-attempt06.json` 六项通过，
报告 SHA-256 `972ff1cdf8a9b2de1987e52386070de31c145683acb050cadeb68df4d31b498e`；
`isolation-probe-cancel02.json` 同一 start 前信号注入正确返回 failed 并完成三层清理，
SHA-256 `44cd6b559795124458192a0d7c6f873b04cc3587d93dfc53f55a4707d9770ea4`。
这两份执行脚本 SHA-256 均为
`ca0e11287762256e7be13c3f27b19fadf9de2b65f8ef3a63e714af8c118d2600`。
资源 helper 未变，仍为 `190ef01fdc3084094909839f6a265d3ce13a09084417806045f6303e20b2a7e1`。

最终修复脚本 SHA-256 为
`21159d25ce044fafd6fe227490f0b0defa5b9f497b8ea895d03ade8546ec6274`。
`isolation-probe-attempt07.json` 六项通过，退出 0，报告 SHA-256
`d16cd8acf8f67af85afee2f941f94a8277d8cf8d4c13837d674164f0da3ddff0`。
`isolation-probe-cancel03.json` 正确记录 SIGTERM 取消失败，报告 SHA-256
`83643080a4d93268ecdbfcede49a5230898573422703dc8972a1003c0d640f29`。
最终两份报告的合成对象清理均确认；额外只读检查确认全部十份历史报告对应的
宿主/VM 临时目录均不存在，带本探针标签的容器列表为空。失败诊断报告仍保留。

验证：70 项新增隔离测试，与既有资源测试合跑 137 passed；最终全量
2573 passed、5 项既有 skipped、15 warnings。Ruff、format、mypy、Harness 与
diff 检查通过。FastAPI curl health/ready 正常，轻量任务完成、44 条记录且无错误，
临时服务已停止。上述为合成基础设施和现有服务烟测，不是身份或准确率验收。
Wiki 同步保留既有 lint 基线问题，不借此修改无关知识页。

## 2026-09-07：用户授权的单次外部复核与测试补强

上下文来自 Wiki `agu-current-state`、本契约和 TASK-0276 清单。
用户在三轮内部复核停止后明确授权一次外部调用。Gemini CLI 0.58.0 的个人 OAuth
尝试被拒绝，未形成复核；随后用户登录并授权 AGY。AGY 1.1.27 使用
`gemini-3.8-flash-high` 成功返回一个 turn；事件仅有 user_input / agent_response，
没有工具调用。只提供输出 helper、main 和相关测试片段，不提供媒体、真值或对话。
原始输出保存在操作者指定外置盘，不进入 Git/Wiki。输出 NDJSON SHA-256：
`ef58051b8c518b2046fdcedaba456094d6d720eba45fad80b0bf9fb3b76f0d8d`；
输入 NDJSON SHA-256：
`04567a4a6ad905f2f37d3f3097732a00f6bbf1607459c46b7d331ff45bc01f50`。

复核提出六项意见；按当前代码与契约逐项核对，不照搬模型评级或虚构文件链接：

| 意见 | 核对与处置 |
| --- | --- |
| stderr 前缀令整个流不是 JSON | 契约误读：stderr 是诊断前缀加完整报告，不承诺整个流为单个 JSON；原序列化报告实际完整保留。 |
| failed fixture 掩盖投递返回值错误 | 有效测试缺口；两组测试均扩展 passed/failed，独立覆盖成功检查但投递失败必须退出非零。 |
| 双输出通道失效缺少测试 | 有效测试缺口；新增 stdout absent/closed × stderr absent/closed/write/flush 八项，验证返回 False 且 main 退出 1。 |
| mock.write 返回 None | 保真性建议；使用 StringIO 基类保存内容并返回真实字符数，flush 故障仍可独立注入。 |
| defer_cancellation 未包围 emit_report | 假设不成立：scope 退出不检查取消，handler 只记录意图；终端输出期间没有异步抛错或新 safe point。 |
| stdout=None 时 --help 抛 AttributeError | Python 3.12 实测为 SystemExit(0)，帮助转到可用 stderr；未复现该说法。 |

本批只修改测试；生产脚本仍为上述 `21159d25...` SHA，helper、配置、API、v3
和输入输出格式均未变。新断言验证完整序列化报告，而非只检查 nonce 子串。
补强后的测试文件 SHA-256：
`c94df0d6941e02b8ed3f61a295c3f01a998385854c1bf1d599a79edadccf0d53`。
测试 RED 使用内存变异，不向磁盘生产文件写入错误实现：

- 将 emit_report 的结果强制改为 True：旧四项均通过，新 passed 四项明确失败。
- 去掉 stderr 非空保护：新双流矩阵中的 absent 两项失败。
- 让 stderr 的异常逃逸：新双流矩阵中 closed/write/flush 六项失败。
- 恢复未修改的生产函数后，隔离/资源组合回归 149 passed（隔离 82 + 资源 67）；
  Ruff/format/diff 与 Harness 检查通过。完整 `.venv/bin/python -m pytest -q`：
  2585 passed、5 项既有 skipped、15 warnings，耗时 79.84 秒。

外部意见中的两项可执行测试缺口已通过变异验证补齐；没有追加第二次外部模型调用，
也没有把新测试 SHA 冒充已获外部复审。该工程子项可继续接续网络/socket 验证；
完整 T2、独立人员/数据、持久恢复、准确率和发布门禁仍未完成。此测试/内部记录批次
不触发服务代码/README/API 变更，故不重复启动服务或运行 VM 攻击；先前实机事实保留原义。
Wiki lint 仍为 56 页、2 项既有未知标签错误和 8 项警告；未修改无关页面，不声称该门禁通过。
