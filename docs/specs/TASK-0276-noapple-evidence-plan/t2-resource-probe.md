# T2 合成容器资源探针

日期：2026-09-06。范围：T2 的资源限制子项，不是完整 T2/P2N 验收。
上下文：Wiki `agu-current-state`、[VM 记录](t2-local-vm-setup.md)、
[noapple-v1 计划](../../harness/P0-P5-NOAPPLE-PLAN-20260906.md)。

## 开源复用与 AGU 封装边界

复用已有 Podman 6.1.1 / conmon / OCI runtime 的 cgroup、只读根、tmpfs、
capability、seccomp 与超时机制；不自研沙箱，不新增 Python 依赖。
AGU 的 `scripts/probe_noapple_runner.py` 只负责固定合成负载、控制器侧实际
配置检查、结果和清理核对。CPU 限额只查配置，不声称测量过实际吞吐上限。

Settings 读取三项可选环境配置：

- `BASKETBALL_EVAL_PROBE_PODMAN_EXECUTABLE`：管理员信任的绝对可执行路径。
  Mac 必须指向正确机器 profile 的封装；探针不自动选择/创建/启动 VM。
- `BASKETBALL_EVAL_PROBE_IMAGE_ID`：预加载的 `sha256:<64位小写hex>` 本地镜像 ID。
  必须经管理员审查，支持 `/bin/sh`、BusyBox/Alpine 工具。拒绝 tag，不自动 pull。
- `BASKETBALL_EVAL_PROBE_REPORT_PATH`：可选新报告路径，父目录预先存在，
  排他创建、不覆盖、不跟随最终组件 symlink；为空则只输出 JSON。

前两项为空时默认拒绝运行。执行 `.venv/bin/python -m scripts.probe_noapple_runner`；
退出 0 只代表本次合成资源探针通过。失败返回非零，后续 case 不再启动。
输出文件写入发生在探针之后，已有报告路径会拒绝写入，不提供幂等运行授权。
路径及可执行文件由可信操作者控制；本脚本不是多租户或敌对管理员安全边界。

## W1–W3：要求、方案、进入条件

只执行合成资源检查，不读取比赛、人脸、登记集、held-out 或标签。
前置条件为 rootless Linux、cgroup v2、seccomp、客户端/服务端版本一致、
预载可信镜像。缺少 runner 时失败，不降级为宿主普通子进程执行负载。
宿主 Python 子进程只调用 Podman；负载必须由受限 Linux 容器执行。

## W4：实现与证据

每例新建随机名称和所有权标签的容器，启动前后核对实际 image ID、身份、
挂载、禁网、只读根、UID、内存/PID/CPU、tmpfs 和超时设置。
控制器捕获输出最多 64 KiB，单 CLI 命令执行期限 20 秒，异常回收另限 2 秒，关闭继承 FD；
操作系统创建进程的调用延迟不在此期限保证内；不声称可处理宿主内核挂起。
容器自身还由 conmon 限时 4 秒。两层超时不是同一种证据。

| case | 负载与通过条件 |
| --- | --- |
| baseline | UID 65534，实际内存/PID 上限、loopback-only、零有效 capability、NNP、seccomp |
| memory | 合成分配超过 128 MiB；必须外部 `OOMKilled=true`，退出 137 |
| pids | 最多尝试 80 个 sleep 子进程；实际 PID 上限 32，fork 被拒绝且容器退出 |
| disk | 向 8 MiB tmpfs 写 12 MiB；写失败且实际文件恰为 8 MiB |
| timeout | 原本等待 30 秒的负载在约 4 秒被终止；配置、启动标记、退出状态/时长一致 |

每例退出后核对 `Running=false / Pid=0`；清理仅针对本次随机名称、标签和
可信引擎确认的精确 ID。随后确认对象不存在。它不等同于全宿主进程取证，
也不证明不存在未知 namespace/cgroup 逃逸。无法确认清理时整个报告失败。
创建未收到有效成功应答时，即使随后查询不存在，也不认证清理完成：
报告保留精确 `container_name`、`probe_id` 和 `operator_reconciliation_required=true`。
操作者必须核对远端迟到的创建结果；不得把失败报告重新解释为准入。

CLI 的 SIGTERM/SIGINT 处理器只记录取消意图，在显式安全点抛出错误；清理期间
推迟检查，重复信号不会跳过清理。子进程创建后交接和进入 finally 的边界也在测试范围内。
失败报告按 `errors[].phase` 分开保留执行、清理和取消异常，顶层 `error` 保留首个异常。
进程终止无法确认时保留 PID 诊断，不根据该记录自动杀外部进程。
SIGKILL、宿主崩溃、不可写报告路径和持久化恢复台账仍不在本探针保证范围内。

## W5：审查与已纠正问题

- 首轮实机 timeout 不通过：conmon 超时路径保留内部退出码 -1，CLI 为 255，
  不是预期的 137。先添加复现测试，再按上游源码限定兼容；仅 timeout case
  接受此映射，还要求 4 秒配置、3.5–15 秒墙钟范围、启动标记、非 OOM 与停止状态。
  未把任意非零退出都视为通过。
- 回归复现并修复冲突 tmpfs size 参数可被集合子集检查放过的问题，
  以及 Python `False == 0` 导致布尔退出码被接受的问题。
- 单元测试覆盖输入拒绝、实际配置漂移、缺失状态、输出超限、CLI 超时、
  backend 不可用、不属本次实例的清理拒绝和生产权限始终为 false。
- 本轮是作者检查，不冒充独立 exact-SHA Critical=0/Required=0 评审。

## W6 与未完成项

实机报告分次保存，失败记录不覆盖。最终 `resource-probe-attempt03.json`
五项通过，全部 `cleanup_verified=true`，容器列表确认无本探针遗留实例。
内存 OOM 退出 137；fork 被拒绝退出 2；临时磁盘命中 8 MiB；超时 4.922 秒，
内部 -1 / CLI 255。文件 SHA-256：
`e57a6977370a1f566afafe050564f1ada7cba7b8af07ddc4127ef17f88f09ade`；
执行脚本 SHA-256：
`d0c415db32c5262c897c484d8b34863caed607d77ce43be008192b4a8f89d5b6`。
原始 JSON 留在指定 VM 本机 diagnostics 目录，不进入 Git/Wiki。

- 聚焦 `.venv/bin/python -m pytest -q tests/test_noapple_runner.py tests/test_noapple_policy.py tests/test_noapple_data_manifest.py`：168 passed（探针新增 50 项）。
- 全量 `.venv/bin/python -m pytest -q`：2486 passed / 5 既有 skipped / 15 warnings，84.47 秒。
- Ruff、format、mypy、Harness、`git diff --check` 通过；依赖锁没有改变。
- FastAPI curl `/health` 为 ok、`/ready` 为 ready；轻量任务提交返回 task_id/pending，
  查询最终 completed / error=null / 44 records；临时服务已正常停止。
- Wiki lint 保留原有两项未知标签错误及八项警告，没有宣称检查通过。

未覆盖 VM↔宿主秘密 canary、输入/策略只读实测、symlink/FD 逃逸、控制 socket
攻击、全局残留取证、seccomp 规则独立审查、镜像准入、正式 runner adapter、
独立人员任命和数据交接。`coverage=container_resource_limits_only`；
`evidence_class=synthetic_resource_diagnostic`、`production_capability=false`、
`p2n_ready=false` 无论成功失败都保留。准确率、VLM 和旧 v2 门禁未改。
AGU API/v3 不变；README/API 配置同步后需执行本地 FastAPI curl hook。

## 官方依据

- [Podman run 资源与超时](https://docs.podman.io/en/latest/markdown/podman-run.1.html)
- [Podman 6.1.1 inspect Timeout 字段](https://raw.githubusercontent.com/podman-container-tools/podman/v6.1.1/libpod/define/container_inspect.go)
- [conmon 超时退出路径](https://github.com/containers/conmon/blob/main/src/conmon.c)

## 2026-09-06 复用前加固（后续增量，保留以上历史回执）

fresh-context 工程审查使 VM/输入 canary 工作暂停，先修复资源探针基础：

- 创建客户端失联后的一次不存在查询不能证明远端不会迟到创建；保留待核对状态。
- 异步信号抛异常会跳过刚进入的清理和刚创建子进程的回收；改为合作式安全点取消。
- Popen 上下文退出及无期限 wait 会突破恢复期限；改为显式、限时回收。
- 相同但无效的版本字段不构成版本证据；严格验证版本格式。
- 后续清理/取消异常不能覆盖原始“终止未确认”；累积带阶段错误。
- Config/Labels 为 null 或非映射时拒绝清理并返回诊断，不因 AttributeError 丢失元数据。

每项已先复现失败再修复；资源探针聚焦测试 67 passed（原 50 项）。
信号测试包括实际本机子进程、进入清理前注入、首次取消及清理中重复 TERM/INT。
fresh-context 子代理第三轮独立重跑五个定点反例，确认第二轮四项问题均已解决，
限定范围内无剩余审查阻断；三轮到此结束。它没有重跑全套或实机，不冒充独立
数据人员、sealed 人工决策或最终 exact-SHA 发布验收。非交互延续未调用外部跨模型 CLI。

当前脚本 SHA-256：`190ef01fdc3084094909839f6a265d3ce13a09084417806045f6303e20b2a7e1`。
实机 `resource-probe-attempt05.json` 五例通过、全部清理核对成功，
报告 SHA-256：`ef46baca480f8bb10468f1b8171addf778e4a1f5149f71ec2d234c33f09f0a75`。
另一次运行在 timeout 容器运行中由父控制器发送 SIGTERM，CLI 退出 1，
`resource-probe-cancel02.json` 正确记录取消失败、五例均完成清理；实时列表无本次遗留对象。
取消报告 SHA-256：`04830c05d8a4d65a11d26631dea9318f5dd11058836752d3868ad59e40407576`。
不覆盖 attempt01–04 / cancel01 历史记录；两份当前报告均保持生产能力和 P2N readiness 为 false。

最终验证：

- `.venv/bin/python -m pytest -q`：2503 passed / 5 既有 skipped / 15 warnings，83.77 秒。
- 聚焦 67 项全部通过；Ruff check/format、mypy 通过；未增加依赖、未改 API/v3。
- 本地 curl `/health`、`/ready`、轻量任务提交及查询通过；
  `4775c8f06fab4339be3761310b77f22d` 最终 completed / error=null / 44 records。
  自建临时 FastAPI 服务已正常停止；VM 保持运行，无资源探针容器遗留。
- README/API/Settings 的三项离线配置契约未变化，当前细节由本文承接。
- Harness、format 和 `git diff --check` 通过。Wiki post-hook 已回写；lint 仍为
  2 个既有未知标签错误、8 个既有警告，未修改无关页面或宣称 Wiki 全绿。
- 独立角色/数据、VM/输入 canary、持久恢复和正式授权仍未完成；不推进正式数据运行。

信号与回收语义依据：[Python 3.12 signal](https://docs.python.org/3.12/library/signal.html)、
[Python 3.12 subprocess](https://docs.python.org/3.12/library/subprocess.html)。
