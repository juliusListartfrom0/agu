# T2 网络/socket 可行性证据汇总

日期：2026-09-07。整理时实机可行性子项有证据，尚无可重复网络探针实现。
后续已实现四 case CLI 并重放，见 [N2/N3 记录](t2-network-probe.md)；下文为原可行性证据，
完整 T2/网络覆盖仍未完成。
上下文：Wiki `agu-current-state`、TASK-0276 todo、noapple-v1 原计划和外置盘诊断回执。
本记录整理已执行事实，不替换完整 T2、独立审查或正式授权。

## 已证实的边界

| 对象 | 实机对照 | 可以支持的结论 | 不能支持的结论 |
| --- | --- | --- | --- |
| 真实 Podman pathname socket | guest controller 前后 `_ping=OK`；无挂载 worker curl exit 7 | 该实际路径在受测 worker 中不可连接 | 所有路径安全；同一客户端的 pathname 正控已完成 |
| guest 合成 pathname socket | socket 可见、666；worker Permission denied；guest 收到精确 nonce | SELinux journal 对应 connectto AVC、permissive=0 证明拒绝来源 | 关闭 SELinux 或宽松正控可作为正式隔离验收 |
| abstract Unix socket | 同一 curl 镜像、匹配 SELinux level；共享网络 namespace 成功、独立 namespace 失败、共享再次成功 | 去除 MCS 差异后，受测 abstract socket 的 namespace 隔离 | 该诊断 profile 等于原始 worker；pathname 与 abstract 等价 |
| IPv4/IPv6 loopback TCP | 同镜像正控/负控/正控；负控保留原始 network=none | 受测 loopback namespace 分离 | VM/宿主/公网端点均已覆盖 |
| VM 非回环 IPv4 TCP | VM network 正控两次精确 nonce；原始隔离 worker Network unreachable | 对该真实 VM 网卡地址的 TCP 阻断 | 所有网络出口、IPv6 出口已证明 |
| VM 非回环 IPv4 UDP | 同一 socat 镜像往返精确 nonce 两次；负控 sendto Network unreachable | 对该 VM 网卡地址的 UDP 发送阻断 | DNS 语义、IPv6 UDP、所有出口已证明 |

每个成功三段对照均检查服务端在客户端执行前后仍运行，客户端前后 inspection、
退出码、Pid=0、无 OOM/状态错误；最后核验准确归属并清理。控制器信任、VM 内核
和镜像可信仍是前提，不能由 worker 自报代替。没有媒体、人工真值或外部模型调用。
所有临时容器/监听器已清理，VM 保持运行；代码、默认配置和安全策略均未改动。

## 可复用开源能力评估与封装边界

复用 Podman、curl、socat 的现成 namespace、客户端和合成监听能力；不自研网络
栈或沙箱。curl 镜像及 socat 镜像独立于 AGU 依赖锁和正式推理镜像，仅本地诊断。

- curl 固定 image ID：`sha256:e01ac4ff6ffe67815886b43dc9d6a6cf9e46a622ef11cd1f39aa34030fd4b6d2`。
- socat 固定 image ID：`sha256:beb118fc0fcfc1a000f5668aceb6b37330fe0f0c5d1c4e3b8b32a7aa8d46eaec`。
- [curl 构建仓库](https://github.com/curl/curl-container)为 MIT；curl 自身和镜像组件
  分别核查，不把构建脚本许可证扩大到全镜像。
- [socat 当前构建仓库](https://github.com/alpine-docker/multi-arch-docker-images/tree/master/socat)
  为 GPL-3.0 仓库，Dockerfile 安装 Alpine socat 包。这里只调用独立工具，不再分发
  或链接进 AGU；签名、组件清单、漏洞和正式使用/分发审查仍未完成。
- 旧 socat 仓库已归档，其真实 daemon 转发示例未使用。镜像拉取中的通用 signature
  字样不等于已完成 publisher/cosign 认证。无工具时应报告缺能力，不关闭隔离 fallback。

后续 AGU 只封装固定攻击负载、可信 inspection、正负对照、证据和所有权清理。
诊断正控可有明确限定的不同 namespace；必须独立验证，不能静默放松原始 worker。
可变 executable/image/machine/report 配置继续走 Settings；不将本机地址或路径写入业务。

## 必须保留的失败教训

1. BusyBox nc 无 Unix socket 支持，路径不存在或工具不存在不是有效连接负控。
2. guest 的 unconfined_t listener 即使 socket relabel、mode 666，也可被 container_t
   的 connectto 策略拒绝。完整 journal 有 AVC，kernel-only 查询没有；不错误归因只读挂载。
3. socat SYSTEM 会先解析引号/转义，初版 HTTP 响应失败；固定响应 pipe/file 避免双层 shell。
4. curl 错误中含 socket 名称；nonce 子串不能判定成功。正控须 exit 0 + 精确响应体。
5. UDP-RECVFROM 不支持本镜像的 max-children 选项；收到包后的子进程失败使正控空输出。
   去掉无效选项后重测通过，仍保留 cgroup 32-PID/128-MiB/CPU/30 秒上限。
   UDP 不能宣称 socat 两子进程上限；后续工具应在清理前即使失败也捕获服务日志。
6. 单次 Podman 时间戳有微小先后倒置；本批以控制器顺序、状态和响应为证，不宣称计时精度。

## 回执字节绑定

原始本地诊断记录留在操作者指定的外置盘，不进入 Git/Wiki。以下是回执文件的摘要，
不是带独立签名的运行证明，也不把人工整理 Markdown 冒充原始完整命令日志。

| 记录 | SHA-256 |
| --- | --- |
| 实际控制 socket 可行性 | 695b99e3f7f0e562017970967f3276e55ca2a5f74a4d58b4a39f3614b5a05acd |
| pathname 正控失败定位 | 5a19ea013eef6e2df3f5babbc8245438b439b51bf9dee114b95a7543d3ea1358 |
| abstract namespace 三段对照及 AVC | c7b176659caf4844671a1824c007b9312f70f22e51279f04c3dc0ea1ed071a16 |
| IPv4/IPv6 TCP loopback 对照 | b8fc7869b1039c1a551ba1593da45fa7bfcfa6d154fb780f7f60819abae28ce5 |
| VM 地址 TCP 对照 | bc346eac1e03f81aa7f7ea1a281ba8a975ec8cfc79b31f56cdd604ba41b9c6b9 |
| VM 地址 UDP 对照 | be1b8bd7c0fefba5899268c247811a2716375eec6d38fe24e48b99c2e3f7c9c2 |

## 下一批实施重点与不变门禁

优先把已验证设计转为默认关闭的可重复网络诊断，按 TDD 覆盖：实际 inspection
不符、正控失败/空响应、负控意外成功、端点中途退出、清理前日志丢失、取消和创建
应答不确定。复用 bounded command/ownership/report 机制；保留原零挂载检查。
先确定该独立工具的契约，再改代码；本文件不声称新 CLI 或配置已经存在。

覆盖仍需审查：pathname 同客户端正控、DNS/IPv6 UDP/其他出口等是否满足冻结威胁
模型；不得以现有矩阵推断任意秘密或所有端点不可达。完整持久恢复/残留进程与正式
adapter 仍缺。后续实现需聚焦/全量测试、真实 VM、相关文档和适用的服务 hook。

T2 管理员确认及正式镜像冻结、Checkpoint A 独立评审、T3 数据保管/权利/划分、
T4 唯一授权、T5 正式执行、T6/T7 独立评分/VLM、T8 发布批准均保持原清单未完成。
模型不能任命独立人员、填写真值或把本次工程诊断作为一次正式运行授权。

本轮仅内部记录/导航同步；执行 Harness 与 diff 检查，不重复 pytest、模型或服务烟测。
结果：Harness 和 `git diff --check` 通过。Wiki 同步 current-state/index/log；lint
仍为 56 页、2 项既有未知标签错误和 8 项警告，未改无关页面，不宣称 Wiki 门禁通过。
