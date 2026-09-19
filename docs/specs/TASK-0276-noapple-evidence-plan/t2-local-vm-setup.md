# T2 本机 VM 基础设施记录（2026-09-06）

## 范围与边界

用户明确授权创建本机虚拟机，并指定 1 TB 外置盘。上下文来自 Wiki
`agu-current-state`、[ADR-001](../../decisions/001-noapple-evidence-route.md)
和本任务清单。这是 VM 安装和基础冒烟，不是完整 T2/P2N 验收，
不授权读取真实 held-out、执行正式预测或发布结果。

## 可复用开源能力评估

- 使用 Podman 6.1.1 + applehv/vfkit，Linux 为 Fedora CoreOS
  44.20260817.3.1 / aarch64，客户端与服务端 Podman 均为 6.1.1。
- Podman 官方推荐安装包，并明确不保证社区 Homebrew 安装稳定性。
  本次选择已存在的 Homebrew，安装单一预编译 formula，无新依赖和 sudo；
  通过实际启动、版本一致性和容器测试验证这个安装路径。
- Homebrew bottle SHA-256：
  `1b5eddf74e17b0be5c420f18cd7cf7d699185e5e46b23e823d7707675dafc651`，
  下载后实算与包元数据一致。未为无关第三方 tap 放开信任。
- 初始化使用官方 `quay.io/podman/machine-os:6.1`；本次下载 blob 为
  `b71b8a4e95a4405858415c0844ea36d7835a8c0af2fc4e70f1e24983f28e00a1`。
  此标签初始化记录不是正式运行的不可变镜像授权。
- 没有安装 Docker Desktop helper、注册 Apple Developer、申请 entitlement、
  自行签名或修改 SIP。核验已有 vfkit 签名通过，不代表取得内核认证证据。

## AGU 自研/封装边界

只建立仓库外本机 profile 和一个 `agu-podman` shell 封装，使用 Podman 的
`XDG_CONFIG_HOME` / `XDG_DATA_HOME` / `XDG_CACHE_HOME` 与 `CONTAINERS_CONF`。
路径属于安装配置，不进入 AGU 业务代码。封装检查用户指定外置卷 UUID，
磁盘未挂载时拒绝运行；不回退在系统盘创建 VM。

- VM 名 `agu-eval`，2 CPU / 4096 MiB RAM / 80 GiB 稀疏磁盘。
- 磁盘、VM 镜像和安装缓存位于指定外置盘；约 97 MB 主机工具和小型临时
  socket 留在系统盘。不是给 VM 预分配整块 1 TB，也没有重分区/格式化。
- 显式 `volumes=[]`，rootless；不共享主目录、仓库、密钥、标签或控制 socket。
- 不开机自启，不安装常驻 LaunchAgent，不改变 AGU `.env`、Python `.venv`、
  API、v3 预处理或依赖锁。将来 Linux AGU 应使用自己的 Python 3.12 `.venv`，
  不复制 macOS 的虚拟环境。当前 VM 中未安装 AGU 或模型。
- 普通终端通过本机封装执行 `machine start/ssh/stop agu-eval`。
  使用会清理子进程组的执行器时，启动进程需独立会话并关闭继承描述符。
  本机目录内 README 保存准确命令；不要使用未指定 profile 的普通 podman。

## 排障与基础验证

首次启动返回成功后连接中断；再次启动在 Ignition 创建用户阶段报
`cannot lock /etc/group` 并进入 emergency mode。保留失败磁盘克隆和日志，
删除本次创建的无业务数据 VM 后重建。曾试用手动 LaunchAgent，但返回
EX_CONFIG，已卸载并删除本次新增 plist。最终通过独立进程会话启动成功。
没有把每个故障原因单独证实；该修复组合的有效性以重启验证为准。

已实测：

- Linux SSH 可达，客户端/服务端版本一致；rootless、cgroup v2、seccomp、
  SELinux 均由运行时信息确认。
- VM 配置 `Mounts=[]`，虚拟磁盘路径在外置 profile 内；guest 无 virtiofs/9p
  挂载，宿主主目录和仓库路径不可见。
- Alpine 3.23 合成容器以 UID 65534、只读根、零有效 capability、
  no-new-privileges、seccomp filter、network none 运行；无 bind mounts。
- 容器内核确认内存 128 MiB、PID 32；宿主 inspect 确认 CPU quota 1 核。
  根目录写入失败，8 MiB tmpfs 可写；仅 loopback 网卡，外连返回
  `Network unreachable`；宿主路径及常用控制 socket 不存在。
- 合成容器退出 0，标记 `RESTRICTED_CONTAINER_SMOKE_PASS`，随后清理该容器；
  没有删除业务数据，失败 VM 克隆可恢复。
- 正常 `machine stop` 后独立会话重新启动通过；后续独立命令再次确认
  `Currently running`、SSH 可达、`systemctl is-system-running` 返回 `running`。
  最终保持 VM 运行，无遗留烟测容器。当前 raw 实占约 4.8 GiB，目录 `du`
  合计约 11 GiB（含缓存/失败克隆；APFS 克隆共享块会影响物理空间计数）。

烟测镜像 ID：`1087dfd14fa77fe3bd102f39d42ee9c7e183876bd1a65f38fe2c18198ae976b4`。
它不是 AGU 的正式 runner 镜像。使用 `--pull=never` 执行已取得的镜像。

## 未通过的正式门禁

T2 完整探针/adapter 和回归测试、真实 canary、symlink/FD 逃逸、超限终止、
残留进程、冻结镜像与 seccomp 审查、独立管理员/评审确认仍待完成。
VM 自身可以联网，只有此次受限容器显式禁网；没有宣称所有未来容器自动隔离。
外置卷未加密且忽略文件所有权；主机/管理员仍受信任，不能声称抵御管理员。
真实独立数据和权利审查、一次授权、准确率及 VLM 门禁均保持未通过。

AGU 服务未改，因此本次不重跑全量 pytest 和 FastAPI curl；只运行基础设施
实机检查与文档 Harness。之前的 2436 pytest 通过不是本次 VM 内的结果。
本次 Harness 与 `git diff --check` 通过。Wiki lint 仍有两项原有未知标签
错误和八项原有警告，未把它报告为通过，也未修改无关页面规避检查。

## 官方参考

- [Podman 安装与 Homebrew 限制](https://podman.io/docs/installation)
- [machine init / 默认挂载与资源](https://docs.podman.io/en/latest/markdown/podman-machine-init.1.html)
- [machine 配置与后端](https://docs.podman.io/en/latest/markdown/podman-machine.1.html)
- [6.1.1 外置数据路径实现](https://raw.githubusercontent.com/podman-container-tools/podman/v6.1.1/pkg/machine/env/dir.go)
