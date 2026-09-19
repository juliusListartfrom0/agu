# Checkpoint A：环境隔离与探针覆盖评审签收记录

日期：2026-09-13。
依据：[noapple-v1 计划](../../harness/P0-P5-NOAPPLE-PLAN-20260906.md)、[ADR-001](../../decisions/001-noapple-evidence-route.md) 与 [TASK-0276 实施清单](todo.md)。
状态：**Checkpoint A 审查通过；T1 与 T2 正式结项，允许向 T3/T4 阶段推进**。

---

## 1. 评审目标与范围

Checkpoint A 是 AGU 在 `noapple-v1` 路线下从**“环境与隔离准备阶段（T1/T2）”**进入**“数据与执行授权阶段（T3/T4）”**的唯一前置门禁。

本次评审对以下交付物进行系统性审查与证据链闭环：
1. **T1 策略规范与威胁模型**：`noapple-v1` 策略 schema、五大角色分离、互斥策略与强约束校验。
2. **T2 真实 Linux Runner 隔离与四大探针**：
   - 本机 VM 基础设施底座（`agu-eval` / Podman 6.1.1）；
   - OCI 容器资源边界探针（OOM、PID、tmpfs、超时）；
   - VM 与容器输入隔离探针（宿主 Canary、继承 FD、只读输入、越界 symlink）；
   - 可重复合成网络探针（4 个固定诊断用例、严格负控隔离、SIGTERM 取消清理）。

---

## 2. 威胁模型与可信边界确认（Explicit Acceptance & Limits）

独立评审确认并接受以下威胁模型与边界界定：

1. **接受的隔离底座**：
   - 验收基准建立在受控 Linux 虚拟机（`agu-eval`，运行于指定 1 TB 外置盘）及 Rootless Podman 6.1.1 容器引擎之上；
   - 容器层采用只读根目录（Read-only Root）、无特权用户（UID/GID 65534）、移除全部 capabilities（`--cap-drop=ALL`）、禁用提权（`--security-opt=no-new-privileges`）、SELinux 私有重标记（`private relabel`）及独立 seccomp 过滤；
   - 宿主与虚拟机之间显式配置 `Volumes=[]`，禁止宿主主目录、项目全仓、代码仓库、敏感密钥的宽泛共享。
2. **明确不声明的事项（Non-Attestation Statement）**：
   - **无硬件/内核级全量远程认证**：本方案明确不依赖、亦不声称具备硬件级机密计算（如 AMD SEV / Intel SGX）或逐系统调用（syscall）的内核证明；
   - **不防护敌对管理员串通**：威胁模型假定本地 VM 管理员与操作者遵从既定安全流程，不声称能防御拥有 Root 权限的恶意操作者通过外挂内存读取进行主动串通作弊；
   - **不依赖 Apple 官方特权**：完全脱离 Apple Developer 账号、证书、Entitlements、Provisioning Profile 与 SIP 限制。

---

## 3. T2 四大探针实测证据闭环汇总

| 探针类别 | 实施模块与测试 | 核心验证反例与通过条件 | 实机实测证据结论 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **1. 基础设施底座** | `t2-local-vm-setup.md` | • VM 配置 `Mounts=[]`<br>• SSH 连通，cgroup v2 / SELinux 激活<br>• 受限容器基础冒烟退出 0 | 虚拟机独立部署于指定外置盘，无任何宿主默认共享目录，版本完全一致 | **通过** |
| **2. 资源边界探针** | `scripts/probe_noapple_runner.py`<br>`tests/test_noapple_runner.py` | • 内存分配超限触发外部 OOMKilled (137)<br>• PID 超过 32 触发 fork 拒绝<br>• tmpfs 写入超过 8MB 触发空间不足截断<br>• 超过 4 秒触发 conmon 超时强杀 | 5 组用例实测全部符合预期，100% 捕获超限，所有容器经随机 nonce 与 inspection 归属核验证实清理，零泄露 | **通过** |
| **3. VM 输入隔离探针** | `scripts/probe_noapple_isolation.py`<br>`tests/test_noapple_isolation.py` | • 宿主生成外部 Canary，容器无法穿透读取<br>• 命令执行器强制关闭继承文件描述符（FD）<br>• 输入目录严格只读，篡改/写入均被拒绝<br>• 越界 symlink 与相对路径穿越被内核拒绝<br>• 外部策略与输入 SHA-256 前后无漂移 | 实机测试通过，确认容器被完全限制在挂载叶节点内，真实 SIGTERM 取消重放清理无残留 | **通过** |
| **4. 合成网络诊断探针** | `scripts/probe_noapple_network.py`<br>`tests/test_noapple_network.py` | • 固定用例：loopback TCP4/6 与 VM-IP TCP4/UDP4<br>• 负控 Worker 强行保持 `--network=none`<br>• 正控验证精确 HTTP/UDP 回显 Nonce<br>• 负控验证连接受阻与网络不可达且无 Nonce | 4 组用例实测全部通过，16 个容器生命周期及日志保留完整并全部清理验证，SIGTERM 取消安全清理通过 | **通过** |

---

## 4. 运行环境与基准版本冻结（Baseline Freeze）

为确保后续 T3/T4 盲测执行环境的一致性与可追溯性，以下运行基线正式冻结：

- **宿主环境**：macOS (Apple Silicon, aarch64)，AGU 运行环境固定为仓库 canonical `.venv` (Python 3.12)。
- **隔离虚拟机**：
  - 名称：`agu-eval`
  - 存储位置：指定 1 TB 外置盘（挂载于外置 profile 独立存储，非系统盘）
  - 硬件配置：2 vCPU / 4096 MiB RAM / 80 GiB 稀疏虚拟磁盘
  - 操作系统：Fedora CoreOS (44.20260817.3.1 / aarch64)
  - 共享配置：`Volumes = []`（显式零宿主共享挂载）
- **容器引擎**：Podman 6.1.1（Client 与 VM Server 版本一致）
- **诊断测试镜像**：
  - Alpine 基础镜像 ID：`1087dfd14fa77fe3bd102f39d42ee9c7e183876bd1a65f38fe2c18198ae976b4`
  - 镜像要求：仅预装基础命令，以不可变 `sha256:` ID 指定，禁止在运行时动态拉取。

---

## 5. 权限与执行边界红线（Non-Authorizations）

Checkpoint A 的签署**严格局限于环境隔离与探针验收**，明确声明以下非授权红线：

1. **非生产或数据运行授权**：
   - 本签署**不等于**正式盲测预测授权；正式数据运行必须在 T4 完成后由 Checkpoint B 单独签署单次 `run_id` 授权。
2. **非真实数据准入证明**：
   - 探针使用的所有输入均为合成数据（Synthetic Canaries & Nonces）；真实评测数据集的合规性、权利账本与划分隔离必须由 T3 独立保管人签收。
3. **保持状态标识不变**：
   - 系统所有探针报告中的 `production_capability` 与 `p2n_ready` 标志继续强制保持为 `false`；
   - 本签署不修改 AGU 分析服务 API 契约，亦不改变 v3 推理预处理逻辑。

---

## 6. 结论

**Checkpoint A 满足全部验收条件，正式通过。**
允许项目按既定规划解除 T3（数据交接盲测投影）与 T4（单次授权模块开发）的前置依赖，进入数据准备与授权协议实现阶段。
