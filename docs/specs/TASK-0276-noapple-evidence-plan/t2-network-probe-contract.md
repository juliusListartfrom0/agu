# T2 可重复网络诊断：已确认实现边界

状态：用户已确认仅可信合成正控可共享 VM 网络/测试命名空间，负控始终保持原始严格
隔离；N1 已验证，N2 四 case CLI 与对应 N3 重放见 [实施记录](t2-network-probe.md)。
完整覆盖/持久恢复及独立验收未完成，不签发任何正式运行或验收权限。
上下文：noapple-v1 原计划、TASK-0276 todo、Wiki `agu-current-state` 和
[实机覆盖矩阵](t2-network-feasibility.md)。本规格细化 T2 一个诊断能力，不取代 T2–T8。

## 目标与成功标准

把已有实机网络对照转为默认不运行、明确配置后可重复执行的诊断工具。
必须区分可信合成正控与真实隔离负控，任何正控无效、负控意外成功、状态/所有权
异常或清理不确定均使该次诊断失败。所有报告固定保留
`production_capability=false`、`p2n_ready=false`；不得被正式授权入口消费。

## 已确认的安全边界

1. **负控 worker**：沿用原始 baseline profile。network=none、无 host binds、
   非特权 UID/GID、只读根、cap-drop、no-new-privileges、原资源/运行限额。
2. **可信正控/监听器**：只执行固定合成负载；可以明确选择 VM host network 或
   本次合成监听器的 network namespace。不得接受任意命令、URL、socket 路径。
   VM host network 不是 macOS host network。host 模式只服务已验证的 VM 私有地址。
3. **Abstract Unix 对照**：负控不得改变原始安全选项或 MCS level。历史同 level 实验
   仅保留原有诊断意义；新工具不得将其当作原始负控。N1 不提供安全标签覆盖入口，
   不允许以 namespace 例外隐含授权更多安全选项；pathname 正控仍待完成。
4. 正控和负控使用分别定义的封闭 profile；检查原始 inspection，不允许调用方
   传入任意“忽略字段”。仅在核实精确差异后复用既有资源检查，原校验器保持不变。
5. 真实 Podman socket 只允许可信控制器只读 `_ping`，绝不 bind/转发进任何容器。
   不挂载用户主目录、仓库、环境文件、真值或媒体，不关闭 SELinux/SIP。

## 实现分步、结构与范围

- N1：拟在 `scripts/noapple_network_profiles.py` 定义固定 profile 和纯校验；
  `tests/test_noapple_network_profiles.py` 验证错角色、host/network 混淆、附加 mounts、
  错 image/ID/nonce、安全选项或资源值漂移、输入畸形、不修改原 inspection。
  无外部调用、CLI、配置更改或服务接入；它只是后续工具依赖，不宣称整个诊断完成。
- N2（依赖 N1）：拟建单独网络 probe，固定正控→负控→正控顺序，记录逐对象
  inspection、精确响应、退出/资源状态及清理前日志；响应 substring 不算成功。
  executable/image/machine/report 配置统一走 Settings，默认关闭，并同步配置文档。
- N3（依赖 N2）：真实 VM 重放已支持的各 case；失败/取消/未知创建必须保留可核对
  的对象归属，不覆盖已有报告。随后覆盖审查、聚焦/全量测试及适用的服务 hook。

网络 probe 不能私自承担正式 runner、单次授权或断电恢复台账职责；它们仍是原计划
独立交付项。DNS/IPv6 UDP/其他出口的覆盖充分性、pathname 正控、持久恢复、独立
角色/镜像冻结尚未通过，不因先实现现有 case 而删减。

## 可复用开源能力与 AGU 封装边界

沿用覆盖矩阵中已核对的 Podman/curl/socat，仅 Python 薄封装固定负载、检查和证据。
不新增 Python 依赖，不自研沙箱；工具/image 缺失或能力不支持时失败，不以普通宿主
子进程代替隔离执行。镜像许可证、权重/媒体权利及正式供应链审查分别处理。

## 风格、验证与命令

Python 3.12、snake_case、小型显式函数、既有 ProbeError；输入类型/角色不符则拒绝，
例如 `if role not in ALLOWED_ROLES: raise ProbeError("unknown diagnostic role")`。
测试使用 pytest 和最小 synthetic inspection，不依赖真实媒体或 API 密钥。

N1 采用 TDD，先验证新测试失败，再实现：

```bash
.venv/bin/python -m pytest -q tests/test_noapple_network_profiles.py tests/test_noapple_runner.py
.venv/bin/python -m ruff check scripts/noapple_network_profiles.py tests/test_noapple_network_profiles.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_harness.py
git diff --check
```

以上新文件命令是实施后的验证目标，不表示文件已经存在。无新 CLI 启动命令，不能
在规格阶段虚构可运行接口。N1 不改服务；N2 变更配置/文档时执行项目服务 curl hook。

## Always / Ask / Never

- Always：先验证实际角色/profile，精确 nonce 响应、有限资源、失败留证、按归属清理。
- Ask：本规格的正控例外；新增外部模型调用、数据运行、独立人员任命、正式批准。
- Never：用正控成功给负控授信、跳过失败、放宽正式 worker、泄漏真值、修改旧 sealed。

批准本规格只允许实现上述诊断，不是 Checkpoint A/B、独立角色确认或正式运行授权。

## N1 实施记录

已新增纯 `validate_network_profile` 与 60 项测试，五种封闭角色：worker、positive_vm、
positive_peer、listener_vm、listener_peer。只校验 inspection，不创建/启动容器；
peer ID 形状/对应 network 不能证明 peer 所有权或存活，N2 必须在调用前独立核实。
无安全标签覆盖/任意忽略字段入口。实际网络、严格整数 timeout、端口映射先校验；
再在副本上投影两个已核实差异复用原校验器，证据原件不变。

RED：模块缺失时测试收集失败；实现后组合回归 209 passed（N1 60 + 原资源/隔离 149）。
另以内存变异移除 network 匹配条件，四个原始 worker 网络反例全部失败，证明可捕获
正控网络被错误接受；生产文件没有写入变异。Ruff/format、mypy、Harness、diff 通过。

真实 VM 仅创建并 inspect 五种角色（不 start，不运行网络负载），新函数均接受精确
配置，并把其他四种角色拒绝为 worker；五个 nonce 归属容器均核验清理。
这是新校验器的真实字段兼容性，不替代 N2 正负连接对照、存活认证或完整 T2。
服务/config/API/v3/README 无变化，未重复服务 curl hook。

模块 SHA-256：`0da42deec0e42dfa685f16b62435288192d0e0985f5cff59ccf44ad4fabd803b`。
测试 SHA-256：`3309a39193dd5322e1b440cb1d30bf1c699b49d304c1b6654defc7cae062807a`。
用户选择追加跨模型复核并先确认方案；仅验证 AGY 1.1.27 可用，尚未发送新复核请求。
全量回归：2645 passed、5 项既有 skipped、15 warnings，79.62 秒。外部复核前不将
本批标为已独立审查，不提交/发布未经核对的新外部意见。

后续用户确认执行一次。AGY 1.1.27 / gemini-3.8-flash-high 的 plan+sandbox 请求
在 175.95 秒后返回 ERROR（stream interrupted），CLI exit 1、正文为空；只有
user_input/agent_response/error 元事件，没有工具调用或可核对复核意见。输入摘要
`71ca9d0d867fc3be3a3a23033aa9a896b9a5590b3a59fdafa0f3bd2f453a5d47`。
失败请求及回执保留在外置盘；未自动重试，不把错误文字中的 continue 当作授权。
N1 本地测试结果不变，外部复核仍未完成。

## 多次复核授权后的核对（2026-09-07）

用户随后明确允许 AGY 多次复核。同模型、plan+sandbox 的首个重试成功，
conversation `32dab644-a333-4247-8494-e8287470472f`，exit 0、SUCCESS、无工具调用。
原始输出 SHA-256 `2dcd326f832a35984336b57a89b0d975b72ba19aed4bb5b7ec7c2d37c81bae3e`。
原先中断的失败记录不覆盖；上述“未重试/未完成”是当时状态，不是最新结果。

五项意见逐项核对：接受 positive_peer 安全漂移、全角色端口、多余 server 参数的
测试缺口；将合法但网络不匹配的 server ID 与畸形/自身 ID 测试拆开，避免误归因。
命名意见未构成运行时缺陷：全部对象复用 `agu-resource-<nonce>-baseline`，控制器
逐对象分配唯一 nonce；名称仅约束归属，不赋予角色。角色来自可信控制器并核对
实际 network/timeout。补充明确契约与交叉角色拒绝测试，不放宽名称或安全检查。

本批 N1 94 项 + 原资源/隔离 149 项 = 243 passed。内存故障变异分别绕过 peer 安全、
peer ID 形状、自身 ID、端口、多余 server 检查，得到预期 4/5/1/20/4 个失败。
生产判断逻辑未改，模块仅补充文档说明；变异不落盘。Ruff/format、Harness、diff 通过。
新模块 SHA-256 `80fdf6eae534a8b605364aafe391eeafe393338194e297a09b21a6cc12782624`；
新测试 SHA-256 `793b058b1d3ffed56843e7cea56b5210ab14a85bf13545a3008c05fbf035b252`。
更新后的代码与测试已送第二次只读复核，输入 SHA-256
`86b0dec1e6671d3d946400a1a746cd12a89822b8ca83702831c909f35595f897`。
尚不以首轮模型意见替代新 SHA 的审查或正式独立验收；N2/N3、完整 T2 仍未完成。

第二次复核已返回 SUCCESS、exit 0、无工具调用，结论为无阻断问题；conversation
`9ec82e02-85dd-489d-9409-7730e0453a08`，64.56 秒。输出 SHA-256
`013094145c05bd2589d5d5b3ca9d0b3711293eef863e21fda8a923a4228bafdc`。
接受非阻断建议追加五种角色的 null PortBindings 正例，最终组合回归 248 passed
（N1 99 + 原有 149），Ruff/format 通过。最后五项测试为本地验证，未再次送外部模型。
测试最终 SHA-256 `05f06db4c6fc0146accfae35744ae166d96a9604cc1e2f1ce2d8daad9f58e72c`。
另外两项风格建议不改变实现：私有 peer 占位符在比较前必定替换；非字符串 server
在 JSON 输入范围内均不等于唯一允许的空字符串，现有条件已拒绝，不新增冗余判断。
补五项正例之前的全量命令 `.venv/bin/python -m pytest -q`：2679 passed、5 既有
skipped、15 warnings、76.19 秒；补测后运行上述三文件聚焦命令 248 passed、2.85 秒。
没有宣称外部模型独立执行测试。本轮两次成功调用即止，保留旧失败与每次独立回执。
本批只增加测试及内部说明，没有服务/config/API/v3/README 变化，服务 curl 不重复。
