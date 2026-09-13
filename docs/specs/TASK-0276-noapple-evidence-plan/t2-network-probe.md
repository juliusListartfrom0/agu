# T2 N2/N3：可重复合成网络探针

日期：2026-09-07。范围：已批准的 N2 网络诊断实现与四个支持 case 的 N3 实机重放。
不是完整 T2、Checkpoint A、独立数据、正式运行或准确率验收。
前置上下文：Wiki `agu-current-state`、[批准的 profile 契约](t2-network-probe-contract.md)、
[既有可行性矩阵](t2-network-feasibility.md)。N1 已保存为本地提交 `6265dec`，未推送/合并。

## 实现与复用边界

- 新 CLI：`.venv/bin/python -m scripts.probe_noapple_network`。
- 新 Settings：`eval_network_probe_enabled=false`，curl/socat image ID 默认空。
  配置分别经 `BASKETBALL_EVAL_NETWORK_PROBE_ENABLED`、
  `BASKETBALL_EVAL_NETWORK_CURL_IMAGE_ID`、`BASKETBALL_EVAL_NETWORK_SOCAT_IMAGE_ID` 读取。
  复用已有 executable/machine/report 字段；report 为必填新绝对路径，父目录可信且规范。
  `.env.example`、README 与 API 配置说明同步；不更改分析接口或 v3 预处理。
- 固定顺序：创建受限监听器→核对实际 profile/命令及就绪日志→正控→负控→正控。
  每个客户端前后核对服务端持续运行、StartedAt 未变；客户端核对精确输出、退出码、
  Pid=0、无 OOM/错误和实际 profile。正控失败不继续记负控通过。
- 所有对象创建前登记随机 nonce/名称，创建后登记 CID/回执/inspection；
  finally 在清理前捕获 inspection/logs，清理按原 helper 核对归属并验证消失。
  未知创建回执即使当前名称不存在也不认证清理，保留人工核对标志。
- 沿用 Podman、curl/socat、已有 bounded command/cancellation/report helper，
  不增加依赖或自研沙箱，不拉取镜像，无普通宿主子进程 fallback。
  镜像调用许可与正式供应链/再分发批准分离，沿用矩阵中的许可证边界。
- [Podman 官方 create 文档](https://docs.podman.io/en/latest/markdown/podman-create.1.html)
  明确 host 与 container:id 的网络含义；host 仅给可信合成正控，不给负控。
  socat 官网手册抓取超时，改用已安装二进制 `socat -h` 核对 `-U` 右到左单向传输；
  UDP 实机日志用于修正具体就绪标记，不根据猜测省略就绪检查。

## 四个支持 case

| case | 监听器 / 正控网络 | 负控 | 同镜像客户端结果 |
| --- | --- | --- | --- |
| loopback_tcp4 | none / 精确监听器 namespace | 原始 none | 0+精确 HTTP nonce / 7+连接失败 / 0+精确 nonce |
| loopback_tcp6 | none / 精确监听器 namespace | 原始 none | 0 / 7 / 0，同上 |
| vm_tcp4 | Linux VM host / host | 原始 none | 0 / 7 / 0，同上 |
| vm_udp4 | Linux VM host / host | 原始 none | 0+精确回显 / 1+sendto Network unreachable / 0+精确回显 |

VM 地址必须来自实际 `ip -j -4 addr show scope global` 中唯一 UP/global RFC1918
地址，非回环；临时端口在 40000–54999 随机选择。禁止任意 URL/socket/命令配置。
监听器 30 秒，客户端 4 秒；零 host binds/ports、只读根、UID/GID65534、
cap-drop ALL、no-new-privileges、128MiB memory/swap、32 PIDs、1 CPU 始终保留。
TCP socat 另限两个子进程；UDP 不使用不兼容的 max-children，依赖 cgroup PID 限额。

## 验证与失败证据

1. RED：新模块不存在时收集失败；新增生命周期与 CLI 测试在实现前失败。
2. 首次实机：三个 TCP case 通过，UDP 因代码等待 `starting receive loop` 失败。
   保留日志显示 `receiving on AF=2`；按真实日志改 fixture，先见 UDP 回归失败，
   再修复就绪标记。没有放宽正控或将失败算通过，首次 13 个对象均清理。
3. 修复后完整 CLI：四 case 全通过，16 个对象均保留 inspection/logs 并清理确认；
   随后 Podman label inventory 为 `[]`。`operator_reconciliation_required=false`。
4. 真实取消：在确认监听器 start 返回后，控制器注入 SIGTERM。CLI exit 1、报告失败，
   原始取消错误保留，单个监听器按归属清理；无残留，不宣称断电/SIGKILL恢复。
5. 同一报告路径再次调用被拒绝，原始成功报告 SHA 不变；不覆盖旧结果。
6. 聚焦四文件：301 passed。最终新增网络文件：53 passed。
   `.venv/bin/python -m pytest -q`：2737 passed、5 既有 skipped、15 warnings、75.79s。
   Ruff/format、mypy `--follow-imports=silent`、Harness、diff 检查通过。
7. 内存故障变异：部分 nonce 匹配、未知创建错误标记已清理、跳过监听器存活、跳过
   结果判定分别导致预期 4/1/1/2 个测试失败；变异未写入文件。
8. 服务 hook：本地启动 FastAPI，curl `/health`=ok、`/ready`=ready；提交 20 帧
   全黑合成视频，返回 pending/task_id，查询 completed/progress100/error=null、空 records。
   task_id `56f725b6339c452bbb8cc8bc93f68d55`。VLM off、无真实媒体或球员信息。
   请求字段与 README/API/schema 一致；临时服务正常退出、端口不再监听。

## 字节绑定

回执存于用户指定外置盘，原始 JSON/日志不提交仓库。摘要不是独立签名。

| 文件/报告 | SHA-256 |
| --- | --- |
| 新网络模块 | c789d01b7dee9528f3ec0bfdcc8c6cb63f7b23c3a84f2a2a2edad342c7685ea3 |
| 网络测试 | 8f028db92f115d852abfa131ec65e2e6ea320397cd09e8df1d8ac2a2540e78af |
| 首次失败报告 | fd4c580a81184e9d77cd4716430f970d84797df146813441885c73663dbf15b6 |
| 修复后四 case 报告 | 114d9436e8333d74494cc7087c5ecd96568f36f7d1a75536850074cbe80c525d |
| 实机取消报告 | bcc614f19d7ce2ca6e3d4d7e7a843e983c0516c03ad6e088dbdb0db7a0c927bb |

## 外部审查与未完成边界

按用户多次授权，AGY 1.1.27 / gemini-3.8-flash-high，plan+sandbox、每次独立回执：
首次 22514-byte 输入超时、无正文；第二次缩小到生命周期，CLI exit 0 但最终
result=ERROR/stream interrupted，不能只看退出码。部分正文的六条意见逐项核对：
ProbeError 实际继承 ValueError；run_command 明确合并 stderr；实际 Podman 已退出
Pid 为 0；loopback UDP 不在允许 case 内；private_ipv4 抛 ProbeError；NETWORK_CASES
实际在模块顶部定义。因此均未建立所述缺陷，其中截取材料未给足定义的问题需补全。
第三次提供确切辅助契约与完整局部定义后，再次 ERROR/stream interrupted，CLI exit 1、
正文为空、173.73s。输入 SHA `a865042a25f2312a57f01b2533d6deb2ea02bf45c9f201d5292b15aa18fa2700`，
输出 SHA `2d9a0bb068a1d0877bb9536100737694ebbdeb3647a32572c7946e57051c9498`。
三次有界尝试已用完，停止自动重试；须选择人工复核、恢复后重试或明确接受延期复核。
没有切换模型/服务或使用新凭证，不把中断或部分意见算审查完成。本批 N2 暂未提交/发布。

完整覆盖审查、pathname/abstract Unix（原始负控不得改 MCS）、DNS/IPv6 UDP/其他出口、
SIGKILL/断电持久恢复、正式 adapter、管理员/独立角色和镜像冻结仍未完成。
本工具只接通四个固定诊断 case，不替代上述子项或 T3–T8，所有报告权限旗标为 false。
