# ADR-001：无 Apple 授权依赖的独立验收路线

## 状态与日期

2026-09-06：用户已批准重新规划方向；以下技术方案待实施验证，不是验收通过记录。

## 背景

历史 TASK-0258 的 P2 要求 Apple Endpoint Security entitlement、用户批准和
外部认证的内核读隔离证据。该路线与用户不使用 Apple Developer 授权/签名的
约束冲突。普通 AGU Python/FastAPI 分析并不需要这些平台能力。

## 决策

为未来交付设立独立的 `noapple-v1` 验收策略，阶段名使用 P2N–P5N。
保留 P0 和 exact-SHA P1 的历史成果；后续代码必须接受自己的独立审查。
旧 P2–P5、sealed receipt、v1/v2 terminal outcome 和生产授权校验保持原义，
不把新报告转换成旧平台 attestation，也不修改旧门禁来接受新策略。

日常分析留在 Mac 的 Python 3.12 `.venv`。正式独立验收拟使用 Linux 隔离运行器：
优先 Podman（Mac 使用其 Linux VM），已有受控 Linux 主机也可承载相同策略。
人工真值由独立数据保管人留在运行器之外，预测封存后再由独立评分器读取。

新策略证明的是在声明的受信任运行器边界内的输入隔离、无标签预测、结果完整性
和独立评分；**不证明 macOS 内核级全部读取被认证记录**，也不防御恶意宿主
管理员或内核被攻破。该威胁模型变化必须在每份新验收报告中显式注明。
如果未来确需原强度的内核证明，另行设计 Linux 可信提供方，不用容器日志代替。

## 替代方案

- 单纯 Python 子进程/文件 hash：可调试，不足以隔离标签或证明独立执行，不能正式验收。
- Podman：采用现成 Linux OCI 隔离能力；AGU 只实现策略、封存和评分 adapter。
- Colima：可替换的 Mac Linux 运行环境，但需通过相同测试，不并行维护第二套业务流程。
- bubblewrap：可供已有 Linux 环境试验；不是完整安全策略，首版不自组低层沙箱。
- Apple Endpoint Security：保留历史文档，退出本次后续交付关键路径。

## 不变条件与后果

独立、合法可用、production/source-disjoint 数据，隐藏因果标签，逐来源事件
precision/recall 均 ≥0.85，以及独立 VLM 闭环仍为硬门禁。身份验收单独执行，
不能以事件指标代替。不得在 held-out 上调参，不得用平均值掩盖失败来源。

新策略、单次 run authorization 和最终 promotion approval 是三个不同对象。
本次同意重拟方案不等于批准使用私有数据、自动造人工决策、执行盲测或上线。
本轮仅修改规划与导航，不安装虚拟机，不运行正式模型实验，不改变现有 API。

实施与来源详见 [执行计划](../harness/P0-P5-NOAPPLE-PLAN-20260906.md)。
