# Implementation Plan: AGU Python 3.12 canonical environment migration

## Overview

将 AGU 唯一的 `.venv` 从 Python 3.11 迁移到本机 Python 3.12，使用仓库
`pyproject.toml`/`uv.lock` 重新解析并安装服务、推理、训练、开发和可选离线
能力依赖；同步维护文档、CI、Docker 与验证脚本，修复因磁盘/平台假设暴露的
测试问题，并通过全量测试和 FastAPI 轻量任务冒烟。

## Architecture decisions

- `.venv` 仍是 AGU 唯一环境，版本固定为 Python 3.12；不创建并行 `venv/`。
- 依赖事实来源使用 `pyproject.toml` 与 `uv.lock`；废弃根目录旧版
  `requirements.txt` 中不适配现代 Python 的历史锁定集合，保留兼容入口但改为
  指向可复现的项目 extras。
- 迁移前将旧环境移到同一磁盘的明确备份路径，成功验证后仍保留，便于回滚；不
  删除数据集、模型、分析输出或用户媒体。
- 只修复由 Python 3.12/跨磁盘迁移直接触发的运行与验证问题；历史证据文档保留
  原始环境描述，不伪造旧实验的 Python 版本。

## Task list

### Phase 1: Baseline and dependency contract

- [x] 记录当前 Git、Python、uv、依赖、模型与磁盘基线。
- [x] 检查 `pyproject.toml`、`uv.lock`、requirements 入口、CI、Docker、VS Code
  与维护文档中的 Python 版本和命令。

### Phase 2: Canonical Python 3.12 environment

- [x] 将项目运行时契约、安装入口和维护文档统一到 Python 3.12。
- [x] 使用 Python 3.12 重建 `.venv`，按锁文件安装所需 extras。
- [x] 验证 `pip check`、关键依赖导入、模型加载、CLI 与 Python 编译。

### Checkpoint: dependency boundary

- [x] `.venv/bin/python` 为 3.12.x。
- [x] `uv sync --locked` 或等价锁定安装成功。
- [x] 服务、推理、人脸、训练、OCR/VLM 可选入口没有导入回归。

### Phase 3: Runtime and automation repair

- [x] 修复迁移后暴露的跨磁盘临时文件、进程回收和固定环境契约测试。
- [x] 更新 GitHub CI、release、Docker 和本地 harness，使自动化使用 Python 3.12。
- [x] 为迁移相关行为补充回归测试，并保持 v3 推理预处理契约不变。

### Phase 4: Final verification

- [x] 运行 AGU harness 与完整 pytest。
- [x] 启动 FastAPI，验证 `/health`、`/ready`、分析任务提交和完成状态。
- [x] 运行 CLI、Ruff、编译、依赖一致性和构建检查。
- [x] 写入最终验证记录与剩余风险；确认 Git 工作区变更可审阅。

## Acceptance criteria

- `.venv/pyvenv.cfg` 与 `.venv/bin/python --version` 显示 Python 3.12。
- `pip check` 无 broken requirements，核心服务/推理/人脸依赖可导入。
- 迁移相关测试不再因旧 Python、旧绝对路径、跨设备 hard-link 或未处理的
  process-group mock 失败。
- `python scripts/verify_harness.py --run-tests` 通过。
- FastAPI 本地轻量分析任务完成且返回完整状态/结果形状。
- 不提交 `.env`、模型、数据集、视频、输出或 `.venv`。

## Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| 旧 `.venv` 被覆盖 | High | 先移动到同磁盘带时间戳的备份目录，验证后再决定保留周期 |
| PyTorch/torchvision 或 MLX wheel 不兼容 | High | 使用锁文件和 Python 3.12 wheel，逐项导入及 MPS/模型冒烟 |
| 历史测试绑定旧机器环境 | Medium | 区分历史证据与当前可复现契约，增加动态/跨设备安全测试 |
| 文档/CI 仍调用 3.11 | Medium | 扫描维护文件并纳入 harness 检查 |

## Open questions

- 保留 Python 3.10/3.12 的 framework CI 矩阵，用于验证公开的 `requires-python >=3.10`
  包兼容性；AGU 本地 canonical `.venv`、服务 CI、release 和 Docker 统一为 Python 3.12。
