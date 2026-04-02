# Fuzhou 15-minute Walking Catchment Project

本项目目录：

- `F:\GlobalReachableArea\fuzhou_15walking_catchment`

这是 `city_23 / Fuzhou` 可达圈分析与聚类的主工作区。

Primary operating guide for new agent threads:

- `AGENTS.md`

## 已包含内容

- 历史输入：`inputs`
- 历史方法：`methods`
- 历史检查点：`checkpoints`
- 历史方法说明：`docs`
- 当前线程记忆与项目规则：`context`
- 项目本地 Python 运行时与虚拟环境：`.runtime`、`.venv`

## 当前推荐主方法

- `patchwise_profile_clustering`

核心结果位于：

- `methods/patchwise_profile_clustering/outputs/core`

## 环境规则

所有 Python 代码、脚本、测试和 notebook 必须使用：

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv`

本项目不再依赖全局 `conda`。本地解释器位于：

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe`

初始化与激活入口：

- `scripts/Bootstrap-LocalPythonRuntime.ps1`
- `scripts/Activate-ProjectPython.ps1`

先阅读：

- `AGENTS.md`
- `ENVIRONMENT.md`
- `context/NEXT_THREAD_START.md`
- `context/PROJECT_CONTEXT.md`
- `context/DECISIONS_LOG.md`
