# City_23 历史方法说明

本目录已经内置到项目 `F:\GlobalReachableArea\fuzhou_15walking_catchment` 中，用于集中管理 `city_23` 的输入数据、方法脚本、中间检查点和历史结果。

## 目录结构

- `inputs`
  - 历史输入栅格。
- `methods`
  - 按方法版本组织的脚本与结果。
- `checkpoints`
  - 可跨方法复用的全点中间检查点。
- `docs`
  - 当前说明文档与文件清单。

## 方法版本说明

### `baseline`

- 用途：最基础的非分区基线方法。
- 当前状态：`outputs/core` 预留为空，方便后续补充非人口加权的 baseline 主结果。
- 派生结果：现有人口加权平均结果位于 `outputs/derived/population_weighted`。

### `sample_shape_clustering`

- 用途：基于抽样起点的 15 分钟可达圈形态聚类。
- 特点：不是全点方案，主要用于早期探索和对比。

### `boundary_spatial_clustering`

- 用途：加入城市边界约束和空间位置约束后的抽样聚类。
- 特点：相较纯抽样形态聚类，更强调空间连续性。

### `fullpoint_radial_clustering`

- 用途：全点计算后，基于 `Radial uniformity variance(r(theta))` 的 `MiniBatchKMeans` 分区。
- 派生结果：`shape medoid` 对照图和摘要位于 `outputs/derived/shape_medoids`。

### `patchwise_profile_clustering`

- 用途：先构建连续小片区，再基于加权面积、归一化 radial profile 和软化后的 axis ratio 聚类。
- 当前推荐主版本：这是目前最推荐继续扩展的一版。
- 推荐原因：空间连续性最好，核心文件位于 `methods/patchwise_profile_clustering`。

## 关于“人口加权”的组织方式

- “人口加权”不是独立版本，而是一种统计口径或派生结果层。
- 当前只有 `baseline` 方法下放置了人口加权结果。
- 后续如为其他方法补做人群加权统计，应统一放入对应方法目录下的 `outputs/derived/population_weighted`。

## 文件类型说明

- 输入文件：位于 `inputs`
- 核心结果：位于各方法目录的 `outputs/core`
- 派生结果：位于各方法目录的 `outputs/derived`
- 中间检查点：位于 `checkpoints`
- 脚本：位于各方法目录的 `scripts`

## 使用提醒

- 本项目已经内置了 `city_23` 的历史方法和结果，不需要依赖外部归档包。
- 部分脚本保留了生成时的原始路径假设或方法依赖关系，若未来需要直接重跑，请先统一校对路径与导入设置。
- 更细的文件对应关系见同目录下的 `[city23_file_manifest.csv](F:/GlobalReachableArea/fuzhou_15walking_catchment/docs/city23_file_manifest.csv)`。
