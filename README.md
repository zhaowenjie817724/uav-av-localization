# 无人机音视觉定位实验：代码与原始数据

本仓库整理音视觉方位估计、多候选圆周滤波和联邦房间级保形校准（Fed-CRC）的实验代码、原始数据、逐帧预测、统计结果及论文图表程序。

- [实验代码](02_实验工程/)：299 个原始源码文件，保留原有目录和相对导入关系。
- [原始数据下载（GitHub Release）](https://github.com/zhaowenjie817724/uav-av-localization/releases/tag/data-20261201)：STARSS23 和 AVQ 的本地归档原件，包含音频、视频、标注和来源说明。
- [数据清单与还原说明](data/README.md)：逐文件大小、SHA-256、来源和下载方法。
- [结果核对报告](04_核对记录/结果核对报告.md)及[源码索引](04_核对记录/source_inventory.csv)。

## 快速复算已有结果

Python 3.11 或更新版本，在仓库根目录执行：

```bash
python -m pip install -r requirements-review.txt
python -X utf8 tools/check_results.py
```

该命令使用仓库内的官方标注和已保存预测，重新计算点误差、命中率、配对比较、覆盖率及弧宽。无需 GPU，也无需先下载完整音视频。终端显示 `passed: true` 表示与归档结果一致；核对结果写入 `04_核对记录/`。这是对已完成实验的重新评分，不会重新训练模型。

## 下载原始数据

```bash
python -X utf8 tools/download_raw_data.py
```

脚本从本仓库的 Release 下载数据分卷，按清单验证 SHA-256，再还原到 `02_实验工程/data/archives/`。文件内容与本地归档原件逐字节一致；数据 ZIP 保持原样，程序直接读取 ZIP 内成员。只取某个数据集可用：

```bash
python -X utf8 tools/download_raw_data.py --only AVQ
python -X utf8 tools/download_raw_data.py --only STARSS23-eval
```

完整下载规模、磁盘空间和手动下载方法见[数据说明](data/README.md)。仓库的 `Code → Download ZIP` 包含源码和结果；大体积原始音视频位于 Release 附件。

## 代码入口

以下日期目录均位于 `02_实验工程/outputs/experiments/`，日期仅用于保留实验版本。

| 内容 | 入口 |
|---|---|
| 数据索引、特征与缓存 | `02_实验工程/scripts/dataset.py`、`features.py`、`acoustics.py`、`cache.py` |
| 圆周滤波与视觉融合 | `20261125-4090/grid.py`、`20261126-confirm/methods.py`、`20261127-optimize/optimization.py` |
| 基线训练与推理 | `20261125-avseld/`、`20261126-confirm/server.py` |
| 公开强模型推理 | `20261127-strong/strong.py` |
| 旋翼噪声与 AVQ 实飞验证 | `20261127-local/strong_noise.py`、`avq_external.py` |
| 不确定度与联邦校准 | `20261128-coverage/equal_coverage.py`、`20261128-fedcrc/fed_crc.py`、`fed_crc_ablations.py` |
| 评分与配对统计 | `20261126-confirm/score.py`、`stats.py`、`20261128-v4/confirm_v4.py` |
| 论文图表 | `03_论文图表/figures/make_figures.py`、`03_论文图表/tables/make_tables.py` |

完整训练和推理的基础依赖见 [requirements.txt](02_实验工程/requirements.txt)；第三方模型还需各自环境和预训练权重。现有源码、配置及历史启动脚本已保留，整套实验包含多个阶段，不是一个命令从头训练的流程。生成的特征缓存和模型权重不属于原始数据附件。

## 检查记录与来源

原始交付包含 80 项通过的测试记录，另有 1 项依赖开发集缓存的测试未执行，详见[程序检查记录](04_核对记录/程序检查记录.md)。仓库发布时的复算及完整性检查记录见 [publication_check.json](data/publication_check.json)。

数据与第三方代码的来源及许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。STARSS23 的 MIT 许可和第三方模型许可证保留在各自目录中。使用数据时请引用原发布者。
