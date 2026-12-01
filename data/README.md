# 原始数据

[打开原始数据 Release](https://github.com/zhaowenjie817724/uav-av-localization/releases/tag/data-20261201)

本次发布收录实验工作区 `data/archives/` 中现有的全部 13 个文件，共 **14,671,409,680 字节（14.67 GB / 13.66 GiB）**。其中包括 8 个原始数据 ZIP 和配套说明、许可证、映射及下载回执；这不是上游数据集所有发行版本的全集。实验预测和统计结果位于仓库的 `02_实验工程/outputs/experiments/`，论文图表输入位于 `03_论文图表/`。

| 原始文件 | 字节数 | 内容 |
|---|---:|---|
| `STARSS23/mic_dev.zip` | 3,370,049,004 | 开发集四通道麦克风阵列音频 |
| `STARSS23/video_dev.zip` | 4,102,871,214 | 开发集同步全景视频 |
| `STARSS23/metadata_dev.zip` | 1,165,845 | 开发集事件、方位和距离标注 |
| `STARSS23/foa_dev.zip` | 3,406,085,425 | 开发集一阶 Ambisonics 音频 |
| `STARSS23/foa_eval.zip` | 1,643,937,003 | 评测集一阶 Ambisonics 音频 |
| `STARSS23/README.md` | 28,707 | 官方数据说明 |
| `STARSS23/LICENSE` | 1,194 | 官方 MIT 许可证 |
| `STARSS23-v1.2/README.md` | 28,574 | v1.2 官方说明 |
| `STARSS23-eval/metadata_eval.zip` | 573,735 | 评测集官方标注 |
| `STARSS23-eval/metadata_eval_map_to_original_filenames.txt` | 3,284 | 评测录制原始文件名映射 |
| `AVQ/all_drone_noises.zip` | 60,045,688 | 原始无人机噪声录音 |
| `AVQ-flight/avq.zip` | 2,086,619,123 | 原始实飞音视频数据包 |
| `AVQ-flight/avq.zip.receipt.json` | 884 | 实飞包的来源与下载校验回执 |

## 自动下载与还原

使用 Python 3.11 或更新版本，在仓库根目录执行，无需安装第三方 Python 包：

```bash
python -X utf8 tools/download_raw_data.py
```

脚本依照 [raw-data-manifest.json](raw-data-manifest.json) 下载、验证并合并分卷，将原始 ZIP 和配套文件还原到 `02_实验工程/data/archives/`。完成一个文件后会删除自动下载的临时分卷；建议准备至少 20 GB 可用磁盘空间。已有文件的大小和 SHA-256 一致时自动跳过；发现不同内容时停止，不覆盖已有文件。网络中断后可重复执行同一命令续传。

只下载指定数据集，或核验已下载的数据：

```bash
python -X utf8 tools/download_raw_data.py --only AVQ
python -X utf8 tools/download_raw_data.py --only AVQ-flight
python -X utf8 tools/download_raw_data.py --only STARSS23 --only STARSS23-eval
python -X utf8 tools/download_raw_data.py --verify-only
```

## 手动下载

在 Release 的 Assets 中下载所需附件，放到同一目录。原始路径中的 `/` 在附件名称中变为 `--`；大于 512 MiB 的文件以 `.part001`、`.part002` 等数字后缀分卷。然后运行：

```bash
python -X utf8 tools/download_raw_data.py --from-directory /path/to/downloaded-assets
```

如只手动下载了某个数据集，加上相应的 `--only`。该模式不会联网，也不会删除手动下载的附件。附件中的分卷是连续二进制片段，单个分卷不能作为 ZIP 解压；合并后必须与清单中的完整文件 SHA-256 一致。

`--archives-dir /path/to/archives` 可以指定数据存放位置；默认路径与实验代码一致。`--keep-parts` 可保留自动下载的分卷，需要更多磁盘空间。

## 完整性与来源

[raw-data-manifest.json](raw-data-manifest.json) 同时记录完整原件和每个分卷的字节数及 SHA-256；Release 中另提供 `SHA256SUMS.txt`。`published_md5_verified: true` 表示本次还校验了已有记录中的发布方 MD5；未提供官方校验值的文件使用实际原件的 SHA-256 标识，不冒充官方校验值。AVQ 实飞包另与原下载回执核对。

来源、引用和许可证见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
