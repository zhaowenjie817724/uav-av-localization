# 第三方数据与代码

## STARSS23

STARSS23 数据的原始作者及引用信息见随数据保留的 [README](02_实验工程/data/archives/STARSS23/README.md) 和 [MIT LICENSE](02_实验工程/data/archives/STARSS23/LICENSE)。开发集归档对应 [Zenodo 7880637](https://zenodo.org/records/7880637)，DOI 为 `10.5281/zenodo.7880637`。评测标注和 v1.2 说明作为独立文件保留；完整归档及 SHA-256 见 [raw-data-manifest.json](data/raw-data-manifest.json)。开发集下载来源还包括[固定版本镜像](https://huggingface.co/datasets/cssen/audio_visual_starss23_son/tree/b588a65211c73b0d556d7827b587801d7297a422)。

## AVQ

无人机噪声包 `all_drone_noises.zip` 来自 [Zenodo 4553667](https://zenodo.org/records/4553667)，DOI 为 `10.5281/zenodo.4553667`，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。作者、论文及引用信息以原发布页为准。

实飞包 `avq.zip` 来自作者的[原始下载地址](https://webspace.eecs.qmul.ac.uk/lin.wang/download/avq.zip)。该包的下载回执随原始数据发布；其 SHA-256 对应实际收到的文件，不能替代发布者未提供的官方校验值。噪声包的 CC BY 4.0 声明只按该发布记录记录，不推定为所有其他附件的统一许可；实飞包内的说明和作者原始条款继续适用。

数据附件只做二进制分卷，没有修改音频、视频或标签。合并分卷可还原原始文件。

## 第三方模型实现

以下代码按原有目录保留，沿用各自许可证：

- [avseld-d712445/LICENSE](02_实验工程/outputs/experiments/_upstream/avseld-d712445/LICENSE)
- [ovseld-3beb131/LICENSE](02_实验工程/outputs/experiments/_upstream/ovseld-3beb131/LICENSE)

各模型的 README、引用信息和依赖文件与对应源码一起归档。本说明不对整个仓库统一授予第三方许可证。
