# Datasets

The training configurations use paired DIV2K HR and MATLAB bicubic LR images. Obtain DIV2K from the [dataset authors](https://data.vision.ee.ethz.ch/cvl/DIV2K/). Prepare aligned training patches and write them in BasicSR LMDB format. Match the HR and LR keys exactly, including each crop identifier. Each database directory contains the LMDB files and a BasicSR `meta_info.txt`.

| Data | Path relative to the repository root |
| --- | --- |
| DIV2K HR patches | `datasets/DIV2K_HR_sub_480.lmdb/` |
| DIV2K LR patches | `datasets/DIV2K_X2_sub_480.lmdb/`, `datasets/DIV2K_X3_sub_480.lmdb/`, `datasets/DIV2K_X4_sub_480.lmdb/` |
| Set5 HR and LR | `datasets/Set5/GTmod12/`, `datasets/Set5/LRbicx2/`, `datasets/Set5/LRbicx3/`, `datasets/Set5/LRbicx4/` |
| Set14 HR and LR | `datasets/Set14/GTmod12/`, `datasets/Set14/LRbicx2/`, `datasets/Set14/LRbicx3/`, `datasets/Set14/LRbicx4/` |

The loader takes random 64 × 64 LR crops during training and aligned HR crops at the selected scale. The `480` in the database names refers to the prepared database, while the training crop is controlled by `gt_size` in each YAML.

Set5 and Set14 use ordinary image folders. Each HR/LR pair should share a basename, or you can set `filename_tmpl` on the corresponding validation dataset. For another storage layout, change `dataroot_gt` and `dataroot_lq` in the training YAML.
