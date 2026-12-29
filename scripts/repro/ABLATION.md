# 长跨度重建的加帧消融

另见 [ZPressor++ 固定相机与高斯数的可恢复性实验](RECOVERY.md)，分析低覆盖与原始观测的关系，并比较重选锚帧和颜色优化。

本实验沿用 [RE10K 压力测试](README.md) 的 `wide` 和 `dense`。每段视频的首尾帧、裁剪内参、目标图像与目标位姿相同。`dense` 包含全部 6 个原输入，另外在最长帧间隙逐次补入 6 帧。实际共有帧按原始帧号关联。每个条件都使用固定的 3 张未参与推理的目标图，分别计算全图 PSNR、SSIM 和 VGG LPIPS，再按场景等权平均。视频的时间跨度与实际空间大小并不等价。

## 从图像到网格

1. [骨干网络](../../src/model/encoder/backbone/backbone_local_global.py#L168)在偶数层把张量整理成 `(B·V, L, C)`，每张图独立注意。在奇数层变为 `(B, V·L, C)`，同场景所有图的 token 共同参与注意力。新增图也会影响原图的表征。输入数翻倍时全局注意力分数的元素数增至四倍，计算量的变化本身不能证明质量下降。
2. [三个预测分支](../../src/model/encoder/encoder_trisplat.py#L545)读取共享特征。点图分支给出 `local_pts` 和深度 `depths`。图元分支再融合 RGB，预测 `densities` 和 `raw_params`。相机头输出相机到世界的变换 `c2w`，左乘首相机的逆变换。[推理分支](../../src/model/encoder/encoder_trisplat.py#L601)在 pose-free 模式直接选预测相机，因此仅改输入批次的 `extrinsics` 无法完成位姿消融。
3. [三角形解码](../../src/model/encoder/encoder_trisplat.py#L866)用局部点与原图估计和修正法线。[三角适配器](../../src/model/encoder/common/triangle_adapter.py#L117)从内参和像素得到单位射线 `u`，中心是 `C = t + R·u·d`。边长也随深度 `d` 变化。顶点是 `C + R·R_local·(T_k ⊙ S)`。因此相机旋转同时改变中心和朝向，点图会影响中心、法线和尺寸。单换图元属性仍可能改变颜色、不透明度、尺寸和回退旋转。
4. [直接导出](../../src/mesh/tsdf_gs2d.py#L4131)将各视角生成的三角形汇集，经过不透明度筛选、量化去重和[几何分位数清理](../../src/mesh/tsdf_gs2d.py#L3150)。[网格评估](run_stress.py#L206)采用完整网格、最近命中、每轴两倍超采样及原有的模糊设置。一个新面可以填补缺口，也可以挡住更准确的旧面。覆盖率只能说明射线是否命中。

[RE10K 训练脚本](../train/train_re10k.sh#L36)默认使用 6 张，允许覆盖视图数。[训练配方](../../config/experiment/trisplat_re10k_triangle_refiner_unet_10m_wide.yaml#L17)还定义了构造图元时使用标注位姿的调度。默认配置提供了训练与推理分布可能不同的线索，无法单独证明公开权重的实际训练历史或退化成因。

## 如何分离各项变化

[运行脚本](run_ablation.py)在 `_forward_triangle` 入口捕获模型预测，冻结权重与各分支张量。重放原始条件并逐像素对照旧的预测图及参考图。不能把不同尺度下直接换相机的结果当作纯位姿效应。

评估坐标系按标注输入相机中心的最大两两距离归一化。模型只把首帧设为参考相机，预测轨迹的最大间距 `B` 未必等于 1。对原始网格做尺度对照时，复用同一份 PLY，将目标相机平移乘 `B`，等效于将网格除以 `B`。`B` 完全取自预测输入相机。脚本同时检查共有六帧与完整十二帧对应的预测最大间距相同。

跨组换位姿时，若局部点图的原生间距为 `B_local`，相机来自间距为 `B_pose` 的预测，则平移乘 `B_local / B_pose`。目标相机平移乘 `B_local`。标注轨迹按 `B_pose = 1` 处理。这保留了原生点图与法线修正过程，没有用目标图像优化尺度。标注轨迹来自数据集，存在估计误差。

| 条件 | 点图和图元属性来源 | 位姿来源 | 输出视角 |
| --- | --- | --- | --- |
| A `aligned_six` | 6 | 6 | 原 6 |
| E `aligned_pose` | 6 | 12 | 原 6 |
| D `aligned_fixed` | 12 | 6 | 原 6 |
| C `aligned_shared` | 12 | 12 | 原 6 |
| F `aligned_twelve` | 12 | 12 | 全 12 |

对同一指标分别计算两种替换顺序的边际差，均分交互项 `C−D−E+A`。位姿项 `[(E−A)+(C−D)]/2` 加局部预测项 `[(D−A)+(C−E)]/2` 恰好等于 `C−A`。再加 `F−C` 得到完整变化。最后一项包含重新导出时过滤阈值与遮挡的变化。分解对上述顺序及渲染约定成立，不能定位某一个注意力层或推断总体因果比例。

另外保留 5 个未对齐条件，4 个固定其他分支、分别只换旋转、平移、点图或属性的条件，以及 3 个标注相机条件。脚本检查共有帧的像素、相机和测试帧隔离。按原始分数升降分组仅用于事后描述。

```bash
python scripts/repro/run_ablation.py
python scripts/repro/summarize_ablation.py
```

使用 `--capture-only` 仅缓存前向张量。修改权重、推理配置或推理代码后加 `--force` 重算。`outputs/ablation/summary.md`、`frames.csv`、`study.json` 和 `images/` 仅在本地生成。

## ZPressor 同帧对照

使用 [ZPressor 指定版本](https://github.com/ziplab/ZPressor/tree/7969f8bff4489527e53cf46838e063811e970408) 提供的 RE10K 权重。所选骨干的发布尺寸为 256 × 256，这里都直接输入 TriSplat 使用的 224 × 224 图。维持相同测试相机、裁剪内参和逐像素目标，沿用各自的渲染方式。在这批固定视频上比较新视角图像质量，无法推断官方榜单排名、城市级重建能力或表面精度。

* `--both` 分别用数据集输入位姿和尺度统一后的 TriSplat 预测输入位姿。前者与 `gt6/gt12` 配对，后者与 `aligned_six/aligned_twelve` 配对。ZPressor++ 的压缩器可以从特征选帧，完整骨干仍需要相机。LVSM 特征本身就包含相机射线。更换相机时，锚帧也可能变化。
* [MVSplat 与 pixelSplat](run_zp_explicit.py)将输入和目标平移同步还原到 RE10K 原始长度单位。MVSplat + ZPressor 使用 6 个锚，MVSplat + ZPressor++ 自适应上限 10。额外以同一权重将上限降为 6，仍从全部 12 个输入中选取。该操作同时改变支持视角与压缩率条件。
* pixelSplat + ZPressor++ 为节省内存使用内置的 `3136` 空间 token 上限、至多 6 个锚，沿独立射线分批计算，固定 PyTorch 随机种子 `42`。可以用 `--pixel-budget 10 --pixel-tokens 0` 恢复更大的配置，所需内存显著增加。
* [CPU 光栅器](render_zp_cpu.py)按发布代码使用的 [3DGS 光栅器版本](https://github.com/dcharatan/diff-gaussian-rasterization-modified/tree/1250c420ebb945f0dce9945086e22faab9157c92)实现前向评估，使用黑色背景、球谐颜色和按深度的透明度混合。需要 C++17 编译器。包含数值测试，未和 CUDA 逐像素实机比对。
* [LVSM + ZPressor++](run_zp_lvsm.py)用官方函数联合调整输入和测试相机坐标，直接生成 RGB。模型只获得输入图及相机参数。固定锚帧实验沿用原 6 张的锚帧编号和顺序，保留 12 张的特征并重算支持邻域。该对照反映锚帧与邻域选择的联合影响。

在 RE10K 复现环境中使用 Python 3.11。各模型的源码包都叫 `src`，下列命令分进程运行。第三方仓库放在忽略目录，各模型在加载前检查权重 SHA-256。若已经准备了对应版本则跳过下载。

```bash
git clone https://github.com/ziplab/ZPressor.git outputs/ZPressor-main
git -C outputs/ZPressor-main switch --detach 7969f8bff4489527e53cf46838e063811e970408
git clone https://github.com/facebookresearch/dino.git outputs/dino-main
git -C outputs/dino-main switch --detach 7c446df5b9f45747937fb0d72314eb9f7b66930a
python -m pip install --target outputs/lvsm_deps --no-deps easydict==1.13
base=https://huggingface.co/lhmd/ZPressor/resolve/93719eb5a73e8f599023170d2e17ef40a97a8043
for f in mvsplat-re10k-zpressor-pp-256x256.ckpt mvsplat-re10k-zpressor-n200-256x256.ckpt pixelsplat-re10k-zpressor-pp-256x256.ckpt lvsm-re10k-zpressor-pp-256x256.pt
do
  curl -fL --retry 3 -o "checkpoints/$f" "$base/$f"
done
curl -fL --retry 3 -o checkpoints/scene_decoder_only_256.pt https://huggingface.co/coast01/LVSM/resolve/d8aaea3abb9da87b805005f4f848ff09c8b2bced/scene_decoder_only_256.pt
```

```bash
python scripts/repro/run_zp_explicit.py --model mvsplat --both
python scripts/repro/run_zp_explicit.py --model mvsplat_v1 --both
python scripts/repro/run_zp_explicit.py --model pixelsplat --both
python scripts/repro/run_zp_explicit.py --model mvsplat_cap6 --variant dense --both
python scripts/repro/run_zp_lvsm.py --both
python scripts/repro/run_zp_lvsm.py --lock-anchors
python scripts/repro/score_zpressor.py --locked --cap6
python scripts/repro/summarize_ablation.py --models mvsplat mvsplat_v1 pixelsplat lvsm --locked --cap6
python -m unittest scripts.repro.test_run_stress scripts.repro.test_ablation scripts.repro.test_render_zp_cpu scripts.repro.test_pack_splats
pnpm --dir viewer run build
python scripts/repro/build_viewer.py --refresh-views
```

最后一条命令假设已经[构建过场景库](README.md#交互查看器)。初次构建去掉 `--refresh-views`。在本机查看器进入 [TriSplat 消融](http://127.0.0.1:8765/#ablation) 或 [模型对照](http://127.0.0.1:8765/#zpressor)。点选有三维结果的模型图打开对应测试机位。消融页面的 WebP 使用无损编码。网页无需分发网络权重、绝对路径或中间张量。

三维对照沿用统一尺度评测的坐标系。TriSplat 的原位姿网格与 GT 位姿网格都除以预测最大间距 B。ZPressor 高斯中心除以 `unit_scale`，协方差除以 `unit_scale` 的平方。[高斯导出器](pack_splats.py)仅保留不透明度达到 1/255 的图元，编码为 16 位位置、半精度 Cholesky 因子和 8 位 RGBA。网页以首个输入机位的方向固定球谐颜色，[渲染器](../../viewer/splats.js)根据实时相机投影各向异性形状并按深度混合。轻量预览额外按不透明度抽样，调整足迹和透明度以缓解空洞，可能引入模糊。模型指标和图片对照均采用完整离线渲染。
