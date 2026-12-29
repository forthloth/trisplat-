# TriSplat 网格复现与压力测试

这组脚本用 [TriSplat 的 RE10K 权重](https://huggingface.co/lhmd/TriSplat)从稀疏照片直接导出带顶点颜色的三角网格，再用未参与推理的真实视频帧检查新视角。实验比较拉大输入跨度和增加视图数量对重建质量的影响，并测量视点离开已观测区间后的渲染误差和覆盖率。

所有命令都从仓库根目录执行。代码和场景清单可以随仓库同步，数据、权重、缓存、图像和评估结果保留在本地。

## 环境与权重

以下两种环境任选一种。这里只复现已训练模型的推理与网格评估。

### CPU 复现环境

Apple Silicon 上的复现使用 Python 3.11、PyTorch 2.5.1、torchvision 0.20.1 和 Open3D 0.19.0。下列命令只在安装时替换上游的 Open3D 版本，保留仓库的依赖文件。直接导出网格和 Open3D 射线渲染可在 CPU 上运行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel 'setuptools<80'
sed 's/^open3d==0.18.0$/open3d==0.19.0/' requirements.txt | \
  python -m pip install torch==2.5.1 torchvision==0.20.1 -r /dev/stdin --no-build-isolation
```

### 上游 CUDA 环境

以下命令来自[原项目安装说明](https://github.com/ziplab/TriSplat#installation)，需要兼容的 NVIDIA GPU、CUDA 工具链和扩展源码。基准脚本默认查找 `.venv/bin/python`，用 `PYTHON` 指向激活的 Conda 解释器即可。压力测试脚本固定用 CPU，以保持同一渲染和评估流程。

```bash
conda create -y -n trisplat python=3.10
conda activate trisplat
python -m pip install --upgrade pip
python -m pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt --no-build-isolation
bash scripts/env/rebuild_extensions.sh
export PYTHON="$(command -v python)"
```

### 准备文件

两个环境都使用同一个 RE10K 检查点。脚本从检查点加载编码器，无需另行下载训练初始化用的 Pi3 和 Omnidata 权重。首次计算 LPIPS 时，torchvision 可能联网下载 VGG 权重。

```bash
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/re10k_trisplat.ckpt \
  https://huggingface.co/lhmd/TriSplat/resolve/main/re10k_trisplat.ckpt
python scripts/repro/download_cases.py
python scripts/repro/download_cases.py --check
```

[下载脚本](download_cases.py)从[打包的 RealEstate10K 测试集](https://huggingface.co/datasets/lhmd/re10k_torch)读取固定版本的索引和所需分块，逐个核对 SHA-256。`--check` 只检查本地文件。已有文件校验失败时脚本会停止，先核实数据版本和文件完整性再继续。数据格式见[数据说明](../../data/README.md)。

## 执行顺序

先构建基准网格，外推测试便能沿用同一份几何。可选的单场景检查为 `bash scripts/repro/run_single_scene_repro.sh`，它还会生成对照图和转台预览。

```bash
bash scripts/repro/run_all20_scenes.sh
python scripts/repro/aggregate_all20.py
python scripts/repro/run_stress.py
python scripts/repro/summarize_stress.py
python scripts/repro/audit_mesh.py
```

基准批处理默认跳过已有网格和指标的场景。重算基准时使用 `FORCE=1 bash scripts/repro/run_all20_scenes.sh`。压力测试支持 `--scene` 和 `--variant`，可用 `--rerender` 基于已有网格重新渲染，或用 `--force` 重算配对组、刷新外推组引用的基准网格。权重或设置变更后应同步更新基准和压力测试，再运行审计。

```bash
python scripts/repro/run_stress.py --scene c9c30723d7c54793 --variant short wide dense
python scripts/repro/run_stress.py --variant extrapolate --rerender
```

## 如何比较

[基准索引](../../assets/evaluation_index_re10k_mesh_6ctx.json)指定 20 个场景各自的 6 个上下文视图和 3 个目标视图。[压力测试清单](../../assets/repro_cases.json)另选 7 个场景做配对实验，并从基准中选 4 个场景做外推。第七组 `c9c30723d7c54793` 只取前 240 帧，输入和目标都限定在索引 0 到 239。下表中的全段均指该场景的可用区间。

| 变体 | 输入采样 | 对照问题 |
| --- | --- | --- |
| `short` | 在序列中间的短区间均匀选 6 帧 | 局部视角下的重建质量如何？ |
| `wide` | 在全段均匀选 6 帧 | 固定输入数量，扩大时间跨度后如何变化？ |
| `dense` | 保留 `wide` 的 6 帧，逐次平分最长间隔，补到 12 帧 | 在相同跨度下增加观测是否有帮助？ |
| `extrapolate` | 沿用基准输入与网格，选择首尾两侧剩余时间较长的一侧 | 从输入区间边缘走向序列端点，误差和覆盖率如何变化？ |

配对组把全部输入帧合并排序，在短区间内选取三个最长空档的中点作为共同目标。三个变体逐帧对照，目标图像不会输入编码器。外推组分别走过剩余帧间隔的 10%、50% 和 100%，按帧索引取整。视频中可能存在回转和停顿，时间间隔、相机位移与观察方向应分别解读。

### 推理与渲染

1. 将 RGB 图像等比缩放并中心裁剪至 `224 × 224`，同步调整归一化相机内参。编码器接收上下文图像和内参，自行预测相机位姿。真实外参只用于构造评估坐标系、渲染与计算位姿误差。
2. 使用 `trisplat_re10k_triangle_refiner_unet_10m_test`，按[上游网格评估脚本](../eval/eval_re10k_mesh.sh)将三角形尺度上下限设为 `0.25` 和 `9.0`。[直接导出配置](../../config/mesh/tsdf_gs2d.yaml)先按不透明度筛选，导出原始 PLY，再依据边长、面积和离群半径等条件清理并导出 `_post.ply`。以每次运行的 `run_config.yaml` 和网格统计为准。
3. 评估时以第一个输入相机为参考，按输入相机中心间的最大距离归一化平移。在真实目标相机下用 [Open3D 渲染器](../eval/render_mesh_open3d.py)取最近命中点的顶点插值颜色，关闭额外光照，每轴两倍超采样，缩小后对预测图应用默认高斯模糊，再和真实目标图比较。
4. PSNR 和 SSIM 越高越好，LPIPS 使用 VGG，越低越好。三项覆盖整张图，包括未命中区域。`coverage` 是超采样射线命中网格的比例，命中错误表面也会计入。比较配对组时先看同一场景、同一目标帧的差异，再按场景汇总。

`span_frames` 表示时间跨度，`rotation_span_deg` 是输入相机姿态间的最大旋转角。`baseline_raw` 记录归一化前的相机基线，`target_nearest_distance` 和 `pose_translation_mean` 处于各组归一化坐标系中，均不能直接解释为米。这里的长轨迹测试只能检验稀疏视频上的视角跨度、遮挡和重叠变化。城市级地图、跨片段拼接、回环一致性和真实尺度误差仍需专门数据与实验。

### 网格审计

[审计脚本](audit_mesh.py)独立读取清理前后的 PLY，按文件内的顶点索引统计，不合并位置相近的点。`candidate_faces` 是不透明度筛选前的候选面数，`opacity_faces` 是筛选后的面数，`raw_*` 对应原始 PLY，`faces`、`vertices`、`bytes` 和无前缀的拓扑字段对应后处理 PLY。`removed_faces` 只统计两份 PLY 之间减少的面数。

`shared_vertices` 统计被多个面引用的顶点。无向边恰好被一个、两个或更多面使用时，分别计入 `boundary_edges`、`shared_edges`、`nonmanifold_edges`。`boundary_ratio` 以不同索引边总数为分母，与渲染空洞面积没有直接换算关系。`independent_triangles` 表示各面没有共享顶点索引，空间上仍可能重叠。

存在边界或多于两面共边时，`watertight` 为 `false`。即使每条边都恰有两个相邻面，脚本也仅报告 `edge_closed`，保留 `watertight: null`，因为尚未验证顶点流形性和三角形自交。审计不执行碰撞、接触稳定性或物理仿真测试。

## 审稿问题与实验边界

[论文第 5 节](https://arxiv.org/html/2605.26115v1#S5)说明，直接导出的三角片集合不适用于要求水密网格的任务，逐像素预测也让三角形密度受输入分辨率约束。固定分辨率时，增加视图会按比例增加筛选前的候选面数。

[OpenReview 原始讨论](https://openreview.net/forum?id=0AaiHNGPSg)在核对时访问受限。下表根据 [AcceptOdds 的 ICLR 2027 投稿 1075 讨论镜像](https://acceptodds.com/papers/iclr2027-1075)概括，按题名和论坛 ID 对应。镜像中，作者补充了 DL3DV 上的几何指标与优化方法对照，审稿人在后续讨论中仍希望看到偏离输入相机更远的侧视图。镜像属于第三方转录，无法独立核验每条原文，不据此判断录用状态。

| 讨论重点 | 此处可以检查 | 仍需额外验证 |
| --- | --- | --- |
| 远离输入相机时的视图质量、遮挡和侧视伪影 | 配对组的共同目标、外推组的留出图、误差与命中率 | 轨迹外任意侧视角的真实对照，以及独立的几何误差 |
| 输入数量、姿态估计和坐标系对比较的影响 | 固定跨度增补视图、比较归一化相机平移与旋转误差 | 独立真值网格上的表面距离与跨方法配准对照 |
| 三角片之间是否连接，仿真是否依赖额外校准 | 原始与清理后网格的边界和共享索引、相机归一化尺度 | 重力方向、绝对尺度、接触动力学及与真实物体的物理一致性 |
| 导出时的过滤和清理影响有多大 | 候选面、筛选后面、清理前后面数及文件大小 | 阈值敏感性、清理前后的画质与碰撞对照 |

## 长跨度消融与模型对照

[消融实验与 ZPressor 复现步骤](ABLATION.md)覆盖同一跨度下 6 张与 12 张的比较、预测尺度对齐、位姿与局部图元的交叉替换，以及两种输入相机条件下的模型对照。完成 `wide` 和 `dense` 后可以单独运行。生成的 `outputs/ablation/study.json` 会在下一次构建查看器时自动接入「消融实验」。已构建过基础场景库时使用 `--refresh-views` 导出新增三维资产。

## 交互查看器

完成上述基准、压力测试和审计后，用 Node.js 和 pnpm 构建静态页面。页面从本地按场景加载网格，不需要访问 CDN。以下命令使用已激活的 Python 环境。

```bash
pnpm --dir viewer install --frozen-lockfile --ignore-scripts
pnpm --dir viewer run build
python scripts/repro/build_viewer.py
python -m http.server 8765 --bind 127.0.0.1 --directory outputs/viewer
```

进入 [本机查看器](http://127.0.0.1:8765/)。在「3D 浏览」中点选输入帧可跳到输入机位。拖动旋转，滚轮缩放，右侧工具切换相机轨迹、线框与整体视图。绿色轨迹为输入相机，黄色为测试相机。「输入照片」与「GT 实拍」分别显示输入与独立测试照片。在「图像对比」中拖动分隔线可对照实拍与完整离线渲染。滚轮或双指缩放，放大后拖动平移。误差图是原始图像每像素 RGB 绝对差均值放大 4 倍。

完成消融实验和模型对照后，进入[红沙发客厅三维对照](http://127.0.0.1:8765/#36fc018c7b62b997/dense/duo/t1/mvsplat/dataset)。7 个长跨度场景支持 6 / 12 帧、GT / 预测位姿、模型切换和同机位分屏。选中测试帧时，左右两侧同时移到保留的标注机位。GT 位姿表示使用数据集相机生成的重建，RealEstate10K 只提供实拍和相机，没有表面真值。LVSM 只产生 RGB 图像，支持二维对比。

「实验对比」列出各组均值和逐场景配对差。场景链接中的 `#场景ID/变体/模式/序号` 可以直接定位视角，序号从 0 开始。三维模式用 `t` 前缀表示测试机位，可在序号后追加 `/模型/相机`。三维视图采用 WebGL 2，镜头自由旋转时的画面与定量评估渲染设置有差别。

可选参数 `--preview 60000` 将轻量预览单独写入 `outputs/site-build/dist/`。它优先保留从输入相机可见的三角面，对顶点坐标做 16 位量化，恢复量化后退化的面，并压缩照片。抽样可能额外引入空隙。可用 `--splat-limit` 单独设置每份高斯预览的抽样上限。所有指标和误差图始终从原始评估读取或计算。只刷新前端时，重新运行 pnpm 构建并在对应的 Python 构建命令上加 `--ui-only`。

## 本地目录

| 位置 | 内容 |
| --- | --- |
| `data/re10k/test/`、`checkpoints/` | 测试分块与索引、模型权重 |
| `outputs/repro_inputs/<scene>/` | 基准输入帧、裁剪内参、评估相机元数据 |
| `outputs/custom_mesh/<scene>/` | 基准预测位姿、配置、网格、渲染帧、真实对照帧与指标 |
| `outputs/all20/`、`outputs/repro_report/` | 基准日志与汇总、可选单场景预览 |
| `outputs/stress/<scene>-<variant>/` | 采样索引、输入、模型导出、逐帧指标和 `case.json`，失败时查看 `failure.json` |
| `outputs/stress/audit.json` | 以场景或场景加变体名为键的审计结果。外推和验证副本与同场景基准逐字节相同时只保留基准条目 |
| `outputs/stress/summary.md`、`outputs/stress/summary.csv` | 中文配对报告与逐帧结果 |
| `outputs/ablation/` | 分支张量、消融网格、渲染图、配对报告、逐帧 CSV 与网页数据 |
| `outputs/zpressor/` | 对照模型的高斯、选中锚帧、逐帧图片与指标 |
| `outputs/viewer/`、`outputs/site-build/dist/` | 本机完整版与可选的抽样预览 |

以上文件由本地脚本生成或下载，受[忽略规则](../../.gitignore)保护。审计会扫描目录内所有匹配文件，包括清单外的自定义实验。复现固定场景集合时应按清单筛选，排查旧缓存混入的情况。
