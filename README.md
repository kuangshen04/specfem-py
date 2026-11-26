# my-specfem

一个单进程的 3D 谱元教学项目，包含弹性、纯声学和流固耦合三个算例。

```powershell
uv run python main.py
uv run python main.py --case acoustic
uv run python main.py --case coupled
uv run python -m unittest discover -s tests -v
```

`output/seismogram.csv` 每行是一座台站在一个物理时刻的位移，列为 `time_s, station_id, ux_m, uy_m, uz_m`。内置算例有 201 个采样时刻和两座台站，Ricker 峰值时刻为 0 秒。盒子的六个外表面均为零牵引，波形包含边界反射。算例参数在 `main.py` 的 `homogeneous_box()` 里。

纯声学沿用同一套网格和台站。外表面是刚壁，法向通量为零。算例推进单分量势 `chi`，在每个完整时间步采样 `-chi_ddot`，写成 `output/acoustic_seismogram.csv` 的 `pressure_Pa` 列。点源的振幅是势方程中空间 Dirac 项的系数，单位为 m³。参数在 `main.py` 的 `acoustic_box()` 里。

流固耦合在一张长方体网格里指定流体和固体两个材料区域，区域之间是平直共形面。流体中的初始高斯平面脉冲沿界面法向传播，流体台站记录入射和反射压力，固体台站记录透射位移。输出为 `output/coupled_pressure.csv` 和 `output/coupled_displacement.csv`。固体取零第一 Lamé 参数，使平面纵波满足侧壁零牵引，便于在外端反射返回前与一维解比较。

## 沿一次正演读代码

| 模块 | 输入和输出 |
| --- | --- |
| `mesh.py` | 从盒子边长和单元数生成六面体连通性、材料区域、外边界面和内部邻接面。 |
| `sem.py` | `SpectralGrid` 构造整张网格的 GLL 几何和求积。 `SpectralDomain` 为指定单元建立场节点映射，负责取值、装配和生成插值 stencil。源与台站坐标需在单元内部。 |
| `elastic.py` | 从区域材料装配集中质量，应用刚度算子。每个全局节点有 XYZ 三个位移分量，共用同一个标量质量。 |
| `acoustic.py` | 用 `1/kappa` 装配集中质量，用 `grad(chi)/rho` 计算通量。 |
| `coupling.py` | 从跨域的内部邻接面提取两侧的场节点号和面权重，把固体法向位移和流体压力分别装配成另一侧的载荷。 |
| `acquisition.py` | 把弹性点力或声学标量源投影成全局载荷，定义台站及地震图的分量和单位。 |
| `time_integration.py` | 用显式 Newmark 推进状态。步进器通过函数求加速度。 |
| `forward.py` | 编排初始状态、推进和采样。 |
| `io.py` | 按地震图中的通道名和单位写 CSV。 |

耦合保留两侧各自的场编号。在 Newmark 给出两侧的预测场后，`run_coupled()` 先把固体位移的界面贡献交给声学算子，再把本步的声压贡献交给弹性算子。界面算子使用指向流体的固体外法向。场变量推进后，两侧按同一时间轴分别采样压力和位移。

场数组按 `(domain_node, component)` 存储。单元场按 `(domain_element, i, j, k, component)` 存储，`i, j, k` 分别沿三个参考坐标轴。梯度末轴是物理空间方向。同域单元在共享面上使用同一个场节点号，单元贡献在装配时累加。流固界面的一个几何点在两个域中各有一个场节点，分别索引标量势和位移。

测试中另有一个双单元、双材料盒子，检查共享面的 25 个 GLL 点、全局质量、应变能和点力与采样的功配对。时间推进用振子校验，完整弹性正演用时间步减半检查波形。纯声学用刚壁盒子的解析驻波检查频率和压力符号。耦合测试检查各域的集中质量、面权重、共享边的载荷累加、台阶界面的法向，以及法向入射的反射压力和透射位移。

## Firedrake 对照实验

`experiments/firedrake_acoustic.py` 用 Firedrake 的六面体 Q4 空间复现纯声学盒子。基函数和体积求积均采用每轴 5 点的 GLL 规则。Firedrake 负责网格、DOF、质量和刚度装配，以及通过 VertexOnlyMesh 建立点插值算子。点源载荷由该算子的转置构造。实验复用项目的 Ricker、Newmark、压力定义和 CSV writer。

在项目根目录执行以下 PowerShell 命令，需要 Docker Desktop 的 Linux 引擎运行。

```powershell
docker run --rm --mount "type=bind,source=$PWD,target=/work" -w /work firedrakeproject/firedrake-vanilla-default:2026.4.1 python3 -m experiments.compare_firedrake
```

本次使用的官方镜像 digest 为 `sha256:705e7375e46c0772f4b54cf413fa74e8f7388f25cb4624a104754f80fdcf29ea`，本地镜像大小约 6.48 GB。Firedrake 运行环境为 Linux / Python 3.12.3 / Firedrake 2026.4.1。常规 NumPy 算例仍通过上面的 uv 命令运行。

比较程序输出 `output/firedrake/comparison.json`、Firedrake 和 NumPy 的压力 CSV，以及驻波压力 CSV。所有对照均在同一容器、单进程下执行，按坐标匹配两种实现各自的节点编号。2026-11-26 的实测结果如下，表中的差异均为相对 L2 范数。

| 检查 | 结果 |
| --- | --- |
| 全局 GLL 节点 | 两边均为 1377 个 |
| 质量矩阵非对角部分 | 0 |
| 集中质量相对差异 | 3.20e-15 |
| 随机场的刚度作用相对差异 | 1.86e-15 |
| 两站 201 个时刻的压力相对差异 | 7.72e-15 |
| 刚壁驻波对解析解的相对误差 | 2.67e-5 |

一次运行中 Firedrake 的算子初始化约 2.73 s，点算子准备约 0.0043 s，时间推进约 0.015 s。NumPy 的整个算例约 0.033 s。计时排除了 Python 导入和对照检查。这里 Firedrake 先装配稀疏刚度矩阵，NumPy 每步计算单元积分，这些数据用于了解小算例的运行成本。这一初始实验只验证了均匀声学和刚壁边界；下面的原生场实现补充了弹性和流固耦合验证。

当前版本的 UFL 会对自定义 TensorProductQuadratureRule 打印 metadata 转字符串的警告。比较程序继续执行，并检查质量确实为对角及算子和波形的一致性。

## Firedrake 原生场实现

`my_specfem/firedrake/` 提供可选的串行实现，覆盖纯弹性、纯声学及同一父网格上的流固耦合。主程序继续使用 NumPy。此目录只在显式导入时依赖 Firedrake，因此普通 uv 环境和原来的测试仍可直接使用。

在项目根目录执行：

```powershell
# 分别运行 elastic、acoustic 或 coupled
docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work firedrakeproject/firedrake-vanilla-default:2026.4.1 python3 -m experiments.run_firedrake --case coupled

# 检查空间算子、点源、Newmark、界面和三个完整算例
docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work firedrakeproject/firedrake-vanilla-default:2026.4.1 python3 -m experiments.compare_firedrake_native
```

运行及对照结果写入 `output/firedrake_native/`。比较程序生成 `comparison.json` 和各场的 Firedrake / NumPy CSV。这里通过挂载源码运行，不在容器中安装本项目：容器采用 Python 3.12，项目的 uv 环境采用 Python 3.13 及以上。

| 模块 | 迁移后的责任 |
| --- | --- |
| `discretization.py` | 构造六面体父网格、GLL 体积和面求积，从带材料标记的父网格提取流体与固体子网格。 |
| `spatial.py` | 空间离散方案构造完整弱形式。当前 `HexCG` 使用连续 Q 空间和 GLL 积分，可传单个材料或区域到材料的映射。 |
| `operators.py` | 装配和应用 `M/C/K`，求解半离散加速度方程，支持速度相关载荷。 |
| `linear_solve.py` | 显式选择对角求逆或 LU 求解；对角求逆会检查矩阵，拒绝默默丢弃非对角元。 |
| `boundaries.py` | 局部声学、弹性阻抗边界提供阻尼形式，与时间推进分开。 |
| `acquisition.py` | 用 VertexOnlyMesh 建立稀疏点采样算子，以其转置产生点源的对偶载荷。 |
| `time_integration.py` | 每个物理域各有 `Function` 类型的 `q/qdot/qddot`。Newmark 和 RK4 是分别实现、可选择的时间步进器。 |
| `coupling.py` | 在固体子网格的界面面元上做跨子网格积分，装配 `B`；流体载荷为 `B u`，固体载荷为 `Bᵀ p`。 |
| `systems.py` | 单域或流固系统求加速度，明确流体加速度、压力、固体载荷之间的物理依赖。 |
| `forward.py` | 在公共时间轴上调用选定的步进器，再采样和生成地震图。 |

网格拓扑的来源是一张父网格，子网格保留到父网格的关系。流体标量空间和固体向量空间各自只覆盖所属区域，质量矩阵的每个对角元均为正。界面不靠坐标搜索匹配节点，也不在完整父网格上保存非活动区域的场自由度。坐标匹配仅出现在验证程序中，用于比较两套独立的编号。

场状态始终保存在 Firedrake `Function` 中，载荷保存在 `Cofunction` 中，矩阵作用和质量求逆使用 PETSc 向量。只有台站采样值进入 NumPy 地震图数组。材料参数转换、Ricker、压力定义、通道单位和 CSV writer 继续复用原有模块。默认 Newmark 在耦合预测时先更新两侧位移，再求流体加速度和压力，最后求固体加速度，与原来的离散算法一致。RK4 在每个阶段对同一套流固半离散方程求加速度，并在完整时间层重新计算加速度，供压力采样使用。

2026-11-26 在 Firedrake 2026.4.1 上实测，以下差异均为相对 L2 范数：

| 检查 | 相对差异 / 误差 |
| --- | --- |
| 双材料弹性随机场刚度作用，对照 NumPy | 1.75e-15 |
| 平直界面随机场的两个方向载荷，对照 NumPy | 2.41e-15 |
| 台阶界面随机场的两个方向载荷，对照 NumPy | 2.08e-15 |
| 纯弹性完整位移波形，对照 NumPy | 6.63e-15 |
| 纯声学完整压力波形，对照 NumPy | 7.70e-15 |
| 耦合完整压力波形，对照 NumPy | 1.44e-13 |
| 耦合完整位移波形，对照 NumPy | 1.84e-14 |
| 耦合反射压力，对照一维阻抗解析解 | 6.45e-4（0.0645%） |
| 耦合透射位移，对照一维阻抗解析解 | 2.69e-4（0.0269%） |

比较程序还检查双材料质量及共享面的累加、质量矩阵非对角元为零、刚体平移、点插值坐标与点力功配对、Newmark 振子的二阶收敛、界面载荷转置配对。原来的 12 个 NumPy 测试也全部通过。

迁移在当前范围内已经可行，但仍有两处依赖细节要维护。Firedrake 2026.4.1 不支持六面体上的 DGT 面标记函数，因此 `fluid_solid_meshes()` 通过 PETSc 的相邻单元区域给父网格界面打标，再由子网格继承；这部分集中在一个函数中。跨子网格的自定义 GLL 求积还必须给出参考单元及面坐标轴反向、交换的排列信息，已经用台阶界面随机场检查覆盖。它们是采用此版本 Firedrake 的实际适配成本。

当前验证范围是串行、共形 Q4 六面体、两类物理域、刚壁/零牵引及下述局部阻抗外边界，使用装配后的稀疏矩阵；不包含 DG、非共形界面、曲面网格或并行验证。除了前述 UFL metadata 警告，编译面积分时 Loopy 可能打印整数表达式构造中的 overflow 警告；本次数值检查均通过。命令行参数还可能被 PETSc 报为未使用选项，算例仍按指定参数运行。

相关 API 依据：[Submesh 与跨网格积分示例](https://www.firedrakeproject.org/demos/submesh_reaction_diffusion.py.html)、[自定义求积说明](https://www.firedrakeproject.org/quadrature.html)。以上可行性判断来自固定版本镜像的实际运行结果。

## 可选算法与吸收边界

空间离散、时间算法和矩阵求逆分别选择。例如：

```python
operator = acoustic_operator(mesh, material, spatial=HexCG(degree=4),
                             boundaries=(AcousticImpedance(material, (1, 2)),),
                             mass_inverse=DiagonalSolve)
trace = run_acoustic(operator, source, receivers, station_ids,
                     t0=0, dt=0.0005, steps=1200, stepper=RK4())
```

`HexCG`、`AcousticImpedance`、`DiagonalSolve`、`RK4` 分别来自上述同名职责模块。`LUSolve` 可以求解非对角的质量矩阵；目前默认 CG/GLL 方案仍选集中质量，默认步进器仍是 Newmark。旧的调用方式保持兼容。

空间方案的约定是：提供 `degree`、`acoustic_forms(mesh, materials)` / `elastic_forms(mesh, materials)`，返回空间、质量形式、完整刚度形式；另提供 `surface_measure()` 供物理边界和跨物理域耦合使用。未来的 hex DG 实现需要自己的内部面通量与稳定化，构造出完整半离散方程。尚未实现 DG，单独把 Q 空间替换成 DQ 不构成可用的 DG 方法。二阶势/位移形式的 DG 可以复用当前状态与步进器；如果选择一阶压力—速度或速度—应力 DG，状态和半离散系统也需要随方程形式调整。

半离散单域方程为 `M a + C v + K q = f`。声学阻抗边界满足 `∂n chi = -chi_dot / vp`，因而 `C` 的系数为 `1/(rho*vp)`。弹性局部阻抗为 `rho*vp` 乘法向速度加 `rho*vs` 乘切向速度；该简单条件对法向平面波有效，斜入射并非完全吸收。

Newmark 使用半步速度 `v_half` 时，求解 `(M + dt C/2) a_new = f_new - K q_new - C v_half`，随后完成速度校正。没有阻尼时回到原来的显式算法。RK4 则对 `(q, v)` 求四个阶段的导数。两种算法通过同一个系统求加速度，时间循环无需判断空间采用 CG 还是未来的 DG。

吸收算例在 `(600,40,40)` 的盒子上放置向右传播的高斯平面势脉冲，只在 x 两端施加阻抗边界，其余侧面保留刚壁。使用 24×1×1 个 Q4 单元，记录 x=300 的压力。执行：

```powershell
docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work firedrakeproject/firedrake-vanilla-default:2026.4.1 python3 -m experiments.run_firedrake --case absorbing --stepper rk4

docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work firedrakeproject/firedrake-vanilla-default:2026.4.1 python3 -m unittest experiments.test_firedrake_algorithms -v
```

其他三个算例也支持 `--stepper newmark|rk4`。吸收验证分别运行吸收和刚壁算例，在 0.38–0.56 s 的反射时间窗比较压力 L2 范数，结果写入 `output/firedrake_algorithms/`：

| 时间算法 | 残余反射 / 刚壁反射 | 完整压力对无界平面波解析解的相对误差 |
| --- | --- | --- |
| Newmark | 0.0551% | 0.1281% |
| RK4 | 0.0558% | 0.1139% |

附加测试用非对角质量矩阵上的阻尼振子检查 Newmark 的二阶和 RK4 的四阶收敛，检查声学和弹性阻抗矩阵的对称性与耗散功，并用 RK4 推进已有流固算例。原有三算例与 NumPy 的 Newmark 对照也重新通过，差异仍为上表数值。

之后做 CG/DG 对比时，先固定物理方程、几何网格、阶数、求积与时间算法，再记录各自的 DOF、误差、能量、稳定时间步和成本。相同网格与阶数下 CG 和 DG 的 DOF 不同；时间步也需要分别检查稳定性，并通过时间细化排除时间误差的干扰。同物理域内部面的 DG 通量，与流固物理界面的耦合分别维护。
