# my-specfem

一个用来理解 3D 波动正演业务流程的教学项目。主实现使用 Firedrake，包含弹性、势声学、流固耦合和局部吸收边界。手写 NumPy CG/GLL 实现保存在 `reference/numpy_sem/`，用于阅读算法和交叉验证。

## 运行

在项目根目录执行以下 PowerShell 命令，需要 Docker Desktop 的 Linux 引擎运行：

```powershell
$solverImage = "firedrakeproject/firedrake-vanilla-default:2026.4.1"
docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work $solverImage python3 main.py --case coupled --stepper newmark
```

`--case` 可以选 `elastic`、`acoustic`、`coupled`、`absorbing`；`--stepper` 可以选 `newmark`、`rk4`。默认是弹性和 Newmark。输出目录默认为 `output/firedrake/`，可用 `--output` 修改。

| 算例 | 输出 |
| --- | --- |
| elastic | `elastic_displacement.csv`：两站 XYZ 位移 |
| acoustic | `acoustic_pressure.csv`：两站压力 |
| coupled | `coupled_pressure.csv`、`coupled_displacement.csv`：流体压力和固体位移 |
| absorbing | `absorbing_pressure.csv`：带阻抗边界的平面脉冲压力 |

每行包含 `time_s, station_id`。位移列为 `ux_m, uy_m, uz_m`，压力列为 `pressure_Pa`；时间轴、通道和单位由地震图对象携带。

验证使用官方镜像 digest `sha256:705e7375e46c0772f4b54cf413fa74e8f7388f25cb4624a104754f80fdcf29ea`，环境为 Python 3.12.3 / Firedrake 2026.4.1。镜像约 6.48 GB。通过挂载源码运行，不在容器中安装本项目。`pyproject.toml` 和 `uv.lock` 描述本机 Python 3.13+ / NumPy 环境，用于通用代码和参考实现；它们不会安装完整 Firedrake 环境。

## 代码边界

```text
my_specfem/
  materials.py          # 材料及参数转换
  wavelets.py           # Ricker 时间函数
  observables.py        # 压力定义、通道、Seismogram
  io.py                 # CSV
  firedrake/            # 主数值实现
examples/
  parameters.py         # 两套实现共用的盒子参数
  firedrake_cases.py    # 主实现的四个算例
reference/numpy_sem/    # 手写 CG/GLL 实现、算例及其测试
tests/
  core/                 # 不依赖 Firedrake 的通用测试
  firedrake/            # 原生物理及算法测试
  crosscheck/           # 两套实现的交叉验证
main.py                 # Firedrake 命令行入口
```

两套实现都依赖共用定义，主实现不导入 NumPy 参考实现。只有交叉验证同时导入两套数值实现。NumPy 仍用于参数检查、采样数组及输出；完整场状态在主实现中保存在 Firedrake Function 里。

| Firedrake 模块 | 责任 |
| --- | --- |
| `discretization.py` | 父网格、GLL 规则、带区域标记的流体与固体子网格。 |
| `spatial.py` | 空间方案构造空间及完整半离散形式。当前 `HexCG` 使用连续 Q 空间及 GLL 求积。 |
| `operators.py` | 装配、应用 `M/C/K`，求解加速度方程。 |
| `linear_solve.py` | 对角求逆或 LU；对角求逆会拒绝非对角矩阵。 |
| `boundaries.py` | 声学和弹性阻抗边界的速度阻尼形式。 |
| `acquisition.py` | VertexOnlyMesh 点采样及转置点源注入。 |
| `coupling.py` | 跨子网格界面积分，流体载荷为 `B u`，固体载荷为 `Bᵀ p`。 |
| `systems.py` | 单域及流固系统求加速度，维护物理依赖。 |
| `time_integration.py` | 每域的 `q/qdot/qddot`，可选择的 Newmark 和 RK4。 |
| `forward.py` | 公共时间轴、调用步进器、采样和生成地震图。 |

两侧场空间来自同一张父网格的子网格，分别只覆盖所属物理域。物理界面的对应关系由网格拓扑给出，主实现不通过坐标搜索匹配节点。

## 方程和数值选择

盒子算例使用 Q4，即每轴 5 个 GLL 点，质量及刚度求积均与插值点配套。弹性外边界为零牵引，声学外边界为刚壁，Ricker 源从 -0.075 s 推进到 0.125 s。

声学推进势 `chi`：`chi_ddot/kappa = div(grad(chi)/rho) + s`，`kappa = rho*vp²`，压力为 `-chi_ddot`。声学点源幅值是空间 Dirac 项的系数，单位 m³；弹性点源是以 N 为单位的力。

流固算例由流体高斯平面脉冲入射固体。固体的第一 Lamé 参数取零，使平面纵波满足侧壁零牵引，便于在外端反射返回前与一维阻抗解比较。系统先求流体加速度和压力，再求固体载荷及加速度。

单域半离散方程为 `M a + C v + K q = f`。空间、时间及矩阵求逆分别选择：算子工厂支持 `spatial=HexCG(degree=4)`、`boundaries=(AcousticImpedance(material, (1, 2)),)`、`mass_inverse=DiagonalSolve`；正演函数支持 `stepper=Newmark()` 或 `stepper=RK4()`。`LUSolve` 可求解非对角质量矩阵。

Newmark 使用 beta=0、gamma=1/2。有阻尼时用半步速度解 `(M + dt C/2) a_new = f_new - K q_new - C v_half`，然后校正速度。RK4 对 `(q,v)` 求四阶段导数，在完整时间层重算加速度以采样压力。两者复用同一套系统方程。

空间方案提供 `degree`、`acoustic_forms()` / `elastic_forms()` 以及 `surface_measure()`。未来 hex DG 必须提供内部面数值通量及稳定化，单独把 Q 换成 DQ 不构成完整 DG 方法。当前尚未实现 DG。二阶方程形式的 DG 可以复用现有状态及步进器；一阶速度—应力等形式需相应调整状态和系统。

声学局部阻抗满足 `∂n chi = -chi_dot/vp`，阻尼系数为 `1/(rho*vp)`。弹性法向和切向阻抗分别为 `rho*vp` 和 `rho*vs`。简单阻抗条件对法向平面波有效，不能完全吸收一般斜入射波。

## 验证

在项目根目录执行：

```powershell
# 本机：通用测试和参考测试，不需要 Firedrake
uv run --locked python -W error -m unittest discover -s tests/core -t . -v
uv run --locked python -W error -m unittest discover -s reference/numpy_sem/tests -t . -v

# 容器：通用测试及主实现测试
docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work $solverImage python3 -m unittest discover -s tests -t . -v

# 容器：算子、界面和三个完整算例的交叉验证
docker run --rm -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --mount "type=bind,source=$PWD,target=/work" -w /work $solverImage python3 -m tests.crosscheck.compare_numpy
```

测试发现命令保留 `-t .`，以完整包名加载 `tests.firedrake`。原生测试独立检查驻波、常数模态、点力功配对、流固反射透射、阻尼振子收敛和吸收边界，不导入参考实现。共用测试 1 项，参考测试 11 项，Firedrake 测试 8 项。交叉验证另以脚本运行。

交叉验证写入 `output/crosscheck/`；吸收测试写入 `output/validation/absorption/`。主要对照结果如下，差异均为相对 L2 范数：

| 检查 | 差异 / 误差 |
| --- | --- |
| 双材料弹性随机场刚度，对照 NumPy | 1.75e-15 |
| 平直 / 台阶界面载荷，对照 NumPy | 2.41e-15 / 2.08e-15 |
| 弹性 / 声学波形，对照 NumPy | 6.63e-15 / 7.70e-15 |
| 耦合压力 / 位移，对照 NumPy | 1.44e-13 / 1.84e-14 |
| 反射压力 / 透射位移，对照一维解 | 0.0645% / 0.0269% |
| 残余反射 / 刚壁反射，Newmark / RK4 | 0.0551% / 0.0558% |

吸收算例使用 `(600,40,40)` 盒子、24×1×1 个 Q4 单元，脉冲向右传播，仅 x 两端设阻抗边界。上述反射比比较 0.38–0.56 s 时间窗。

CG/DG 对比应固定物理问题、网格、阶数、求积和时间算法，分别报告 DOF、误差、能量、稳定时间步和成本，用时间细化排除时间误差。同网格同阶数的 CG/DG 自由度数量不同，当前 CG 对照的坐标编号匹配不能直接用于 DG。同物理域内部面通量与流固物理界面分别维护。

## 范围和运行细节

当前验证覆盖串行、共形直边六面体上的 CG/GLL，未验证曲面、非共形界面或并行。Firedrake 2026.4.1 不支持六面体 DGT 面标记函数，`fluid_solid_meshes()` 根据相邻单元区域给 PETSc 父网格界面打标，再由子网格继承。跨子网格 GLL 求积携带参考单元及方向排列，已有台阶界面测试覆盖。

此版本 UFL 会打印自定义求积 metadata 的警告，Loopy 编译面积分时可能打印整数表达式构造中的 overflow 警告。PETSc 也可能将脚本参数报告为未使用选项。以上数值检查会验证实际结果。

早期 Firedrake＋NumPy 状态混合实验已删除，其解析驻波检查已迁入原生物理测试。参考实现见 [reference/numpy_sem/README.md](reference/numpy_sem/README.md)。相关 API：[跨网格积分](https://www.firedrakeproject.org/demos/submesh_reaction_diffusion.py.html)、[求积说明](https://www.firedrakeproject.org/quadrature.html)。
