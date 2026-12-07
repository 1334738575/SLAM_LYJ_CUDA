# 深度投影（`CUDAProjector`）优化改造与实测对比

环境：RTX 4070 (sm_89, 46 SM)、CUDA 12.8、VS2022 14.44、Release
场景：合成房间网格 633k 顶点 / 1.26M 三角形，1080p 与 4K；近景球 7.4k 顶点（大三角形）
对照方式：同一份 benchmark 源码分别链接改前（git HEAD）与改后的库源码，只调用公开 API
（`create` + `ProjectorCache` + `project`），各 25 次 × 3 轮取中位数。

---

## 0. 前后对比

| 场景 | init 改前 | init 改后 | `project` 改前 | `project` 改后 | 只算可见性（改后） |
|---|---|---|---|---|---|
| room 1080p (1.26M 面) | 18.80 ms | **7.55** | 5.15 ms | **1.81**（2.9×） | **0.53 ms**（9.7×） |
| room 4K (8.3M px) | 55.67 ms | **9.48** | 18.99 ms | **6.28**（3.0×） | **1.25 ms**（15.2×） |
| sphere 1080p（大三角形） | 12.61 ms | **1.19** | 5.23 ms | **1.45**（3.6×） | **0.16 ms**（32.7×） |
| sphere 1080p（鱼眼） | 12.92 ms | **1.29** | 5.69 ms | **1.63**（3.5×） | **0.39 ms**（14.6×） |

按 QT_LYJ 现在的用法（每个位姿 `initProjector` + `ProjectorCache` + `project`）：

| 场景 | 改前/位姿 | 改后/位姿 | 提速 |
|---|---|---|---|
| room 1080p | 23.9 ms | 9.4 ms | 2.6× |
| room 4K | 74.7 ms | 15.8 ms | 4.7× |
| sphere 1080p | 17.9 ms | 2.6 ms | 6.8× |
| sphere 鱼眼 | 18.4 ms | 2.9 ms | 6.3× |

> 若把 init 提到位姿循环外（应当如此），每位姿只剩 `project`：1080p 5.15 → 1.81 ms，4K 18.99 → 6.28 ms；
> 若该调用方不需要深度图/fId 图（QT_LYJ 就是这种情况），再降到 **0.53 / 1.25 ms**（9.7~15.2×）。

---

## 1. 改了什么

### 1.1 深度缓冲清零：H2D 拷贝 → 设备 memset（`CUDAProjector.h`）

```cpp
- cudaMemcpy(cache.dIdsDev_, dIdsReset_.data(), w_*h_*8, cudaMemcpyHostToDevice); // 13~20 GB/s，每次 16/66 MB
+ cudaMemsetAsync(cache.dIdsDev_, 0xFF, (size_t)w_ * h_ * sizeof(unsigned long long)); // 440~820 GB/s
```

配套：哨兵从 `(FLT_MAX, UINT_MAX)` 改为 `0xFF...FF`，`dIds2Depth` 改判 `fid == UINT_MAX`；
删除 `ProjectorCU::dIdsReset_` 与 `ProjectorCache::dIds_` 两个 `w*h*8` 的主机 vector（4K 各 66 MB）。

### 1.2 深度缓冲原语：CAS 轮询 → 64 位 `atomicMin`（`CUDAProjector.cu`）

深度 > 0 时 IEEE 位模式单调，把 key 打包成 `(floatBits(depth) << 32) | fid`，一次原子操作完成，
不再有 `atomicCAS` 重试循环：

```cpp
__device__ __forceinline__ unsigned long long makeDepthKey(float d, unsigned int fid)
{ return ((unsigned long long)__float_as_uint(d) << 32) | fid; }
atomicMin(_dIds + v * _w + u, makeDepthKey(depth, fi));
```

### 1.3 光栅化内核重写（`testDepthAndFidCU`）

| 原来 | 现在 |
|---|---|
| 每像素重新读 3 个投影顶点（6 个 float）+ 相机内参（4 个 float），原子写后编译器无法提升 | 顶点/内参/变换矩阵进寄存器 + 全部指针 `__restrict__` |
| 每像素 3 次叉积（6 乘 6 减）判三角形 | 边函数每行起点算一次，行内每像素 3 次减法 |
| 每像素 `unproject` 求 `n·ray`，再除一次 | 针孔下 `n·ray` 是 (u,v) 仿射函数，逐像素一次加法；鱼眼保留逐像素迭代（每面只做一次平面偏置） |
| 每像素 `transformNormalZ` 判朝向（`dIds2Depth` 里，12 次加载） | 每面算一次存 `fNormalZ[fn]`，输出 pass 只查 1 次表 |
| 1024×1024 固定网格 + 每线程连续分块 | 256 线程 / 按工作量定块 + grid-stride（访存合并） |
| 主机单线程 `for (i<w*h) fIds[i] = dIds_[i].fid` | 设备端 `dIds2DepthAndFids` 直接产出 depth + fId 两个数组 |

### 1.4 输出可空：跳过 12 B/px 的 PCIe 回传（`CUDAProjector.h`）

```cpp
void project(..., float *depths, unsigned int *fIds, char *allVisiblePIds, char *allVisibleFIds, ...);
// depths / fIds 传 nullptr 时不回传，只算可见性
```

`depths==nullptr` 时也跳过 `fIds` 的下载；主机解包循环整段删除（4K 原 5.6 ms）。

### 1.5 子集路径不再每次 `cudaMalloc`（`CUDAProjector.h` / `CUDADefines.*`）

`faceIds` / `pointIds` / `pointMask` 的 device buffer 移进 `ProjectorCache`，`project()` 里只做
`cudaMemcpy`（`cudaMalloc` 会隐式同步设备）。

### 1.6 删掉没人用的 pass

`testCenter2UVZ` 里 `_ctr2ds` 全被注释掉，面中心投影整段跳过（`project()` 里加了说明注释）。
`ProjectorCache::fNormalZDev_`、`fIdsDev_` 新增，`ctrPixelsDev_` 保留以兼容。

---

## 2. 正确性验证

同一网格/位姿下逐像素对比改前/改后：

| 用例 | 覆盖率 改前 → 改后 | 深度差异 | fId 差异 | 点可见性 | 面可见性 |
|---|---|---|---|---|---|
| room 1080p | 78.822% → 78.824% | 42 px（最大差 0） | 0.325% | 0 | 0 |
| room 4K | 78.797% → 78.800% | 233 px（最大差 0） | 0.442% | 0 | 0 |
| sphere 1080p | 45.676% = | 0（最大差 4e-06） | 0.041% | 0 | 0 |
| sphere 鱼眼 | 40.203% = | 0 | 0.001% | 0 | 0 |
| room 1080p 子集(1/3 面) | 26.383% → 26.385% | 66 px（最大差 0） | 0.596% | 0 | 0 |
| room 4K 子集 | 26.414% → 26.418% | 280 px（最大差 0） | 0.560% | 0 | 0 |
| sphere 子集 ×2 | = | 0 | 0 | 0 | 0 |

- **深度**：共视像素逐位一致（最大差 0，球面 4e-06）；差异像素全部是改后**多覆盖**的轮廓像素
  （包围盒由 `(int)` 截断改成 `floor/ceil`，只多不少：42/233 个，占 0.002%）。
- **fId**：差异全部落在共边像素（1~2 px 大的三角形，采样点正好压在相邻两个三角形的公共边上）；
  原实现是"先写到者赢"（依赖原子顺序、不可复现），新实现是"fid 小者赢"（确定）。
- **可见性**：点/面可见性 0 差异。

---

## 3. 还没做的（可选后续）

1. 4K 下 `project` 剩 6.67 ms 里 **5.3 ms 是 8 B/px 的 D2H**（66 MB，可分页 13.8 GB/s）。
   需要回传时这是物理下限，除非（a）调用方只读 pinned staging buffer，或（b）跨位姿流水线化。
2. 鱼眼逐像素牛顿迭代可换成 `theta(thetaD)` 的 1D 查表（该函数径向单调，512 项 + 线性插值足够）。
3. `create()` 仍上传 `centers`（15 MB @1.26M 面）但已无人使用；彻底去掉需要改 `create` 签名。
4. `pointMask` 仍是 O(PSize) 主机循环 + H2D，可改成 kernel 按 `pointIds` 打标。
5. 面中心投影已跳过，`ctrPixelsDev_` 的显存（fSize×12 B）仍保留。

---

## 4. 复测

```powershell
bench\build.bat bench             # 编译 bench\build\api_bench.exe
bench\build\api_bench.exe --iters 25
```

输出 `init / project / vis-only` 三列（ms）。需要改前数据时，用 `git stash` 回到旧实现后跑同一条命令即可。

> 注意：`ProjectorCache` / `ProjectorCU` 的类布局变了（去掉了两个 host vector、加了 5 个 device 指针），
> 链接本 DLL 的工程（QT_LYJ）**必须重新编译**，不能只换 DLL。
