# `sci-lg-native`：`en_core_sci_lg 0.5.4` 原生 C++ / AVX-512 / VNNI / ROCm HIP 推理引擎

面向 AMD Zen 4 CPU 与 RDNA 3 GPU 从零重写的 `en_core_sci_lg 0.5.4`（spaCy 3.7.5）高性能原生推理引擎，完整实现 `tok2vec`、`tagger`、编译版 O(1) `attribute_ruler`、`lemmatizer`、`ArcEager` 依存句法分析（含 `deprojectivize` + `set_children_from_heads`）以及 `BiluoPushDown` NER。

本仓库**不包含**官方模型权重或导出后的词向量数据文件，运行前请自行准备官方 `en_core_sci_lg 0.5.4` 模型并通过导出脚本生成本地二进制包。

---

## 快速使用指南

### 0. 前置准备（只需做一次）

准备好官方 `en_core_sci_lg 0.5.4`（需 Python + `spacy==3.7.5` 环境），导出本地二进制模型包和紧凑 Hash 索引：

```powershell
# 假设你的 spacy 3.7.5 环境与模型已就绪
$modelDir = '<path-to-en_core_sci_lg-0.5.4>'   # 或设置环境变量 $env:SCI_LG_MODEL_DIR
python tools\export_model.py --model-dir $modelDir
# 产出：
#   data\sci_lg_native.bin   (16.30 MB，权重 + 编译规则表)
#   data\sci_lg_key2row.idx  (53.24 MB，4,087,446 键紧凑 CSR 索引)
```

> 仅在**需要运行 GPU 后端**时，才需要将 ROCm `bin` 目录加入 `PATH`（默认自动探测 `$env:ROCM_PATH\bin` 或 `C:\Program Files\AMD\ROCm\7.1\bin`）。只跑 CPU 后端（`CPU_FP32` / `CPU_INT8_*`）无需 GPU 驱动。

### 1. 获取二进制（二选一）

- **方式 A：直接下载 Release 预编译包（免编译）**
  下载 [v0.1.0](https://github.com/tylevnovik/sci-lg-native/releases/tag/v0.1.0) 的 `sci-lg-native-v0.1.0-win-x64.zip` 解压即可（`python/sci_lg_native.py` 会自动查找根目录或 `build/` 下的 `sci_lg_cpu.dll`）。
- **方式 B：从源码编译**
  ```powershell
  powershell -ExecutionPolicy Bypass -File build.ps1
  # 产出：build\sci_lg_cpu.dll、build\sci_lg_gpu.dll、build\sci_lg_bench.exe
  ```

### 2. 零 Python 独立原生 CLI：`sci_lg.exe`（推荐）

已内置**两套** 100% 原生 C++ 分词器（无需安装 Python 或 spaCy），可通过 `--tokenizer` 自由切换：
- `pcre2`（**路线 A，默认**）：静态编入 **PCRE2 10.44（JIT + Unicode）**，完整执行 scispaCy 官方 3 条正则（含前瞻/后瞻）+ 1,367 例外表。
- `fast`（**路线 B**）：**零正则纯 C++20 手写科研分词状态机**，冷态未见词比 `pcre2` 快 **~1.9×**。

```powershell
# 完整管线（表格输出；自动探测 data\sci_lg_native.bin 与 data\sci_lg_key2row.idx）
.\build\sci_lg.exe --tokenizer pcre2 --backend cpu_fp32 --pipe full --text "Aspirin inhibits platelet aggregation."

# 管道流式输入 + 路线 B 快速分词 + RX 7900 XTX GPU 极速 NER（JSON 输出）
"EGFR mutations drive resistance in lung cancer." | `
  .\build\sci_lg.exe --stdin --tokenizer fast --backend gpu_fp32 --pipe ner_only --format json

# 按行处理大文件，仅输出 tab 分隔实体
.\build\sci_lg.exe --file abstracts.txt --tokenizer fast --backend cpu_int8 --pipe ner_only --threads 16 --format ents

# 内置路线 A vs 路线 B 纯分词与端到端速度对比基准
.\build\sci_lg.exe --bench-texts data\bench_texts.json --threads 16 --reps 5
```

> 若使用 Python 封装：同样可用 `python python\sci_lg_native.py --model-dir $modelDir --backend cpu_fp32 --pipe full --text "Aspirin inhibits platelet aggregation."`

### 3. Python 集成示例

```python
import sys
sys.path.insert(0, "python")

from sci_lg_native import (
    BACKEND_CPU_FP32,
    BACKEND_CPU_INT8_ALL,
    BACKEND_GPU_FP32,
    PIPE_FULL,
    PIPE_NER_ONLY,
    SciLgNativeEngine,
)

model_dir = r"<path-to-en_core_sci_lg-0.5.4>"

with SciLgNativeEngine(
    model_bin="data/sci_lg_native.bin",
    idx_path="data/sci_lg_key2row.idx",
    n_threads=8,
    enable_gpu=True,                 # 无 AMD GPU 时设为 False
    tokenizer_model_dir=model_dir,   # 仅加载 73.6 KB 官方分词器
) as eng:
    texts = [
        "Aspirin inhibits platelet aggregation.",
        "We trained a graph neural network for node classification on the Cora dataset.",
    ]

    # 示例 1：极速批量抽取 ENTITY 提及（有 GPU 自动走 GPU_FP32 纯 GPU 解码，否则走 CPU_INT8_ALL）
    ents = eng.extract_entities(texts, pipeline=PIPE_NER_ONLY)
    print("NER:", ents)

    # 示例 2：完整标注（POS / TAG / MORPH / LEMMA / DEP / HEAD / SENT_START / ENTITIES）
    docs = eng.annotate(texts, backend=BACKEND_CPU_FP32, pipeline=PIPE_FULL)
    print("FULL tokens:", docs[0]["tokens"])

    # 示例 3：高吞吐离线批处理（全层 AVX-512 VNNI INT8，无须校准数据）
    out_arrays, timings = eng.run_texts(texts, backend=BACKEND_CPU_INT8_ALL, pipeline=PIPE_FULL)
    print("Timings (ms):", timings, "tag_ids:", out_arrays["tag_ids"])
```

### 4. C / C++ 零 Python 集成示例

引入 [include/sci_lg_api.h](include/sci_lg_api.h) 并链接 `build\sci_lg_cpu.lib`：

```cpp
#include "sci_lg_api.h"

SciLgEngine* eng = sci_lg_create("data/sci_lg_native.bin", "", "data/sci_lg_key2row.idx", 8, 1);

SciLgBatchInput in{};
in.n_docs = n_docs;
in.total_tokens = total_tokens;
in.doc_offsets = offsets; // uint32_t[n_docs + 1]
in.feats = feats;         // uint64_t[total_tokens * 6]: NORM,PREFIX,SUFFIX,SHAPE,SPACY,IS_SPACE
in.orths = orths;         // uint64_t[total_tokens]
in.lowers = lowers;       // uint64_t[total_tokens]

SciLgBatchOutput out{};
out.tag_ids = tags;       // 不需要的输出指针可置为 nullptr
out.pos_ids = pos;
out.heads = heads;
out.dep_ids = deps;
out.ent_iob = iob;        // 2=O, 3=B, 1=I

SciLgTimings tm{};
sci_lg_run_batch(eng, SCI_LG_BACKEND_CPU_INT8_ALL, SCI_LG_PIPE_FULL, &in, &out, &tm);
sci_lg_destroy(eng);
```

### 5. 后端与管线选型速查表

| 使用场景 | 推荐 `backend` | 推荐 `pipeline` | 说明 |
|---|---|---|---|
| **严格对齐官方 spaCy（无损）** | `BACKEND_CPU_FP32` | `PIPE_FULL` | `TAG/POS/MORPH/UAS/LAS/NER-F1` 全部 **100.00%** |
| **大批量全管线（CPU 性价比最高）** | `BACKEND_CPU_INT8_ALL` | `PIPE_FULL` | 16T 达 **715k tok/s**（52.4×），NER-F1 仅掉 0.29% |
| **极速纯实体抽取（有 AMD GPU）** | `BACKEND_GPU_FP32` | `PIPE_NER_ONLY` | 纯 GPU 解码 **7.59M tok/s**（202.5×），100.00% 无损 |
| **极速纯实体抽取（仅 CPU）** | `BACKEND_CPU_INT8_ALL` | `PIPE_NER_ONLY` | 16T 达 **2.05M tok/s**（54.6×），NER-F1 99.71% |
| **只需句法/词性/词形，不要实体** | `BACKEND_CPU_FP32` / `INT8_ALL` | `PIPE_SYNTAX` | 直接跳过独立的 NER 编码器 |

---

## 一、硬件与工具链

| 组件 | 规格 |
|---|---|
| CPU | AMD Ryzen 7 7800X3D（8 核 16 线程，Zen 4，AVX-512 + AVX-512 VNNI，96 MB 3D V-Cache） |
| 内存 | 95.6 GB RAM |
| GPU | AMD Radeon RX 7900 XTX（24 GB GDDR6，RDNA 3 `gfx1100`，ROCm 7.1） |
| 编译器 | ROCm 7.1 Clang 21 (`-march=znver4 -mavx512vnni -mfma`) + `clang++ -x hip --offload-arch=gfx1100` + MSVC 14.44 工具集 |

---

## 二、目录结构

```text
sci-lg-native/
├── build.ps1                      # 一键构建 CPU DLL、GPU DLL 和独立基准程序
├── README.md                      # 本中文架构与实测报告
├── data/
│   ├── sci_lg_native.bin          # 导出的单文件模型包 (16.30 MB: 14.99 MB FP32 权重 + 编译规则/词表)
│   ├── sci_lg_key2row.idx         # 紧凑 CSR 64-bit Hash 索引 (53.24 MB, 4,087,446 键)
│   ├── parity_corpus.bin          # 校验语料 (254 篇, 7,894 tokens, 3,704 独立词形 + 官方 FP32 黄金输出)
│   ├── bench_corpus.bin           # 基准语料 (2,048 篇, 72,677 tokens, 1,646 独立词形)
│   └── eval_results.json          # 校验与 L4 精度实测 JSON
├── include/
│   ├── sci_lg_api.h               # 稳定 C ABI
│   ├── sci_lg_gpu.h               # ROCm HIP GPU 后端 C ABI
│   ├── sci_lg_model.hpp           # mmap 模型/向量/CSR 索引与 FP32/INT8 打包结构
│   ├── sci_lg_kernels.hpp         # AVX-512 FP32 / VNNI INT8 GEMM、融合 Maxout+LN+Residual、Arena
│   └── sci_lg_transitions.hpp     # AttributeRuler、ArcEager、deprojectivize、BiluoPushDown、Lemmatizer
├── src/
│   ├── sci_lg_model.cpp           # 零依赖 JSON manifest 解析 + mmap 加载 + 权重预打包
│   ├── sci_lg_kernels.cpp         # MurmurHash3 + 6x32 FP32 微内核 + dpbusd INT8 微内核 + 算子融合
│   ├── sci_lg_transitions.cpp     # 编译版 O(L) AR + 完整 ArcEager/deproj + BiluoPushDown + Lemmatizer
│   ├── sci_lg_engine.cpp          # 常驻线程池 + 每线程 Arena + 动态加载 GPU DLL
│   ├── sci_lg_gpu.hip             # RX 7900 XTX ROCm 7.1 HIP + rocBLAS + 纯 GPU BILUO 解码核
│   └── sci_lg_bench.cpp           # 零 Python 独立原生基准程序
├── python/
│   └── sci_lg_native.py           # 薄 ctypes 封装（仅复用官方 73.6 KB 分词器）
└── tools/
    ├── export_model.py            # 从官方 0.5.4 导出 sci_lg_native.bin
    ├── build_corpus.py            # 生成高多样性科研校验与基准语料
    └── eval_and_bench.py          # 全量一致性校验 + L4 精度评测 + E2E/基线对比
```

---

## 三、架构亮点

```mermaid
flowchart LR
    A["Token 特征整数数组<br/>ORTH/NORM/PREFIX/SUFFIX/SHAPE/SPACY/IS_SPACE"] --> B["多核线程池 (CPU) /<br/>RX 7900 XTX (HIP+rocBLAS)"]
    B --> C["Tok2Vec 主编码器<br/>MurmurHash3 + mmap 静态向量<br/>融合 Maxout+Res+LN (pad=4)"]
    B --> D["Tok2Vec NER 独立编码器"]
    C --> E["Tagger (49类) +<br/>编译版 O(L) AttributeRuler"]
    E --> F["Parser PrecomputableAffine<br/>+ ArcEager + deprojectivize"]
    D --> G["NER PrecomputableAffine<br/>+ BiluoPushDown"]
    F -.->|SENT_START| G
```

1. **零堆分配稳态执行**：每工作线程独占预分配 64B 对齐 `ScratchArena`，彻底消灭原版 `ntdll!ZwAllocateVirtualMemory / ZwFreeVirtualMemory` 内核分配。
2. **精确 `pad=4` 文档级并行**：每篇文档左右各 4 行全零 padding，与 spaCy 批量 `flatten(pad=4)` 数学等价且无跨文档污染，天然按文档无锁并行。
3. **Zen 4 双微内核**：
   - `CPU_FP32`：列块预打包（`NR=32`）+ `6×32` AVX-512 FMA 寄存器分块微内核。
   - `CPU_INT8_*`（L4 量化）：权重每输出通道对称 `int8` 打包（`NR=16, K/4, 4`）+ 激活每行动态 `uint8` 量化 + AVX-512 VNNI `_mm512_dpbusd_epi32`。
4. **编译版 `AttributeRuler`**：跳过 13 条在 `parser` 前永远不触发的死 `DEP` 规则，展开 201 条单 token 规则按 `tag_id` 分桶 + 11 条双 token 规则，从原版 `58.8 ms` 压至 **<0.2 ms**。
5. **AMD RX 7900 XTX 常驻显存**：480 MB 静态词向量和全量 FP32/FP16 权重一次上传 24 GB 显存；每批仅传输极小的整数特征数组（H2D）；`NER_ONLY` 路径使用纯 GPU `kern_biluo_decode` 核直接回传 1 字节/token 的 IOB 标签，彻底绕开大矩阵 PCIe 回传。

---

## 四、一致性校验与 L4 量化精度评测

测试集：`data/parity_corpus.bin`（**254 篇**含边界用例及多领域生物医学/临床/CS 科研句，**7,894 tokens**，**3,704 独立词形**，147 个 OOV 词）。对比基线：官方 spaCy 3.7.5 FP32。

| 后端 | `doc.tensor` maxErr | meanErr | TAG | POS | MORPH | UAS | LAS | SENT | NER-F1 | NER 全文档一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CPU_FP32`** (AVX-512) | `3.70e-06` | `4.46e-07` | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **254/254** |
| **`GPU_FP32`** (RX 7900 XTX) | `4.05e-06` | `4.71e-07` | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **254/254** |
| **`GPU_FP16`** (L4, RX 7900 XTX) | `1.74e-03` | `2.14e-04` | **99.99%** | **99.99%** | **99.99%** | **100.00%** | **99.99%** | **100.00%** | **100.00%** | **254/254** |
| **`CPU_INT8_MIXED`** (L4, 仅量化 Tok2Vec) | `6.61e-02` | `7.50e-03` | 99.77% | 99.80% | 99.82% | 98.80% | 98.63% | 100.00% | **99.73%** | 243/254 |
| **`CPU_INT8_ALL`** (L4, 全层 VNNI INT8) | `6.61e-02` | `7.50e-03` | 99.78% | 99.81% | 99.85% | 98.63% | 98.43% | 100.00% | **99.71%** | 243/254 |

- 原生 `Lemmatizer` 与官方 spaCy 一致率：**7,893 / 7,894（99.99%）**。唯一差异为 `better (ADJ, Degree=Cmp)`（原生输出 `'good'`，官方异常表首项为 `'well'`）。
- **L4 核心结论**：
  - `CPU_INT8_ALL`（全层动态 `uint8` 激活 × 每通道 `int8` 权重）无需任何训练校准数据，**NER-F1 仅掉 0.29 个百分点、TAG 仅掉 0.22 个百分点、Parser LAS 掉 1.57 个百分点**，却带来 **2.75×~3.04×** 的纯 CPU 额外加速！
  - `CPU_INT8_MIXED` 与 `CPU_INT8_ALL` 精度几乎相同（NER-F1 99.73% vs 99.71%，LAS 98.63% vs 98.43%），说明量化误差主要来自两套 `Tok2Vec` CNN，而非 `PrecomputableAffine` / `upper` 分类头；因此实际工程直接选 `CPU_INT8_ALL` 性价比最高。

---

## 五、全后端性能基准（高多样性科研语料）

基准语料：`data/bench_corpus.bin`（**2,048 篇文档，72,677 tokens，1,646 独立词形**）。官方 spaCy 基线取前 512 篇（18,176 tokens）单核实测。

### 5.1 官方 spaCy 3.7.5 基线（单核）

| 配置 | 耗时 (512 篇) | 吞吐 (tok/s) |
|---|---:|---:|
| `spaCy FULL bs=1` | 2,620.9 ms | 6,935 |
| `spaCy FULL bs=32` | 1,332.5 ms | **13,641** |
| `spaCy FULL bs=128` | 1,271.6 ms | 14,294 |
| `spaCy NER_ONLY bs=32` | 485.2 ms | **37,467** |
| `spaCy NER_ONLY bs=128` | 453.8 ms | 40,055 |

### 5.2 零 Python 纯原生引擎（`sci_lg_bench.exe`，2,048 篇 / 72,677 tokens）

| 后端与线程 | 管线 | 耗时 | 吞吐 (tok/s) | 相对 spaCy `bs=32` 加速比 | 分段 (dense / xfer / trans ms) |
|---|---|---:|---:|---:|---|
| `CPU_FP32` 1T | FULL | 2,277.1 ms | 31,917 | **2.34×** | 2122.6 / 0.0 / 157.1 |
| `CPU_INT8_MIXED` 1T | FULL | 1,320.3 ms | 55,047 | **4.04×** | 1159.8 / 0.0 / 152.7 |
| `CPU_INT8_ALL` 1T | FULL | 828.6 ms | 87,708 | **6.43×** | 674.0 / 0.0 / 151.6 |
| `CPU_FP32` 4T | FULL | 599.2 ms | 121,293 | **8.89×** | 558.2 / 0.0 / 41.9 |
| `CPU_INT8_ALL` 4T | FULL | 231.1 ms | 314,436 | **23.1×** | 186.4 / 0.0 / 43.3 |
| `CPU_FP32` 8T | FULL | 402.5 ms | 180,558 | **13.2×** | 376.7 / 0.0 / 28.9 |
| `CPU_INT8_ALL` 8T | FULL | 143.2 ms | 507,685 | **37.2×** | 116.7 / 0.0 / 25.4 |
| `CPU_FP32` 16T | FULL | 275.8 ms | 263,538 | **19.3×** | 263.4 / 0.0 / 20.8 |
| **`CPU_INT8_ALL` 16T** | **FULL** | **101.6 ms** | **715,200** | **52.4×** | 82.7 / 0.0 / 18.9 |
| `GPU_FP32` + 8T (`bs=2048`) | FULL | 151.0 ms | 481,309 | **35.3×** | 24.3 / **90.9** / 35.1 |
| `GPU_FP16` + 8T (`bs=2048`) | FULL | 162.8 ms | 446,414 | **32.7×** | 34.9 / **90.9** / 36.5 |
| `CPU_FP32` 1T | NER_ONLY | 889.7 ms | 81,686 | **2.18×** | 865.9 / 0.0 / 21.6 |
| `CPU_INT8_ALL` 1T | NER_ONLY | 305.8 ms | 237,704 | **6.34×** | 282.2 / 0.0 / 20.8 |
| `CPU_FP32` 16T | NER_ONLY | 107.8 ms | 674,077 | **18.0×** | 105.0 / 0.0 / 3.6 |
| **`CPU_INT8_ALL` 16T** | **NER_ONLY** | **35.5 ms** | **2,047,459** | **54.6×** | 32.1 / 0.0 / 2.7 |
| `GPU_FP32` + 8T (`bs=512`) | NER_ONLY | 11.58 ms | 6,277,760 | **167.6×** | 10.4 / 1.2 / 0.0 |
| **`GPU_FP32` + 8T (`bs=2048`)** | **NER_ONLY** | **9.58 ms** | **7,587,197** | **202.5×** | **8.9 / 0.7 / 0.0** |
| `GPU_FP16` + 8T (`bs=2048`) | NER_ONLY | 13.72 ms | 5,298,277 | **141.4×** | 13.0 / 0.7 / 0.0 |

### 5.3 含 Python spaCy 分词的端到端实测（2,048 篇 / 72,677 tokens）

| 后端（8T） | FULL E2E | NER_ONLY E2E | 备注 |
|---|---:|---:|---|
| `CPU_FP32` | 491.4 ms (147,911 tok/s) | 251.2 ms (289,347 tok/s) | 分词占约 89 ms |
| `CPU_INT8_MIXED` | 319.8 ms (227,228 tok/s) | 164.5 ms (441,755 tok/s) | 分词占约 85 ms |
| `CPU_INT8_ALL` | **231.8 ms (313,477 tok/s)** | 139.3 ms (521,664 tok/s) | 相对 spaCy `bs=32` 快 **23.0× / 13.9×** |
| `GPU_FP32` | 265.9 ms (273,297 tok/s) | **96.8 ms (750,567 tok/s)** | **85% 耗时在 Python 分词（81.9 ms vs GPU 14.9 ms）** |
| `GPU_FP16` | 252.5 ms (287,810 tok/s) | 110.5 ms (657,988 tok/s) | 分词已成绝对瓶颈 |

### 5.4 双原生分词器对比：路线 A (`pcre2`) vs 路线 B (`fast`)

在 **254 篇校验语料（7,894 tokens / 3,704 独立词形）** 上的精确度与 **2,048 篇基准语料（72,677 tokens）** 上的纯分词速度实测：

| 分词器 | 精确切词文档 | 8 维特征哈希完全一致 | 原始文本 NER-F1 | TAG 一致 | 1T 冷态 / 热态 | 8T 冷态 / 热态 | 16T 冷态 / 热态 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python spaCy（基线 1T） | — | — | — | — | 75.31 ms (965k/s) | — | — |
| **路线 A `pcre2` (PCRE2-JIT)** | **254/254 (100.00%)** | **254/254 (100.00%)** | **100.00%** | **100.00%** | 77.62 / 5.26 ms (**0.94M / 13.82M tok/s**) | 11.20 / 1.67 ms (**6.49M / 43.59M tok/s**) | 8.37 / 1.37 ms (**8.69M / 52.92M tok/s**) |
| **路线 B `fast` (纯 C++ FSM)** | **254/254 (100.00%)** | **254/254 (100.00%)** | **100.00%** | **100.00%** | **40.37** / 5.32 ms (**1.80M / 13.67M tok/s**) | **6.50 / 1.57 ms (11.18M / 46.30M tok/s)** | **4.34 / 1.21 ms (16.73M / 59.95M tok/s)** |

- **结论**：**两套原生分词器在全部 254 篇边界与科研语料上均达到 100.00% 完全一致**；在**未见词冷态**下，**路线 B (`fast`) 比路线 A (`pcre2`) 快 1.72×~1.92×**（16T 冷态达 **1,673 万 tok/s**，是 Python spaCy 1T 分词的 **17.3×**）；热态缓存下两者均突破 **5,200万–6,000万 tok/s**。
- **零 Python 原生端到端（`sci_lg.exe`，原始 UTF-8 文本 → 最终标注，72,677 tokens）**：
  - `16T fast + GPU_FP32 NER_ONLY`：**11.53 ms → `6,300,673 tok/s`（630 万 tok/s，比 Python 端到端快 8.4×，比官方 spaCy `NER bs=32` 快 `168.2×`）**。
  - `16T pcre2 + CPU_INT8_ALL FULL`：**95.58 ms → `760,417 tok/s`（76.0 万 tok/s，比官方 spaCy `FULL bs=32` 快 `55.7×`）**。
  - 提示：遇到仓库未覆盖的极端生僻 Unicode 正则边界时，优先用默认 `pcre2`（PCRE2 精确执行官方原正则）；追求冷态极致速度选 `fast`。

### 5.5 三个关键硬件洞察

1. **为什么 `GPU_FP32 FULL` 输给了 `CPU_INT8_ALL 16T`？**
   `GPU_FP32 FULL` 的稠密 GPU 计算其实只要 **24.3 ms（3.0M tok/s）**，但把 `parser_cache + ner_cache`（`72,677 × 4,224 × 4 B ≈ 1.23 GB`）通过 PCIe 传回 CPU 花掉了 **90.9 ms（占总时间 60%！）**。下一步若把 `ArcEager` 状态机也搬上 GPU（类似 `kern_biluo_decode`），`GPU_FP32 FULL` 有望从 481k tok/s 直接跃升到 **~2.5M–3M tok/s**。
2. **为什么当前 `GPU_FP16` 比 `GPU_FP32` 略慢？**
   本模型矩阵维度很小（`K ∈ {96, 128, 200, 288, 480, 672}`），当前实现为保持接口简单在每次 GEMM 前动态启动 `kern_f32_to_f16` 转换核，launch 与转换开销超过了 `rocblas_gemm_ex` 的收益。若改为全链路 FP16 存储/计算（省掉逐层 FP32↔FP16 转换），`GPU_FP16` 才能跑赢 `GPU_FP32`。
3. **Python 端到端的新瓶颈已彻底转移到分词器**：
   `GPU_FP32 NER_ONLY` 引擎本身只需 `9.6–14.9 ms`，而复用 spaCy 的分词器+`to_array` 要 `82–90 ms`——如果想把端到端推向数百万 tok/s，下一步唯一值得重写的是 **C++/Rust 原生分词器**。

---

## 六、一键复现命令

```powershell
# 1. 导出官方模型与构建高多样性语料（可通过 --model-dir 或环境变量 SCI_LG_MODEL_DIR 指定路径）
$py = '<path-to-spacy-3.7.5-python>'
$modelDir = '<path-to-en_core_sci_lg-0.5.4>'
& $py tools\export_model.py --model-dir $modelDir
& $py tools\build_corpus.py --model-dir $modelDir

# 2. 编译 CPU (AVX-512 + VNNI) + GPU (ROCm 7.1 gfx1100) + Bench
powershell -ExecutionPolicy Bypass -File build.ps1

# 3. 运行一致性校验、L4 精度评测、Python 端到端基准及零 Python 原生基准
$env:PATH = "$env:ROCM_PATH\bin;C:\Program Files\AMD\ROCm\7.1\bin;$env:PATH"
& $py tools\eval_and_bench.py --model-dir $modelDir
.\build\sci_lg_bench.exe --model data\sci_lg_native.bin --idx data\sci_lg_key2row.idx --corpus data\bench_corpus.bin
```

---

## 七、开源协议与致谢

- 本仓库推理引擎源代码采用 [MIT License](LICENSE)。
- 官方 `en_core_sci_lg 0.5.4` 模型权重与词表归 Allen Institute for AI（AI2）所有，按 CC BY-SA 3.0 协议发布；本仓库与 Release 均不包含模型权重。
