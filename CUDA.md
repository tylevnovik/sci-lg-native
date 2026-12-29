# NVIDIA CUDA FP32 与批量词性标注

处理科学英语文本时，如果只需要词性、形态特征和词形原形，选 `--pipe tag_only`。它保留 `tok2vec`、词性分类器、属性规则和词形还原，跳过依存句法与实体识别。需要句法树或实体时，选下面对应的管线。

| `--pipe` | NVIDIA GPU 执行 | CPU 执行 | 主要输出 |
|---|---|---|---|
| `tag_only` | 主编码器、词性分类 | 属性规则、词形还原 | `tag`、`pos`、`morph`、`lemma` |
| `syntax` | 主编码器、词性分类 | 属性规则、词形还原、依存句法与断句 | 词性、词形、句法树、句界 |
| `ner_only` | 独立的实体编码器 | 实体解码 | 实体跨度 |
| `full` | 两套编码器、词性分类 | 词形规则、句法与实体解码 | 全部标注 |

原文分词和结果序列化由 CPU 完成。CUDA 使用有序 FP32 运算，保留原模型的权重。预投影 INT8 静态词向量也可输入 CUDA，但量化已改变向量值。对照原模型时，请显式指定 `--vectors data\sci_lg_vectors.bin`。

## 从源码构建

在仓库根目录打开 Windows x64 PowerShell。需要 Visual Studio C++ Build Tools、Windows SDK、可用的 NVIDIA 驱动和 CUDA Toolkit。构建脚本从 `CUDA_PATH` 或 `PATH` 寻找 `nvcc.exe`。CPU 库按 AVX-512 编译，CPU INT8 用到 AVX-512 VNNI。使用 CUDA 也要保留 CPU 库。首次构建会下载 PCRE2 10.44，也可预先解压到 `third_party\pcre2-10.44\src`。

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Backend CUDA
```

默认 `-CudaArch native` 面向本机 GPU。交叉编译时可显式指定目标架构，例如 RTX 3090 用 `-CudaArch sm_86`。`-Backend CPU` 只构建 CPU 部分，`-Backend ROCm` 走原有 AMD 工具链。`-Backend Auto` 按 ROCm、CUDA、CPU 的顺序检测编译工具。切换构建选项时，旧插件可能仍保留在 `build` 中，可用 `--no-gpu` 禁止加载。

导出和校验使用 Python。验证环境为 Python 3.11、spaCy 3.7.5、NumPy 1.26.4 及 `en_core_sci_lg 0.5.4`。将下面的占位路径换成含 `config.cfg`、`tokenizer` 和 `lemmatizer` 的模型目录。

```powershell
$env:SCI_LG_MODEL_DIR = '<path-to-en_core_sci_lg-0.5.4>'
python tools\export_model.py --model-dir $env:SCI_LG_MODEL_DIR
.\build\sci_lg.exe --info --vectors data\sci_lg_vectors.bin
.\build\sci_lg.exe --backend cuda_fp32 --pipe tag_only --vectors data\sci_lg_vectors.bin "These bases were acidic."
```

检查 `--info` 中的 `NVIDIA GPU` 和 `Vectors`。上面的例句里，`bases` 的原形应为 `basis`，粗词性是 `NOUN`，细词性是 `NNS`。导出后运行 CLI 无需 Python。请把同一次构建的 `sci_lg.exe`、`sci_lg_cpu.dll`、`sci_lg_cuda.dll` 放在一起。CPU 库只在自身目录加载 CUDA 插件。

- **运行时自动选择**　CLI 的 `--backend auto` 在 `tag_only` 下优先选择 CUDA，在 `ner_only` 下优先选择 ROCm，其余情况使用 `cpu_int8`。显式指定 `cuda_fp32` 时，缺少插件或设备会报错。`--exact` 会指定 PCRE2 和 CPU FP32。CUDA 搭配原正则分词可用 `--backend cuda_fp32 --tokenizer pcre2`。
- **旧模型**　v0.4.0 模型文件和 `sci_lg_vectors_proj_i8.bin` 仍可读取。旧导出文件保留了当时的词形表。请用新版导出脚本生成完整的异常词形和 Unicode 表。旧版发布包没有 CUDA 插件和新管线。

## Python 与 C 接口

Python 的 `annotate` 需要传入原始分词器目录，`run_arrays` 接收预分词特征。请在同一 PowerShell 环境中运行下面的 Python 代码。

```python
import os
import sys

sys.path.insert(0, "python")
import sci_lg_native as sl

with sl.SciLgNativeEngine(
    tokenizer_model_dir=os.environ["SCI_LG_MODEL_DIR"],
    vectors_path="data/sci_lg_vectors.bin", enable_gpu=True,
) as engine:
    if not engine.has_cuda:
        raise RuntimeError(engine.last_error)
    docs = engine.annotate(
        ["These bases were acidic."],
        backend=sl.BACKEND_CUDA_FP32, pipeline=sl.PIPE_TAG_ONLY,
    )
    print(docs[0]["tokens"][1])
```

C/C++ 程序沿用 [sci_lg_api.h](include/sci_lg_api.h)。`sci_lg_create` 的 `enable_gpu` 传 1，通过 `sci_lg_has_cuda` 探测 NVIDIA 支持。调用 `sci_lg_run_texts` 或 `sci_lg_run_batch` 时可选 `SCI_LG_BACKEND_CUDA_FP32` 和 `SCI_LG_PIPE_TAG_ONLY`。原来的 `sci_lg_has_gpu` 与 Python 的 `has_gpu` 继续表示 ROCm。

底层 `lemma_hashes` 保存属性规则指定的原形哈希。需要完整字符串时把词元原文、POS、形态编号和该哈希传给 `sci_lg_lemmatize_token`，哈希为零时接口按词形规则计算。Python 可直接用 `annotate` 取 `lemma`。

## 校验和测速

```powershell
python tools\build_corpus.py --model-dir $env:SCI_LG_MODEL_DIR
python tools\test_native.py --require-cuda -v
python tools\verify_tokenizers.py --model-dir $env:SCI_LG_MODEL_DIR
python tools\eval_and_bench.py --model-dir $env:SCI_LG_MODEL_DIR --parity-only
```

只测 CPU 时可去掉 `--require-cuda`，测试程序会标明跳过的 GPU 用例。核对两种后端的最终输出时，可用上面生成的 2,048 段基准文本。

```powershell
foreach ($be in @("cpu_fp32", "cuda_fp32")) {
    & .\build\sci_lg.exe --backend $be --pipe tag_only --tokenizer pcre2 --vectors data\sci_lg_vectors.bin --json-in data\bench_texts.json --batch-size 1024 --threads 40 --format jsonl --stats -o "build\$be.jsonl"
    if ($LASTEXITCODE) { throw "CLI failed on $be" }
}
Get-FileHash -LiteralPath build\cpu_fp32.jsonl,build\cuda_fp32.jsonl
```

### 一致性与已修复的问题

- 在 254 段、7,894 个词元的固定校验集上，CPU FP32 和 CUDA FP32 的 TAG、POS、MORPH、词形、断句、UAS、LAS 及 NER-F1 均与 spaCy 参考结果一致。与参考张量的最大绝对误差约为 `3.70e-6`。固定样本不能保证任意输入都一致。
- 旧版临时缓冲区扩容时会释放仍被使用的内存。现在保留旧块到当前文档结束。CUDA 每块最多 65,536 行，跨块时两侧各保留最多四个相邻词元，文档之间补零。测试覆盖 65,545 个词元的单篇长文、空文档和相邻短文，并逐字节比较标签和返回的 96 维向量。
- 旧版直接取异常词形表首项。新版按 spaCy 对规则、词典和异常项的排序导出。对 5,965 个词形与词性组合逐项核验，其中 72 项与旧选择不同。两套分词器和词形还原也统一处理带点的 `İ` 和希腊文词尾 `Σ`。
- C 接口现在能直接返回属性规则指定的词形。评测分别使用各后端预测的标签和实际返回的原形，删除了用参考词形填补缺失结果的路径。`data/eval_results.json` 包含各后端的命中数和总数。

### 一次大批量测试的三个计时范围

测试机器使用两颗 Xeon Silver 4210R、40 个逻辑线程、RTX 3090 24 GB、CUDA Toolkit 12.9 和 MSVC 14.44。独立样本含 24,260 段文本、2,158,267 个词元，使用 `tag_only`、`pcre2`、原始 FP32 词向量、每批 1,024 段和 JSONL 输出。两后端交替先后顺序，各启动五次独立进程。表中列出中位数，十份输出的 SHA-256 相同。

| 计时范围 | CPU FP32 | CUDA FP32 | CPU 耗时 ÷ CUDA 耗时 |
|---|---:|---:|---:|
| CLI 的 `infer`，含编码、词性分类和属性规则 | 3,509.02 ms | 360.11 ms | 9.74× |
| CLI 的 `wall`，另含读取、分词、词形字符串生成和写文件 | 5,188.45 ms | 2,015.10 ms | 2.57× |
| 进程总耗时，另含启动、加载模型和退出 | 5,992.92 ms | 3,509.00 ms | 1.71× |

这组样本未随仓库分发。上面的 2,048 段命令用于本机核对输出与计时。不同的文本长度、批大小和文件系统缓存都会影响速度。`syntax`、`full` 和 `ner_only` 还有 CPU 解码工作，需单独计时。
