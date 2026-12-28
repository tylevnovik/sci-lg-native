============================================================
sci_lg.exe v0.4.0 — 零 Python 原生科研 NLP 引擎 (30 秒速查)
============================================================

开箱即用（瘦身版仅 ~174 MB）：无需安装 Python、无需安装 spaCy、无需手动配置 PATH！
解压后目录自带：
  sci_lg.exe                        零 Python 独立命令行工具（默认即最快）
  sci_lg_cpu.dll                    Zen 4 AVX-512 / VNNI + PCRE2-JIT + Fast FSM 引擎
  sci_lg_gpu.dll                    AMD ROCm HIP GPU 加速模块（RDNA2/3/4）
  sci_lg_bench.exe                  独立底层微基准工具
  model\sci_lg_native.bin           神经网络权重、规则表与双分词器元数据 (16.52 MB)
  model\sci_lg_key2row.idx          408.7 万词形 CSR 哈希索引 (53.24 MB)
  model\sci_lg_vectors_proj_i8.bin  预投影融合 INT8 词向量 (120.00 MB，省 4x 显存与体积)
  bench\bench_texts.json            内置 2,048 篇科研语料（用于一键复现峰值速度）
  LICENSE                           引擎 MIT 协议
  MODEL_LICENSE.txt                 模型数据 CC BY-SA 3.0 署名与改动说明

实测峰值（7800X3D 16T + RX 7900 XTX）：
  - 纯推理 GPU_FP32 NER_ONLY : 8.12M tok/s (8.95 ms)
  - 零 Python E2E GPU NER    : 6.75M tok/s (10.76 ms)
  - 零 Python E2E CPU FULL   : 805k tok/s  (90.25 ms)
  - CPU/GPU_FP32 NER-F1      : 99.91% (LAS 99.73%, SENT 100.00%)

------------------------------------------------------------
1. 环境自检（确认模型、CPU AVX-512/VNNI、AMD GPU 状态）
------------------------------------------------------------
  .\sci_lg.exe --info

------------------------------------------------------------
2. 单句直接分析（默认即最快：auto 线程 + fast 分词 + cpu_int8）
------------------------------------------------------------
  .\sci_lg.exe "Aspirin inhibits platelet aggregation."
  .\sci_lg.exe "10 μg/mL IL-1β ± 0.5 inhibits EGFR signaling."

  # 一键无损对齐官方 spaCy FP32（pcre2 + cpu_fp32）
  .\sci_lg.exe --exact "Aspirin inhibits platelet aggregation."

  # 仅抽实体（有 AMD ROCm GPU 时自动启用 gpu_fp32，否则自动降级 cpu_int8）
  .\sci_lg.exe --pipe ner_only "EGFR mutations drive resistance in lung cancer."

------------------------------------------------------------
3. 大批量流式批处理（自动分块 --batch-size 2048，稳住内存与显存）
------------------------------------------------------------
  # (A) 纯文本文件（每行 1 篇）→ 输出 JSONL（直接 UTF-8 写文件，避免 PowerShell 重定向乱码）
  .\sci_lg.exe -i .\abstracts.txt --pipe full -o .\out.jsonl

  # (B) 纯文本文件 → 极速仅抽实体（tab 分隔每行）
  .\sci_lg.exe -i .\abstracts.txt --pipe ner_only --format ents -o .\ents.tsv

  # (C) JSONL 文件批处理（提取指定字段，默认 text）→ 输出单个合法 JSON 数组
  .\sci_lg.exe --jsonl-in .\papers.jsonl --text-field abstract --batch-size 1024 --format json -o .\out.json

  # (D) JSON 字符串数组文件 → CoNLL 风格 TSV 输出
  .\sci_lg.exe --json-in .\bench\bench_texts.json --format tsv -o .\out.tsv

  # (E) 标准输入管道流式处理（边读边算边吐出）
  Get-Content .\abstracts.txt -Encoding UTF8 | .\sci_lg.exe --stdin --pipe ner_only --format jsonl -o .\out.jsonl

  # (F) 保留空行与输入行号 1:1 对齐
  .\sci_lg.exe -i .\abstracts.txt --keep-empty --format ents -o .\ents.tsv

------------------------------------------------------------
4. 一键复现全部峰值速度基准
------------------------------------------------------------
  .\sci_lg.exe --bench
  .\sci_lg.exe --bench --bench-all --reps 5
  .\sci_lg.exe --bench-texts .\my_corpus.txt --threads 16

------------------------------------------------------------
5. 常用参数速查
------------------------------------------------------------
  --pipe <full|ner_only|syntax>   管线模式（默认 full）
  --backend <auto|cpu_int8|cpu_int8_mixed|cpu_fp32|gpu_fp32|gpu_fp16>
                                  推理后端（默认 auto：ner_only 有 GPU 用 gpu_fp32，其余 cpu_int8）
  --tokenizer <fast|pcre2>        分词器（默认 fast C++ FSM，比 pcre2 冷态快 ~1.9x）
  --exact                         无损预设（等价 --tokenizer pcre2 --backend cpu_fp32）
  --threads <N|auto>              线程数（默认 auto = 全部逻辑核）
  --batch-size <N>                批处理分块大小（默认 2048；0 = 整批不分块）
  --format <auto|table|json|jsonl|ents|tsv>
                                  输出格式（默认：单句 table，批处理 jsonl）
  -o, --output <path>             直接写入 UTF-8 文件（无 BOM）
  --no-gpu                        禁用 GPU 探测
  --no-cache                      禁用分词器跨文档缓存
  --stats / -q                    强制打印 / 静默吞吐摘要
  --help                          查看完整帮助

------------------------------------------------------------
6. 硬件要求提示
------------------------------------------------------------
  - CPU：需要支持 AVX-512F（INT8 加速需要 AVX-512 VNNI；如 AMD Zen 4/5、Intel Sapphire Rapids 等）。
  - GPU（可选）：支持 AMD RDNA2/3/4（gfx1030/1100/1101/1102/1200/1201），需安装 AMD ROCm 7.x 运行库；
    程序会自动探测环境变量与 C:\Program Files\AMD\ROCm\*，无需手动改 PATH。
    无 AMD GPU 或未装 ROCm 时会自动静默回退到 CPU，不影响使用。
