<a id="hygon-dcu-gfx936"></a>
<a id="hygon-dcu-dtk"></a>

# 海光 DCU（DTK）

[English](../../../HYGON_DCU.md) · 简体中文 · [日本語](../../ja/docs/HYGON_DCU.md) · [한국어](../../ko/docs/HYGON_DCU.md)

DTK 是海光的计算平台，源自 ROCm；DAS 是与之配套的 PyTorch、Triton 和内核轮子。本页在 Linux x86-64 上准备一套 DTK 环境，把整条链路——语言模型、DiT、音频解码器——跑在同一张卡上，输出 48 kHz 立体声。实测平台是一张 **BW 加速卡（gfx936，80 个计算单元，64 GB）**，两套环境各验过一遍：DTK 26.10 配 CPython 3.12、PyTorch 2.13、vLLM 0.33，以及 DTK 26.04 配 CPython 3.11、PyTorch 2.9。

这里不用 uv，也没有 lock 文件可循：DTK 的轮子来自海光自己的包索引，钉死一个 Python 版本和一个 PyTorch 构建，所以用 pip 装进你自己的虚拟环境。

服务不会替你准备这套环境。`acemusic setup` 装的是锁定的 NVIDIA CUDA 环境，在这里没有东西可装；按下面建好环境，再把 `ACEMUSIC_PYTHON` 指向它的解释器。

有三件事决定这张卡怎么用，其中前两件在这张卡上并不独立：

- **后端。** vLLM 的 DTK 26.10 构建是两者里更快的，下面的速度数字以它为主。图捕获运行时（`--lm-backend nanovllm`）完全不需要 vLLM，只要一个 DAS 的 PyTorch 和 Triton，是 DTK 26.04 镜像上、或者拿不到 vLLM 轮子时该走的路。
- **精度。** **最优精度随后端而变，这是本页最可能出乎意料的一条结论。** 在 vLLM 上 bfloat16 最快，INT4 慢 50%；在图捕获运行时上 INT4 比 bfloat16 快 33%。同一张卡、同一份 checkpoint，差别在于跑的是谁家的 4-bit 内核。**按后端选精度，不要反过来。**INT8 在这里的 vLLM 路线上根本装载不起来。
- **音频模式。** 流式第 28 秒出声、第 77 秒做完整首；`--whole-song` 到第 71 秒之前一点声音都没有，但到那里就做完了。那 8% 就是提前出声的价钱，每首都付，值不值取决于渲染时有没有人在听。

## 需要什么

本页验过的版本。同一条路线内，所有 DTK 轮子必须对齐到同一个 PyTorch 构建：轮子名的 local version 段里写着它（`...torch2130...`），配错了能装上，但会在很久以后、在真卡上才炸。

| 组件 | vLLM 路线 | 图捕获运行时 |
| --- | --- | --- |
| 加速卡 | BW（gfx936），64 GB | 同上 |
| 工具包 | DTK 26.10 | DTK 26.04（`/opt/dtk`） |
| Python | CPython 3.12 | CPython 3.11 |
| PyTorch | `2.13.0+dtk2610` | `2.9.0+das.opt1.dtk2604`，HIP 6.3.26093 |
| Triton | `3.7.0+dtk2610.torch2130` | `3.3.0+das.opt1.dtk2604.torch290` |
| vLLM | `0.33.0+dtk2610.torch2130` | 不用 |
| HCU 适配层 | `hcu_adapter` 0.5.22、`hcu_vllm_das_plugin` 0.33.0 | 不用 |
| 注意力 | `flash_attn` 2.8.4（DTK 构建） | `flash_attn` 2.8.3（DAS 构建） |
| DiT 门控增量规则 | `flash-linear-attention` >= 0.6 | 同上 |
| 短卷积 | `causal_conv1d` **必须卸载**，见下 | 从源码编，值 11% |

`lm/`、`dit/`、`decoder/` 约 10 GB，加上想要的 `lm-int4/`，再加环境本身。

## 1. DTK 与这张卡

加载或安装工具包，确认卡能应答。共享机器上 DTK 通常以 module 形式提供：

```sh
module load compiler/dtk/26.10
hy-smi
python -c "import torch; print(torch.version.hip, torch.cuda.get_device_properties(0))"
```

卡自报是 `gfx936:sramecc+:xnack-`，80 个计算单元、65520 MiB。**完整的 target id 是要紧的**：为裸 `gfx936`（不带特性位）编出来的内核在加载时会被直接拒绝，而不是回落，下面有一处失败就是这么来的。

## 2. 一个 CPython 环境

每条路线只发布给一个 CPython 版本——DTK 26.10 的轮子是 3.12，DAS 26.04 的是 3.11。用对应版本建环境并激活，让下面每条命令、以及之后的服务都用同一个解释器。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

在 PyTorch 装在系统层的 DTK 26.04 镜像上，改用 `--system-site-packages` 建，让环境继承那份 PyTorch，而不是自己再解析一个。

## 3. 走 vLLM 的那条路

轮子在海光的 nightly 索引上。它是 devpi：包的路径是 `/<user>/<index>/+simple/<pkg>/`，而普通的 `/simple/<pkg>/` 永远是空的。

```sh
export DTK_INDEX=https://pypi.sourcefind.cn/nightly/dtk2610/+simple/

python -m pip install --no-deps --index-url "${DTK_INDEX}" \
  torch==2.13.0+dtk2610 triton==3.7.0+dtk2610.torch2130 \
  vllm==0.33.0+dtk2610.torch2130 hcu_adapter hcu_vllm_das_plugin \
  torchvision==0.28.0+dtk2610.torch2130 sgl_kernel==0.1.0+dtk2610.torch2130 \
  flash_attn==2.8.4+dtk2610
```

**这些包上的 `--no-deps` 一个都不能省。** 不加的话，pip 会认定 `+dtk2610` 的 PyTorch 不满足某个 `torch>=X`，于是从 PyPI 拉一份连同整套 `nvidia-*` CUDA 运行时的构建，本地那份把 DTK 的盖住。不报任何错，只是 `torch.cuda.is_available()` 悄悄变成 `False`。

还有四个包索引不会替你装，而且每个都卡在不同的地方：

- **`llguidance` 1.6.0**，不是 vLLM 钉的 `>=1.7.0,<1.8.0`。1.7.0 起它的 CPython 3.12 轮子是 `manylinux_2_31`，而这些机器的 glibc 是 2.28，pip 于是回落去编 Rust 源码，机器上没有 cargo。1.6.0 还是 `manylinux_2_28`。这条路上没有任何地方用 guided decoding，这个包只是 import 链上的一环。
- **`torchvision`**，是必须装而不是可以躲开的：`qwen3_5.py` 会 import `qwen3_vl.py`，后者 import transformers 的 Qwen2-VL 图像处理器，那里硬依赖 `torchvision.transforms.v2`。装 DTK 的构建，不要装 PyPI 的。`timm` **不**需要，也不要装。
- **`sgl-kernel`**，根本不会被 import：HCU 适配层的 vLLM 桥接在插件加载阶段读它的**发行元数据**，读不到就抛 `VllmCompatibilityError: adapter distribution metadata is unavailable: 'sgl-kernel'`。
- **`flash_attn`**，索引上没有 `torch2130` 的构建，只能用 `torch2141` 那个——这是整套里唯一的版本错配，实测可用。

四个里只有 `llguidance` 在没挂卡时就能暴露。另外三个必须有真卡：没卡时 `current_platform` 是 `UnspecifiedPlatform`，适配层的 runtime 根本不初始化，也就永远不会去选注意力后端。

### `aillvm` 垫片

Triton 的 HCU 后端要 `$ROCM_PATH/aillvm`。如果这台机器上的 DTK 26.10 没装全，`path_to_rocm_llvm()` 会**只打印错误、不中断**，回落到 `$ROCM_PATH/llvm`——那是另一个编译器（驱动运行时带的 clang 17，对 AI 工具链的 clang 18）。回落后的编译器接受那串参数、返回 0、却不产出 `.amdgcn`，于是故障表现成缺一个临时文件：

```
HSACOError: File operation failed: [Errno 2] No such file or directory: '/tmp/tmpXXXX.amdgcn'
```

看着像 `/tmp` 的问题，不是。做一个垫片目录，条目全部软链到 26.10，只把 `aillvm` 指向一份 26.04，然后导出它。**目录名必须含 `dtk`**，这正是 `path_to_rocm_llvm()` 判断的东西：

```sh
export ROCM_PATH=/path/to/dtk-26.10-shim
export HIP_PATH="$ROCM_PATH/hip"
```

### 卸掉 `causal_conv1d`

索引上有 DTK 26.10 的 `causal_conv1d`，而它在这张卡上加载不了：`.so` 里写着 `gfx936`，但编的是裸目标，卡却是 `gfx936:sramecc+:xnack-`，加载器直接以 `hipErrorNoBinaryForGpu` 拒绝。DiT 自己有回落，但 Transformers 5.20 的 `modeling_qwen3_5.py` 是通过 `use_kernel_func_from_hub_with_fallback` 装饰器去取这个内核的，代码层面关不掉。卸包是唯一干净的开关，而且是安全的——vLLM 自带 Triton 版，没有任何包把它声明为依赖：

```sh
python -m pip uninstall -y causal_conv1d
```

## 4. 不走 vLLM 的那条路

在 DTK 26.04 镜像上，把 DAS 轮子装在镜像自带的 PyTorch 之上，跑图捕获运行时。不需要 vLLM，不需要 C++ 构建，也不需要转 GGUF。

```sh
PI="-i https://pypi.tuna.tsinghua.edu.cn/simple"
DAS=https://download.sourcefind.cn:65024/directlink/4

pip install $PI "numpy==1.26.4"
pip install $PI "transformers>=5.20" scipy soundfile tinytag loguru \
    "py3langid>=0.3,<0.4" "safetensors>=0.8" pyyaml pytest

curl -ksLO "$DAS/triton/DAS1.8/triton-3.3.0+das.opt1.dtk2604.torch290-cp311-cp311-manylinux_2_28_x86_64.whl"
curl -ksLO "$DAS/flash_attn/DAS1.8/flash_attn-2.8.3+das.opt1.dtk2604.torch290-cp311-cp311-manylinux_2_28_x86_64.whl"
pip install --no-deps ./triton-*.whl ./flash_attn-*.whl

pip install $PI "flash-linear-attention>=0.6"
pip install $PI --no-deps compressed-tensors

pip install $PI --force-reinstall --no-deps "numpy==1.26.4"
```

其中四行是承重的，每一行都在[排错](#12-排错)里有解释：numpy 的钉版、每一个 `--no-deps`、`pytest`，以及最后那次「复查没有谁把 numpy 拖到 2.x」。

`causal_conv1d` 这条 DTK 线没有 cp311 轮子，而源码编译会卡在一个版本探测上：它从 `hipcc --version` 里找含 `HIP version` 的那行，这套工具链不打印那行，探测返回 `None`，`None < Version("6.0")` 直接抛。在它的 `setup.py` 里加六行回落到 `torch.version.hip` 即可：

```python
import torch as _torch
if _torch.version.hip and "HIP version" not in raw_output:
    major_minor = ".".join(_torch.version.hip.split(".")[:2])
    return "torch.version.hip " + _torch.version.hip, parse(major_minor)
```

```sh
export ROCM_HOME=/opt/dtk ROCM_PATH=/opt/dtk HIP_PATH=/opt/dtk
export PATH=/opt/dtk/bin:$PATH
export PYTORCH_ROCM_ARCH=gfx936 CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16
pip install --no-build-isolation --no-deps .
```

十分钟，回落警告归零，240 秒曲上 music 阶段提速 11%。`mamba_ssm` 有完全相同的探测，编法一样。注意这与 vLLM 路线正好相反——那边同一个包必须卸掉：源码编译针对的是卡的真实 arch，发布的轮子不是。

## 5. 本项目与权重

从源码目录装，不带依赖，再补上纯 Python 的那些；`--no-deps` 是为了不让 pip 替换掉 DTK 那一套：

```sh
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install pyyaml soundfile tinytag loguru "transformers>=5.20,<5.21" \
  "safetensors>=0.8" "py3langid>=0.3,<0.4" "flash-linear-attention>=0.6,<0.7" "compressed-tensors>=0.17"
```

vLLM 路线上有两处钉版要手工设：`pytorch` extra 要 `torch>=2.14`，而这个 vLLM 是对着 2.13 编的；`transformers` 必须落在「这边 `>=5.20`、那边 `<5.21`」之间留出的 5.20.x 窗口里。在 CPython 3.11 上本项目低于 `requires-python` 下限，根本不 pip 安装，走检出目录 + `PYTHONPATH` 跑。用 `ast.parse(feature_version=(3, 11))` 把 `acemusic/` 下全部 88 个模块解析了一遍，没有 3.12 专属语法，所以挡路的只有元数据检查这一条。

权重从 ModelScope 拉。组织名是小写的 `acemusic`；GitHub 那种写法 `ACE-Music/` 在那边返回 `record not found`。

```sh
modelscope download --model acemusic/ACE-Music-V1-Flash --local_dir /path/to/models \
  --include 'lm/*' 'lm-int4/*' 'dit/*' 'decoder/*' 'config.json'
```

`lm/` 3.66 GB、`dit/` 5.52 GB、`decoder/` 0.67 GB。`drafter/` 在这张卡上不用，原因见[测过但否决的](#测过但否决的)。

## 6. 自检

```sh
python -c "import torch; print(torch.__file__, torch.version.hip, torch.cuda.is_available())"
python -c "from vllm.platforms import current_platform; print(type(current_platform).__name__, current_platform.is_rocm())"
pip list --format=freeze | grep -E "torch2[0-9]{3}"
```

`torch.version.hip` 不能是 `None`，第三条命令的每一行必须指向同一个 PyTorch 构建。挂卡时平台打印 `HcuPlatform`，`is_rocm()` 为真、`is_cuda()` 为假。**登录节点不能代替这一步**：没挂卡时平台是 `UnspecifiedPlatform`、`is_rocm()` 为假，上面四个坑里有三个根本不会出现。

## 7. 运行

```sh
export ACEMUSIC_PYTHON="$PWD/.venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ACEMUSIC_ATTENTION_BACKEND=TRITON_ATTN       # vLLM 路线，需要第 10 节说的那处改动
export ACEMUSIC_PAUSE_LM_FOR_CONDITION=1            # vLLM 路线，见下
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FA_SO_PATH="$(ls .venv/lib/python3.*/site-packages/flash_attn_2_cuda*.so | head -1)"
```

图捕获路线上再加两个内核参数，它的速度大半在这两行上——随包发的默认值是在 RX 9060 XT（gfx1200）上调的，在这里是错的：

```sh
export ACEMUSIC_NANOVLLM_WARPS=4
export ACEMUSIC_NANOVLLM_CHUNK=2048
```

单曲，以及常驻服务——除了一次性跑，都该用后者：装载和释放模型 `--bits 4` 要 78 秒、`lm-int4` 要 190~320 秒，短曲上这就是墙钟的大头：

```sh
python -m acemusic.generate --models /path/to/models \
  --backend pytorch --lm-backend vllm --bits 16 \
  --caption "温暖的钢琴三重奏，慢板，雨后清晨的感觉" \
  --duration 240 --seed 100 --out /path/to/songs

acemusic service start --models /path/to/models --out /path/to/songs \
  --backend pytorch --lm-backend vllm
```

图捕获路线换成 `--lm-backend nanovllm --bits 4`；Linux 上服务默认钉 `vllm`，所以这条必须显式要。没人在等第一个小节时加 `--whole-song`——它在最后一次性渲染而不是流式出窗口，便宜 8%，代价是整首做完之前没有任何声音（[第 9 节](#流式要付-8)）。

`ACEMUSIC_PAUSE_LM_FOR_CONDITION=1` 让语言模型在 DiT 做条件编码的那几秒暂停。不加的话，争用之下 prompt 编码器会间歇产出 NaN；这个暂停只关掉那几秒的重叠窗口，其余部分照常流式。带着它跑了三遍，零次重试。

## 8. 精度

| | vLLM 路线 | 图捕获路线 |
| --- | --- | --- |
| bfloat16（`lm/`） | **最快**，RTF 0.404 | RTF 0.388 |
| INT4（`lm-int4/`） | 慢 50%，RTF 0.606 | **最快**，RTF 0.290 |
| INT8（`lm-int8/`） | 装载不起来 | 没测 |
| 装载时打包成 INT4（`--bits 4`） | — | RTF 0.304 |

这个反转是内核属性，不是卡的属性。vLLM 的 4-bit 路径在这张卡上落到 `TritonW4A16LinearKernel`：`RDNA3W4A16LinearKernel` 要 gfx1100、`RDNAHybridW4A16LinearKernel` 要 RDNA 目标，CDNA 一类的卡于是穿透到通用 Triton 内核，而它没有 autotune，只有两个写死的 block 尺寸分支——一个给 RDNA 3.5，一个给 MI300（gfx942，304 个计算单元）。80 个计算单元哪个都不合。图捕获运行时的 4-bit 内核是本仓库手写、并按这张卡调过参的，在那边 4 bit 值 +33%。

`lm-int4` 和 `--bits 4` 除了速度，量化方案也不同：`lm-int4` 每 32 个输入列一组、非对称带零点、用 MSE 搜索截断范围；`--bits 4` 是 G64、对称、min/max。这张卡上两者都没有做过歌曲质量对比，所以按方案推断：常驻服务用 `lm-int4`，一次性命令行跑、在意那 78 秒装载的用 `--bits 4`。

`lm-int8` 在 vLLM 路线上根本装载不起来。这个检查点是 `uint8b128`、分组大小 32，而这套栈上两个 WNA16 内核都不收：`TritonW4A16LinearKernel` 只认 `uint4b8` 和 `uint4`，`ConchLinearKernel` 只认分组大小 −1 和 128——Marlin 与 Machete 是 CUDA 专有的，这里压根没有。引擎在 `create_weights` 里以 `ValueError: Failed to find a kernel that can implement the WNA16 linear layer` 失败，`acemusic profile` 把那一行记成 `lm_load` 错误，并跳过同组剩下的配置。按分组大小 128 重新量化大概能让 Conch 收下——它抱怨的是分组大小而不是类型——但多半不值得折腾：这张卡上 4 bit 已经比 bfloat16 慢 50%，量化路径在这里是亏的，不是赚的。

## 9. 速度

用 [`acemusic profile`](PROFILE.md) 跑 `suite-v3.json` 的四首参考曲，流式、一次一首、模型只装载一次、先写配乐稿——与 [Results](RESULTS.md) 速度表同一套测法。实时系数按逐曲「生成秒数 / 音频秒数」计算，取四首中位。在 `acf7d68`（`main`，2026-12-15）上重跑一遍，整张表的变化都在 0.5% 以内，说明那个提交与取这些数字的快照之间的改动都没碰到这条路径。三补丁那一列取自 2026-12-16，跑的是这张卡上 catalog 给出的完整选项——四首曲、三种精度、两种音频模式——而不是前面几列只取的那一个角。

| | vLLM BF16，原版 | vLLM BF16，两个补丁 | vLLM BF16，三个补丁 | 图捕获，`lm-int4` 调参 |
| --- | --- | --- | --- | --- |
| 实时系数中位 ↓ | 0.458 | 0.426 | **0.404** | 0.445 |
| 单曲中位 | 86.4 s | 81.0 s | **76.9 s** | 81.7 s |
| 首次出音中位 | 33.6 s | 29.9 s | **28.1 s** | 32.4 s |
| `plan` | 103.2 tok/s | 112.2 | **118.1** | 约 104 |
| `abc` | 104.6 tok/s | 113.0 | **120.4** | 100.6 |
| `music` | 79.4 tok/s | 84.7 | **88.2** | 81.5 |
| 批处理速度 | 2.19× 实时 | 2.33× | **2.45×** | 2.23× |

原版 vLLM 和图捕获运行时相差在 3% 以内，而且方向相反、落在不同阶段：vLLM 在文本阶段领先，在 `music` 上落后——那边图捕获运行时有手写的 decode attention，而这里用不上 AITER。加上[第 11 节](#11-三个值得随身带的内核补丁)的三个内核补丁之后，vLLM 路线每一行都领先。想看单个补丁自己的贡献，要拿两个打补丁的列互相比，而不是跟原版比：四首曲是同样四首，但各次跑出来的时长并不完全一样，所以实时系数才是该信的那一行。

文本阶段占生成时间 28%，而 M5 Max 上是 9%，`abc` 落后它 4.9 倍；差距在内核效率，不在模型。解码还会随上下文变长而变慢：30 秒曲 109.5 tok/s，240 秒曲 79.8，300 秒曲 78.1，到那里已经基本走平。**要在你真正会生成的长度上调参和对比**——30 秒曲上值 +23% 的内核参数，到 240 秒曲只值 +11%。

### 流式要付 8%

上面每个数字都是流式。同样四首曲改成最后一次性渲染，也就是 `--whole-song` 干的事，四首全都更快：

| BF16，三个补丁 | 流式 | 整首渲染 |
| --- | --- | --- |
| 实时系数中位 ↓ | 0.404 | **0.374** |
| 单曲中位 | 76.9 s | **71.3 s** |
| 首次出音中位 | **28.1 s** | 71.3 s |
| `music` | 88.2 tok/s | **118.6** |
| DiT，四首合计 | 41.0 s | **9.5 s** |
| 解码器，四首合计 | 46.7 s | **31.1 s** |
| 批处理速度 | 2.45× 实时 | **2.66×** |

逐曲是 −7.7%、−6.9%、−9.0%、−8.1%，四首方向一致，所以这不是跑间波动。两笔开销解释了它，而且在报告里都看得见：流式按重叠窗口跑 DiT、每窗 16 次函数求值，于是 DiT 的活多做了四倍；而且它在每个窗口打断语言模型，让 `music` 丢掉四分之一的解码速率。`lm-int4` 也一样，流式 0.606 对整首 0.585。

流式买到的是第 28 秒而不是第 71 秒听到声音。这就是全部的取舍，反过来说一遍也值得：**如果没人在等第一个小节，`--whole-song` 便宜 8%。** 常驻服务是流式的，没有这个开关。

## 10. 代码在这张卡上做了什么

- 只要 `current_platform.is_rocm()`，`lm.py` 就注册 AMD 架构，而那个类只在 `vllm.models.qwen3_5.amd` 存在时才有定义——那是 vLLM 到 0.34 才发的包。在 0.33 构建上这个架构解析不出来。`rocm_architecture()` 回落到原生架构，它只要 `vllm.model_executor.models.qwen3_5`（那棵树里有），引擎就能起。
- `_rocm_attention_backend()` 只在 vLLM 能 import 到的时候才要 AITER 的 unified attention，判据是去找 `aiter/ops/triton/unified_attention` 这个文件。**这个探测在这里不够。** 这套栈上模块是在的，于是探测返回 `ROCM_AITER_UNIFIED_ATTN`，引擎随后以 `TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'` 失败：vLLM 的 ROCm AITER 后端无条件传这个参数，而索引上所有对 PyTorch 2.13 构建的 `aiter` 都没有声明它——声明了的是 2.14 / 2.15 的档，拿过来就违反配对规则。探测防的是模块搬家，这里是签名变了，所以它还得看签名。**在它学会之前，本页的数字都是把后端强制成 `TRITON_ATTN` 测出来的**，而发行版的代码没有办法被要求这么做。AITER 正是 vLLM 在别处领先图捕获运行时的主要原因，所以这约值 2%。
- 图捕获路线上 `acemusic profile` 选不中 `lm-int4`，直到 `device.py` 学会像它的 vLLM 分支那样去查 `checkpoint_bits()`；在那之前它会静默地去测运行时打包的权重。
- 这个平台采不到设备显存，所以 benchmark 报告里没有峰值。权重不到 10 GB，对 64 GB 的卡，任何一次运行里显存都不是约束。

## 11. 三个值得随身带的内核补丁

三个改的都是 vLLM 而不是本项目，都在真实形状上与未打补丁的内核逐一比对过，合起来就是上表「三个补丁」那一列的含义。每一个都是路由而不是替换：没有实测过的形状、精度和卡，走的仍是原版内核。

**W4A16 的 block 尺寸。** 通用 Triton W4A16 内核每个 K 分块只取一行 scale，因此要求 `BLOCK_K <= group_size`，而 checkpoint 的 group size 是 32。于是每层固定跑 `K/32` 次串行循环，耗时跟着 K 走、与 N 几乎无关：16 KB 的层和 16 MB 的层都是约 50 us。把组行号从「每分块一个」改成「每个 k 元素一个」（`g_idx = offs_k // group_size`，scale 与零点按 `[BLOCK_K, BLOCK_N]` 二维取），约束随之消失；`BLOCK_K` 可以取 256，`BLOCK_N` 降到 16 以填满 80 个计算单元。144 组配置逐一与原内核比对输出，零组判错：内核级 1.8 倍，**INT4 端到端 RTF 从 0.786 到 0.628**。

**高瘦 GEMM。** rocBLAS 在这里给高瘦形状选错了内核——搬同样的 25.2 MB，`[2048, 6144]` 用 21.7 us，`[6144, 2048]` 用 52.3 us。一个二十行的 Triton GEMM，按运行时实测过的形状查表路由、表外一律回落 rocBLAS，就能把它追回来：**BF16 端到端 RTF 从 0.458 到 0.426**，其中最大的单项是输出头（280,896 行，每个 token 都要读）。

有两个陷阱值得重复，因为每一个都先给出过错误答案。**形状清单必须来自引擎，不能来自 checkpoint**：vLLM 把 gate+up 融成 `[12288, 2048]`、q/k/v 融成 `[8192, 2048]`，checkpoint header 里的 `[*, 6144]` 运行时根本不会出现。**解码也不是一步一个 token**——`mtp_num_hidden_layers: 1` 意味着多 token 预测，所以按 `n == 1` 设门控会把大部分真实调用挡在外面。

**不要在这里打开 vLLM 的 `wvSplitK` 高瘦 GEMM 路径。** 它的 `_ON_GFX9` 判定只列 gfx90a、gfx942、gfx950，把 gfx936 排除在外是有道理的：强行打开会在 `skinny_gemms.hip` 里触发设备端断言，随后 `HSA_STATUS_ERROR_EXCEPTION`。

**top-k / top-p 采样。** Triton 采样核每行只用一个 program 扫完 280,896 个词表项：一遍求最大值、最小值、有限值计数和离群集合，末尾再一遍施加掩码。一个 program 就是 80 个计算单元里的 1 个。把这两遍拆到 32 个 program——一个并行遍写出逐切片统计量并就地收集该切片的离群项，一个很小的单 program 把统计量合起来、再把离群项压成一条连续缓冲，最后一个并行掩码遍——内核从 595 us 降到 392 us，**1.52 倍**，**BF16 端到端 RTF 从 0.426 到 0.404**。夹在中间的三分搜索和 top-p 段原样不动：那部分是六百行平手判定的细节，所以打补丁的文件是在原版上按锚点做文本手术生成的，不是手抄的。它只在 gfx936、同时给了 `k` 和 `p`、batch 不超过 8 时路由过去；其余一律走原版内核。

拆分里有两个细节是承重的，而且每一个都先给出过错误答案。**每个切片的离群容量必须覆盖切片本身。**280,896 除以 32 个切片是 8,778，容量写成 8,192 的话，收集时会把超出的部分静默丢掉，而压缩那一步仍按统计量里的真实计数往前推——于是写到缓冲区外面去，在对抗性输入下 batch 1 就能把设备打挂。**而且压缩后缓冲的行跨度必须是词表大小**，因为逐字保留的中段读的是 `BUFFER + pid * VOCAB_SIZE`；按「切片数 × 容量」走只有第 0 行对得上，往上每一行都从错误的偏移开始读。与原版内核在 120 组组合上逐一比对——六种 logits 形态、四种 batch、五组 `(k, p)`——修好之后 120 组全对；修之前错 75 组，而且全都在 batch 2 及以上。把容量再向上取到 2 的幂 16,384，又值 0.15%，因为一处地址乘法变回了移位，代价是 8 MB。

前两个补丁都打上之后对 decode 做 profile：GEMM 占 GPU 时间 46.5%，逐元素内核与拷贝 27.4%，采样 9.8%，注意力加门控增量规则只有 4.5%。采样补丁就是从这 9.8% 里来的，拿回了其中大约三分之一。逐元素那一块没有融合，因为 ROCm 骨干继承并覆写了带 `@support_torch_compile` 的骨干，TorchInductor 从来没跑过——这是下一块余量，而且要改模型，不是加开关。

## 12. 排错

- **不加 `--no-deps` 装包会静默地让卡失效。** pip 认定 `+dtk` / `+das` 的 PyTorch 不满足 `torch>=X`，就从 PyPI 装一份连 `nvidia-*` 运行时的构建盖上去。不报错，`torch.cuda.is_available()` 变成 `False`。**被装的包名不是信号**——DAS 自己也出 `torchvision`——local version 段才是。查 `torch.__file__`、`torch.version.hip` 和 `torch.cuda.is_available()`；要恢复，卸掉所有 `torch*`、`triton`、`nvidia-*`，再用 `--no-deps` 重装 DTK 轮子。
- **对错 PyTorch 编的轮子，炸的地方离安装处很远。** `flash_attn-2.8.4+dtk2610.torch2141` 装得干净、`pip check` 通过、在登录节点上 import 正常，到真卡上才报 `undefined symbol: _ZN3c104cuda19CUDAErrorLogCaptureC1Ev`。每次装完都审一遍：`pip list --format=freeze | grep -E "torch2[0-9]{3}"`。
- **`HSACOError: ... No such file or directory: '/tmp/tmpXXXX.amdgcn'`。** 不是 `/tmp` 的问题，是 Triton 从 `aillvm` 回落到了 `llvm`。做[第 3 节](#aillvm-垫片)的垫片。
- **`TypeError: unified_attention() got an unexpected keyword argument 'shuffled_kv_cache'`。** AITER 注意力后端配上了早于该参数的 `aiter` 构建。改跑 `TRITON_ATTN`。
- **装载 `lm-int8` 时报 `ValueError: Failed to find a kernel that can implement the WNA16 linear layer`。** 这套栈上没有 WNA16 内核收 `uint8b128` 加分组大小 32，见[第 8 节](#8-精度)。改用 `lm/` 或 `lm-int4/`。
- **`causal_conv1d` 报 `hipErrorNoBinaryForGpu`。** 发布的轮子针对裸 `gfx936`，而卡是 `gfx936:sramecc+:xnack-`。vLLM 路线卸包，图捕获路线从源码编。
- **`lm_plugin.py` 里 `TypeError: 'NoneType' object is not callable`。** 这个平台上 `is_musa` 存在但是 `None`，调用前加 `callable()`。
- **DTK 26.04 上 numpy 必须留在 1.x。** 装了 numpy 2 之后，那份 PyTorch 在任何 `.numpy()` 调用上都抛 `RuntimeError: Numpy is not available`。钉 1.26.4，并在每次安装后复查。
- **明明装了 `flash_attn`，却报 `RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`。** 那份 PyTorch 的 SDPA 用 `dladdr` 找到自己的 `.so`，再往上走到包含它的 site-packages 目录里找——那是镜像的，而 `flash_attn` 在虚拟环境里。把 `FA_SO_PATH` 指到文件即可跳过搜索。
- **`ModuleNotFoundError: No module named 'pytest'`。** DAS 的 `flash_attn` 有三个模块在顶层 import pytest。
- **装载 DiT 时 `AttributeError: 'Func' object has no attribute '__name__'`**，出现在 transformers 5.27 及更新版本上，那里 `causal_conv1d_fn` 解析成 kernels 库的 `Func` 对象。当前发行版带了回落到类名的处理，旧检出需要补。与这张卡无关。
- **第一首歌很慢。** 第一次运行要为这张卡编 Triton 内核——最早那次 prefill 为 60 个 token 花了 69 秒。本页每一个数字都来自热缓存，冷热混着测会得出无意义的结果。

## 测过但否决的

每一条都是实测否决，不是放弃。

**DSpark 投机解码，music 阶段。** 接受率 0.18——目标模型 top-1 概率均值 0.167，95% 的质量要 75 个 token——对 8 的块长只折算成每轮 1.22 个 token。这是分布的性质，不是卡的性质。光是 drafter 自己的开销就超过一轮能拿回来的。

**DSpark，文本阶段。** `abc` 上的接受率是另一个世界：目标模型 top-1 概率中位是 1.000，drafter 有 79.7% 的时候与它一致，一轮值 4.65 个 token。它仍然输 4.5 倍，因为 Markov 头为块内每个槽位都要读一张 280,845 × 256 的表——144 MiB。

**图捕获路线上量化输出头。** 头是 1.07 GiB 的 bfloat16、每个 token 都读，所以 4 bit 本该值约 1.5 倍。实测在 `abc` 上 1.14 倍、`music` 上 1.03 倍，并且翻掉了 `music` 上 10.2% 的 top-1 选择。这个缺口本身就是线索，后来引出了上面那个 W4A16 的工作。

**把语言模型和音频侧串行（`--staged`）。** 争用是真的——卡独占时 music 阶段 115.8 tok/s，与 DiT 和解码器共享时 88.2——但串行付出的比拿回来的多：240 秒曲上串行 129.1 秒、流式 69.8 秒。`--staged` 保留它真正的用途，即在装不下两者的卡上跑起来。`--whole-song` 用更便宜的路子拿到了同样不受争用的解码速率——它把 DiT 推到最后而不是交错进去，对做完的整首走一遍只要 9.5 秒，而重叠窗口要 41 秒——所以 `--staged` 输的地方它赢。

**AITER，在它被解锁之后。** 两个一行改动能让它加载，实测比 `TRITON_ATTN` **慢** 2%。

**vLLM 路线上自编的 `causal_conv1d`。** 在图捕获路线上值 11%，在这条路上测不出来：装着它的对照组和不装的对照组，差异小于运行间的波动。

## 怎么复现

一张卡、热缓存，以及[运行](#7-运行)那一节的配置。在你自己的卡上跑 `acemusic profile -o report.json` 会得到同样形状的报告，`acemusic profile --show latest --compare ID` 可以把两份并排。

**实时系数只能和用同样算法算出来的实时系数比。**「生成秒数 / 音频秒数」与「各阶段墙钟之和 / 音频秒数」在同一次运行上就差 3~4%，比本页好几处差异还大。本页每一个数字都是前者。
