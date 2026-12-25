# 第 2 周 · C++ 基础 · 详细自学清单

> 上游文档：`../../PLAN-C-底座与算子学习路线.md`（「第 2 周 · C++ 基础」一节）
> 上周：`../w1-pytorch/README.md`（第 1 周在 Windows 侧 `swift` 环境跑的，这周不用重跑）
> 节奏：10-12 小时，分 7 天。工作日 1-1.5h/天，周末 4-5h/天。
> 本周目标：**不再怵 C++** —— 能读懂、能改、能独立编译一个多文件小工程；手写出 LRU Cache 并讲清复杂度；第一个 CUDA 程序跑通。
> 本周**不做性能优化**（那是第 2.5 周的事），只求"跑通 + 知道每行在干什么"。
> 标注说明：带「实测」的数字、报错原文，是之前在你本机 WSL 里实际跑出来的；本次补全的代码（D2 各实验、D3 完整版与残缺版、D4 LRU 与对拍、D5 计时版）都用 MSVC 实际编译跑过一遍确认无误，但**尚未在 WSL 的 g++ / ASan 下重跑** —— ASan 的具体报错样式以你跑出来为准（文中引用的是 2026-12-24 WSL 实测样式）。

**本周主线环境：WSL2 Ubuntu。** 理由有三条：vLLM 在 Windows 上根本装不起来（后面 6 周躲不掉）；`g++ -fsanitize=address` 能把越界、泄漏、双重释放当场抓出来并给行号，MSVC 命令行下很难受；你的 WSL 里已经有一套比 Windows 更新的 torch 环境（2.16.0+cu132 vs 2.13.0+cu132）。

Windows/MSVC 那套命令我折到文末「附录」里，反悔时不用重写。

**开工口诀：打开 WSL 终端 → `conda activate infra` → 再敲别的。** 本周所有命令都在这个状态下执行。原因见下文「先看清」第 1 条 —— 不激活的话，`nvcc` 是 command not found，`python3` 也不是带 torch 的那个。

------

## 怎么读这份清单里的代码和命令

1. **每个"修改前 / 修改后"都给完整文件或完整片段**，没有任何"其余略"或 `...` 省略。标注"完整替换 `xxx.cpp`"时，就把那个文件原来的内容**全删掉、整段贴进去**，不用自己找该改哪一行。
2. **命令块里的注释都是 `#` 开头**，直接整段复制粘贴进终端也能跑（bash 会忽略 `#` 后面的内容）。注释里不会藏着你必须手敲的命令。
3. **每条命令默认的执行目录**：D1 起每个任务我都给了 `cd ~/ai-infra/plan-c/w2-cpp/xxx` 或 `mkdir ... && cd ...` 的完整命令，照抄即可，不用担心"我现在在哪个目录"。
4. **编译命令分两种，别混**：
   - 普通版：`-O2`，接近真实性能，bug 不一定会暴露。
   - ASan 版：`-g -O1 -fsanitize=address,undefined`，专门抓内存错误，运行慢一点，但出错当场报行号。
5. **assert 是什么**：`assert(条件)` 在条件为假时立刻中止程序并打印文件名和行号（不引第三方测试框架，零额外安装）。所以测试程序"安安静静跑完并打印 passed"就是全绿，报错中止就是挂了。

---

## 环境基线（WSL 侧实测，2026-12-24）

| 项 | 实际情况 |
| --- | --- |
| 系统 | Ubuntu **26.04.1 LTS**，内核 `6.6.87.2-microsoft-standard-WSL2`；发行版装在 `E:\wsl\Ubuntu\ext4.vhdx`（动态扩展 vhdx，2026-12-24 compact 后约 22 GB；`/` 下可用 936 GB） |
| CPU / 内存 | AMD Ryzen 7 H 255（8 核 16 线程）；WSL 可用内存 **15 GiB** + 4 GiB swap（`.wslconfig` 没设上限，默认取宿主一半）→ D2 的泄漏实验总量别超过 5 GB |
| GPU | RTX 5060 Laptop 8 GB，`nvidia-smi -L` 正常；驱动 621.47，CUDA 用户态驱动 13.5 |
| g++ | 未激活 conda 时是系统的 **15.2.0**；`conda activate infra` 之后是 conda-forge 的 **15.3.0**。两套都跑过本周的编译和 sanitizer 实验，不用纠结用哪个 |
| make / gdb | make 4.4.1；gdb 17.1（系统）；`infra` 里另有 cuda-gdb 13.3 |
| cmake / ninja | **都没有**（系统和 `infra` 里都没装）。本周用不到 |
| nvcc | 只有 conda `infra` 里一个：**13.3.73**（`~/miniconda3/envs/infra/bin/nvcc`，conda `nvidia` channel 装的）。apt 那套 `nvidia-cuda-toolkit` 12.4 已于 2026-12-24 清理 → 没激活 `infra` 时 `nvcc` 是 command not found |
| CUDA 工具 | `infra` 里齐全：`cuobjdump`、`ptxas`、`nvdisasm`、`compute-sanitizer`（13.3） |
| Python | `~/miniconda3/envs/infra/bin/python3`（conda `infra` 环境，Python 3.11.18）。注意 `base` 是 Python 3.14.10，**里面没有 torch 和 Triton** |
| torch | **2.16.0+cu132，`torch.cuda.is_available() == True`**，`arch_list` 含 `sm_120` |
| Triton | **3.9.0 已装**（`infra` 环境，pip）→ D6 可以真跑 |
| git | 2.53.0，**没配 `user.name` / `user.email`** → Day 0 第 2 步补上 |
| 网络 | 走 Windows 上的代理 `http://127.0.0.1:7897`（mirrored 网络 + autoProxy 自动注入）；实测 GitHub 200 / PyPI 200；apt 是 USTC 镜像 |
| `/tmp` | tmpfs（内存盘），WSL 重启即清空 → 代码别放 `/tmp` |

Windows 侧留作对照：MSVC 14.51.36231、CUDA 13.2.51、torch 2.13.0+cu132（`swift`）。

---

## 先看清四件事

### 1. 为什么不能用 apt 装 CUDA toolkit（之前装的 12.4 已清理）

这台 WSL 里曾经装着 apt 的 `nvidia-cuda-toolkit` **12.4.131**（Ubuntu 26.04 仓库里只有这个版本），和 `infra` 里 conda 装的 13.3 并存，而且新开终端时 `nvcc` 默认解析到 12.4（终端自动激活的是 `base`，不是 `infra`）。它有两个坑，都实测过：

- `nvcc -arch=sm_120` 直接报 fatal：`Value 'sm_120' is not defined for option 'gpu-architecture'` —— sm_120（Blackwell）从 CUDA 12.8 才开始支持，12.4 对它一无所知
- 更阴险的是**不加 `-arch` 时它能编译、能运行**（产物 `sm_52.cubin` + PTX，靠运行时 JIT 翻译到 sm_120），你不会发现任何异常，只是第 2.5 周测出来的性能数字全是错的

**已于 2026-12-24 清理**：先 `apt-get -s purge` + `-s autoremove` 模拟、确认清单全是 toolkit 拖进来的依赖后，执行 `apt purge nvidia-cuda-toolkit && apt autoremove --purge`，连带删掉 **162 个孤儿包**（整套 CUDA 12.4 运行库、apt 版 Nsight 2023/2024、g++-13、一大串 Qt6/gstreamer/OpenCL/文档依赖），释放 **6.9 GB**。**别再装回来。**

现在 `nvcc` 只剩 `infra` 里一个：激活后是 13.3.73，没激活时敲 `nvcc` 是 command not found —— 这是好事，错不了。从 Windows 侧用 `wsl.exe` 一行调用时不走 `.bashrc`，那种场景直接写绝对路径：`~/miniconda3/envs/infra/bin/python3`、`~/miniconda3/envs/infra/bin/nvcc`。

### 2. nvcc 的默认编译目标是 sm_75，不是你的 sm_120

WSL 实测（②，13.3）：不加 `-arch` 编 vector add，`cuobjdump --list-elf` 显示 `sm_75.cubin`，另有一份 `sm_75.ptx`；显式 `-arch=sm_120` 后产物才是 `sm_120.cubin`。Windows 侧 13.2 的结论一样。

不加也能跑 —— 运行时靠驱动把 PTX JIT 翻译成 sm_120。现在只是"知道一下"，到第 2.5 周就是硬伤：不加 `-arch=sm_120` 测出来的性能数字全是错的。**从今天起所有 nvcc 命令都带 `-arch=sm_120`。**

### 3. `operator-development/demo1_vector_add.py` 是 Triton 写的，不是 CUDA —— 这次能真跑

计划里写「读它，对照着看比手写 CUDA 省了什么」。实际那个脚本 `import triton`（28 行 Triton kernel）。Windows 侧 `swift` 没装 Triton 所以跑不了；WSL 的 `infra` 里有 Triton 3.9.0，**实测跑通**：首次运行约 8 秒（JIT 编译），先打一行 `UserWarning: TRITON_DEFAULT_FP_FUSION is unset ...`（Triton 3.9 的提示，无害，每个新进程都会出现一次），然后是 `最大绝对误差: 0.0` 和 `向量加法验证成功！`。

所以 D6 可以直接真跑这个 demo，和 D5 的手写 CUDA 版对照 —— 对照价值翻倍。专项 D 也直接解除了"先装 Triton"这个前置。

### 4. WSL 里不要装 NVIDIA 驱动

WSL 的 `libcuda.so.1` 是 Windows 驱动透传到 `/usr/lib/wsl/lib/` 的，版本必须和 Windows 侧驱动配套。装 `nvidia-driver-*` 或名字叫 `cuda` 的元包会把它搞坏，修起来很烦。

apt 那套 12.4 曾经顺手带进来一份 Linux 版驱动的用户态库（`/usr/lib/x86_64-linux-gnu/libcuda.so.1`，595.112.07），导致 `ldconfig -p` 里出现两份 libcuda —— 当时靠 WSL 透传那份排在前面才没出事。**2026-12-24 已随 toolkit 一起清理**，现在 `ldconfig -p | grep libcuda` 只剩 `/usr/lib/wsl/lib/` 一份（实测确认）。

**健康检查**（每次动过 apt 里的 NVIDIA 包、或者 CUDA 莫名其妙挂了，就跑这三行）：

```bash
nvidia-smi -L                                                          # 能看到 GPU 0: ... 说明显卡透传正常
~/miniconda3/envs/infra/bin/python3 -c "import torch; print(torch.cuda.is_available())"   # 打印 True 说明 PyTorch 能用 GPU
ldconfig -p | grep libcuda      # 列出系统里的 libcuda 库；排在第一的必须是 /usr/lib/wsl/lib/libcuda.so.1
```

---

## 每天的时间分配

| 天    | 时长  | 内容                                                  | 类型    |
| ----- | ----- | ----------------------------------------------------- | ------- |
| Day 0 | 20min | 环境确认、git 身份、建目录、hello CUDA                | 跑      |
| D1    | 1.5h  | 编译链路：`.cpp → .o → 可执行文件`、头文件、符号、ODR | 读 + 跑 |
| D2    | 1.5h  | 指针 / 引用 / 栈堆 / const + RAII（**ASan 上手**）    | 读 + 跑 |
| D3    | 2h    | vector、智能指针、move 语义 + Rule of Five            | 读 + 写 |
| D4    | 2.5h  | **LRU Cache（本周主项目）**                           | 写 + 测 |
| D5    | 2h    | 第一个 CUDA 程序 vector add                           | 写 + 跑 |
| D6    | 1h    | 对照 Triton 版 + CUDA 扩展的最小结构                  | 读      |
| D7    | 1.5h  | 回顾、笔记、面试题自测                                | 写笔记  |

---

## D0 · 环境确认（20 分钟）

nvcc、g++、make、GPU、torch、Triton 都已经齐了。Day 0 只做四件事。

### 1. 确认工具链（2 分钟）

```bash
conda activate infra          # 激活 conda 环境（之后命令行最左边应该出现 (infra)）
which nvcc                    # 看 nvcc 路径 → 预期 /home/xavier/miniconda3/envs/infra/bin/nvcc
nvcc --version                # 看版本 → 预期含 release 13.3, V13.3.73
g++ --version                 # 看 C++ 编译器 → 预期 g++ (conda-forge gcc 15.3.0-10) 15.3.0
nvidia-smi -L                 # 列出显卡 → 预期 GPU 0: NVIDIA GeForce RTX 5060 Laptop GPU (UUID: ...)
python3 -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available())"
                              # 预期打印：2.16.0+cu132 3.9.0 True
```

（`#` 或注释文字后面写的是实测输出，不是你手动输入的部分。）哪一行不符，90% 是没激活 `infra`，回到「先看清」第 1 条。

### 2. 配 git 身份（1 分钟，只做一次）

WSL 里的 git 没配身份，直接 commit 会被拒（"Please tell me who you are"）。从 Windows 的全局配置抄过来，两边保持一致：

```bash
# $(...) 会先执行括号里的命令，把输出当作参数塞给外面的 git config
# 下面这条：读取 Windows 侧 .gitconfig 里的 user.name，写进 WSL 的全局 git 配置
git config --global user.name  "$(git config -f /mnt/c/Users/Xavier/.gitconfig user.name)"
git config --global user.email "$(git config -f /mnt/c/Users/Xavier/.gitconfig user.email)"
git config --global --list     # 应该只看到两行：user.name=... 和 user.email=...
```

### 3. 建目录：代码放 WSL 原生路径，**不要放 `/mnt/e`**

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp   # -p：父目录不存在也一起创建，已存在不报错
cd ~/ai-infra/plan-c/w2-cpp         # 进入刚建好的目录（~ 代表 /home/xavier）
git init -b main                    # 初始化一个 git 仓库，主分支名叫 main
```

**为什么不能放 `/mnt/e`**：那是 drvfs 挂载，编译慢、`chmod` 不生效、**大小写不敏感**（`Foo.cpp` 和 `foo.cpp` 会被当成同一个文件）。放 `~/` 下就没这些问题。第 2 周的文件很小，放 `/mnt/e` 其实也编得动；但后面要在 WSL 里编 vLLM / FlashAttention 这种大工程，现在把习惯养好。

**两边各放什么**：这份 README 住在 Windows 仓库（`Inference/ai-infra/plan-c/w2-cpp/README.md`，和 PLAN-C、第 1 周的 README 挨着），代码住在 WSL 的 `~/ai-infra/plan-c/w2-cpp/`。目录同名是有意的 —— README 是计划，代码是执行。周日收尾时一条命令把代码同步回 Windows 仓库，见「交付物」。

**编辑器**（任选）：

- **VS Code**：在 WSL 里敲 `code .`。前置条件是 Windows 的 VS Code 里装了 `WSL` 扩展（`ms-vscode-remote.remote-wsl`）—— 查过你的扩展目录，**目前没装**，WSL 里也还没有 `~/.vscode-server`，说明这条路你还没走过。装上扩展后第一次 `code .` 会自动下载 server（走你的代理）
- **PyCharm**：用 WSL 解释器（你之前用过，`~/.pycharm_helpers` 还在）
- 只是想看看文件：Windows 资源管理器地址栏输入 `\\wsl$\Ubuntu\home\xavier\ai-infra\plan-c\w2-cpp\`

**`.gitignore`**（新建文件 `~/ai-infra/plan-c/w2-cpp/.gitignore`，内容如下）：

```gitignore
# .gitignore 的匹配规则：从上往下匹配，后面规则覆盖前面；感叹号 ! 表示"例外，不要忽略"
*           # 默认忽略当前目录下所有东西
!*/         # 例外：不忽略子目录（否则进不去子目录找源码）
!*.cpp      # 例外：跟踪所有 .cpp 源文件
!*.h        # 例外：跟踪 .h 头文件
!*.cu       # 例外：跟踪 .cu CUDA 源文件
!*.md       # 例外：跟踪 .md 笔记
!*.txt      # 例外：跟踪 .txt 文件
!.gitignore # 例外：跟踪 .gitignore 自己
```

实测效果：`git add .` 只会加源码和笔记，`d1_build.o`、`test_lru` 这类编译产物显示为已忽略（`git status --ignored` 里显示为 `!!`）。

### 4. 跑通第一个 CUDA 程序（10 分钟）

新建目录 `day0_hello`，在里面新建文件 `hello.cu`（完整内容如下，可直接整段贴入）：

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp/day0_hello && cd ~/ai-infra/plan-c/w2-cpp/day0_hello
```

```cuda
#include <cstdio>            // printf：C 风格格式化打印
#include <cuda_runtime.h>    // CUDA 运行时头文件：声明 cudaGetDeviceCount / cudaDeviceProp 等

int main() {
    int n = 0;                                  // 用来存"显卡数量"
    // CUDA API 的习惯：返回值是错误码 cudaSuccess，结果通过指针参数写回来（所以传 &n）
    cudaGetDeviceCount(&n);

    cudaDeviceProp p{};                         // 显卡属性结构体；{} 先把所有字段清零
    cudaGetDeviceProperties(&p, 0);             // 查询编号为 0 的那块显卡（第 1 块）的属性，填进 p

    printf("devices=%d  name=%s\n", n, p.name); // p.name 是显卡型号字符串

    // 下面 printf 里 %d 对应 int，%zu 对应 size_t 类型的整数
    // p.sharedMemPerBlock 单位是"字节"，>> 10 等价于除以 1024，换成 KB；>> 20 换成 MB
    printf("cc=%d.%d  SMs=%d  smem/block=%zuKB  smem/SM=%zuKB  L2=%dMB\n",
           p.major, p.minor,                     // 计算能力（compute capability）：12.0 即 sm_120 的由来
           p.multiProcessorCount,                // SM（流式多处理器）数量：26 个
           p.sharedMemPerBlock >> 10,            // 每个线程块最多能用多少共享内存
           p.sharedMemPerMultiprocessor >> 10,    // 每个 SM 一共有多少共享内存
           p.l2CacheSize >> 20);                  // L2 缓存容量（字节 → MB）
    return 0;                                     // 0 表示正常结束
}
```

```bash
# 确认当前已在 day0_hello 目录（不在的话先 cd ~/ai-infra/plan-c/w2-cpp/day0_hello）
nvcc -arch=sm_120 -o hello hello.cu   # -arch=sm_120：针对你的 RTX 5060 架构编译；-o hello：输出的可执行文件叫 hello
./hello                               # 运行当前目录下的 hello（./ 不能省）
```

实测输出：

```
devices=1  name=NVIDIA GeForce RTX 5060 Laptop GPU
cc=12.0  SMs=26  smem/block=48KB  smem/SM=100KB  L2=32MB
```

这四个数字（26 个 SM、48 KB / 100 KB SMEM、32 MB L2）后面几周反复要用，记进 `notes.md`。编译通过 = nvcc + host 编译器 + 运行时 + 驱动整条链路都通了，D5 就不会再有环境问题。

### 编译命令模板

下面每个命令都可以直接复制用；注释说明了每个参数管什么：

```bash
# 【模板 1】一步把多个 .cpp 编译并链接成可执行文件 app（最常用）
# -std=c++20 使用 C++20 标准； -Wall -Wextra 开启常见警告； -O2 开启 2 级优化
g++ -std=c++20 -Wall -Wextra -O2 -o app main.cpp util.cpp

# 【模板 2】分两步：先各自编译成 .o 目标文件，再链接（D1 要看中间产物时用）
g++ -std=c++20 -Wall -Wextra -c main.cpp util.cpp   # -c：只编译不链接，生成 main.o 和 util.o
g++ -o app main.o util.o                             # 把两个 .o 链接成可执行文件 app

# 【模板 3】带 AddressSanitizer + UndefinedBehaviorSanitizer（D2/D3/D4 抓越界、泄漏、双重释放）
# -g 带调试信息（报错才能显示行号）； -O1 少量优化（太多优化会打乱 ASan 的行号定位）
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined -o app main.cpp util.cpp

# 【模板 4】CUDA 编译（WSL 里没有 C4819 那类代码页问题，所以不需要 Windows 的 -Xcompiler -utf-8）
nvcc -arch=sm_120 -o vecadd vecadd.cu
```

四条说明：

- **`-Wall -Wextra` 一定要开**。GCC 默认几乎不报东西，加上这两项才会告诉你"未初始化变量""有符号/无符号比较"
- **`-O2` 是测性能的唯一选项**，`-O0` 的数字没有意义。调试用 `-O0 -g`（gdb 好看），ASan 用 `-O1 -g`
- **ASan 是 WSL 相对 Windows 的最大增量**。它会在错误发生的那一行停下来并打印堆栈，而不是像 Release 版那样"看起来正常地跑完"
- 符号和反汇编：`nm -C app`（看符号表）、`objdump -d app | head -50`（看前 50 行反汇编）—— D1 会用到

### 如果哪天 nvcc 坏了（仅供参考，现在用不着）

- 重装走 conda 的 `nvidia` channel（例如 `conda install -n infra -c nvidia cuda-toolkit`）—— 现在这套 13.3 就是这个 channel 装的
- 别用 apt 的 `nvidia-cuda-toolkit` 补：Ubuntu 26.04 仓库里只有 12.4，2026-12-24 清理掉的就是它
- NVIDIA 官方的 WSL apt 源（包名 `cuda-toolkit-13-x`，注意不是 `cuda`）URL 实测可达，但我没在这台机器上走过

### 磁盘空间不够时（回收 vhdx 的空间）

WSL 里删文件（以后编 vLLM / FlashAttention 这种大工程时难免）**不会自动缩小** `E:\wsl\Ubuntu\ext4.vhdx`。回收三步（2026-12-24 实测：清掉 apt 那批包后找回 **7.1 GB**，29.8 GB → 22.7 GB）：

```bash
# 第 1 步：在【WSL 终端】里执行 —— 把文件系统里已删除文件占的空闲块打上标记，便于压缩
sudo fstrim -av

# 第 2 步：到【Windows 的 PowerShell 或 CMD】里执行 —— 彻底关停 WSL（不关 vhdx 被占用没法压）
# wsl --shutdown

# 第 3 步：在【Windows 管理员 PowerShell/CMD】里运行 diskpart，然后依次敲下面四行（每敲一行回车一次）：
#    select vdisk file="E:\wsl\Ubuntu\ext4.vhdx"    # 选中 WSL 的虚拟硬盘文件
#    attach vdisk readonly                          # 以"只读"方式挂载（compact 要求）
#    compact vdisk                                  # 真正开始压缩，会把文件变小
#    detach vdisk                                   # 卸载（做完必须卸载，否则下次启动 WSL 可能出问题）
# 完成后 exit 退出 diskpart，再正常打开 WSL 即可
```

`wsl --manage Ubuntu --set-sparse true` 这条路别试：新版 WSL 已弃用稀疏 VHD（数据丢失风险），强制要加 `--allow-unsafe`，不值得。

### 顺手补第 1 周的账（选做，10 分钟）

第 1 周 D6 的 `torch.compile` 在 Windows 上因为 `cl` 不在 PATH 而失败。WSL 里不缺编译器，**实测跑通**（打印 `compile 成功`，约 13 秒）：

```bash
conda activate infra                                   # 必须激活 infra（base 里没有 torch）
cd /mnt/e/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra/plan-c/w1-pytorch   # 第 1 周代码在 Windows 盘上，这里用 /mnt/e 路径访问它
python3 d6_dynamo.py
```

跑之前也会先看到「先看清」第 3 条说的那行 Triton `UserWarning`。**不补也不影响本周**，但欠着的话第 3 周的 `torch.compile` 会再卡一次。

---

## D1 · 编译链路（1.5h）

**为什么先讲这个**：你后面所有的"改不动 / 编译不过"都会回到这一层。第 1 周 `torch.compile` 报 `InvalidCxxCompiler` 就是编译链没搞清的后果。

### 要搞懂

- 四步：**预处理 → 编译 → 汇编 → 链接**。`#include` 是预处理阶段把头文件**原样贴进来**（所以头文件里的定义会重复出现）
- 编译单元（TU）：每个 `.cpp` 是一个独立 TU，编译时**互不知道对方存在** —— 所以才需要头文件里的声明
- 符号（symbol）：函数/全局变量编译后变成符号；链接器负责把"我用了但没定义的符号"和"别人定义的符号"对上。`nm -C app` 可以直接看
- `#pragma once` / include guard 防的是什么（同一个头文件被间接包含两次 → 重复定义）
- **ODR（One Definition Rule）**：同一个实体在整个程序里只能有一份定义。违反它可能链接报错，也可能**不报错但行为诡异**（不同 TU 各自看到不同的类定义）
- GCC 的典型错误对照（Windows 上是 LNK2019 / C2084）：

| 情况 | GCC 报什么 | 哪个阶段 |
| --- | --- | --- |
| 声明了但没人定义 | `undefined reference to 'add(int, int)'` | **链接期** |
| 同一个 `.cpp`（TU）里定义两遍 | `redefinition of 'int add(int, int)'` | 编译期 |
| 两个 `.cpp` 各定义一遍（跨 TU） | `multiple definition of 'add(int, int)'` | **链接期**（编译器各编各的，看不见对方） |
| 头文件（含**定义**）被包含两次 | `redefinition of ...`（配 `note: ... previously defined here`） | 编译期 |
| 头文件只含声明、被包含两次 | 什么都不报 —— 重复声明是合法的 | — |
| 找不到头文件 | `fatal error: math_util.h: No such file or directory` | 预处理期 |

### 跑这个

建 `d1_build/` 目录并进入：

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp/d1_build && cd ~/ai-infra/plan-c/w2-cpp/d1_build
```

三个基础文件（共 30 行，**建议先照着敲一遍**，体会"声明和定义分家"；下面是**基准原版**，后面改错实验做完都要恢复成这三份）：

**`math_util.h`** —— 只放声明（告诉别人"有这两个函数、长什么样"）：

```cpp
#pragma once    // 告诉预处理器：这个头文件在同一个 .cpp 里只贴一次（防重复包含）

int add(int a, int b);   // 函数声明：只写函数名、参数类型、返回值，末尾是分号不是大括号
int mul(int a, int b);   // 没有函数体 —— 编译器知道怎么调用，但还不知道函数体在哪
```

**`math_util.cpp`** —— 放定义（真正实现）：

```cpp
#include "math_util.h"   // 引自己的头文件，让编译器核对"这里的定义和头里的声明是否一致"

int add(int a, int b) {  // 函数定义：有函数体 { ... }
    return a + b;        // 返回两数之和
}

int mul(int a, int b) {
    return a * b;        // 返回两数乘积
}
```

**`main.cpp`** —— 调用它们：

```cpp
#include <cstdio>          // printf 的声明在这里；<> 表示去系统/编译器搜索路径里找
#include "math_util.h"     // "" 表示先去当前目录找 math_util.h

int main() {               // 程序入口函数，每个可执行文件必须有且只有一个 main
    printf("add(2, 3) = %d\n", add(2, 3));   // %d 是占位符，add(2,3) 的结果填进去
    printf("mul(4, 5) = %d\n", mul(4, 5));
    return 0;              // 返回 0 给操作系统，表示正常退出
}
```

编译运行：

```bash
# 确认在 d1_build 目录里：pwd 应该输出 /home/xavier/ai-infra/plan-c/w2-cpp/d1_build
cd ~/ai-infra/plan-c/w2-cpp/d1_build
g++ -std=c++20 -Wall -Wextra -O2 -o app main.cpp math_util.cpp
./app
```

实测输出：

```
add(2, 3) = 5
mul(4, 5) = 20
```

#### 1. 故意改错四处（每次：改 → 跑命令 → 看报错 → 恢复原版再改下一处）

下面每处都给了**改之前长什么样**和**改之后完整文件**，以及**对应的编译/运行命令**。改完一处看完报错，就把"改前"那份重新贴回去（或按提示恢复），再做下一处，避免两处错误混在一起。

---

**改错 ①：删掉 `math_util.cpp` 里的函数体（声明了但没人定义）**

- 改前（`math_util.cpp` 原版）：

  ```cpp
  #include "math_util.h"

  int add(int a, int b) {
      return a + b;
  }

  int mul(int a, int b) {
      return a * b;
  }
  ```

- 改后：**完整替换 `math_util.cpp`** 为下面 1 行（`math_util.h` 和 `main.cpp` 不动）：

  ```cpp
  #include "math_util.h"   // 头文件里声明还在，但 .cpp 里没有任何函数体定义
  ```

- 运行命令（一次性编译+链接；`math_util.h` 和 `main.cpp` 保持原版）：

  ```bash
  cd ~/ai-infra/plan-c/w2-cpp/d1_build
  g++ -std=c++20 -Wall -Wextra -O2 -o app main.cpp math_util.cpp
  ```

- 结果 → **链接期**报错（报错的是 **ld 链接器**，不是编译器；`math_util.cpp` 单独用 `g++ -c math_util.cpp` 编是能过的）：

  ```
  /usr/bin/x86_64-linux-gnu-ld.bfd: /tmp/ccXXXXXX.o: in function `main`:
  main.cpp:(.text.startup+0x13): undefined reference to `add(int, int)`
  /usr/bin/x86_64-linux-gnu-ld.bfd: main.cpp:(.text.startup+0x37): undefined reference to `mul(int, int)`
  collect2: error: ld returned 1 exit status
  ```

  报错里 `/tmp/ccXXXXXX.o` 是编译器临时生成的目标文件（名字每次随机）；下面第 2 步分步编译后，报错里看到的就是 `main.o` 本名。

- 恢复：把 `math_util.cpp` 重新贴回上面的原版（三个函数/文件保持干净再往下）。

---

**改错 ②：在两个 `.cpp` 里各定义一遍 `add`（跨编译单元重复定义）**

- 改前（`main.cpp` 原版）：

  ```cpp
  #include <cstdio>
  #include "math_util.h"

  int main() {
      printf("add(2, 3) = %d\n", add(2, 3));
      printf("mul(4, 5) = %d\n", mul(4, 5));
      return 0;
  }
  ```

- 改后：**完整替换 `main.cpp`** 为下面这份（在 `main` 前面自己写了一个 `add`，而 `math_util.cpp` 里仍有一个 `add`）：

  ```cpp
  #include <cstdio>
  #include "math_util.h"

  int add(int a, int b) {    // 在 main.cpp 里也定义一遍 add —— 对编译器来说合法（每个 .cpp 独立编译）
      return a - b;          // 故意写成减法，万一链接器没报错你会看到结果变成 -1（更容易发现问题）
  }

  int main() {
      printf("add(2, 3) = %d\n", add(2, 3));
      printf("mul(4, 5) = %d\n", mul(4, 5));
      return 0;
  }
  ```

- 运行命令（**用分步编译**，这样链接器报错里直接出现 `main.o` 和 `math_util.o`，和下面实测报错原文一致）：

  ```bash
  cd ~/ai-infra/plan-c/w2-cpp/d1_build
  g++ -std=c++20 -Wall -Wextra -c main.cpp math_util.cpp   # 生成 main.o 和 math_util.o（这一步会成功！）
  g++ -o app main.o math_util.o                            # 链接这一步才失败
  ```

- 结果 → 还是**链接期**，报 `multiple definition`（跨 TU 的重复定义编译器管不着，链接器对账才撞见两份）：

  ```
  /usr/bin/x86_64-linux-gnu-ld.bfd: math_util.o: in function `add(int, int)`:
  math_util.cpp:(.text+0x0): multiple definition of `add(int, int)`; main.o:main.cpp:(.text+0x0): first defined here
  collect2: error: ld returned 1 exit status
  ```

- 恢复：把 `main.cpp` 贴回原版（删掉新加的 `add` 那段即可），并顺手删掉残留的 `main.o`、`math_util.o`：`rm -f main.o math_util.o`。

---

**改错 ③：去掉 `#pragma once`，让头文件被包含两次**

这一步分 A、B 两小步——因为头文件里只有**声明**时，包含两次根本不报错。

**A. 只删 `#pragma once` + `main.cpp` 里 include 两次 → 实测什么都不报，正常跑完**（重复声明是合法的）：

- `math_util.h` 改后（删掉第一行 `#pragma once`，其余不变）：

  ```cpp
  int add(int a, int b);
  int mul(int a, int b);
  ```

- `main.cpp` 改后（完整替换；第 1 行 `#include <cstdio>`，第 2、3 行重复包含同一个头文件）：

  ```cpp
  #include <cstdio>
  #include "math_util.h"    // 第 2 行：第一次包含
  #include "math_util.h"    // 第 3 行：第二次包含 → 头里没有函数体，只重复声明，合法！

  int main() {
      printf("add(2, 3) = %d\n", add(2, 3));
      printf("mul(4, 5) = %d\n", mul(4, 5));
      return 0;
  }
  ```

- 编译运行命令（这次会成功，输出 `add(2, 3) = 5` 和 `mul(4, 5) = 20`）：

  ```bash
  g++ -std=c++20 -Wall -Wextra -O2 -o app main.cpp math_util.cpp && ./app
  # && 表示"前一条命令成功（退出码 0）才执行后一条"
  ```

**B. 再把函数定义搬进头文件（且依然没有 `#pragma once`）→ 立刻编译期 `redefinition`**：

- `math_util.h` 改后（完整替换为下面这份；注意第 1 行就是 `int add...`）：

  ```cpp
  int add(int a, int b) {    // 第 1 行：函数定义被直接放进了头文件
      return a + b;
  }

  int mul(int a, int b) {    // 把 mul 也放进来，让 main.cpp 里的 mul(4,5) 找得到定义
      return a * b;
  }
  ```

  （`main.cpp` 保持上面 A 里 include 两次的那份，不动。）

- 运行命令：

  ```bash
  g++ -std=c++20 -Wall -Wextra -O2 -o app main.cpp math_util.cpp
  ```

- 结果 → **编译期**报错（在预处理阶段头文件被原样贴进 `main.cpp` 两次，同一个 `.cpp` 里出现两份 `add` 函数体）：

  ```
  In file included from main.cpp:3:
  math_util.h:1:5: error: redefinition of 'int add(int, int)'
      1 | int add(int a, int b) {
        |     ^~~
  In file included from main.cpp:2:
  math_util.h:1:5: note: 'int add(int, int)' previously defined here
  ```

  看 `In file included from main.cpp:3` 和 `main.cpp:2` 这两行，就是编译器在告诉你"这两处 include 分别贴进来了一份定义"。这才是 `#pragma once` 真正防的东西 —— D4 的 `lru_cache.h` 里放的是**类定义**，没有 guard 才会真的炸。

- 恢复：把 `math_util.h` 和 `main.cpp` 都贴回开头的基准原版。

---

**改错 ④：把 `#include "math_util.h"` 写成 `#include <math_util.h>`**

- 改前（`main.cpp` 原版）：

  ```cpp
  #include <cstdio>
  #include "math_util.h"

  int main() {
      printf("add(2, 3) = %d\n", add(2, 3));
      printf("mul(4, 5) = %d\n", mul(4, 5));
      return 0;
  }
  ```

- 改后：**完整替换 `main.cpp`**（只有第 2 行把引号改成尖括号，其余一字不动）：

  ```cpp
  #include <cstdio>
  #include <math_util.h>     // 尖括号 <> 不会去当前目录找 math_util.h

  int main() {
      printf("add(2, 3) = %d\n", add(2, 3));
      printf("mul(4, 5) = %d\n", mul(4, 5));
      return 0;
  }
  ```

- 运行命令（不带 `-I`）：

  ```bash
  g++ -std=c++20 -Wall -Wextra -O2 -o app main.cpp math_util.cpp
  ```

- 结果 → **预处理期**直接失败：

  ```
  main.cpp:2:10: fatal error: math_util.h: No such file or directory
      2 | #include <math_util.h>
        |         ^~~~~~~~~~~~~
  ```

- 再加 `-I.` 重编（`-I` 指定额外搜索头文件的目录，`.` 代表当前目录）—— 又能编过并正常打印结果：

  ```bash
  g++ -std=c++20 -Wall -Wextra -O2 -I. -o app main.cpp math_util.cpp && ./app
  ```

  `""` 先搜**当前文件所在目录**再搜 `-I` 与系统路径；`<>` 只搜 `-I` 与系统路径。自己做的小头文件养成写 `""` 的习惯。

- 恢复：把 `main.cpp` 贴回原版。

**2. 手动分步走一遍，看清中间产物和符号**

先确保三个文件都是上面的原版（`main.cpp` 和 `math_util.h` 没被改错实验改坏）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d1_build
g++ -std=c++20 -Wall -Wextra -c main.cpp math_util.cpp   # -c 只编译不链接 → 各自生成 main.o 和 math_util.o
ls -la *.o                                                # 确认两个 .o 文件生成了
g++ -o app main.o math_util.o                             # 把两个 .o 链接成可执行文件 app
./app                                                     # 正常运行验证
nm -C main.o                                              # nm 看目标文件符号表；-C 把 C++ 修饰名还原成人话
nm -C math_util.o
```

实测输出（不加 `-C`，`add` 显示为 `_Z3addii` 这种 mangling 后的名字）：

```
$ nm -C main.o
                 U add(int, int)      ← U = Undefined：用了但没定义，等链接器补
                 U mul(int, int)
0000000000000000 T main               ← T = 已定义，在代码（Text）段
                 U printf

$ nm -C math_util.o
0000000000000000 T add(int, int)      ← T = add 在这个 .o 里定义了
0000000000000018 T mul(int, int)
```

`main.o` 里那两个 `U` 就是改错 ① 里链接器"对不上账"的账目，`math_util.o` 里的 `T` 就是来还账的。

**3. 用 `-Wall -Wextra` 编一段故意有问题的代码**

在 `d1_build/` 里新建 `warn_demo.cpp`（完整内容如下）：

```cpp
#include <cstdio>    // printf

int bad_compare(unsigned a, int b) {
    if (a < b) {           // ① 问题 1：unsigned（无符号）和 int（有符号）比大小，b 为负时会转成超大正数
        puts("b was positive");
    }
    return 0;
}

int double_it(int n) {
    if (n > 0) {
        return n * 2;
    }                      // ② 问题 2：n <= 0 时直接掉到函数末尾，没有 return —— 返回值未定义！
}

int main() {
    bad_compare(3u, -1);   // 3u 是无符号字面量 3，第二个参数传了 -1
    printf("%d\n", double_it(5));   // 传 5 恰好走有 return 的分支，看着没事，不代表函数写对了

    int x;                 // ③ 问题 3：声明了变量 x 但没赋初值
    printf("%d\n", x + 1); // 直接用未初始化的 x（读到的值不确定）
    return 0;
}
```

编译命令（先只编译 `-c` 看警告）：

```bash
g++ -std=c++20 -Wall -Wextra -O2 -c warn_demo.cpp
```

实测三条警告，与三处问题一一对应：

```
warn_demo.cpp:4:11: warning: comparison of integer expressions of different signedness: 'unsigned int' and 'int' [-Wsign-compare]
warn_demo.cpp:14:1: warning: control reaches end of non-void function [-Wreturn-type]
warn_demo.cpp:21:11: warning: 'x' is used uninitialized [-Wuninitialized]
```

**现在把三处修掉，让警告清零** —— 对照"修改前 → 修改后"：

- 修改前（第 3-13 行 `bad_compare`）：

  ```cpp
  int bad_compare(unsigned a, int b) {
      if (a < b) {
          puts("b was positive");
      }
      return 0;
  }
  ```

  修改后（参数统一成有符号 `int`，调用处也别再传 `u`）：

  ```cpp
  int bad_compare(int a, int b) {      // 两个参数类型统一为 int，不再发生"有符号 vs 无符号"混比
      if (a < b) {
          puts("b was positive");      // 顺带这句英文本身就不准（打印时机是 a<b），但这里只练警告清零
      }
      return 0;
  }
  ```

- 修改前（`double_it` 函数）：

  ```cpp
  int double_it(int n) {
      if (n > 0) {
          return n * 2;
      }
  }
  ```

  修改后（补全另一条路径的返回值）：

  ```cpp
  int double_it(int n) {
      if (n > 0) {
          return n * 2;
      }
      return 0;                        // n <= 0 时也明确返回 0，函数所有路径都有 return
  }
  ```

- 修改前（`main` 里的两行）：

  ```cpp
  bad_compare(3u, -1);
  ```
  以及
  ```cpp
  int x;                 // 未初始化
  ```

  修改后（对应的完整 `main` 替换下面这个）：

  ```cpp
  int main() {
      bad_compare(3, -1);            // 传 int 字面量 3，配合新签名（也可以顺手把 puts 那句改成合理文案）
  
      int x = 0;                     // 声明的同时初始化成 0
      printf("%d\n", x + 1);
      return 0;
  }
  ```

改完后的完整 `warn_demo.cpp`（懒得逐处改就直接整份替换）：

```cpp
#include <cstdio>

int bad_compare(int a, int b) {
    if (a < b) {           // 两侧都是 int，不再触发 -Wsign-compare
        puts("a is smaller than b");   // 文案也顺手改准确了
    }
    return 0;
}

int double_it(int n) {
    if (n > 0) {
        return n * 2;
    }
    return 0;              // 所有路径都有返回值，-Wreturn-type 消除
}

int main() {
    bad_compare(3, -1);
    printf("%d\n", double_it(5));

    int x = 0;             // 已初始化，-Wuninitialized 消除
    printf("%d\n", x + 1);
    return 0;
}
```

验证命令：

```bash
g++ -std=c++20 -Wall -Wextra -O2 -c warn_demo.cpp   # 预期：什么输出都没有 = 警告清零
# 再拿掉 -Wall -Wextra 编一段旧的（或验证别人代码时理解为什么漏报）：
# 注意：GCC 15 已把 -Wreturn-type 默认打开（实测），所以缺 return 即使不加 -Wall 也会警告，另外两条不加就静默
```

### 验收

能说出 `undefined reference` 和 `redefinition` 分别在哪一步、为什么一个在编译期一个在链接期；能解释为什么头文件里放定义会出问题；能用 `nm` 说明一个 `.o` 里哪些符号是缺的。

### 配套阅读

- learncpp.com 第 1-2 章（程序结构 / 编译流程）—— 免费、系统、适合零基础，本周主教材
- GCC 官方文档的 Warning Options 页 —— 当字典查，别通读

---

## D2 · 指针、引用、栈与堆、RAII（1.5h）

**今天是 ASan 首次登场**。Windows 上这些实验只能"看现象"，这里能"拿到行号"（实测：越界、泄漏都能精确到 `文件:行号`）。

### 要搞懂

- 指针是地址、引用是别名。`&` 和 `*` 在**声明**和**使用**两种语境下含义不同（新手最容易晕的地方）
- `const` 正确性：`const T*`（指向不可改）vs `T* const`（指针本身不可改）vs `const T&`（只读引用）。读别人代码时最常卡的就是这一层
- 栈 vs 堆：栈对象生命周期由作用域决定、分配极快但空间有限（Linux 默认 8 MB，WSL 里 `ulimit -s` 实测就是 8192）；堆对象手动管理、活到 `delete` 为止
- **`new` 出来的内存不会立刻占用物理内存**：Linux 是惰性分配，页面第一次被写入才真正占物理内存。所以泄漏实验必须往里写数据，否则 `free` 看不到任何变化（实测：`new` 30×100 MB 但不写，进程 RSS 纹丝不动）
- `new`/`delete` 与 `malloc`/`free` 的区别：前两者会构造/析构对象，后两者只管内存；**`new T[N]` 必须配 `delete[]`**，不能配 `delete`
- **内存泄漏的思维陷阱**：小程序里"进程退出就释放了"看似无害，但推理服务是**长跑**的，一个请求漏一点就是几小时后 OOM
- **RAII**：把资源释放绑到对象析构上，作用域一结束自动执行。这就是 C++ 不需要 GC 的原因，也是后面 `cudaMalloc` 为什么要包一层 RAII 类的理由
- 悬垂指针 / 越界访问：属于 UB（未定义行为），**不开 ASan 可能完全不崩** —— 这是 C++ 最危险的地方

### 跑这个

先建目录并进入。今天一共有 **5 个独立 `.cpp` 文件**，每个文件里都只有一个小实验（**一个程序只放一种 bug**：ASan 遇到第一个错误就退出，后面的检查不再进行）。

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp/d2_memory && cd ~/ai-infra/plan-c/w2-cpp/d2_memory
```

为了方便对比，每个实验的编译命令都给两条（普通版 `-O2` 和 ASan 版 `-fsanitize=address,undefined`），**输出可执行文件的名字也不一样**（`xxx` 和 `xxx_asan`），不会互相覆盖。

#### 1. 栈变量 vs 堆变量各打印地址，看分布

新建 `addr_demo.cpp`（完整内容如下）：

```cpp
#include <cstdio>

int main() {
    int stack_var = 42;              // 局部变量：分配在栈（stack）上，函数 return 时自动销毁
    int* heap_var = new int(42);     // new int(42)：在堆（heap）上分配一个 int 并初始化为 42，返回它的地址

    // %p 专门打印指针地址；(void*) 把不同类型的指针统一转成 void* 给 printf 用
    printf("stack var address : %p\n", (void*)&stack_var);   // &stack_var 取栈变量自己的地址
    printf("heap  var address : %p\n", (void*)heap_var);     // heap_var 本身就是地址，直接打印（注意不是 &heap_var！&heap_var 是指针变量在栈上的地址）
    printf("diff = %lld bytes\n", (long long)((char*)heap_var - (char*)&stack_var));
    // 上面强转成 char* 再做减法：指针减指针得到的是"相差几个元素"，char 大小 1 字节，所以差值就是字节数

    delete heap_var;                 // 堆内存用完必须手动释放（一个 new 配一个 delete）
    return 0;
}
```

编译运行（普通版 + ASan 版都跑，这个程序没有内存错误，两个都应该干净结束）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
g++ -std=c++20 -Wall -Wextra -O2 addr_demo.cpp -o addr_normal
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined addr_demo.cpp -o addr_asan
./addr_normal
./addr_asan
```

预期现象：打印两个地址（每次运行地址都不同，这是 ASLR 地址随机化，正常），栈地址和堆地址的差值通常有几万亿字节量级。顺便体会上面注释里 `heap_var` 与 `&heap_var` 的区别。

#### 2. 泄漏演示（普通版看内存涨，ASan 版看精确到行的报告）

新建 `leak_demo.cpp`（完整内容如下，**5 GB 版本跑普通版，别改大**，WSL 总共只有 15 GiB 内存）：

```cpp
#include <chrono>      // std::chrono::seconds：表示"多少秒"这个时间长度
#include <cstdio>      // puts：打印一行字符串并换行
#include <cstring>     // std::memset：把一块内存每个字节填成同一个值
#include <thread>      // std::this_thread::sleep_for：让当前进程睡一会儿不退出
#include <vector>

int main() {
    std::vector<char*> leaked;               // 一个 vector，里面存"指向堆内存的裸指针"
    for (int i = 0; i < 100; ++i) {          // 循环 100 次
        char* p = new char[50 << 20];        // 50 << 20 = 50 × 2^20 字节 = 50 MB，new 在堆上分配
        std::memset(p, 1, 50 << 20);         // 把刚分配的 50 MB 每个字节写成 1 —— 必须真写，Linux 惰性分配才给物理内存
        leaked.push_back(p);                 // 把指针地址存进 vector：一来地址不丢，二来防止编译器认为 p 没用把 new 优化掉
    }
    puts("leaked 5 GB, sleep 30s ...");
    std::this_thread::sleep_for(std::chrono::seconds(30));   // 睡 30 秒：给你留时间去【另一个终端】看内存占用
    return 0;                                // 全程没有 delete[]！这就是内存泄漏
}
```

**普通版运行步骤（两条命令 + 一个额外终端）**：

```bash
# 【终端 1（WSL）】编译普通版
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
g++ -std=c++20 -Wall -Wextra -O2 -pthread leak_demo.cpp -o leak_normal
# -pthread：链接 POSIX 线程库（std::thread 睡眠计时在部分平台需要它；写上永远没错）

# 【终端 2（新开一个 WSL 终端，在 30 秒睡眠期间看内存）】敲下面这条，每秒刷新一次内存占用，按 Ctrl+C 退出
watch -n1 free -m
# 想只看 leak_normal 这个进程吃了多少 MB（RSS 列就是实际占的物理内存 KB），也可以在终端 2 敲：
# watch -n1 "ps -o pid,rss,cmd -C leak_normal"
```

```bash
# 【回到终端 1】运行普通版（大约 5 秒分配完 5 GB，然后停住 30 秒让你看）
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
./leak_normal
```

实测普通版现象：RSS 涨到约 5000 MB、分配耗时约 5 秒，然后停 30 秒；30 秒后程序退出，内存被操作系统一次性收回（所以"退出时看内存"永远看不出泄漏）。

**ASan 版**：5 GB 泄漏 ASan 也能抓，但为了跑得快、省内存，用一个改小尺寸的版本 `leak_small.cpp`。下面给出和上面原版相比的**三处改动**及完整文件：

- 修改前 vs 修改后（只有这三行不同）：

  | 位置 | 修改前 | 修改后 |
  | --- | --- | --- |
  | 循环次数 | `for (int i = 0; i < 100; ++i) {` | `for (int i = 0; i < 20; ++i) {` |
  | 分配 + 写内存（两行） | `char* p = new char[50 << 20];`<br>`std::memset(p, 1, 50 << 20);` | `char* p = new char[1 << 20];`<br>`std::memset(p, 1, 1 << 20);` |
  | 睡眠时间 | `std::this_thread::sleep_for(std::chrono::seconds(30));` | `std::this_thread::sleep_for(std::chrono::seconds(1));` |

  改后总共泄漏 20 × 1 MB = 20 MB，1 秒跑完，照样 100% 触发 LeakSanitizer。

新建 ``（完整内容如下）：

```cpp
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

int main() {
    std::vector<char*> leaked;
    for (int i = 0; i < 20; ++i) {               // 改小 ①：只循环 20 次
        char* p = new char[1 << 20];             // 改小 ②：每次只分配 1 MB
        std::memset(p, 1, 1 << 20);              //         照样真写一遍让物理内存被占用
        leaked.push_back(p);                     // 地址存进 vector，防止被优化掉
    }
    puts("leaked 20 MB (for ASan), sleep 1s ...");
    std::this_thread::sleep_for(std::chrono::seconds(1));   // 改小 ③：只睡 1 秒，进程退出时触发 ASan 检查
    return 0;                                    // 还是没 delete —— ASan 在退出时统一清算
}
```

编译运行 ASan 版（顺带把普通版也编一下对比"静默通过"）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined -pthread leak_small.cpp -o leak_small_asan
./leak_small_asan
echo "退出码 = $?"     # 非 0（通常是 1）：ASan 发现问题并主动中止了程序
```

预期现象（与 2026-12-24 WSL 实测同类，行号对应你文件里的 `new` 那行）：

```
leaked 20 MB (for ASan), sleep 1s ...

=================================================================
==xxxxxx==ERROR: LeakSanitizer: detected memory leaks

Direct leak of 1048576 byte(s) in 1 object(s) allocated from:
    #0 ... in operator new[](...)
    #1 ... in main leak_small.cpp:15 ...
...
SUMMARY: AddressSanitizer: 20971520 byte(s) leaked in 20 allocation(s).
```

重点看两处：`Direct leak of ...` 指向 **`leak_small.cpp` 里 `new` 的那一行**；SUMMARY 里的总字节数是 20 MB（20971520 = 20×1024×1024）。

#### 3. 把上面的代码改成 `std::unique_ptr<char[]>`，确认 ASan 不再报泄漏

新建 `leak_fixed.cpp`（完整内容如下）：

```cpp
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>      // std::unique_ptr / std::make_unique 在这个头文件里
#include <thread>
#include <vector>

int main() {
    // vector 的元素类型是 std::unique_ptr<char[]>：
    // unique_ptr<char[]> 表示"独占一块 char 数组所有权的智能指针"，析构时自动调 delete[]
    std::vector<std::unique_ptr<char[]>> held;

    for (int i = 0; i < 20; ++i) {                    // 20 × 50 MB = 1 GB（普通版和 ASan 版都只用 1 GB，跑得很快）
        auto p = std::make_unique<char[]>(50 << 20);   // 在堆里 new 一块 char[50MB]，立刻交给 unique_ptr 接管（p 是 owner）
        std::memset(p.get(), 1, 50 << 20);             // p.get()：只借出裸指针地址用于写内存，不改变所有权
        held.push_back(std::move(p));                  // 放进 vector：unique_ptr 禁止拷贝（两份拷贝会重复释放），必须 std::move 转移所有权
        // 这一行执行完后，局部变量 p 变成空壳（nullptr），内存归 vector 里的那个元素所有
    }

    puts("held 1 GB in unique_ptr, sleep 1s ...");
    std::this_thread::sleep_for(std::chrono::seconds(1));
    return 0;   // 函数结束 → held 这个 vector 析构 → 逐个析构里面的 unique_ptr → 各自自动 delete[] → 零泄漏！
}
```

编译运行（普通版和 ASan 版都跑一遍）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
g++ -std=c++20 -Wall -Wextra -O2 -pthread leak_fixed.cpp -o leak_fixed
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined -pthread leak_fixed.cpp -o leak_fixed_asan
./leak_fixed
./leak_fixed_asan
echo "ASan 版退出码 = $?"
```

预期输出：两行各打印 `held 1 GB in unique_ptr, sleep 1s ...`，**ASan 版没有任何 LeakSanitizer 报告**，退出码 `0`。这就是"RAII 自动释放"和裸指针的区别。

#### 4. 越界演示

新建 `oob_demo.cpp`（完整内容如下）：

```cpp
#include <cstdio>

int main() {
    int* a = new int[10];     // 分配 10 个 int 的数组，合法下标只有 0 ~ 9（内存大小 = 10 × 4 = 40 字节）
    for (int i = 0; i < 10; ++i) {
        a[i] = i * 10;        // 正常给 a[0]..a[9] 赋值
    }
    a[10] = 999;              // 越界写！a[10] 已经是这块 40 字节内存的边界之外了

    printf("a[0]=%d a[9]=%d (如果你看到这行，不代表上面越界没发生)\n", a[0], a[9]);
    delete[] a;               // 数组版 new 配数组版 delete[]
    return 0;
}
```

编译运行两份：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
g++ -std=c++20 -Wall -Wextra -O2 oob_demo.cpp -o oob_normal
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined oob_demo.cpp -o oob_asan

./oob_normal     # 实测：正常跑完并打印 a[0]=0 a[9]=90，什么都不报（越界写到了堆里别的未用区域）
./oob_asan       # ASan 当场报 heap-buffer-overflow
```

ASan 版关键输出长这样（行号 9 对应 `a[10] = 999;` 那一行，行号以你的文件为准）：

```
==xxxxxx==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x... at pc 0x...
WRITE of size 4 at 0x... thread T0
    #0 ... in main oob_demo.cpp:9 ...
0x... is located 0 bytes after 40-byte region [0x...,0x...)
allocated by thread T0 here:
    ...
    #1 ... in main oob_demo.cpp:4 ...    ← 顺便告诉你这块 40 字节内存是在哪一行 new 出来的
```

读这段报告学会看三件事：**读还是写**（WRITE of size 4）、**越界发生在第几行**（oob_demo.cpp:9）、**这块内存原本在哪分配、多大**（40-byte region）。

#### 5. RAII 演示：提前 `return` 和抛异常，析构都会执行

新建 `raii_demo.cpp`（完整内容如下）：

```cpp
// ==================== 第一部分：引入工具箱（头文件） ====================
#include <cstddef>        // 引入 std::size_t（一种专门用来表示“大小/长度”的非负整数类型）
#include <cstdio>         // 引入 printf 和 puts（C语言风格的屏幕打印工具）
#include <stdexcept>      // 引入 std::runtime_error（标准库里现成的“报错信息”工具）

// ==================== 第二部分：定义一个“内存管家”类 ====================
// class（类）就像一张图纸，这里定义了一个叫 Buffer（缓冲区）的管家类型
class Buffer {
public: // public 代表“公开的”，外面的代码可以调用下面这些功能

    // 【构造函数】：当一个 Buffer 对象“出生”时，会自动调用这个函数。
    // explicit：防止别人不小心把数字直接当成 Buffer 用（固定写法，先混个眼熟）。
    // std::size_t n：需要申请多少字节的内存。
    // 冒号后面的 size_(n), data_(new char[n]) 是“初始化列表”，意思是：
    //   1. 把 n 存进成员变量 size_ 里。
    //   2. new char[n]：向操作系统申请一块能装 n 个字符(字节)的连续内存，并把这块内存的“首地址”存进指针 data_ 里。
    explicit Buffer(std::size_t n) : size_(n), data_(new char[n]) {
        // %zu 是专门用来打印 size_t 类型数字的占位符，\n 代表换行
        printf("Buffer ctor: alloc %zu bytes\n", size_); 
    }

    // 【析构函数】：名字前面有个波浪号 ~。当一个 Buffer 对象“死亡”（离开它所在的大括号 {}）时，系统自动调用它。
    ~Buffer() {
        // %p 用来打印内存地址；(void*)data_ 是把指针转成通用的地址格式方便打印
        printf("Buffer dtor: free buffer (%p)\n", (void*)data_);
        
        // delete[]：把当初用 new char[n] 借来的整块数组内存，还给操作系统！
        // 关键点：不管函数怎么退出，~Buffer() 都会被自动触发，内存绝对不会漏还。
        delete[] data_;     
    }

    // 下面两行末尾的 = delete，意思是“禁止复制”这个对象。
    // 原因：如果把 Buffer 复制一份，两个对象里的 data_ 会指向同一块内存。
    // 到时候两个对象“死亡”时，会去释放同一块内存两次，程序会直接崩溃！
    Buffer(const Buffer&) = delete;               // 禁止在创建时复制（拷贝构造函数）
    Buffer& operator=(const Buffer&) = delete;    // 禁止用等号赋值复制（拷贝赋值运算符）

private: // private 代表“私有的”，只允许 Buffer 自己内部使用，外面不能乱改
    std::size_t size_; // 末尾加下划线 _ 是一种习惯写法，表示“这是类的内部变量”。用来记录内存大小
    char* data_;       // 星号 * 表示这是一个“指针”，它不存数据本身，只存那块内存的“门牌号（地址）”
};

// ==================== 第三部分：测试场景 1（半路提前 return） ====================
// void 表示这个函数不需要返回任何结果；int flag 是传入一个整数参数
void early_return_case(int flag) {
    // 创建一个叫 local 的 Buffer 对象，申请 1024 字节内存。
    // 这句话一执行，就会立刻触发上面的【构造函数】。
    // local 是建在“栈”上的局部变量，它的寿命就在这个函数的 { } 大括号里面。
    Buffer local(1024);                 

    if (flag == 1) {                    // 如果传入的参数等于 1
        puts("flag==1: early return!"); // puts 用来打印一行字（会自动换行）
        return;                         // 提前结束函数！
        // 【魔法发生在这里】：虽然直接 return 了，但因为要离开这个 { } 作用域了，
        // local 对象“死亡”，C++ 会强行自动调用它的 ~Buffer() 析构函数把内存还掉！
    }

    // 如果 flag 不是 1，才会走到这一行
    puts("normal end of early_return_case");   
    // 函数正常走到末尾的大括号 } 时，local 也会“死亡”并自动释放内存
}

// ==================== 第四部分：测试场景 2（半路发生报错/异常） ====================
void throw_case() {
    // 创建一个叫 local 的 Buffer 对象，申请 2048 字节内存（触发构造函数）
    Buffer local(2048);                 
    
    puts("about to throw ...");         // 打印：马上要报错了...
    
    // throw（抛出异常）：相当于拉响警报！
    // 程序会立刻中断当前函数，不再往下执行，一路往外逃，直到遇到 catch（处理警报的地方）。
    // 【魔法再次发生】：在逃跑的过程中（专业术语叫“栈展开”），
    // C++ 会自动把当前函数里活着的对象（也就是 local）全部销毁，触发 ~Buffer() 还内存！
    throw std::runtime_error("boom");   
}

// ==================== 第五部分：程序真正开始运行的地方 ====================
int main() {
    puts("=== case A: early return ===");
    early_return_case(1); // 调用场景 1，传入 1，故意触发提前 return

    puts("=== case B: exception ===");
    
    // try ... catch 是一对组合：
    // try 里面的代码如果拉响了警报（throw），程序不会直接崩溃，而是立刻跳进 catch 里处理
    try {
        throw_case();     // 调用场景 2，里面会抛出异常
    } 
    // catch 抓住了上面抛出的异常，起名叫 e（const 和 & 表示只读地借用这个异常对象，不复制）
    catch (const std::runtime_error& e) {
        // e.what() 会取出当初写好的报错文字 "boom"，%s 用来打印字符串
        printf("caught in main: %s\n", e.what());
    }

    puts("=== both cases done ===");
    return 0; // 返回 0，告诉操作系统“程序完美结束”
}
```

编译运行两份（这个程序逻辑完全正确，两个版本都应该干净通过，输出顺序一致）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d2_memory
g++ -std=c++20 -Wall -Wextra -O2 raii_demo.cpp -o raii_normal
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined raii_demo.cpp -o raii_asan
./raii_normal
./raii_asan
```

预期输出（实测输出结构如下，`%p` 地址每次不同；两份输出除了地址以外完全一致）：

```
=== case A: early return ===
Buffer ctor: alloc 1024 bytes
flag==1: early return!
Buffer dtor: free buffer (0x...)
=== case B: exception ===
Buffer ctor: alloc 2048 bytes
about to throw ...
Buffer dtor: free buffer (0x...)
caught in main: boom
=== both cases done ===
```

看输出顺序：**每次 `dtor` 都出现在它该在的位置** —— `early return` 之后立刻析构、`throw` 之后进 `catch` 之前先析构。这就是 RAII 的全部意义：**释放代码写在析构里，调用方怎么折腾都不用担心忘释放**。

### 验收

能解释"RAII 解决了什么问题、代价是什么"；能说出 `unique_ptr` 相比裸指针多了什么、少了什么（多了自动释放、不能拷贝只可 move；不能隐式转换）；能说出 ASan 帮你抓住了哪几类 UB。

### 配套阅读

- learncpp 第 6-7 章（指针 / 引用）、第 21 章（RAII 与智能指针）
- cppreference 的 `std::unique_ptr` 页 —— 当字典
- GCC AddressSanitizer 文档（选项列表）—— 扫一眼知道有哪些开关

---

## D3 · 容器、所有权与 move（2h）

### 要搞懂

- `std::vector`：**连续内存保证** —— `data()` 返回的指针可以直接喂给 `cudaMemcpy`，这是它在 CUDA 代码里出现频率最高的原因
- `size` vs `capacity`：`reserve` 只是预留容量不构造元素；不 `reserve` 就 `push_back` 会触发多次重新分配 + 搬移
- `push_back` vs `emplace_back`：差别是"先构造临时对象再拷贝/移动"vs"原地构造"
- 所有权语义（比语法重要）：`unique_ptr` 独占、不可拷贝只可移动；`shared_ptr` 引用计数、**计数是原子操作**（多线程里有性能代价）；`weak_ptr` 用来打破循环引用
- lambda 捕获：`[=]` 值捕获、`[&]` 引用捕获、`[x = std::move(x)]` 移动捕获 —— 值捕获一个大 Buffer 会偷偷拷一份；**注意捕获发生在 lambda 定义的那一刻，不是调用 lambda 的那一刻**
- **move 语义**：`std::move` 本身只是个类型转换（把左值强转成"可以偷资源的右值"），本身什么都不搬；真正省事的是移动构造/移动赋值"偷指针而不是拷数据"
- **Rule of Five**：自己管资源的类要写全 析构 / 拷贝构造 / 拷贝赋值 / 移动构造 / 移动赋值。少写一个，编译器生成或合成的版本就可能造成"浅拷贝 + 双重释放"

### 跑这个

新建 `d3_buffer/`，里面有 **4 个文件**：完整版 `buffer.h`、`buffer.cpp`、`main.cpp`，以及一个故意写残的 `bad_buffer.cpp`（独立成文件，避免污染主工程）。

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp/d3_buffer && cd ~/ai-infra/plan-c/w2-cpp/d3_buffer
```

#### 文件 1：完整版 `buffer.h`（类声明 + Rule of Five 五个声明 + 两个计数器）

```cpp
#pragma once          // 防重复包含（这个头里有类定义，没它会触发 D1 改错③的 redefinition）

#include <cstddef>    // size_t
#include <iostream>   // std::cout：打印日志观察每个特殊成员函数何时被调用

// 一个自己管理动态数组的 Buffer：用来观察 拷贝 / 移动 / 析构 各在什么时机发生
class Buffer {
public:
    explicit Buffer(size_t size);                 // 普通构造函数：分配 size 个 int
    ~Buffer();                                    // ① 析构：释放内存
    Buffer(const Buffer& other);                  // ② 拷贝构造：创建新对象，深拷贝一份数据
    Buffer& operator=(const Buffer& other);       // ③ 拷贝赋值：给已经存在的对象赋新值（如 b = a; 在 b 已定义之后）
    Buffer(Buffer&& other) noexcept;              // ④ 移动构造：把对方的指针"偷"过来（&& 是右值引用）
    Buffer& operator=(Buffer&& other) noexcept;   // ⑤ 移动赋值：对已存在的对象做移动赋值

    // noexcept 的作用：向编译器保证移动过程不抛异常 → std::vector 扩容时才敢用移动构造而不是拷贝构造！
    // （vector 扩容若用拷贝，万一中途抛异常旧数据还在；用 noexcept 移动才安全高效）

    size_t size() const { return size_; }         // 内联小函数：直接定义在类体里，返回当前大小

    static int copy_count;    // 统计拷贝发生了几次（声明；唯一一份定义写在 buffer.cpp 里 —— 呼应 D1 的 ODR）
    static int move_count;    // 统计移动发生了几次

private:
    size_t size_ = 0;         // 成员默认初始值 0（类内初始化）
    int* data_ = nullptr;     // 初始化为 nullptr：被移动走的对象处于"空壳但可析构"的安全状态
};
```

#### 文件 2：完整版 `buffer.cpp`（五个特殊成员函数的定义）

```cpp
#include "buffer.h"    // 先引自己的头文件

#include <cstring>     // std::memcpy：按字节复制内存

int Buffer::copy_count = 0;    // 静态成员变量必须在某一个 .cpp 文件里定义一次并初始化
int Buffer::move_count = 0;

Buffer::Buffer(size_t size) : size_(size), data_(new int[size]()) {
    // 初始化列表：size_ 设为 size，data_ 指向新分配的 size 个 int（int[size]() 里的 () 会把数组清零）
    std::cout << "ctor(size=" << size << ")\n";
}

Buffer::~Buffer() {
    std::cout << "dtor(size=" << size_ << ", data=" << (data_ ? "non-null" : "null") << ")\n";
    delete[] data_;   // delete[] 对 nullptr 是安全的（什么都不做）—— 所以被移动走变成空壳的对象也能正常析构
}

// ② 拷贝构造：创建一个新对象（this 是新对象的地址），自己 new 一块新内存，把对方内容复制过来
Buffer::Buffer(const Buffer& other) : size_(other.size_), data_(new int[other.size_]) {
    ++copy_count;
    std::memcpy(data_, other.data_, size_ * sizeof(int));   // 复制 size_ 个 int 的字节数（别漏乘 sizeof(int)）
    std::cout << "copy ctor(size=" << size_ << ")\n";
}

// ③ 拷贝赋值：给【已经存在】的对象赋值（此时 this->data_ 已经指向一块旧内存）
Buffer& Buffer::operator=(const Buffer& other) {
    ++copy_count;
    if (this != &other) {                    // 防止 a = a 自赋值：否则先释放再复制，数据就没了
        if (size_ != other.size_) {
            delete[] data_;                  // 大小不一样：先释放自己的旧内存
            data_ = new int[other.size_];    // 重新分配一样大的
            size_ = other.size_;
        }
        std::memcpy(data_, other.data_, size_ * sizeof(int));   // 拷内容
    }
    std::cout << "copy assign\n";
    return *this;                            // 返回自身引用，支持 a = b = c 这种链式赋值
}

// ④ 移动构造：不分配新内存，直接把对方的指针拿过来，再把对方置空（这就是"偷"的全部过程）
Buffer::Buffer(Buffer&& other) noexcept : size_(other.size_), data_(other.data_) {
    ++move_count;
    other.size_ = 0;
    other.data_ = nullptr;                   // 关键：对方置 nullptr！否则对方析构时会把这块内存再 delete 一次（双重释放）
    std::cout << "move ctor(size=" << size_ << ")\n";
}

// ⑤ 移动赋值：先把自己原有的内存释放掉（不然自己原来的内存就泄漏了），再去偷对方的指针
Buffer& Buffer::operator=(Buffer&& other) noexcept {
    ++move_count;
    if (this != &other) {
        delete[] data_;                      // 释放旧资源（RAII 类的赋值/移动赋值都要处理旧资源）
        size_ = other.size_;
        data_ = other.data_;
        other.size_ = 0;
        other.data_ = nullptr;
    }
    std::cout << "move assign\n";
    return *this;
}
```

#### 文件 3：`main.cpp`（五个实验全在里面）

```cpp
#include "buffer.h"

#include <cstdio>      // puts
#include <iostream>    // std::cout
#include <utility>     // std::move
#include <vector>      // std::vector

int main() {
    // ---- 实验 1：拷贝构造（Buffer b = a; b 是新对象） ----
    puts("=== exp 1: copy ===");
    {
        Buffer a(1024);                // 调普通 ctor
        Buffer b = a;                  // 这是"拷贝构造"（等价于 Buffer b(a);），不是 operator=！b 是新创建的
        std::cout << "a.size=" << a.size() << " b.size=" << b.size() << "\n";
    }                                  // 离开花括号作用域：b 先析构、a 后析构（后构造的先析构）

    // ---- 实验 2：移动构造后原对象变空壳 ----
    puts("=== exp 2: move ===");
    {
        Buffer a(1024);
        Buffer c = std::move(a);       // std::move(a) 把 a 转成右值 → 选中移动构造（④）而不是拷贝构造
        std::cout << "after move: a.size=" << a.size() << " c.size=" << c.size() << "\n";   // a.size=0, c.size=1024
    }

    // ---- 实验 3a：往 vector 里 push 5 个，不 reserve → 统计拷贝/移动次数 ----
    puts("=== exp 3: vector WITHOUT reserve ===");
    Buffer::copy_count = 0;            // 开始前把静态计数器清零
    Buffer::move_count = 0;
    {
        std::vector<Buffer> v;         // 初始容量 capacity = 0，一块元素内存都没分配
        for (int i = 0; i < 5; ++i) {
            v.push_back(Buffer(16));   // Buffer(16) 是临时对象（右值）→ push_back 触发移动构造把它搬进 vector
        }                              // 中途 vector 容量不够会扩容：分配更大新内存，把旧元素逐个搬到新内存，再析构旧的
    }
    std::cout << "no-reserve: copies=" << Buffer::copy_count << " moves=" << Buffer::move_count << "\n\n";

    // ---- 实验 3b：同样 push 5 个，但先 reserve(5) + 用 emplace_back 原地构造 ----
    puts("=== exp 3b: vector WITH reserve(5) ===");
    Buffer::copy_count = 0;
    Buffer::move_count = 0;
    {
        std::vector<Buffer> v;
        v.reserve(5);                  // 一次性预留能装 5 个元素的容量（不构造任何元素）→ 后面不再扩容
        for (int i = 0; i < 5; ++i) {
            v.emplace_back(16);        // 直接把参数 16 传给 vector 内部位置的构造函数：原地造 5 个对象，连临时对象都省了
        }
    }
    std::cout << "reserve: copies=" << Buffer::copy_count << " moves=" << Buffer::move_count << "\n\n";

    // ---- 实验 4：lambda 三种捕获方式 ----
    puts("=== exp 4: lambda captures ===");
    {
        Buffer x(64);

        auto f1 = [=]() {              // [=] 按值捕获：创建 f1 这一刻，把用到的 x 拷贝一份进 f1（触发一次拷贝构造）
            std::cout << "by value: captured.size=" << x.size() << "\n";   // 这里的 x 是 f1 内部那份拷贝
        };
        auto f2 = [&]() {              // [&] 按引用捕获：不拷贝，f2 里引用的就是外面的 x
            std::cout << "by ref: x.size=" << x.size() << "\n";
        };

        f1();                          // 先调 f1、f2（此时原 x 还没被偷走）
        f2();
        std::cout << "original x.size before move capture: " << x.size() << "\n";   // 64

        auto f3 = [x = std::move(x)]() mutable {
            // [x = std::move(x)] 移动捕获（C++14 起支持的"初始化捕获"语法）：
            // 在【创建 f3 的这一行】就把原 x 的资源移动进 f3 内部那份也叫 x 的成员里
            std::cout << "move capture: captured.size=" << x.size() << "\n";
        };
        // 上面 f3 定义完的瞬间，外面的 x 就已经变成空壳了（还没调用 f3() 就已经被搬走了！）
        f3();
        std::cout << "original x.size after move capture: " << x.size() << "\n";    // 0
    }                                  // 离开作用域，f3 里的那份 Buffer 和外层 x（空壳）各自析构
    return 0;
}
```

编译运行命令（把 `buffer.cpp` 和 `main.cpp` 一起编译；再编一份 ASan 版确认完全干净）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d3_buffer
g++ -std=c++20 -Wall -Wextra -O2 buffer.cpp main.cpp -o buffer_demo
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined buffer.cpp main.cpp -o buffer_demo_asan
./buffer_demo
./buffer_demo_asan
```

各实验应该看到什么（行尾 `←` 是讲解，不是输出内容）：

- **实验 1**：`ctor(size=1024)` → `copy ctor(size=1024)` → `dtor` 两次。说明 `Buffer b = a` 走的是拷贝构造。
- **实验 2**：`ctor(size=1024)` → `move ctor(size=1024)` → `after move: a.size=0 c.size=1024` → `dtor(size=1024, data=non-null)` 一次、`dtor(size=0, data=null)` 一次。注意顺序：c 后构造先析构（所以非空的先析构），a 后析构但 data 已是 null。
- **实验 3a（不 reserve）**：会看到 5 次 `ctor(size=16)`（循环造的临时对象）+ 一堆 `move ctor` 和 `dtor(size=0...)`。
  统计行（我用 MSVC 实测是 `copies=0 moves=15`，因为 MSVC 容量按约 1.5 倍涨：**GCC 下按 2 倍扩容推算通常是 `copies=0 moves=12`**，以你跑出来的数为准）：
  推算过程（按 GCC 2 倍扩容）：容量变化 `0 → 1 → 2 → 4 → 8` 共扩容 3 次，分别搬动旧元素 **1 + 2 + 4 = 7** 个（都是移动构造）；另外循环里 5 次 `Buffer(16)` 临时对象 `push_back` 各移动 1 次 = **5** 次移动；`7 + 5 = 12` 次移动，**0 次拷贝**。
  （正因为移动构造标了 `noexcept` 且只偷指针，扩容才全部走 move 而不是 copy；如果删掉移动构造，这 7 次扩容搬移就会全变成昂贵的深拷贝 copy。）
- **实验 3b（reserve(5) + emplace_back）**：5 行 `ctor(size=16)`，然后直接 `dtor(size=16...)` 五次，**没有任何 move ctor 或 copy ctor**，统计行是 `reserve: copies=0 moves=0`。
  → 这就是"vector 扩容时 move 比 copy 划算 + `reserve`/`emplace_back` 能减少临时对象"最直观的证据。
- **实验 4（lambda）**：关键输出顺序如下（我实测确认过这个顺序）：

  ```
  ctor(size=64)
  copy ctor(size=64)                          ← 创建 f1 时 [=] 值捕获拷了一份 x
  by value: captured.size=64
  by ref: x.size=64
  original x.size before move capture: 64
  move ctor(size=64)                          ← 创建 f3 这一刻（还没调用 f3）就移动偷走了 x
  move capture: captured.size=64
  original x.size after move capture: 0
  dtor(size=64, data=non-null)
  dtor(size=64, data=non-null)
  dtor(size=0, data=null)
  ```

#### 实验 5：双重释放 —— 故意只写析构 + 拷贝构造，再补全 Rule of Five 修好

先看**写残的版本**（新建 `bad_buffer.cpp`，完整内容如下）：

```cpp
// 故意写错的 Buffer：只写析构和拷贝构造，不写拷贝赋值、不写移动构造/移动赋值
#include <cstddef>    // std::size_t
#include <cstdio>     // puts / fflush

class BadBuffer {
public:
    explicit BadBuffer(std::size_t size) : data_(new int[size]) {
        puts("ctor"); fflush(stdout);                 // fflush(stdout)：立刻把打印刷出来（崩溃时缓冲里的日志不会丢）
    }

    ~BadBuffer() {
        puts("dtor: about to delete[] data_"); fflush(stdout);
        delete[] data_;          // 两个对象里的 data_ 指向同一块内存 → 第一次 delete 后第二次就是 double-free
    }

    BadBuffer(const BadBuffer& other) : data_(other.data_) {   // 浅拷贝：只复制了指针地址，没复制内存！
        puts("shallow copy ctor"); fflush(stdout);
    }
    // 故意没写 operator=，也没写移动构造：
    // C++ 规则：你自己声明了拷贝构造或析构，编译器【不再自动生成】移动构造；但默认拷贝赋值仍可能存在浅拷贝隐患
    // 这里演示的就是最朴素的"拷贝构造浅拷贝指针 → 两个对象析构同一指针"

private:
    int* data_;
};

int main() {
    puts("--- enter inner scope ---"); fflush(stdout);
    {
        BadBuffer a(16);         // a 拥有一块 16 个 int 的堆内存
        BadBuffer b = a;         // b 调浅拷贝构造 → b.data_ == a.data_（同一个地址！）
    }                            // 离开作用域：b 析构释放这块内存，接着 a 析构又释放一次 → double-free！
    puts("--- leave inner scope (看到这行只代表本次没崩，bug 依然发生了) ---"); fflush(stdout);
    return 0;
}
```

编译运行（普通版看"崩不崩随缘"，ASan 版看精准定位；再对照补全后的完整版）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d3_buffer
g++ -std=c++20 -Wall -Wextra -O2 bad_buffer.cpp -o bad_buffer
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined bad_buffer.cpp -o bad_buffer_asan

./bad_buffer
echo "普通版退出码 = $?"
./bad_buffer_asan
echo "ASan 版退出码 = $?"
```

预期现象：

- **普通版**：先打印 `ctor`、`shallow copy ctor`，然后连着两行 `dtor: about to delete[] data_`，随后进程崩溃退出（非 0 退出码；Linux 下常见提示是 `free(): double free detected in tcache 2` 或 `munmap_chunk(): invalid pointer`，也可能不立刻报错静默跑完 —— 我在 Windows 侧实测是在第二行 `dtor` 后以堆损坏错误码直接终止）。**这就是为什么"不崩"不能证明没 bug。**
- **ASan 版**：报 `ERROR: AddressSanitizer: attempting double-free on 0x...`，并给出**两段堆栈**：
  - 第一段：这次非法释放发生在哪一行（`BadBuffer::~BadBuffer` / `bad_buffer.cpp` 里 `delete[] data_` 那行）；
  - 报告后面的 `previously allocated by`：这块内存当初在哪分配（`operator new[]` 那一行）。
  - ASan 指出的"两个释放点"分别是**两次析构各自的调用位置**（main 作用域结束时析构 `b` 的位置、析构 `a` 的位置）。
- **修好**：用本节目录下已经写好的完整版 `buffer.h` + `buffer.cpp`（五个全写全了）跑实验 1-3，ASan 全程零报告 —— 对比体验"写全 Rule of Five 就修好了"。

### 验收

能解释"为什么 vector 扩容时 move 比 copy 划算"；能说出 `shared_ptr` 的引用计数为什么在多线程下是性能问题（每次拷贝/析构 shared_ptr 都要改计数，多线程同时改同一个计数必须加原子锁/原子指令，争抢缓存行）；能背出 Rule of Five 是哪五个；能说出 ASan 报的 double-free 里两个地址分别对应哪两次析构。

### 配套阅读

- learncpp 第 22 章（move 语义）、第 21 章后半（shared_ptr）
- cppreference `std::vector` / `std::shared_ptr` —— 当字典

---

## D4 · LRU Cache（2.5h，本周主项目）

**为什么做这个**：vLLM 的 prefix cache、KV block 管理、调度器里都是这个结构；面试也爱问"手写一个 LRU"。它是本周唯一值得写成"作品"的东西。

### 要搞懂

- 需求拆解：`get` 命中要**刷新为最近使用**；`put` 超容量要**淘汰最久未用**；两个操作都要 O(1)
- 为什么是 **hash map + 双向链表**：map 负责 O(1) 定位节点，链表负责 O(1) 维护顺序 + O(1) 删尾
- **为什么不能单链表**：删除节点需要知道前驱，单链表得先遍历
- map 里存什么：`std::list::iterator`（节点迭代器，相当于节点的位置句柄）。`std::list` 的迭代器在 splice/insert/erase 其他元素时保持稳定，这正是它比 `std::vector` 适合做链表的原因（vector 一插入或扩容，后面的下标/迭代器位置全变了）
- 复杂度：`get` O(1)、`put` O(1)、空间 O(capacity)

### 写这个

`d4_lru/` 三个文件。下面给了**完整可运行的参考实现和测试**，但建议的学习顺序是：

1. **先花 45-60 分钟只看接口骨架自己写**（接口就在下面第一段代码块里，已经列好了）；
2. 卡住超过 15 分钟，或者写完了，再往下对照参考实现 `lru_cache.cpp`；
3. 最后跑测试和对拍，把 5 个测试怎么设计的看懂（面试比实现更看你能不能想到这些边界）。

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp/d4_lru && cd ~/ai-infra/plan-c/w2-cpp/d4_lru
```

#### 接口骨架（先别上模板，用 `int → std::string` 写，逻辑跑通后再考虑模板）

```cpp
class LRUCache {
public:
    explicit LRUCache(size_t capacity);
    bool get(int key, std::string& out);            // 命中返回 true 并把值写进 out、刷新顺序；未命中返回 false
    void put(int key, const std::string& value);    // 已存在则更新+刷新；超容量淘汰表尾
    size_t size() const;
private:
    // 核心两个成员：
    // 1) 双向链表 std::list<std::pair<int, std::string>>，约定：表头(front) = 最近使用，表尾(back) = 最久未用
    // 2) 哈希表 std::unordered_map<int, 上面那个 list 的迭代器>：key -> 链表节点位置
};
```

下面参考实现里额外多了一个 `keys_in_order()` 辅助方法：按链表顺序返回所有 key，专门给对拍用（不只比"get 到的值对不对"，还比"内部维护的顺序对不对"——顺序错了当时可能没暴露，下次淘汰就暴露，但逐步检查顺序能更早抓到）。

#### 完整参考实现 1：`lru_cache.h`

```cpp
#pragma once   // 防重复包含：这个头里有类定义，包含两次没 guard 会报 redefinition（D1 改错③）

#include <cstddef>        // std::size_t
#include <list>           // std::list：双向链表，splice 挪动节点时不使迭代器失效
#include <string>         // std::string
#include <unordered_map>  // std::unordered_map：哈希表，平均 O(1) 查找
#include <vector>         // std::vector：keys_in_order() 的返回值

class LRUCache {
public:
    // explicit 防止隐式转换（不让 LRUCache c = 16; 这种写法悄悄通过编译）
    explicit LRUCache(size_t capacity);

    // 命中：把值写进 out（通过引用参数传出，省掉拷贝返回值的开销），返回 true，并把该节点移到表头
    bool get(int key, std::string& out);

    // 写入：key 已存在就改值并移到最前；不存在就插入表头；超容量时淘汰表尾
    void put(int key, const std::string& value);

    // 当前存了多少个 key；末尾 const 表示这个成员函数不修改对象内部状态
    size_t size() const;

    // 调试/测试辅助：按"最近使用 → 最久未用"的顺序返回所有 key
    std::vector<int> keys_in_order() const;

private:
    // using 起类型别名：链表节点存 (key, value) 一对
    // 节点里存 key 是必须的：淘汰表尾时，我们要拿 key 去 map 里把对应的索引删掉！
    using Item = std::pair<int, std::string>;

    size_t capacity_;   // 最大容量，构造时给定

    // 双向链表：表头(front) = 最近使用，表尾(back) = 最久未用
    std::list<Item> items_;

    // 哈希表：key -> 该 key 在 items_ 里的迭代器
    // 存迭代器的好处：拿到它就能直接 splice（剪切到表头）或 erase（删除），一步到位 O(1)，不用遍历链表
    std::unordered_map<int, std::list<Item>::iterator> index_;
};
```

#### 完整参考实现 2：`lru_cache.cpp`

```cpp
#include "lru_cache.h"

LRUCache::LRUCache(size_t capacity) : capacity_(capacity) {
    // 初始化列表给 capacity_ 赋值；items_ 和 index_ 默认构造就是空容器
}

bool LRUCache::get(int key, std::string& out) {
    auto it = index_.find(key);          // O(1) 查哈希表；auto 让编译器自动推出 it 的类型（unordered_map 的迭代器）
    if (it == index_.end()) {            // end() 是"尾后"哨兵位置，返回 end() 表示没找到
        return false;                    // 未命中：不改链表顺序、不改 out（调用方看到 false 就不该用 out）
    }
    // 命中：
    // items_.splice(目标位置, 源链表, 要移动的迭代器) —— 把节点从原位置"摘下来"接到目标位置
    // 全程只改几个 next/prev 指针，不拷贝 value、不重新分配内存，时间 O(1)；而且其他迭代器都不失效
    // it->second 是 map 里存的 value（即链表迭代器），所以把它传给 splice
    items_.splice(items_.begin(), items_, it->second);
    out = it->second->second;            // 链表迭代器像指针：it->second 是链表迭代器，再 ->second 是节点里的 value（pair 的第二个元素）
    return true;
}

void LRUCache::put(int key, const std::string& value) {
    auto it = index_.find(key);          // 先看看这个 key 在不在
    if (it != index_.end()) {
        // 情况 A：key 已存在
        it->second->second = value;                          // 更新链表节点里的 value（map 存的是迭代器，节点内存没变，迭代器依然有效）
        items_.splice(items_.begin(), items_, it->second);   // 移到表头（刷新为最近使用）
        return;                                              // 直接返回：size 不变，也不会触发淘汰
    }

    // 情况 B：key 不存在 → 作为新节点插到表头，并登记进 map
    items_.emplace_front(key, value);    // emplace_front 在链表头部原地构造 pair(key, value)
    index_[key] = items_.begin();        // items_.begin() 此刻指向刚插入的新节点；把它存进 map[key]

    // 检查容量：如果超过 capacity_，淘汰表尾（最久未使用的那个）
    if (items_.size() > capacity_) {
        int old_key = items_.back().first;   // 先把表尾节点的 key 存到局部变量（下一步 pop_back 后 back() 就失效了）
        items_.pop_back();                   // 删除链表尾节点（list 的迭代器在删别的节点时不受影响，所以 map 里其他 key 的迭代器都还有效）
        index_.erase(old_key);               // 把表尾对应的 key 也从哈希表里删掉（别忘了这一步，否则 map 里留野迭代器）
    }
}

size_t LRUCache::size() const {
    return items_.size();
}

std::vector<int> LRUCache::keys_in_order() const {
    std::vector<int> keys;
    keys.reserve(items_.size());         // 预留空间，避免 push_back 反复扩容（正好用上 D3 的 reserve）
    for (const auto& item : items_) {    // 范围 for：按链表从头到尾顺序遍历，const auto& 只读引用不拷贝 string
        keys.push_back(item.first);      // 只收集 key（item.first），放进 vector 里
    }
    return keys;
}
```

新手最容易漏的两处（自测一下你第一版有没有漏）：
1. `put` 更新已存在 key 时，忘了 `splice` 刷新顺序 → 淘汰顺序测试挂。
2. `pop_back()` 删链表表尾时，忘了 `index_.erase(old_key)` 删哈希表项 → 之后 `get(被淘汰的key)` 会拿着失效迭代器去 `splice`，直接崩或 UB。

#### 测试代码：`test_lru.cpp`（5 种情况全齐：4 个手写 case + 1 个 naive 对拍）

```cpp
#include "lru_cache.h"

#include <cassert>    // assert：条件不成立就中止程序并打印失败行号（不引 gtest，零额外工具）
#include <cstdio>     // puts
#include <random>     // std::mt19937：伪随机数发生器（固定种子 = 每次跑出完全相同的操作序列，方便复现）
#include <string>     // std::string / std::to_string
#include <utility>    // std::pair
#include <vector>     // naive 版用的 vector

// ---------- case 1：容量 1 的边界 ----------
void case1_capacity_one() {
    LRUCache c(1);
    c.put(1, "a");
    c.put(2, "b");                       // 容量只有 1，put 2 应把 1 淘汰
    std::string out;                     // 用来接收 get 取出的值
    assert(!c.get(1, out));              // 断言：get(1) 应该返回 false
    assert(c.get(2, out) && out == "b"); // 断言：get(2) 返回 true 且值为 "b"
    assert(c.size() == 1);               // 断言：大小为 1
}

// ---------- case 2：重复 put 同一个 key → 更新值、刷新顺序、size 不变 ----------
void case2_put_existing() {
    LRUCache c(2);
    c.put(1, "a"); c.put(2, "b");
    c.put(1, "aa");                      // 重复 put 1：值应变为 "aa"，1 变成最近使用
    assert(c.size() == 2);               // size 不能变成 3，也不能少

    c.put(3, "c");                       // 此时最久未用的是 2 → 应该淘汰 2，而不是刚刷新过的 1
    std::string out;
    assert(!c.get(2, out));
    assert(c.get(1, out) && out == "aa");
    assert(c.get(3, out) && out == "c");
}

// ---------- case 3：淘汰顺序（最容易写错：put 之后接 get 刷新） ----------
void case3_eviction_order() {
    LRUCache c(2);
    std::string out;
    c.put(1, "a"); c.put(2, "b"); c.put(3, "c");   // 依次 put 1、2、3 → 超容量淘汰 1
    assert(!c.get(1, out));              // 确认 1 已被淘汰
    assert(c.get(2, out));               // get(2) 把 2 刷新成最近使用 → 3 变成最久未用
    c.put(4, "d");                       // 再 put 4，应该淘汰 3 而不是 2
    assert(!c.get(3, out));
    assert(c.get(2, out) && out == "b");
    assert(c.get(4, out) && out == "d");
}

// ---------- case 4：get 不存在的 key 返回 false，且不改变顺序 ----------
void case4_get_missing_keeps_order() {
    LRUCache c(2);
    std::string out;
    c.put(1, "a"); c.put(2, "b");        // 链表顺序：2 在前（最近），1 在后（最久）
    assert(!c.get(99, out));             // get(99) 不存在，返回 false
    c.put(3, "c");                       // 如果 get(99) 错误地改变了顺序，这里淘汰的就会不是 1
    assert(!c.get(1, out));              // 正确行为：1 一直没被动过，所以它被 3 挤掉了
    assert(c.get(2, out) && out == "b");
}

// ---------- case 5 的对照组：naive 版本（std::vector + 线性扫描，O(n) 但逻辑直白） ----------
struct NaiveLRU {
    size_t cap;                                // 容量上限
    std::vector<std::pair<int, std::string>> v; // v[0] 放最前面 = 最近使用，往后越来越久未用

    explicit NaiveLRU(size_t capacity) : cap(capacity) {}

    bool get(int key, std::string& out) {
        for (size_t i = 0; i < v.size(); ++i) {     // 从头开始一个个找
            if (v[i].first == key) {
                out = v[i].second;
                auto item = v[i];                   // 先把这一对拷出来（下一步 erase 后元素会前移）
                v.erase(v.begin() + i);             // 从原位置删掉
                v.insert(v.begin(), item);          // 插到 v[0] 表头（模拟"刷新为最近使用"）
                return true;
            }
        }
        return false;
    }

    void put(int key, const std::string& value) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i].first == key) {                // 已存在：改值 + 挪到最前
                v[i].second = value;
                auto item = v[i];
                v.erase(v.begin() + i);
                v.insert(v.begin(), item);
                return;
            }
        }
        v.insert(v.begin(), {key, value});          // 不存在：插到 v[0]
        if (v.size() > cap) v.pop_back();           // 超容量：pop_back 删最后（最久未用）
    }

    std::vector<int> keys() const {                 // 返回当前顺序的所有 key（供逐元素比较）
        std::vector<int> ks;
        for (const auto& p : v) ks.push_back(p.first);
        return ks;
    }
};

// 对拍（fuzz testing）：同一个随机操作流同时喂给 fast（我们的 LRUCache）和 slow（NaiveLRU），每一步比对两者
void fuzz(size_t capacity, int steps, unsigned seed) {
    LRUCache fast(capacity);
    NaiveLRU slow(capacity);

    std::mt19937 rng(seed);                     // 固定随机种子：bug 复现时跑一次同样的 seed 就能重现
    std::uniform_int_distribution<int> key_dist(0, 63);   // key 只从 0..63 里取 —— 范围故意小，让 key 频繁撞车！
                                                         // （如果 key 都在 0~1000000 里随机，大多数 put 都是新 key，测不到更新/顺序分支）
    std::uniform_int_distribution<int> op_dist(0, 99);     // 0..99 均匀分布，取 <40 当 get（40% 读、60% 写）
    std::uniform_int_distribution<int> val_dist(0, 9999);  // 随机 value 数值

    for (int step = 0; step < steps; ++step) {
        int key = key_dist(rng);
        std::string val = "v" + std::to_string(val_dist(rng));   // 先生成一个随机字符串，两边喂同一个值

        if (op_dist(rng) < 40) {                // 40% 概率做 get
            std::string f_out, s_out;
            bool f = fast.get(key, f_out);
            bool s = slow.get(key, s_out);
            assert(f == s);                     // 比对 1：命中与否必须一致
            if (f) assert(f_out == s_out);      // 比对 2：如果命中，取出的值必须一致
        } else {                                // 60% 概率做 put
            fast.put(key, val);
            slow.put(key, val);
        }
        assert(fast.size() == slow.v.size());   // 比对 3：每一步之后 size 必须一致
        assert(fast.keys_in_order() == slow.keys());   // 比对 4：内部链表顺序完全一致（std::vector 重载了 == 逐元素比较）
    }
}

int main() {
    case1_capacity_one();
    case2_put_existing();
    case3_eviction_order();
    case4_get_missing_keeps_order();
    puts("case 1-4 all passed");     // 前面 4 个 case 的任何一条 assert 失败，程序在那就中止了，不会走到这里

    fuzz(1, 100000, 20261225u);      // 容量 1 跑 10 万次随机操作（专测满容量立刻淘汰）
    fuzz(4, 100000, 20261226u);      // 容量 4 跑 10 万次
    fuzz(16, 100000, 20261227u);     // 容量 16 跑 10 万次
    puts("fuzz passed: capacity 1/4/16, 100000 ops each");   // 合计 30 万步对拍全过
    return 0;
}
```

（说明：这里把原计划"跑 10 万次对拍"落实成容量 1 / 4 / 16 各 10 万次、共 30 万步，覆盖小容量高频淘汰边界；每步同时比对返回值、值、size 和内部顺序，逻辑对拍结果我实测全过。）

编译运行（普通版 + ASan 版各跑一遍）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d4_lru

# 普通版：-Wall -Wextra 要求警告清零（不因为警告就放过自己）
g++ -std=c++20 -Wall -Wextra -O2 lru_cache.cpp test_lru.cpp -o test_lru
./test_lru

# ASan 版：额外用 ASan 跑对拍，抓 iterator 失效、越界访问、内存泄漏
g++ -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined lru_cache.cpp test_lru.cpp -o test_lru_asan
./test_lru_asan
```

两次运行的预期输出都是这两行（第一行出现说明前四个 case 全过；若 assert 挂了，会打印类似 `test_lru: test_lru.cpp:xx: ... Assertion '...' failed.` 并中止）：

```
case 1-4 all passed
fuzz passed: capacity 1/4/16, 100000 ops each
```

加练一招（可选）：故意把 `lru_cache.cpp` 里 `items_.splice(...)` 那行注释掉一行（比如 `get` 里的不刷新顺序），重编跑 `./test_lru` —— 看 case 3 的哪一行 assert 直接把你拦下来。看完把注释加回去再确认跑绿。

### 验收

- 能在白板上写完 `get` / `put`，并说清每个操作的时间复杂度
- 能解释"这个结构在 vLLM 里对应什么"（prefix cache 的 block 复用 / KV block 的 LRU 回收）
- 测试全绿，对拍跑过，且 ASan 版干净

---

## D5 · 第一个 CUDA 程序（2h）

**前置**：Day 0 的 `hello` 跑通了（说明 `nvcc` 是 `infra` 里的 13.3，整条链路是通的）。

### 要搞懂

- host（CPU 侧）/ device（GPU 侧）的划分；`__global__`（kernel，host 调用 device 执行）、`__device__`（device 调用）、`__host__`（默认）三个修饰符
- `<<<grid, block>>>` 两个参数：block 是一块里多少线程（常用 128/256/512），grid 是总共多少块（**向上取整** `(n + threads - 1) / threads`）
- 为什么 kernel 里不能用 `std::vector` / `std::string`：device 端没有完整的 C++ 标准库（`printf` 是个例外，CUDA 提供了）
- `cudaMalloc` 拿的是**设备指针**，host 代码不能直接解引用；`cudaMemcpy` 的方向参数（`cudaMemcpyHostToDevice` / `cudaMemcpyDeviceToHost` 等）
- **错误检查**：CUDA API 是"延迟报错"的 —— kernel launch 失败不会当场抛异常，要靠 `cudaGetLastError()` / `cudaDeviceSynchronize()` 才知道。不加检查就会在很远的地方崩
- `cudaMalloc` / `cudaFree` 必须配对（本周手动配，第 2.5 周再包 RAII）
- **计时预告**：kernel launch 是异步的，`time.time()` 量到的是 CPU 发射时间（第 1 周 D5 已经用 8 倍差距证明过）。本周用 `cudaEvent` 写个最小 bench，给第 2.5 周铺路

### 跑这个

新建目录和第一个文件 `d5_vecadd/vecadd.cu`：

```bash
mkdir -p ~/ai-infra/plan-c/w2-cpp/d5_vecadd && cd ~/ai-infra/plan-c/w2-cpp/d5_vecadd
```

`vecadd.cu` 完整代码（逐行加了注释；在 Windows 侧 nvcc 13.2 和 WSL 侧 nvcc 13.3 上都跑通过）：

```cuda
#include <cstdio>          // printf
#include <cstdlib>         // malloc / free / exit
#include <cuda_runtime.h>  // CUDA 运行时 API 和 <<< >>> 语法的支持头文件

// 宏：CUDA 错误检查。写成 do { ... } while(0) 是为了让这个宏在 if/else 里用也安全（C 宏的经典套路）
// (x) 先执行一次 CUDA API 调用并把返回码存进局部变量 e；
// 如果 e 不等于 cudaSuccess，打印出错语句 #x（#x 会把宏参数原样转成字符串）、行号 __LINE__、错误文字，然后退出进程
#define CUDA_CHECK(x) do { cudaError_t e = (x); \
    if (e != cudaSuccess) { printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

// __global__ 修饰符：这是一个 CUDA kernel —— 在 GPU 上执行，但从 CPU（host）代码里调用启动
// 每个线程都会独立执行一遍这个函数，靠 blockIdx.x / blockDim.x / threadIdx.x 区分自己是第几个线程
__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // blockIdx.x  ：当前线程所在 block（块）的编号（0 开始）
    // blockDim.x  ：每个 block 有多少个线程（这里就是 256）
    // threadIdx.x ：当前线程在自己 block 里的编号（0..255）
    // 三者相乘相加 = 全局唯一的线程编号 i：第 0 块负责 0..255，第 1 块负责 256..511，依此类推

    if (i < n) c[i] = a[i] + b[i];   // 越界保护不能省：最后一个块多出来的线程（i >= n）直接跳过，不去碰数组边界外的内存
}

int main() {
    int n = 1 << 20;                          // 元素个数：1 << 20 = 2^20 = 1,048,576（1M 个 float）
    size_t bytes = (size_t)n * sizeof(float); // 总字节数 = n × 4 字节；先把 n 转成 size_t 再乘，防止大数组 int 溢出

    // 1. 分配【主机（CPU）内存】：h_ 前缀 = host
    float *h_a = (float*)malloc(bytes), *h_b = (float*)malloc(bytes), *h_c = (float*)malloc(bytes);
    // malloc 返回 void*，用 (float*) 强转成 float 指针（C++ 里 malloc 必须强转，这是 CUDA 常见写法）

    // 2. 给 host 数组填初值：a 全填 1.0，b 全填 2.0 → 期望 c 每个元素都是 3.0
    for (int i = 0; i < n; ++i) { h_a[i] = 1.0f; h_b[i] = 2.0f; }   // 1.0f 的 f 表示 float 字面量

    // 3. 分配【设备（GPU 显存）内存】：d_ 前缀 = device
    // cudaMalloc 第一个参数是 void**（所以传 &d_a 的地址），它会把分到的显存地址写进 d_a 这个指针变量
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // 4. 把数据从 host 拷到 device（H2D，Host to Device）
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));   // 参数：目的指针, 源指针, 字节数, 方向
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 5. 计算启动配置：每个 block 256 线程；需要多少块？向上取整 = (n + threads - 1) / threads
    int threads = 256, blocks = (n + threads - 1) / threads;           // n = 1M 时 blocks = 4096（恰好整除，但公式对任意 n 都对）

    // 6. 启动 kernel：<<<grid大小, block大小>>> 是 CUDA 专有语法，普通 C++ 编译器 g++ 不认识它，所以必须用 nvcc 编
    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);

    // kernel launch 是异步的：CPU 把它丢进队列就立刻返回了；如果 launch 本身配置非法（如线程数超限）不会当场抛异常
    CUDA_CHECK(cudaGetLastError());      // 立刻查一次"上一次 launch 有没有报错"

    // 7. 把结果从 device 拷回 host（D2H）。注意：cudaMemcpy 本身是同步阻塞的 —— 它会等前面的 kernel 跑完才拷回！
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    // 8. 打印首尾元素验证：应该都是 3.0
    printf("c[0]=%.1f c[n-1]=%.1f blocks=%d threads=%d\n", h_c[0], h_c[n-1], blocks, threads);

    // 9. 释放资源：device 的用 cudaFree，host 的用 free，成对别混
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return 0;
}
```

编译运行（先 `which nvcc` 确认在 `infra` 里）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d5_vecadd
which nvcc                       # 预期 /home/xavier/miniconda3/envs/infra/bin/nvcc
nvcc -arch=sm_120 -o vecadd vecadd.cu
./vecadd
```

实测输出：

```
c[0]=3.0 c[n-1]=3.0 blocks=4096 threads=256
```

#### 1. 确认产物架构（不用改任何源码，纯命令对比）

用"另存一个文件名"的方式对比，不用改来改去、也不怕忘改回来：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d5_vecadd

# 带 -arch=sm_120 编译的版本（上面已经编出了 ./vecadd）
cuobjdump --list-elf vecadd                 # 列出可执行文件里内嵌的 GPU 二进制（cubin）架构
cuobjdump --list-ptx vecadd                 # 列出内嵌的 PTX（中间汇编文本）版本

# 不带 -arch 编译一次，输出成另一个名字 vecadd_default_arch
nvcc -o vecadd_default_arch vecadd.cu
cuobjdump --list-elf vecadd_default_arch    # 预期：sm_75.cubin（而不是 sm_120！）
cuobjdump --list-ptx vecadd_default_arch    # 预期：还能看到一份 sm_75.ptx —— 这就是不加 -arch 也能跑的原因（驱动 JIT 翻译）
```

实测结果：`-arch=sm_120` 编出 `sm_120.cubin`；不带 `-arch` 编出 `sm_75.cubin`（另有 `sm_75.ptx`）。**把两个结果记进笔记**，这决定第 2.5 周的性能数字对不对。

#### 2. 加上 cudaEvent 计时（warmup 10 次 + 跑 50 次取中位数，测 1M / 16M / 256M）—— 同时支持第 3 步扫 block size

为了不让 `vecadd.cu` 被改得面目全非，**新建一个独立文件 `vecadd_bench.cu`**（完整内容如下，已实测编译并跑通三档规模）。它接收一个可选的命令行参数 `threads`（不给就默认 256），程序里依次测 1M / 16M / 256M 三个规模 —— 第 2 步直接跑 `./bench`，第 3 步换参数跑三次就完成扫 block size。

新建 `d5_vecadd/vecadd_bench.cu`：

```cuda
#include <cstdio>
#include <cstdlib>         // atoi：把字符串参数转成 int；exit：出错退出
#include <vector>          // std::vector：存 50 次的耗时
#include <algorithm>       // std::sort：排序用来取中位数
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e = (x); \
    if (e != cudaSuccess) { printf("CUDA err %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];         // 越界保护保留
}

// argc：命令行参数个数（含程序名本身，所以不带参数运行时 argc=1）
// argv：字符串数组，argv[0] 是程序名 "./bench"，argv[1] 是第一个参数
int main(int argc, char** argv) {
    int threads = (argc > 1) ? atoi(argv[1]) : 256;   // 如果用户传了第一个参数（如 ./bench 128），用 atoi 转成整数；否则默认 256

    int sizes[3] = {1 << 20, 16 << 20, 256 << 20};     // 1M / 16M / 256M 个 float（对应显存约 4MB / 64MB / 1GB 每个数组）

    for (int s = 0; s < 3; ++s) {                       // 外层循环：依次测三个规模
        int n = sizes[s];
        size_t bytes = (size_t)n * sizeof(float);       // 每个数组的字节数

        // ---- 分配 host 内存并初始化 ----
        float* h_a = (float*)malloc(bytes);
        float* h_b = (float*)malloc(bytes);
        float* h_c = (float*)malloc(bytes);
        for (int i = 0; i < n; ++i) { h_a[i] = 1.0f; h_b[i] = 2.0f; }   // 只初始化 a、b 就行，c 反正要被 kernel 全部覆写

        // ---- 分配 device 内存并拷贝输入 ----
        float *d_a, *d_b, *d_c;
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_c, bytes));
        CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

        int blocks = (n + threads - 1) / threads;       // 当前规模 + 当前 block size 对应的 grid 大小

        // ---- 创建 CUDA 事件（event）：放在 GPU 执行流上的"计时戳" ----
        // 为什么不能直接用 CPU 时钟：CPU 发射 kernel 只要几微秒就返回了，真正计算在 GPU 上还没做完
        // cudaEventRecord 把"打点"插进 GPU 的任务队列里，stop 事件的打点一定在 kernel 算完之后才触发
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // ---- warmup 10 次：让 GPU 升频/预热缓存与模块加载，这 10 次计时丢掉不要 ----
        for (int i = 0; i < 10; ++i) {
            vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
        }
        CUDA_CHECK(cudaDeviceSynchronize());            // 阻塞等待 GPU 把 warmup 全部跑完再开始正式计时

        // ---- 正式跑 50 次，逐次用 event 计时 ----
        std::vector<float> times;                       // 存 50 次耗时（单位毫秒 ms）
        for (int i = 0; i < 50; ++i) {
            CUDA_CHECK(cudaEventRecord(start));         // 往 GPU 队列里插"开始计时"标记（默认插在默认流 stream 0 上）
            vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);  // 往同一个队列里发射 kernel
            CUDA_CHECK(cudaEventRecord(stop));          // 往同一个队列里插"结束计时"标记（排在 kernel 后面）
            CUDA_CHECK(cudaEventSynchronize(stop));     // 让 CPU 在这里等，直到 GPU 真的执行到了 stop 这个事件
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));   // 计算 start 到 stop 之间 GPU 实际花了多少毫秒
            times.push_back(ms);                        // 存进 vector
        }

        std::sort(times.begin(), times.end());          // 50 个耗时从小到大排序
        float median_ms = times[25];                    // 取第 25 个（0 起算，正好是 50 个数的中位数）——比平均值抗偶发抖动

        // ---- 拷回结果，顺便做一次正确性检查 ----
        CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
        printf("n=%9d threads=%3d blocks=%7d  median=%.4f ms  c[0]=%.1f\n",
               n, threads, blocks, median_ms, h_c[0]);   // c[0] 每次都必须打印出 3.0，否则算得再快也是错的

        // ---- 释放当前规模的资源，再进入下一个规模 ----
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_c));
        free(h_a); free(h_b); free(h_c);
    }
    return 0;
}
```

**第 2 步运行命令**（默认 block size = 256，跑完三个规模）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d5_vecadd
nvcc -arch=sm_120 -O3 -o bench vecadd_bench.cu    # -O3 对 host 侧初始化循环优化更好（kernel 本身已被 nvcc 充分优化）
./bench
```

输出格式（毫秒数随你的机器状态和当前负载变化，下面是我验证代码时顺手跑出的样例数字，**不要当成标准答案**；只要每行末尾 `c[0]=3.0` 就对）：

```
n=  1048576 threads=256 blocks=   4096  median=... ms  c[0]=3.0
n= 16777216 threads=256 blocks=  65536  median=... ms  c[0]=3.0
n=268435456 threads=256 blocks=1048576  median=... ms  c[0]=3.0
```

#### 3. 扫 block size：128 / 256 / 512 各跑一遍（只记录不下结论）

不用改代码，给 `./bench` 传不同参数就行（下面三条命令逐条跑，把三次的 `median` 记到 `notes.md` 的一张小表里，列为 size=1M/16M/256M、行为 block=128/256/512）：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d5_vecadd
./bench 128      # threads=128 跑一遍三个 size
./bench 256      # threads=256 跑一遍
./bench 512      # threads=512 跑一遍

# 或者一行 shell 循环自动跑完并打上分隔标题（效果等同上面三条，省心）：
for t in 128 256 512; do echo "=== block size = $t ==="; ./bench $t; done
```

检查两件事：每次输出对不对（每行 `c[0]` 都是 `3.0`）；时间随 block size 怎么变。**只记录不下结论** —— 第 2.5 周才知道怎么解读。

#### 4. 故意删掉越界保护 `if (i < n)` + 把 `n` 改成不能整除的数

直接改 `vecadd.cu` 做实验（测完恢复）。**只改这两行，其他行都不动**：

- **修改位置 A（`__global__` 函数里的那一行）**

  修改前：
  ```cuda
      if (i < n) c[i] = a[i] + b[i];   // 越界保护保留时的写法
  ```
  修改后：
  ```cuda
      c[i] = a[i] + b[i];              // 把 if (i < n) 删掉！所有线程无保护直接读写 c[i]、a[i]、b[i]
  ```

- **修改位置 B（`main` 函数里给 `n` 赋值那一行）**

  修改前：
  ```cpp
      int n = 1 << 20;                          // 1,048,576，正好能被 256 整除（没有多余线程，删了保护也不越界）
  ```
  修改后：
  ```cpp
      int n = 984321;                           // 改成不能被 256 整除的数：最后多出来的线程 i 会 >= n
  ```

编译成独立的 `vecadd_oob`（避免覆盖你原版编出的 `./vecadd`），分别普通跑和用 `compute-sanitizer` 跑：

```bash
cd ~/ai-infra/plan-c/w2-cpp/d5_vecadd
nvcc -arch=sm_120 -o vecadd_oob vecadd.cu

./vecadd_oob                      # 普通跑：先肉眼看现象
echo "普通跑退出码 = $?"

compute-sanitizer ./vecadd_oob    # 用 CUDA 官方的内存错误检测工具跑（自带慢速模拟插桩，运行会比平时慢很多，正常）
```

预期现象（WSL 实测）：

- **普通跑 `./vecadd_oob`**：**什么都不报，退出码 0**，输出 `c[0]=3.0 c[n-1]=3.0` 看着全对！为什么？因为越界的是"最后一块里多出来的那批线程"（它们去读写 `a[n]`、`b[n]`、`c[n]` 等数组末尾之后的位置），而 `printf` 只打印了 `c[0]` 和 `c[n-1]`（`c[n-1]` 下标还在界内，是最后一个合法线程算的）—— 末尾多出来的线程在数组尾巴外面乱写，你把开头和最后一个合法位置打印出来当然看不出！
- **`compute-sanitizer ./vecadd_oob`**：开头报 `========= Invalid __global__ read of size 4 bytes`（和 `Invalid __global__ write`），最后一行类似 `========= ERROR SUMMARY: 192 errors`（sanitizer 默认只打印前 100 条详情，但计数是真数）。

实验做完，**把 `vecadd.cu` 恢复成原版那两行**（`int n = 1 << 20;` 和 `if (i < n) c[i] = a[i] + b[i];`），再 `nvcc -arch=sm_120 -o vecadd vecadd.cu && ./vecadd` 确认正常。

### 关于库的两个事实（实测，知道就行）

- `nvcc` 默认**静态链接** cudart：`objdump -p vecadd | grep -E "NEEDED|RPATH"` 里找不到 `libcudart`，只有一条 RPATH 指向 `~/miniconda3/envs/infra/lib`。`libcuda.so.1`（驱动）是运行时才加载的，来自 `/usr/lib/wsl/lib/` —— 两个库分工不同，见「先看清」第 4 条
- host 编译器不用你操心：`infra` 的激活脚本自动设了 `NVCC_PREPEND_FLAGS=-ccbin=x86_64-conda-linux-gnu-c++`，让 nvcc 用环境自带的 g++ 15.3。不需要手动 `-ccbin`

### 验收

能解释 host 内存和 device 内存为什么不能互相直接访问、`cudaMemcpy` 在做什么；能说出不加 `-arch=sm_120` 会发生什么、为什么"能跑"不等于"对"。

### 配套阅读

- CUDA C++ Programming Guide 的 "Hello World" 与 Memory Management 两节（很短，半小时）

---

## D6 · 对照 Triton 版 + CUDA 扩展的最小结构（1h）

### 要搞懂

- 读 `E:/LLM/7-Study/Generative-AI-Studies/Inference/operator-development/demo1_vector_add.py`（WSL 里路径是 `/mnt/e/LLM/7-Study/Generative-AI-Studies/Inference/operator-development/demo1_vector_add.py`）
- **逐项对照**手写 CUDA 版和 Triton 版，看 Triton 帮你省掉了什么：显存分配与拷贝、grid/block 计算、越界 mask、编译链、错误检查、launch 语法
- Triton 的抽象层级差别：CUDA 写的是"**一个线程**干什么"，Triton 写的是"**一个 block** 干什么" —— 这是专项 D 的入口，也是"为什么 Triton 几十行能顶 CUDA 几百行"的原因
- CUDA 扩展的最小结构（**只读，不要求跑通**）：`torch.utils.cpp_extension.load` + `PYBIND11_MODULE` 的样板长什么样；为什么 C++ 代码要包一层 Python 绑定才能被 `torch.ops` 调到 —— 第 1 周 D6 学的 dispatcher 在这里见到实物
  - **给第 2.5 周的预告（实测）**：真要跑 `cpp_extension.load` 之前，先在 `infra` 里 `pip install ninja` —— 现在没装，torch 会直接报 `Ninja is required to load C++ extensions`。本周不用装

### 动手

**1. 写 `d6_compare.md`**：放在 `~/ai-infra/plan-c/w2-cpp/d6_compare.md`。下面是表格骨架（直接复制进文件，按你读 demo1 的理解把右边两列填上）：

```markdown
# 手写 CUDA vs Triton：vector add 对照

| 环节 | 手写 CUDA（vecadd.cu） | Triton（demo1_vector_add.py）：省了什么 / 放弃了什么控制权 |
| --- | --- | --- |
| 线程与下标计算 | 手写 `blockIdx.x * blockDim.x + threadIdx.x` | （待填：Triton 的 program_id + arange 偏移怎么对应？） |
| 越界保护 | 手写 `if (i < n)` | （待填：mask 参数怎么传？越界读还会发生吗？） |
| 显存分配与拷贝 | 手动 cudaMalloc / cudaMemcpy / free | （待填：这块谁替你做了？输入 tensor 直接传给了谁？） |
| 编译链 | 手动 nvcc -arch=sm_120 编译成二进制 | （待填：什么时候编译？@triton.jit 装饰器做了什么？） |
| kernel launch | `vecAdd<<<blocks, threads>>>` 算 grid | （待填：grid 怎么写？元参数 BLOCK_SIZE 怎么传？） |
| 错误检查 | 手动 CUDA_CHECK 包每个 API | （待填：还有 CUDA_CHECK 吗？报错了会在哪一层抛 Python 异常？） |
| 你能控制的细节 | 显式控制线程数、块数、指针、同步时机 | （待填：哪些底层控制被抽象掉了？） |
```

**2. 花 20 分钟翻 `torch/utils/cpp_extension.py` 里 `load()` 的签名和 pybind11 的样板**（**只看结构**，别陷进去，跑通是第 2.5 周的选做）。用下面这条命令直接定位 `cpp_extension.py` 在你 WSL 里的准确路径（不用手猜路径）：

```bash
conda activate infra
python3 -c "import torch.utils.cpp_extension as m; print(m.__file__)"   # 打印出 cpp_extension.py 的绝对路径
# 然后复制输出的路径，用 code <路径> 或记事本打开；也可以在终端里直接搜 load 和 PYBIND11_MODULE：
grep -n -E "def load\(|PYBIND11_MODULE|TORCH_LIBRARY" "$(python3 -c 'import torch.utils.cpp_extension as m; print(m.__file__)')"
# 上面 $(...) 会把 cpp_extension.py 的路径替换到引号里；grep 帮你标出这几个关键名字所在的行号
```

**3. 真跑 Triton 版做对照**（`infra` 里 Triton 3.9.0 已装好）：

```bash
conda activate infra        # 再次确认在 infra（如果刚开过新终端，默认激活的是 base，会找不到 triton）
python3 /mnt/e/LLM/7-Study/Generative-AI-Studies/Inference/operator-development/demo1_vector_add.py
```

实测输出（首次约 8 秒，JIT 编译）：

```
UserWarning: TRITON_DEFAULT_FP_FUSION is unset: defaulting to FP fusion ENABLED ...   ← Triton 3.9 的提示，无害
最大绝对误差: 0.0
向量加法验证成功！
```

报 `ModuleNotFoundError: No module named 'triton'`（或 `'torch'`）→ 你用的是 `base` 环境（Python 3.14，没有 torch），执行 `conda activate infra` 后重跑。跑完把它和 D5 的 vector add 放在 `d6_compare.md` 那张表里对比。

### 验收

能回答："让你写一个融合算子，为什么 Triton 快得多？什么情况下 Triton 不够用？"

---

## D7 · 回顾 + 笔记（1.5h）

在 `~/ai-infra/plan-c/w2-cpp/notes.md` 里用自己的话回答（**不要抄这份清单的措辞**；文件不存在就新建一个）：

1. `.cpp → .o → 可执行文件` 每一步在干什么？`undefined reference` 是在哪一步报出来的？
2. 什么是 RAII？为什么 C++ 不需要 GC？`unique_ptr` 是怎么做到自动释放的？
3. Rule of Five 是哪五个？为什么自己管内存的类必须写全？
4. LRU Cache 为什么需要**双向**链表？`get`/`put` 的时间复杂度、整体空间复杂度？
5. `cudaMalloc` / `cudaMemcpy` / `<<<>>>` / `cudaFree` 各做什么？为什么不加 `-arch=sm_120` 也能跑、但不该这样？
6. ASan 在 D2/D3/D4 里各抓到了什么？如果不开 ASan，这些 bug 会以什么形式出现？
7. 为什么 WSL 里不能用 apt 装 `nvidia-cuda-toolkit`？（提示：Ubuntu 26.04 仓库里是哪个版本；`-arch=sm_120` 会报什么；不带 `-arch` 时为什么"能跑"反而更危险）

顺手把下面这些也贴进 `notes.md` 存档（以后复习看自己实测数据比看课本管用）：
- Day 0 `hello` 打出的 GPU 四个数字（SM 数、SMEM/block、SMEM/SM、L2）
- D5 `cuobjdump` 带/不带 `-arch=sm_120` 的产物对比
- D5 `./bench 128` / `256` / `512` 的计时小表

**周日花 20 分钟回顾**（计划里的每周固定动作）：这周哪条从"没听过"变成了"能讲清原理"。

---

## 本周配套阅读清单

书籍目录我查过了，**没有 C++ 章节**，所以本周以在线资料为主：

| 优先级 | 材料 | 读哪部分 | 理由 |
| --- | --- | --- | --- |
| 必读 | learncpp.com | 第 1-2 章、第 6-7 章、第 21 章、第 22 章 | 免费、系统、适合零基础，本周主教材 |
| 必读 | CUDA C++ Programming Guide | Hello World、Memory Management | 半小时读完，够 D5 用 |
| 选读 | GCC 官方文档 | Warning Options、AddressSanitizer | 当字典，不通读 |
| 选读 | cppreference.org | `vector` / `unique_ptr` / `list` | 当字典，不当教材 |
| 选读 | 书籍《第16章 推理算子优化》 | §16.1 开头 | 看真实 kernel 长什么样，建立"为什么学这个"的动机 |
| 选读 | 书籍《第3章》§3.2 | GPU 内存层次 | 第 1 周读过，可跳 |

---

## 本周不做的事

明确划边界，避免第二周就摊太开：

- **不做性能优化** —— naive → optimized 是第 2.5 周的事
- **不写 reduce / softmax / GEMM** —— 那是第 2.5 周
- **不碰 Tensor Core / `mma.sync` / `cp.async`** —— 专项 C 的 L4 选做
- **不要求把 `torch.utils.cpp_extension` 跑通** —— 第 2.5 周选做
- **不学模板元编程、STL 算法库细节** —— 用到再查
- **不需要装任何东西** —— nvcc（`infra` 里的 13.3）、Triton 3.9.0、compute-sanitizer 都已经就绪；cmake / ninja 本周用不上
- **不在 WSL 里装 NVIDIA 驱动、不装 `cuda` 元包、不用 apt 装 CUDA toolkit** —— 见「先看清」第 1、4 条（apt 那套 12.4 已于 2026-12-24 清理）

---

## 时间不够怎么砍

按计划里的优先级提醒，第 2 周的底线是"只做 LRU Cache"。砍的顺序：

1. 先砍 D6 整块（对照表写两行就完事）
2. 再砍 D3 的 Rule of Five，只写析构 + 拷贝构造（跑一下 `bad_buffer.cpp` 看一次 double-free），跳过移动语义
3. 再砍 D1 的"故意改错"，只做一个（建议做改错 ① `undefined reference`）
4. 再砍 D5 的第 2-4 项（只要求 `vecadd.cu` 编译跑通 + `cuobjdump --list-elf` 确认 sm_120）

**绝对保留：D4 的 LRU Cache**（计划指定的底线）+ **D5 的 vector add 编译跑通**（第 2.5 周的前置）。

---

## 交付物（提交到 git）

```
~/ai-infra/plan-c/w2-cpp/          ← WSL 里，独立 git 仓库
├── .gitignore
├── notes.md                (D7 的七个问题 + 你的答案 + GPU 参数 + 计时表)
├── day0_hello/             hello.cu
├── d1_build/               main.cpp  math_util.h  math_util.cpp  warn_demo.cpp
├── d2_memory/              addr_demo.cpp  leak_demo.cpp  leak_small.cpp  leak_fixed.cpp  oob_demo.cpp  raii_demo.cpp
├── d3_buffer/              buffer.h  buffer.cpp  main.cpp  bad_buffer.cpp
├── d4_lru/                 lru_cache.h  lru_cache.cpp  test_lru.cpp
├── d5_vecadd/              vecadd.cu  vecadd_bench.cu
└── d6_compare.md           CUDA vs Triton 对照表
```

README 不在这个目录里 —— 它在 Windows 仓库：`E:\LLM\7-Study\Generative-AI-Studies\Inference\ai-infra\plan-c\w2-cpp\README.md`（就是你正在读的这份）。

`notes.md` 和 `d4_lru/` 是本周真正的产出 —— 代码只是载体，能讲清楚才是目的。

**周日收尾：同步回 Windows 仓库。** WSL 里这个仓库没有远端，不同步的话代码只有一份：

```bash
cd ~/ai-infra/plan-c/w2-cpp

# 1. 先在 WSL 的独立仓库里提交
git add .                                  # .gitignore 已保证只加源码和 .md/.txt，编译产物不会进来
git status                                 # 检查一下"将要提交的文件"列表，确认没有意外文件
git commit -m "w2 done"                    # 提交（如果报 Please tell me who you are，回 Day 0 第 2 步配 git 身份）

# 2. 把 git 跟踪的文件同步到 Windows 仓库（只同步跟踪的文件，编译产物 .o / 可执行文件不会拷过去）
# git ls-files -z：列出所有被 git 跟踪的文件，用 \0 分隔（文件名带空格也安全）
# rsync -0 --files-from=- ：从标准输入读取这个文件清单（-0 表示分隔符是 \0）逐个拷贝
# -r 递归子目录，-t 保留修改时间；./ 是源目录；最后的绝对路径是目标目录（Windows 仓库的 w2-cpp）
# --exclude README.md：双保险，绝不覆盖 Windows 侧的这份计划清单
git ls-files -z | rsync -0 --files-from=- -rt --exclude README.md ./ /mnt/e/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra/plan-c/w2-cpp/
```

如果提示 `rsync: command not found`（极少见），用下面这条纯 `cp` 等价命令也行（不依赖 rsync）：

```bash
cd ~/ai-infra/plan-c/w2-cpp
DST="/mnt/e/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra/plan-c/w2-cpp"
for f in $(git ls-files); do
    if [ "$f" != "README.md" ]; then
        mkdir -p "$DST/$(dirname "$f")" && cp "$f" "$DST/$f"   # 保持子目录结构拷过去
    fi
done
```

同步完在 Windows 仓库里照常 `git add plan-c/w2-cpp` / `git commit`。实测：rsync 那条命令只拷贝被跟踪的文件，写到 Windows 挂载目录正常（`/mnt/e` 与 `/mnt/c` 同为 drvfs 挂载）。

Windows 侧随时看 WSL 里的目录：资源管理器地址栏输入 `\\wsl$\Ubuntu\home\xavier\ai-infra\plan-c\w2-cpp\`

---

## 学完这一周，你应该能回答的面试题

- C++ 为什么不需要 GC？什么是 RAII？
- `unique_ptr` / `shared_ptr` / `weak_ptr` 的区别？`shared_ptr` 有什么性能代价？
- 什么是 Rule of Five？什么时候必须自己写拷贝构造和析构？
- 手写一个 LRU Cache，说清为什么 O(1)、为什么用双向链表
- `std::vector` 的连续内存保证有什么用？扩容时发生了什么？
- CUDA kernel 怎么 launch？`<<<grid, block>>>` 两个参数怎么算？
- 什么是 ODR 冲突？`undefined reference` 和 `redefinition` 分别在哪一步报出来？
- 为什么 GPU 计时不加同步就是错的？CUDA event 怎么用？
- AddressSanitizer 能抓哪几类问题？为什么 Release 版可能"看起来正常"？
- nvcc 不指定 `-arch` 时产物是什么？为什么"能跑"不代表编译对了？

---

## 附录 · 如果你想退回 Windows / MSVC 路线

这套命令之前在 Windows 侧实测过（已核对路径还在：MSVC 14.51.36231、Windows SDK 10.0.26100.0、CUDA 13.2.51）。

**注意 shell 语法**：下面这段是 **Git Bash** 语法（`export ...`）。Windows 侧编带中文注释的 `.cpp` / `.cu` 文件时务必带上 `-utf-8` / `/utf-8`（MSVC 默认按本地 GBK 代码页解析 UTF-8 中文注释会产生 C4819 甚至解析错误，这次我在 Windows 侧验证代码时实测踩到并靠加 `-utf-8` 解决）。

在 **Git Bash** 里执行下面这段（也可以存成 `env-msvc.sh` 每次 `source env-msvc.sh` 激活当前终端）：

```bash
# 1. 定义 MSVC 编译器和 Windows SDK 的安装路径（按你机器实际情况已核对）
MSVC="E:/LenovoSoftstore/Install/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.51.36231"
SDK="C:/Program Files (x86)/Windows Kits/10"

# 2. 把 cl.exe 所在目录加进 PATH（这样敲 cl 就能找到；注意这里 export PATH 用 /e/... 形式的挂载路径最稳）
export PATH="/e/LenovoSoftstore/Install/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64:$PATH"

# 3. 告诉 cl 去哪找 #include <...> 的系统头文件（分号分隔多个目录，这是 cl 的 INCLUDE 环境变量要求）
export INCLUDE="$MSVC/include;$SDK/Include/10.0.26100.0/ucrt;$SDK/Include/10.0.26100.0/shared;$SDK/Include/10.0.26100.0/um;$SDK/Include/10.0.26100.0/winrt"

# 4. 告诉链接器去哪找 .lib 库文件（分号分隔）
export LIB="$MSVC/lib/x64;$SDK/Lib/10.0.26100.0/ucrt/x64;$SDK/Lib/10.0.26100.0/um/x64"

# 5. 编译 C++（如果嫌在 bash 里 /nologo 等参数被 MSYS 改路径，就把 / 换成 -，cl 两种前缀都认）
# -nologo 不打印版本横幅； -EHsc 启用 C++ 异常处理； -std:c++20 C++20； -utf-8 源码按 UTF-8 读； -W4 最高级警告（≈ -Wall -Wextra）
# -Fe:app.exe 指定输出 exe 名字； 多个 .cpp 一起放在最后
cl -nologo -EHsc -std:c++20 -utf-8 -W4 -O2 main.cpp util.cpp -Fe:app.exe
./app.exe

# 6. 编译 CUDA（Windows 侧必须加 -Xcompiler -utf-8 消 C4819 和中文注释解析问题）
# 在 Git Bash 里如果直接写 /utf-8 会被 MSYS 当成路径改写，所以写 -utf-8（连字符形式 MSYS 不动）
nvcc -ccbin "$MSVC/bin/Hostx64/x64" -arch=sm_120 -Xcompiler -utf-8 -o vecadd.exe vecadd.cu
./vecadd.exe
```

如果上面的 bash 脚本你跑不顺，最省心的办法是：**直接打开 Windows 开始菜单里的 "x64 Native Tools Command Prompt for VS 2026"**（这是一个已经自动配好 PATH/INCLUDE/LIB 的 CMD 窗口），然后在里面用原生 `cl /nologo /EHsc /std:c++20 /utf-8 /W4 main.cpp util.cpp /Fe:app.exe` 和 `nvcc -arch=sm_120 -Xcompiler -utf-8 -o vecadd.exe vecadd.cu`（不用 `-ccbin`，因为 cl 已在 PATH）。

Windows 侧两个已知坑：

- 没配环境直接 `nvcc` 会报 `nvcc fatal : Cannot find compiler 'cl.exe' in PATH`（实测），必须先激活 MSVC 环境或用 `-ccbin`
- 没有 Linux 那么好用的 LeakSanitizer/UBSan 组合（MSVC 有 `/fsanitize=address` 但命令行体验差），D2/D3 的越界、泄漏和双重释放实验在 Windows 侧基本只能"看现象"（比如 `bad_buffer` 在 Windows 下是第二行 `dtor` 后直接堆损坏退出，退出码 `-1073740940` / `0xC0000374`），抓不到精确行号 —— 这也是主线放 WSL 的核心原因
