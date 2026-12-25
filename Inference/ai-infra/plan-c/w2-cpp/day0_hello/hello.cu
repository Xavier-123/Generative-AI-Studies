// 引入 C++ 的标准输入输出头文件（相当于工具箱），有了它才能用下面的 printf 打印文字
#include <cstdio>

// 引入 NVIDIA CUDA 的运行时头文件，里面包含了用来查询显卡信息的函数和数据类型
#include <cuda_runtime.h>

// main 是主函数，任何 C++ 程序都是从这里开始一行一行往下执行的
int main() {
    
    // 定义一个整数(int)变量叫 n，并把它的初始值设为 0，用来存放检测到的显卡数量
    int n = 0;
    
    // 调用 CUDA 函数获取电脑上有几张 NVIDIA 显卡。
    // 注意这里的 &n 表示“取 n 的内存地址”，把地址交出去，函数才能把算出的数量填进 n 里
    cudaGetDeviceCount(&n);
    
    // cudaDeviceProp 是一个结构体类型（你可以把它理解成一张“显卡信息登记表”）。
    // 这里声明了一个叫 p 的变量，后面的 {} 是初始化语法，表示先把这张表里的所有格子的内容都清空归零
    cudaDeviceProp p{};
    
    // 调用 CUDA 函数，查询第 0 号显卡（在编程里编号从0开始，0号就是第一张显卡）的详细属性，
    // 并将结果填入 p 这张“登记表”里（同样用 &p 传入地址）
    cudaGetDeviceProperties(&p, 0);
    
    // 在屏幕上打印第一行信息：
    // %d 是整数占位符，会被后面的 n 替换；%s 是字符串占位符，会被 p.name 替换；\n 表示换行
    // p.name 表示读取 p 这张表里的 name（显卡型号名称）这一项
    //devices=1  name=NVIDIA GeForce RTX 5060 Laptop GPU
    printf("devices=%d  name=%s\n", n, p.name);
    
    // 在屏幕上打印第二行更专业的显卡硬件信息（因为参数太多，这句代码分成了好几行写，直到分号 ; 才算这一句结束）：
    // cc 是计算能力，SMs 是流式多处理器数量，smem 是共享内存，L2 是二级缓存
    // %zu 也是一种占位符，专门用来打印表示“大小/长度”的无符号整数（size_t 类型）
    //cc=12.0  SMs=26  smem/block=48KB  smem/SM=100KB  L2=32MB
    printf("cc=%d.%d  SMs=%d  smem/block=%zuKB  smem/SM=%zuKB  L2=%dMB\n",
           
           // 依次对应上面格式字符串里的 cc=%d.%d 和 SMs=%d：
           // p.major(主版本号), p.minor(次版本号), p.multiProcessorCount(SM核心组数量)
           p.major, p.minor, p.multiProcessorCount,
           
           // 依次对应上面的 smem/block=%zuKB 和 smem/SM=%zuKB：
           // 查询出来的内存大小原本是以字节(Byte)为单位的。
           // “>> 10” 是向右移位 10 位的位运算，在数学上等价于“除以 1024”，这样就把字节换算成了 KB
           p.sharedMemPerBlock >> 10, p.sharedMemPerMultiprocessor >> 10,
           
           // 对应上面的 L2=%dMB：
           // “>> 20” 等价于“除以 1024 再除以 1024”，也就是把字节(Byte)换算成 MB。最后 ); 结束这句 printf
           p.l2CacheSize >> 20);
           
    // 给操作系统返回 0，代表“程序顺利执行完毕，没有出错”
    return 0;
} // main 函数结束的标志