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