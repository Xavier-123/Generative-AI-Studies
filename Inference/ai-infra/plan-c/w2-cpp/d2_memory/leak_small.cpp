#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

int main() {
    std::vector<char*> leaked;
    for (int i = 0; i < 20; ++i) {               // 改小 ①：只循环 20 次
        char* p = new char[50 << 20];             // 改小 ②：每次只分配 50 MB
        std::memset(p, 1, 50 << 20);              //         照样真写一遍让物理内存被占用
        leaked.push_back(p);                     // 地址存进 vector，防止被优化掉
    }
    puts("leaked 20 MB (for ASan), sleep 1s ...");
    std::this_thread::sleep_for(std::chrono::seconds(1));   // 改小 ③：只睡 1 秒，进程退出时触发 ASan 检查
    return 0;                                    // 还是没 delete —— ASan 在退出时统一清算
}