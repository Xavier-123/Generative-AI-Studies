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