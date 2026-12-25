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