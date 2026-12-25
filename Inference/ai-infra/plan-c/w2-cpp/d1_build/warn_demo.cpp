#include <cstdio>

int bad_compare(unsigned a, int b) {
    if (b >= 0 && a < static_cast<unsigned>(b)) {           // ① 有符号 / 无符号比较
        puts("b was positive");
    }
    return 0;
}

int double_it(int n) {
    if (n > 0) {
        return n * 2;
    }                      // ② n <= 0 的路径没有 return
    return 0;
}

int main() {
    bad_compare(3u, -1);
    printf("%d\n", double_it(5));

    int x = 0;                 // ③ 未初始化
    printf("%d\n", x + 1);
    return 0;
}