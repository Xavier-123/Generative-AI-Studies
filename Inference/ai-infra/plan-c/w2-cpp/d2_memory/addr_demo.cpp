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
