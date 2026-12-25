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