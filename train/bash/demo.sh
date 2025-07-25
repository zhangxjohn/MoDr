#!/bin/bash

# 循环输出1到60的数字，间隔2秒
for i in {1..60}
do
    echo "数字: $i"
    sleep 2
done

echo "数字循环完成！"

echo "开始字母循环..."

# 循环输出a到z的字母，间隔1秒
for letter in {a..z}
do
    echo "字母: $letter"
    sleep 1
done

echo "字母循环完成！"
