import torch # 需要事先导入，不然会报错：ImportError: libc10.so: cannot open shared object file: No such file or directory
import DCN

# 获取模块中的所有属性
all_attributes = dir(DCN)

# 打印所有属性名
print("All attributes in module DCN:")
for attr in all_attributes:
    print(attr)
