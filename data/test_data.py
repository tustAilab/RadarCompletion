import os
import sys
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

sys.path.append('/home/ubuntu/zhouyiqing/depth/RadarCompletion')
from utils.config import sys_root

# path = sys_root+'/WaterScenes/radar_npz/VOCradar320_seg_5_frames_rand3070'
# files = [os.path.join(path, file) for file in os.listdir(path) if file.endswith('.npz')]

# path = sys_root+'/WaterScenes/depth/depth_anything_v2_l_rel'
path = sys_root+'/WaterScenes/depth/depth_anything_v2_l_fit'
files = [os.path.join(path, file) for file in os.listdir(path) if file.endswith('.png')]

total_items = len(files)
interval = total_items * 0.05

def task(i):
    if (i + 1) % interval < 1:
        percentage = (i + 1) / total_items * 100
        print(f"progress: {percentage:.1f}%")

    try:
        data = Image.open(files[i]).convert('L') #.verify()
        # data = np.load(files[i])['arr_0'][0]
    except:
        print(files[i])

def main():
    process_count = 10 # 定义进程数量
    with ProcessPoolExecutor(max_workers=process_count) as executor:
        futures = [executor.submit(task, i) for i in range(total_items)] # 提交任务到进程池，并收集Future对象

        # 等待任务完成
        for future in futures:
            future.result() # 获取任务结果，有异常会抛出
    print('All tasks completed.')

if __name__ == '__main__':
    main()
