<p align="center">
    <h1 align="center">4D Millimeter-Wave Radar Depth Completion for Water Scenes</h1>
    <p align="center">
        Yiqing Zhou
    </p>
    <div align="center"></div>
</p>

<p align="center">
    <a href="">
    <!-- <img src="https://github.com/Open-YiQingZhou/RadarCompletion/blob/main/images/RadarCompletion.png" alt="Overview" width="90%"> -->
    <img src="./images/RadarCompletion.png" alt="Overview" width="90%">
    </a>
</p>

# How to use

## Environment
* NVIDIA RTX 4090
* Python 3.9
* Pytorch 2.0.1

## Install

### Create a virtual environment and activate it.

```
conda create -n RadarCompletion python=3.9
conda activate RadarCompletion
```

### Dependencies

```
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install opencv-python
pip install scikit-image
pip install matplotlib
pip install tqdm
```


### Install Deformable-ConvNets-V2

```
cd ./model/Deformable-Convolution-V2
python setup.py build install
python test.py
```

# Dataset


* Official Website: [Waterscenes](https://waterscenes.github.io)

* Preprocessing:
 1. Use semantic segmentation labels to filter out water surface point clouds.
 2. Use a deep foundation model [DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2) to filter out sky point clouds.
 3. Filter out samples with fewer than 200 valid depth points; approximately 40,000 samples are retained.

<details>
<summary>Waterscenes</summary>

```
./data/WaterScenes/
└───depth/(relative depth + affine fitting)
└───radar/(point cloud .csv file)
└───radar_npz/(5 frames mapped onto the image plane)
    └───VOCradar320_seg_5_frames_rand/(raw 5 frames point cloud)
    └───VOCradar320_seg_5_frames_rand30/(random sampling 30%)
    └───VOCradar320_seg_5_frames_rand70/(random sampling 50%)
    └───VOCradar320_seg_5_frames_rand50/(random sampling 70%)
    └───VOCradar320_seg_5_frames_rand3070/(random sampling 30-70%)
└───semantic/
```
</details>

#  Training

```
nohup python main.py --data_name WaterScenes --gpus 0 --batch_size 8 --accum_steps 1 --workers 8 --model_name RadarComp --save radar_comp_ab00 --patch_height 180 --patch_width 320 --init_scailing --preserve_input --loss DeepLSG --epochs 25 --lr 0.001 --wd 1e-4 --decay 10,15,20,25 --gamma 1.0,0.5,0.05,0.001 --efficient_tuning freeze > ./nohup.log 2>&1 &
```

#  Testing

```
nohup python test_multiDataLoader.py --data_name WaterScenes --gpus 0 --model_name RadarComp --patch_height 180 --patch_width 320 --init_scailing --preserve_input --efficient_tuning freeze --pretrain ./pretrain/model_best.pth.tar > ./test.log 2>&1 &
```

#  Save Depth Map

```
python test_multiDataLoader.py --data_name WaterScenes --gpus 0 --model_name RadarComp --patch_height 180 --patch_width 320 --prop_kernel 3 --prop_time 1 --conf_prop --init_scailing --preserve_input --efficient_tuning freeze -v --use_raw_depth_as_input --pretrain ./pretrain/model_best.pth.tar
```

# Acknowledgements

The project structure and portions of the code originate from [LRRU](https://github.com/YufeiWang777/LRRU), [DepthPrompting](https://github.com/JinhwiPark/DepthPrompting) and [DCNv2](https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch). We extend our appreciation to the original authors for their remarkable work.
