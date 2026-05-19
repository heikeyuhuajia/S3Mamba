<div align="center">
<p align="center">
  <img src="./imgs/s3.png" width="110" alt="S3Mamba Three-headed Mamba">
</p>
<h1 align="center">S3Mamba</h1>

<h3>S3Mamba: Region-Aware Spatio-Semantic Mamba 
<br> for Remote Sensing Change Detection</h3>

[Yuan Wang]()<sup>1</sup>, [Sixian Chan]()<sup>1 *</sup>, [Guoyu Yang]()<sup>2</sup>, [Tianyang Dong]()<sup>1</sup>, [Zhaomin Chen]()<sup>3</sup>, [Jian Tao]()<sup>1</sup>, [Xiaoqin Zhang]()<sup>1</sup>

<sup>1</sup> Zhejiang University of Technology, 
<sup>2</sup> Shenzhen University,  
<sup>3</sup> Wenzhou University.

<sup>*</sup> Corresponding author


[![PR paper](https://img.shields.io/badge/PR-paper-00629B.svg)]()  

[**Overview**](#overview) | [**Get Started**](#%EF%B8%8Flets-get-started)

</div>

## 🛎️Updates

* **` May. xx, 2026`**: The code for S3Mamba have been uploaded. You are welcome to use them!!
* **` May. 17, 2026`**: S3Mamba has been accepted by PR！We'd appreciate it if you could give this repo a ⭐️**star**⭐️ and stay tuned!!


## 🔭Overview

<p align="center">
  <img src="imgs/arc.png" alt="accuracy" width="90%">
</p>




## 🗝️Let's Get Started!
### `A. Installation`

**Step 1: Clone the repository:**

Clone this repository and navigate to the project directory:
```bash
git clone git@github.com:heikeyuhuajia/S3Mamba.git
cd S3Mamba
```


**Step 2: Environment Setup:**

***Create and activate a new conda environment***

```bash
conda create -n s3mamba
conda activate s3mamba
```

***Install dependencies***
This code has been tested on a workstation equipped with Intel Xeon Gold 6133 CPU and an NVIDIA RTX A6000 GPU (with 48GB of video memory), using Python 3.8.19, PyTorch 2.0, and CUDA 11.8.

***Mamba and VMamba Installation:***

VMamba prerequisites, please refer to: [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba)

Mamba prerequisites, please refer to: [MambaHSI](https://github.com/li-yapeng/MambaHSI)

### `B. Data Preparation`
* LEVIR-CD:
[LEVIR-CD](https://justchenhao.github.io/LEVIR/)
* WHU-CD:
[WHU-CD](https://study.rsgis.whu.edu.cn/pages/download/building_dataset.html)
* GZ-CD:
[GZ-CD](https://github.com/daifeng2016/Change-Detection-Dataset-for-High-Resolution-Satellite-Imagery)
* SYSU-CD:
[SYSU-CD](https://github.com/liumency/SYSU-CD)

and put them into data directory.


### `C. Training`

```bash
python train_S3Mamba.py
```
## `D. Test`

```bash
python eval_S3Mamba.py
```




## 📜Reference

If this code contributes to your research, please kindly consider citing our paper and give this repo ⭐️ :)
```

```



## 🤝Acknowledgments
This project is based on ChangeMamaba([paper](https://ieeexplore.ieee.org/document/10565926)), DMINet ([paper](https://ieeexplore.ieee.org/document/10034787)), VcT ([paper](https://ieeexplore.ieee.org/abstract/document/10294300)). Thanks for their excellent works!!

