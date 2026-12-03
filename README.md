# Image Super-Resolution: A comparative Evaluation of DIP, INR and SwinIR

This repository contains the implementations, used to generate the reported results for Deep Image Prior (DIP), Siren-based Implicit Neural representation (INR) and Swin Image Restoration (SwinIR).

All models are run via the command line and do not take any arguments. All parameters are adusted within the scripts/json files.

# Data and Results 
The repository does not contain the original training and validation data as that would involve the upload of hundreds of images. If cloning the repository, include all training data in the Data folder as follows: 
```
Data 
|- DIV2K_train_HR
|- DIV2k_train_LR_x8
|- DIV2K_valid_HR
|- DIV2k_valid_LR_x8

```
This will ensure all code runs correctly.

# DIP 
Can be run by executing:
```
python DIP.py
```
in the project's root directory. 

The model can be run with the following parameters:
- `--image` - image number (default is 0801)
- `--use-noise` - whether to add noise (pars with sigma)
- `--downsample` - whether to apply further downsampling (pairs with scale)
- `--sigma` - standard deviation of added noise
- `--num-iter` - number of iterations
- `--LR` - learning rate
- `--experiment` - base, noisy, downsampled
- `--scale` - problem size

By default the code is set to optimise over validation image 0801.png found under Data/DIV2K_valid_LR_x8 and Data/DIV2K_valid_HR. 

# INR
Can be run by executing: 
```
python INR.py
```
in the project's root directory. 

The model can be run with the following parameters:
- `--image` - image number (default is 0801)
- `--use-noise` - whether to add noise (pars with sigma)
- `--downsample` - whether to apply further downsampling (pairs with scale)
- `--sigma` - standard deviation of added noise
- `--num-iter` - number of iterations
- `--LR` - learning rate
- `--experiment` - base, noisy, downsampled
- `--scale` - problem size

By default the code is set to optimise over validation image 0801.png found under Data/DIV2K_valid_LR_x8 and Data/DIV2K_valid_HR. 

# SwinIR 
To train a SwinIR model, first cd into the KAIR submodule:
```
cd KAIR
```
Since this is the original KAIR repository, you will first need to swap out the files:
- main_train_psnr.py
- options/swinir/train_swinir_sr_realworld_x4_psnr.json
- data/dataset_sr.py 

with the corresponding modified files in this repositories root under:

```
Project Root
|- KAIR
|- SwinIRModifiedFiles
|   |- dataset_sr.py
|   |- main_train_psnr.py
|   |- train_swinir_sr_realworld_x4_psnr.json
```

Additionally, the datasets for the model need to be populated with data. 

For training data, populate:
```
KAIR
|- trainsets
|   |- trainH
|   |- trainL
```

with the training images serving as the high resolution ground truth and the low resolution observations. 

For validation data, populate:
```
KAIR
|- testsets
|   |- Set5
|       |- HR
|       |- LR_bicubic
|           |-X8
```
with the validation images serving as the high resolution ground truth and the low resolution observations. 

For the purpose of clarity, HR images go in the HR directory, and LR images go in LR_bicubic/X8 directory.

The model can then be run from the KAIR directory using following command:
```
python -m main_train_psnr --opt options/swinir/train_swinir_sr_realworld_x4_psnr.json  --dist False
```