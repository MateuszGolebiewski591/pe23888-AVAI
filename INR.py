import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import laplace, sobel
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.transforms import Resize, Compose, ToTensor, Normalize
import matplotlib.pyplot as plt
import torch.nn.functional as F
from skimage.metrics import (peak_signal_noise_ratio, structural_similarity)
import lpips

import os
import csv
from utils.denoising_utils import *
import argparse

RESULTS_FILE = "experiment_results.csv"

def save_result(result):
    file_exists = os.path.isfile(RESULTS_FILE)

    with open(RESULTS_FILE, "a", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=result.keys()
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(result)

def downsample_image(img, factor=2):
    width, height = img.size
    new_width = width // factor
    new_height = height // factor
    return img.resize((new_width, new_height), Image.BICUBIC)

class SuperResolutionData(Dataset):
    def __init__(self, original_img, factor=2):
        super().__init__()
        self.original_img = original_img
        self.factor = factor

        # High-resolution details
        self.hr_width, self.hr_height = original_img.size
        self.hr_coords = get_mgrid(self.hr_height, self.hr_width, 2) # Coords for HR output
        self.hr_pixels = image_to_tensor(original_img).permute(1, 2, 0).reshape(-1, 3)

        # Low-resolution details for training input
        self.lr_img = downsample_image(original_img, factor)
        self.lr_width, self.lr_height = self.lr_img.size
        self.lr_coords = get_mgrid(self.lr_height, self.lr_width, 2)
        self.lr_pixels = image_to_tensor(self.lr_img).permute(1, 2, 0).reshape(-1, 3)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        if idx > 0: raise IndexError

        # For training, we provide LR coordinates and LR pixels as ground truth
        return self.lr_coords, self.lr_pixels

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SineLayer(nn.Module):

    """ Linear layer followed by the sine activation

    If `is_first == True`, then it represents the first layer of the network.
    In this case, omega_0 is a frequency factor, which simply multiplies the activations before the nonlinearity.
    Note that it influences the initialization scheme.

    If `is_first == False`, then the weights will be divided by omega_0 so as to keep the magnitude of activations constant,
    but boost gradients to the weight matrix.
    """

    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first

        self.in_features = in_features
        # Initialize a linear layer with specified input and output features
        # 'bias' indicates whether to include a bias term
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    # initialize weights uniformly
    def init_weights(self):
        # diasble gradient calculation in initialization
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features,
                                             1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                             np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, input):
        x = self.linear(input)
        x = x * self.omega_0
        x = torch.sin(x)

        return x

class Siren(nn.Module):
    """ SIREN architecture """

    def __init__(self, in_features, out_features, hidden_features=256, hidden_layers=3, outermost_linear=True,
                 first_omega_0=30, hidden_omega_0=30.):
        super().__init__()

        self.net = []
        # add the first layer
        self.net.append(SineLayer(in_features, hidden_features,
                                  is_first=True, omega_0=first_omega_0))

        # append hidden layers
        for i in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features,
                                      is_first=False, omega_0=hidden_omega_0))


        if outermost_linear:
            # add a final Linear layer
            final_linear = nn.Linear(hidden_features, out_features)

            with torch.no_grad(): # weights intialization
                final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                              np.sqrt(6 / hidden_features) / hidden_omega_0)

            self.net.append(final_linear)
        else:
            # otherwise, add a SineLayer
            self.net.append(SineLayer(hidden_features, out_features,
                                      is_first=False, omega_0=hidden_omega_0))

        self.net = nn.Sequential(*self.net) # sequential wrapper of SineLayer and Linear

    def forward(self, coords):
        # coords represents the 2D pixel coordinates
        coords = coords.clone().detach()
        output = self.net(coords)
        return output, coords

def get_mgrid(height, width, dim=2):
    y = torch.linspace(-1, 1, steps=height)
    x = torch.linspace(-1, 1, steps=width)

    yy, xx = torch.meshgrid(y, x, indexing='ij')

    mgrid = torch.stack((xx, yy), dim=-1)

    return mgrid.reshape(-1, dim)

def image_to_tensor(img):
    transform = Compose([
        ToTensor(),
        Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))
    ])
    img = transform(img)
    return img

# Image Fitting Dataloader
class ImageData(Dataset):
    def __init__(self, img):
        super().__init__()

        # convert the image to a tensor with transformations
        img = image_to_tensor(img)

        self.pixels = img.permute(1, 2, 0).reshape(-1, 3) # pixel values of the org img

        # create a grid of coordinates for the image
        self.coords = get_mgrid(img.shape[1], img.shape[2], 2)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        if idx > 0: raise IndexError

        return self.coords, self.pixels

def main(image="0801", use_noise=False, downsample=False, sigma=0.0, num_iter=1000, LR=5e-4,
        experiment="base", scale=8):

    # Get Data
    img_LR_pil = Image.open(f'Data/DIV2K_valid_LR_x8/{image}x8.png')
    img_HR_pil = Image.open(f'Data/DIV2k_valid_HR/{image}.png')

    # Crop LR to dimensions divisible by 32 and crop HR image to 8x that amount
    lr_width = 168 
    lr_height = 120

    lr_left = (img_LR_pil.width - lr_width) // 2
    lr_top = (img_LR_pil.height - lr_height) // 2

    img_LR_pil = img_LR_pil.crop((
        lr_left,
        lr_top,
        lr_left + lr_width,
        lr_top + lr_height
    ))

    img_HR_pil = img_HR_pil.crop((
        lr_left * 8,
        lr_top * 8,
        (lr_left + lr_width) * 8,
        (lr_top + lr_height) * 8
    ))

    image_LR = img_LR_pil
    image_HR = img_HR_pil

    if downsample: 
        image_LR = downsample_image(image_LR)

    # Get width and height
    LR_width, LR_height = image_LR.size
    print(f"Width: {LR_width}, Height: {LR_height}")
    HR_width, HR_height = image_HR.size
    print(f"Width: {HR_width}, Height: {HR_height}")

    tensor = image_to_tensor(image_LR)                 # shape (3, H, W), values -1..1
    shown = ((tensor.permute(1, 2, 0) + 1) / 2).clamp(0, 1)   # (H, W, 3), values 0..1
    tensor_HR = image_to_tensor(image_HR)                 # shape (3, H, W), values -1..1
    shown_HR = ((tensor_HR.permute(1, 2, 0) + 1) / 2).clamp(0, 1)   # (H, W, 3), values 0..1


    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(shown)
    axes[0].set_title(f'Input image (LR) - {LR_width}x{LR_height}')
    axes[0].axis('off')

    axes[1].imshow(shown_HR)
    axes[1].set_title(f'Target image (HR) - {HR_width}x{HR_height}')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()

    # create an ImageData instance
    celeb_LR = ImageData(image_LR)
    dataloader_LR = DataLoader(celeb_LR, batch_size=1, pin_memory=True, num_workers=0)
    celeb_HR = ImageData(image_HR)
    dataloader_HR = DataLoader(celeb_HR, batch_size=1, pin_memory=True, num_workers=0)

    # initialize a SIREN model
    img_siren = Siren(in_features=2, out_features=3, hidden_features=128,
                    hidden_layers=4, outermost_linear=True)
    img_siren = img_siren.to(device)

    def plot_sr_comparison(image_LR, HR_pred, image_HR):
        lr = np.asarray(image_LR) / 255.0
        pred = HR_pred.detach().cpu().squeeze(0).permute(1, 2, 0)
        pred = ((pred + 1) / 2).clamp(0, 1).numpy()
        hr = np.asarray(image_HR) / 255.0

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(lr)
        axes[0].set_title("Low Resolution")
        axes[0].axis('off')

        axes[1].imshow(pred)
        axes[1].set_title("Network Output")
        axes[1].axis('off')
        
        axes[2].imshow(hr)
        axes[2].set_title("High Resolution")
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()

    def calculate_metrics(output, target):

        output = output.detach().float().squeeze(0)
        target = target.detach().float().squeeze(0)

        output = ((output + 1) / 2).clamp(0, 1)
        target = ((target + 1) / 2).clamp(0, 1)

        output_np = output.cpu().numpy().transpose(1, 2, 0)
        target_np = target.cpu().numpy().transpose(1, 2, 0)

        # PSNR
        psnr = peak_signal_noise_ratio(target_np, output_np, data_range=1.0)

        # SSIM
        ssim = structural_similarity(target_np, output_np, data_range=1.0, channel_axis=2)

        # LPIPS 
        output_lpips = (output.unsqueeze(0) * 2 - 1).to(device)
        target_lpips = (target.unsqueeze(0) * 2 - 1).to(device)

        with torch.no_grad():
            lpips_score = lpips_model(output_lpips,target_lpips).item()

        return psnr, ssim, lpips_score

    def save_image(image, image_name, input_dir="Results/Images/INR"):
        image = ((image.detach().cpu() + 1) / 2).clamp(0, 1)
        image = torch_to_np(image)
        image = np.transpose(image, (1, 2, 0))
        image = np.clip(image, 0, 1)
        image = (image * 255).astype(np.uint8)
        Image.fromarray(image).save(os.path.join(input_dir, image_name))

    total_steps = num_iter
    steps_til_summary = 10

    optim = torch.optim.Adam(lr=LR, params=img_siren.parameters())

    LR_coords, LR_pixels = next(iter(dataloader_LR))
    HR_coords, HR_pixels = next(iter(dataloader_HR))

    tensor = image_to_tensor(image_LR)

    if use_noise:
        noise = torch.randn_like(tensor) * sigma
        noisy_image = tensor + noise 
        tensor = noisy_image.clamp(-1, 1)
        LR_pixels = tensor.permute(1, 2, 0).reshape(1, -1, 3)

    LR_coords, LR_pixels = LR_coords.to(device), LR_pixels.to(device)
    HR_coords, HR_pixels = HR_coords.to(device), HR_pixels.to(device)

    LR_width, LR_height = image_LR.size
    HR_width, HR_height = image_HR.size

    for step in range(total_steps):
        out, coords = img_siren(HR_coords)

        HR_output = out.reshape(
            1, HR_height, HR_width, 3
        ).permute(0, 3, 1, 2)

        LR_output = F.interpolate(
            HR_output,
            size=(LR_height, LR_width),
            mode='bicubic',
            align_corners=False,
            antialias=True
        )

        LR_target = LR_pixels.reshape(
            1, LR_height, LR_width, 3
        ).permute(0, 3, 1, 2)


        loss = ((LR_output - LR_target)**2).mean()

        #evaluation with psrn
        HR_pred_np = ((HR_output.detach().squeeze(0).permute(1, 2, 0) + 1) / 2).clamp(0, 1).cpu().numpy()
        HR_gt_np = shown_HR.cpu().numpy()
        psnr_gt = peak_signal_noise_ratio(HR_gt_np,HR_pred_np,data_range=1.0)

        if not step % steps_til_summary:
            print('Step:', step, ' Total Loss:' , loss.item(), ' PSRN_gt: ', psnr_gt)

        optim.zero_grad()
        loss.backward()
        optim.step()

    with torch.no_grad():
        out, _ = img_siren(HR_coords)

    HR_pred = out.reshape(1, HR_height, HR_width, 3).permute(0, 3, 1, 2)
    save_image(HR_pred, f"INR_{image}_{experiment}.png")

    psnr, ssim, lpips_final = calculate_metrics(HR_pred, HR_pixels.reshape(1, HR_height, HR_width, 3).permute(0, 3, 1, 2))

    print(f"Final Evaluation | PSNR: {psnr:.2f} | SSIM: {ssim:.4f} | LPIPS: {lpips_final:.4f}")

    save_result({
        "image": image,
        "method": "INR",
        "experiment": experiment,
        "noise_sigma": sigma,
        "scale_factor": scale,
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lpips_final,
    })
    plot_sr_comparison(image_LR, HR_pred, image_HR)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="0801", type=str)
    parser.add_argument("--use-noise", default=False, type=bool)
    parser.add_argument("--downsample", default=False, type=bool)
    parser.add_argument("--sigma", default=0.0, type=float)
    parser.add_argument("--num-iter", default=1000, type=int)
    parser.add_argument("--LR", default=5e-4, type=float)
    parser.add_argument("--experiment", default="base", type=str)
    parser.add_argument("--scale", default=8, type=int)
    main(**vars(parser.parse_args()))
