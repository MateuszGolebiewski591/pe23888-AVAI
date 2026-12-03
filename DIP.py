from __future__ import print_function
import matplotlib.pyplot as plt
import os
import numpy as np
from models import *
import torch
import torch.optim
import torch.nn as nn
from models.common import *
from skimage.metrics import (peak_signal_noise_ratio, structural_similarity)
from utils.denoising_utils import *
from models.texture_nets import get_texture_nets
from models.resnet import ResNet
from models.unet import UNet
from PIL import Image
import torch.nn.functional as F
import lpips

import csv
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

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

def downsample_image(img, factor=2):
    width, height = img.size
    new_width = width // factor
    new_height = height // factor
    return img.resize((new_width, new_height), Image.BICUBIC)

def main(image="0801", use_noise=False, downsample=False, sigma=0.0, num_iter=1000, LR=0.005,
        experiment="base", scale=8):
    use_gpu = True

    if use_gpu:
        dtype = torch.cuda.FloatTensor
    else:
        dtype = torch.float32

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    imsize =-1
    PLOT = True

    print("Loading images")
    ## data
    lowresname = f'Data/DIV2K_valid_LR_x8/{image}x8.png'
    highresname = f'Data/DIV2K_valid_HR/{image}.png'

    # Load original images
    img_LR_pil = Image.open(lowresname).convert('RGB')
    img_HR_pil = Image.open(highresname).convert('RGB')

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
        lr_left * scale,
        lr_top * scale,
        (lr_left + lr_width) * scale,
        (lr_top + lr_height) * scale
    ))

    if downsample:
        img_LR_pil = downsample_image(img_LR_pil)

    img_LR_np = pil_to_np(img_LR_pil)
    img_HR_np = pil_to_np(img_HR_pil)

    # Initial plots of LR and HR images
    if PLOT:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].imshow(np.transpose(img_LR_np, (1, 2, 0)))
        axes[0].set_title("Low Resolution")
        axes[0].axis('off')

        axes[1].imshow(np.transpose(img_HR_np, (1, 2, 0)))
        axes[1].set_title("High Resolution")
        axes[1].axis('off')

        plt.show()
    print("Image loading complete")

    def skip(
            num_input_channels=2, num_output_channels=3,
            num_channels_down=[16, 32, 64, 128, 128], num_channels_up=[16, 32, 64, 128, 128], num_channels_skip=[4, 4, 4, 4, 4],
            filter_size_down=3, filter_size_up=3, filter_skip_size=1,
            need_sigmoid=True, need_bias=True,
            pad='zero', upsample_mode='nearest', downsample_mode='stride', act_fun='LeakyReLU',
            need1x1_up=True):
        """Assembles encoder-decoder with skip connections.

        Arguments:
            act_fun: Either string 'LeakyReLU|Swish|ELU|none' or module (e.g. nn.ReLU)
            pad (string): zero|reflection (default: 'zero')
            upsample_mode (string): 'nearest|bilinear' (default: 'nearest')
            downsample_mode (string): 'stride|avg|max|lanczos2' (default: 'stride')

        """
        assert len(num_channels_down) == len(num_channels_up) == len(num_channels_skip)

        n_scales = len(num_channels_down)

        if not (isinstance(upsample_mode, list) or isinstance(upsample_mode, tuple)) :
            upsample_mode   = [upsample_mode]*n_scales

        if not (isinstance(downsample_mode, list)or isinstance(downsample_mode, tuple)):
            downsample_mode   = [downsample_mode]*n_scales

        if not (isinstance(filter_size_down, list) or isinstance(filter_size_down, tuple)) :
            filter_size_down   = [filter_size_down]*n_scales

        if not (isinstance(filter_size_up, list) or isinstance(filter_size_up, tuple)) :
            filter_size_up   = [filter_size_up]*n_scales

        last_scale = n_scales - 1

        cur_depth = None

        model = nn.Sequential()
        model_tmp = model

        input_depth = num_input_channels
        for i in range(len(num_channels_down)):

            deeper = nn.Sequential()
            skip = nn.Sequential()

            if num_channels_skip[i] != 0:
                model_tmp.add(Concat(1, skip, deeper))
            else:
                model_tmp.add(deeper)

            model_tmp.add(bn(num_channels_skip[i] + (num_channels_up[i + 1] if i < last_scale else num_channels_down[i])))

            if num_channels_skip[i] != 0:
                skip.add(conv(input_depth, num_channels_skip[i], filter_skip_size, bias=need_bias, pad=pad))
                skip.add(bn(num_channels_skip[i]))
                skip.add(act(act_fun))

            # skip.add(Concat(2, GenNoise(nums_noise[i]), skip_part))

            deeper.add(conv(input_depth, num_channels_down[i], filter_size_down[i], 2, bias=need_bias, pad=pad, downsample_mode=downsample_mode[i]))
            deeper.add(bn(num_channels_down[i]))
            deeper.add(act(act_fun))

            deeper.add(conv(num_channels_down[i], num_channels_down[i], filter_size_down[i], bias=need_bias, pad=pad))
            deeper.add(bn(num_channels_down[i]))
            deeper.add(act(act_fun))

            deeper_main = nn.Sequential()

            if i == len(num_channels_down) - 1:
                # The deepest
                k = num_channels_down[i]
            else:
                deeper.add(deeper_main)
                k = num_channels_up[i + 1]

            deeper.add(nn.Upsample(scale_factor=2, mode=upsample_mode[i]))

            model_tmp.add(conv(num_channels_skip[i] + k, num_channels_up[i], filter_size_up[i], 1, bias=need_bias, pad=pad))
            model_tmp.add(bn(num_channels_up[i]))
            model_tmp.add(act(act_fun))


            if need1x1_up:
                model_tmp.add(conv(num_channels_up[i], num_channels_up[i], 1, bias=need_bias, pad=pad))
                model_tmp.add(bn(num_channels_up[i]))
                model_tmp.add(act(act_fun))

            input_depth = num_channels_down[i]
            model_tmp = deeper_main

        model.add(conv(num_channels_up[0], num_output_channels, 1, bias=need_bias, pad=pad))
        if need_sigmoid:
            model.add(nn.Sigmoid())

        return model


    def get_net(input_depth, NET_TYPE, pad, upsample_mode, n_channels=3, act_fun='LeakyReLU', skip_n33d=128, skip_n33u=128, skip_n11=4, num_scales=5, downsample_mode='stride'):
        if NET_TYPE == 'ResNet':
            net = ResNet(input_depth, 3, 10, 16, 1, nn.BatchNorm2d, False)
        elif NET_TYPE == 'skip':
            net = skip(input_depth, n_channels, num_channels_down = [skip_n33d]*num_scales if isinstance(skip_n33d, int) else skip_n33d,
                                                num_channels_up =   [skip_n33u]*num_scales if isinstance(skip_n33u, int) else skip_n33u,
                                                num_channels_skip = [skip_n11]*num_scales if isinstance(skip_n11, int) else skip_n11,
                                                upsample_mode=upsample_mode, downsample_mode=downsample_mode,
                                                need_sigmoid=True, need_bias=True, pad=pad, act_fun=act_fun)

        elif NET_TYPE == 'texture_nets':
            net = get_texture_nets(inp=input_depth, ratios = [32, 16, 8, 4, 2, 1], fill_noise=False,pad=pad)

        elif NET_TYPE =='UNet':
            net = UNet(num_input_channels=input_depth, num_output_channels=3,
                    feature_scale=4, more_layers=0, concat_x=False,
                    upsample_mode=upsample_mode, pad=pad, norm_layer=nn.BatchNorm2d, need_sigmoid=True, need_bias=True)
        elif NET_TYPE == 'identity':
            assert input_depth == 3
            net = nn.Sequential()
        else:
            assert False

        return net


    INPUT = 'noise' # 'meshgrid'
    pad = 'reflection'
    OPT_OVER = 'net' # 'net,input'

    #training parameters
    reg_noise_std = 1./30.

    OPTIMIZER='adam' # 'LBFGS'
    show_every = 100
    exp_weight=0.99

    input_depth = 3
    figsize = 4

    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()

    #Network structure
    net = get_net(input_depth, 'skip', pad,
        skip_n33d=96,
        skip_n33u=64,
        skip_n11=4,
        num_scales=5,
        upsample_mode='bilinear').type(dtype)
    # Generate noise
    net_input = get_noise(input_depth, INPUT, (img_HR_pil.size[1], img_HR_pil.size[0])).type(dtype).detach()

    # Compute number of parameters
    s  = sum([np.prod(list(p.size())) for p in net.parameters()])
    print ('Number of params: %d' % s)

    # Loss
    mse = torch.nn.MSELoss().type(dtype)

    img_LR_torch = np_to_torch(img_LR_np).type(dtype)
    img_HR_torch = np_to_torch(img_HR_np).type(dtype)

    if use_noise:
        noise = torch.randn_like(img_LR_torch) * sigma
        noisy_image = img_LR_torch + noise
        img_LR_torch = noisy_image.clamp(0, 1)

    net_input_saved = net_input.detach().clone()
    noise = net_input.detach().clone()

    #without smoothing
    out_avg = None

    last_net = None
    psrn_noisy_last = 0

    intermediate_outputs = []

    i = 0
    def closure():

        nonlocal i, net_input, out_avg, intermediate_outputs

        if reg_noise_std > 0:
            net_input = net_input_saved + (torch.randn_like(net_input_saved) * reg_noise_std)
        
        out = net(net_input)

        out_LR = F.interpolate(
            out,
            size=img_LR_torch.shape[-2:],
            mode='bicubic',
            align_corners=False,
            antialias=True
        )

        # Smoothing
        if out_avg is None:
            out_avg = out.detach()
        else:
            out_avg = out_avg * exp_weight + out.detach() * (1 - exp_weight)

        

        # Generate LR image from output and compare against actual LR image
        total_loss = mse(out_LR, img_LR_torch)
        total_loss.backward()

        #evaluation with psrn
        psrn_gt    = peak_signal_noise_ratio(img_HR_np, out.detach().cpu().numpy()[0], data_range=1.0)
        psrn_gt_sm = peak_signal_noise_ratio(img_HR_np, out_avg.detach().cpu().numpy()[0], data_range=1.0)

        # Report progress
        if i % 10 == 0:
            print('Iteration: ', i, ' Loss: ', total_loss.item(), ' PSRN_gt: ', psrn_gt, ' PSNR_gt_sm: ', psrn_gt_sm)

            if PLOT :
                intermediate_outputs.append(torch_to_np(out.detach()))
        i += 1

        return total_loss


    def display_result():
        nonlocal intermediate_outputs, img_HR_np, img_LR_np
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(np.transpose(img_LR_np, (1, 2, 0)))
        axes[0].set_title("Low Resolution")
        axes[0].axis('off')

        axes[1].imshow(np.transpose(intermediate_outputs[-1], (1, 2, 0)))
        axes[1].set_title("Network Output")
        axes[1].axis('off')

        axes[2].imshow(np.transpose(img_HR_np, (1, 2, 0)))
        axes[2].set_title("High Resolution")
        axes[2].axis('off')
        
        plt.show()

    def calculate_metrics(output, target):

        output = output.detach().float().clamp(0, 1)
        target = target.detach().float().clamp(0, 1)

        # Convert to numpy
        output_np = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        target_np = target.squeeze(0).cpu().numpy().transpose(1, 2, 0)

        # PSNR
        psnr = peak_signal_noise_ratio(target_np, output_np, data_range=1.0)

        # SSIM
        ssim = structural_similarity(target_np, output_np, data_range=1.0, channel_axis=2)

        # LPIPS 
        output_lpips = output * 2 - 1
        target_lpips = target * 2 - 1

        with torch.no_grad():
            lpips_score = lpips_model(output_lpips.to(device), target_lpips.to(device)).item()

        return psnr, ssim, lpips_score

    def save_image(image, image_name, input_dir="Results/Images/DIP"):
        image = torch_to_np(image)
        image = np.transpose(image, (1, 2, 0))
        image = np.clip(image, 0, 1)
        image = (image * 255).astype(np.uint8)
        Image.fromarray(image).save(os.path.join(input_dir, image_name))

    p = get_params(OPT_OVER, net, net_input)
    optimize(OPTIMIZER, p, closure, LR, num_iter)
    # Final evaluation using the original, unperturbed input
    net.eval()

    with torch.no_grad():
        final_output = net(net_input_saved)
    save_image(final_output, f"DIP_{image}_{experiment}.png")

    psnr, ssim, lpips_final = calculate_metrics(final_output, img_HR_torch)

    print(f"Final Evaluation | PSNR: {psnr:.2f} | SSIM: {ssim:.4f} | LPIPS: {lpips_final:.4f}")

    save_result({
        "image": image,
        "method": "DIP",
        "experiment": experiment,
        "noise_sigma": 0,
        "scale_factor": scale,
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lpips_final,
    })
    display_result()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="0801", type=str)
    parser.add_argument("--use-noise", default=False, type=bool)
    parser.add_argument("--downsample", default=False, type=bool)
    parser.add_argument("--sigma", default=0.0, type=float)
    parser.add_argument("--num-iter", default=1000, type=int)
    parser.add_argument("--LR", default=0.005, type=float)
    parser.add_argument("--experiment", default="base", type=str)
    parser.add_argument("--scale", default=8, type=int)
    main(**vars(parser.parse_args()))