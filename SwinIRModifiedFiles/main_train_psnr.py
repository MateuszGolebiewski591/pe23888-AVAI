import os.path
import math
import argparse
import random
import numpy as np
import logging
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

from utils import utils_logger
from utils import utils_image as util
from utils import utils_option as option
from utils.utils_dist import get_dist_info, init_dist

from data.select_dataset import define_Dataset
from models.select_model import define_Model
import lpips
from skimage.metrics import structural_similarity
import csv


'''
# --------------------------------------------
# training code for MSRResNet
# --------------------------------------------
# Kai Zhang (cskaizhang@gmail.com)
# github: https://github.com/cszn/KAIR
# --------------------------------------------
# https://github.com/xinntao/BasicSR
# --------------------------------------------
'''

# Experiment settings
selected_images = ['0802', '0805', '0807']
noise_levels = [0.01, 0.03, 0.06, 0.1]
# CSV column structure
csv_fields = [
        'image',
        'method',
        'experiment',
        'noise_sigma',
        'scale_factor',
        'psnr',
        'ssim',
        'lpips'
]
    

base_csv = 'swinir_base.csv'
noisy_csv = 'swinir_noisy.csv'

def calculate_metrics(visuals, border, lpips_model, device):
    E_img = util.tensor2uint(visuals['E'])
    H_img = util.tensor2uint(visuals['H'])

    # PSNR
    psnr = util.calculate_psnr(E_img, H_img, border=border)

    # SSIM
    ssim = structural_similarity(E_img,H_img,channel_axis=2,data_range=255)

    E_tensor = visuals['E'].detach().float().clamp(0, 1)
    H_tensor = visuals['H'].detach().float().clamp(0, 1)
    
    E_tensor = E_tensor.unsqueeze(0)
    H_tensor = H_tensor.unsqueeze(0)

    E_tensor = E_tensor * 2 - 1
    H_tensor = H_tensor * 2 - 1

    with torch.no_grad():
        lpips_value = lpips_model(E_tensor.to(device),H_tensor.to(device)).item()

    return psnr, ssim, lpips_value

def save_result(csv_path, image, experiment, noise_sigma, scale,
                psnr, ssim, lpips_value):

    row = {
        'image': image,
        'method': 'SwinIR_downsampled',
        'experiment': experiment,
        'noise_sigma': noise_sigma,
        'scale_factor': scale,
        'psnr': psnr,
        'ssim': ssim,
        'lpips': lpips_value
    }
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, 'a', newline='') as file:
        writer = csv.DictWriter(
            file, 
            fieldnames=csv_fields
        )
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(row)

def main(json_path='options/train_msrresnet_psnr.json'):

    '''
    # ----------------------------------------
    # Step--1 (prepare opt)
    # ----------------------------------------
    '''

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default=json_path, help='Path to option JSON file.')
    parser.add_argument('--launcher', default='pytorch', help='job launcher')
    parser.add_argument('--local-rank', type=int, default=0)
    parser.add_argument('--dist', type=lambda x: x.lower() == 'true', default=False)

    args = parser.parse_args()

    opt = option.parse(args.opt, is_train=True)
    opt['dist'] = args.dist

    # ----------------------------------------
    # distributed settings
    # ----------------------------------------
    if opt['dist']:
        init_dist('pytorch')
    opt['rank'], opt['world_size'] = get_dist_info()

    if opt['rank'] == 0:
        util.mkdirs((path for key, path in opt['path'].items() if 'pretrained' not in key))

    # ----------------------------------------
    # update opt
    # ----------------------------------------
    # -->-->-->-->-->-->-->-->-->-->-->-->-->-
    init_iter_G, init_path_G = option.find_last_checkpoint(opt['path']['models'], net_type='G')
    init_iter_E, init_path_E = option.find_last_checkpoint(opt['path']['models'], net_type='E')
    opt['path']['pretrained_netG'] = init_path_G
    opt['path']['pretrained_netE'] = init_path_E
    init_iter_optimizerG, init_path_optimizerG = option.find_last_checkpoint(opt['path']['models'], net_type='optimizerG')
    opt['path']['pretrained_optimizerG'] = init_path_optimizerG
    current_step = max(init_iter_G, init_iter_E, init_iter_optimizerG)

    border = opt['scale']
    # --<--<--<--<--<--<--<--<--<--<--<--<--<-

    # ----------------------------------------
    # save opt to  a '../option.json' file
    # ----------------------------------------
    if opt['rank'] == 0:
        option.save(opt)

    # ----------------------------------------
    # return None for missing key
    # ----------------------------------------
    opt = option.dict_to_nonedict(opt)

    # ----------------------------------------
    # configure logger
    # ----------------------------------------
    if opt['rank'] == 0:
        logger_name = 'train'
        utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
        logger = logging.getLogger(logger_name)
        logger.info(option.dict2str(opt))

    # ----------------------------------------
    # seed
    # ----------------------------------------
    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    print('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    '''
    # ----------------------------------------
    # Step--2 (creat dataloader)
    # ----------------------------------------
    '''

    # ----------------------------------------
    # 1) create_dataset
    # 2) creat_dataloader for train and test
    # ----------------------------------------
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            if opt['rank'] == 0:
                logger.info('Number of train images: {:,d}, iters: {:,d}'.format(len(train_set), train_size))
            if opt['dist']:
                train_sampler = DistributedSampler(train_set, shuffle=dataset_opt['dataloader_shuffle'], drop_last=True, seed=seed)
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size']//opt['num_gpu'],
                                          shuffle=False,
                                          num_workers=dataset_opt['dataloader_num_workers']//opt['num_gpu'],
                                          drop_last=True,
                                          pin_memory=True,
                                          sampler=train_sampler)
            else:
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size'],
                                          shuffle=dataset_opt['dataloader_shuffle'],
                                          num_workers=dataset_opt['dataloader_num_workers'],
                                          drop_last=True,
                                          pin_memory=True)

        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=1,
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)

    '''
    # ----------------------------------------
    # Step--3 (initialize model)
    # ----------------------------------------
    '''

    model = define_Model(opt)
    model.init_train()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()

    # Create/overwrite the CSV files and write headers
    for csv_path in [base_csv, noisy_csv]:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()

    if opt['rank'] == 0:
        logger.info(model.info_network())
        logger.info(model.info_params())

    '''
    # ----------------------------------------
    # Step--4 (main training)
    # ----------------------------------------
    '''

    for epoch in range(100):  # keep running
        if opt['dist']:
            train_sampler.set_epoch(epoch + seed)

        for i, train_data in enumerate(train_loader):

            current_step += 1

            # -------------------------------
            # 1) update learning rate
            # -------------------------------
            model.update_learning_rate(current_step)

            # -------------------------------
            # 2) feed patch pairs
            # -------------------------------
            model.feed_data(train_data)

            # -------------------------------
            # 3) optimize parameters
            # -------------------------------
            model.optimize_parameters(current_step)

            # -------------------------------
            # 4) training information
            # -------------------------------
            if current_step % opt['train']['checkpoint_print'] == 0 and opt['rank'] == 0:
                logs = model.current_log()  # such as loss
                message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> '.format(epoch, current_step, model.current_learning_rate())
                for k, v in logs.items():  # merge log information into message
                    message += '{:s}: {:.3e} '.format(k, v)
                logger.info(message)

            # -------------------------------
            # 5) save model
            # -------------------------------
            if current_step % opt['train']['checkpoint_save'] == 0 and opt['rank'] == 0:
                logger.info('Saving the model.')
                model.save(current_step)

            # -------------------------------
            # 6) testing
            # -------------------------------
            if current_step % opt['train']['checkpoint_test'] == 0 and opt['rank'] == 0:

                avg_psnr = 0.0
                idx = 0

                for test_data in test_loader:
                    idx += 1
                    image_name_ext = os.path.basename(test_data['L_path'][0])
                    img_name, ext = os.path.splitext(image_name_ext)

                    img_dir = os.path.join(opt['path']['images'], img_name)
                    util.mkdir(img_dir)

                    model.feed_data(test_data)
                    model.test()

                    visuals = model.current_visuals()
                    E_img = util.tensor2uint(visuals['E'])
                    H_img = util.tensor2uint(visuals['H'])

                    # -----------------------
                    # save estimated image E
                    # -----------------------
                    save_img_path = os.path.join(img_dir, '{:s}_{:d}.png'.format(img_name, current_step))
                    util.imsave(E_img, save_img_path)

                    # -----------------------
                    # calculate PSNR
                    # -----------------------
                    current_psnr = util.calculate_psnr(E_img, H_img, border=border)

                    logger.info('{:->4d}--> {:>10s} | {:<4.2f}dB'.format(idx, image_name_ext, current_psnr))

                    avg_psnr += current_psnr

                avg_psnr = avg_psnr / idx

                # testing log
                logger.info('<epoch:{:3d}, iter:{:8,d}, Average PSNR : {:<.2f}dB\n'.format(epoch, current_step, avg_psnr))

    print("\nStarting evaluation")

    
    for test_data in test_loader:

        # Get image filename
        image_name_ext = os.path.basename(test_data['L_path'][0])
        image_name, _ = os.path.splitext(image_name_ext)
        image_name = image_name.replace('x8', '').replace('X8', '')


        print(f"\nEvaluating image {image_name}")

        # --------------------------------------------------
        # 1. Clean image
        # --------------------------------------------------

        model.feed_data(test_data)
        model.test()

        visuals = model.current_visuals()

        psnr, ssim, lpips_value = calculate_metrics(visuals, border, lpips_model, device)

        save_result(
            base_csv,
            image_name,
            'base_tuned',
            0,
            opt['scale'],
            psnr,
            ssim,
            lpips_value
        )

        print(f"Clean | PSNR: {psnr:.4f} | SSIM: {ssim:.4f} | LPIPS: {lpips_value:.4f}")

        # --------------------------------------------------
        # 2. Noisy images
        # --------------------------------------------------

        if image_name not in selected_images:
            continue

        original_lr = test_data['L']

        for sigma in noise_levels:

            noisy_test_data = dict(test_data)

            noisy_lr = (original_lr + torch.randn_like(original_lr) * sigma).clamp(0, 1)

            noisy_test_data['L'] = noisy_lr

            # Evaluate noisy input
            model.feed_data(noisy_test_data)
            model.test()

            visuals = model.current_visuals()

            psnr, ssim, lpips_value = calculate_metrics(visuals, border, lpips_model, device)

            save_result(
                noisy_csv,
                image_name,
                'noisy',
                sigma,
                opt['scale'],
                psnr,
                ssim,
                lpips_value
            )

            print(f"Noise {sigma:.2f} | PSNR: {psnr:.4f} | SSIM: {ssim:.4f} | LPIPS: {lpips_value:.4f}")

    print("\nEvaluation complete.")
    print(f"Clean results saved to: {base_csv}")
    print(f"Noisy results saved to: {noisy_csv}")

if __name__ == '__main__':
    main()
