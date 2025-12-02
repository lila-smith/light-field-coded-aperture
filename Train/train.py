import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import os
import datetime
import time
from tqdm import tqdm
from PIL import Image

from model import *
from utils.utils import *
from utils.utils_datasets import TrainSetDataLoader, MultiValidSetDataLoader


def main(args):
    ''' Create Dir for Save'''
    _, log_dir, model_dir, mask_dir, val_dir = create_dir(args)

    ''' Logger '''
    logger = Logger(log_dir, args)
    start_time = time.time()
    date = datetime.datetime.today()
    year = "%d"%(date.year%100)
    month = "%02d"%date.month
    day = "%02d" %(date.day)
    timename = year+month+day
    logger.log_string("Training start time @@ %s\n"%str(datetime.datetime.today()))


    ''' Print Parameters '''
    logger.log_string('PARAMETER ...')
    logger.log_string(args)


    ''' CPU or Cuda'''
    device = torch.device(args.device)
    if 'cuda' in args.device:
        torch.cuda.set_device(device)


    ''' DATA Training LOADING '''
    logger.log_string('\nLoad Training Dataset ...')
    train_Dataset = TrainSetDataLoader(args)
    logger.log_string("The number of training data is: %d" % len(train_Dataset))
    train_loader = torch.utils.data.DataLoader(dataset=train_Dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=True, pin_memory=True)


    ''' DATA Validation LOADING '''
    if args.validation:
        logger.log_string('\nLoad Validation Dataset ...')
        valid_Names, valid_Loaders, length_of_valids = MultiValidSetDataLoader(args)
        logger.log_string("The number of validation data is: %d" % length_of_valids)


    ''' MODEL LOADING '''
    logger.log_string('\nModel Initial ...')
    view_point_num = args.angRes*args.angRes
    aperture_mask = ApertureMask(view_point_num, args.aperture_num).to(device)
    reconstruct = Reconstruct(view_point_num, args.aperture_num, 64).to(device)
    esim = DiffEventCam(args.train_threshold_low, args.train_threshold_high, args.train_threshold_noise, args.eps, device).to(device)

    # Physical limitations of masks
    aperture_mask.clip_mask()
    
    ''' Use fixed mask '''
    # aperture_mask.load_state_dict(torch.load("./Dst/ALL/model/epoch600_mask.pth"))
    # aperture_mask.requires_grad = False


    ''' Optimizer '''
    aperture_mask_optim = torch.optim.Adam(aperture_mask.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-08)
    reconstruct_optim = torch.optim.Adam(reconstruct.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-08)


    ''' Load Pre-Trained PTH '''
    if args.use_pre_ckpt_for_train == False:
        start_epoch = 0
        logger.log_string('Do not use pre-trained model')
    else:   # Unimplemented
        try:
            logger.log_string('Use pretrain model')
        except:
            logger.log_string('No existing model')
      
    cudnn.benchmark = True


    ''' TRAINING & VALIDATION '''
    logger.log_string('\nStart training...')
    psnr_list = []
    psnr_list_val = []
    psnr_list_val_idx = []
    for idx_epoch in range(start_epoch, args.epoch):
        logger.log_string("\n----Epoch:%03d/%03d Start----"%(idx_epoch+1, args.epoch))
        epoch_start_time = time.time()

        ''' Training '''
        loss_epoch_train, psnr_epoch_train = train(idx_epoch, train_loader, device, aperture_mask, reconstruct,  aperture_mask_optim, reconstruct_optim, esim, args)
        psnr_list.append(psnr_epoch_train)
        logger.log_string("@@@    Epoch:%03d    psnr:%.6f   mse:%.6f    @@@" %(idx_epoch+1, psnr_epoch_train, loss_epoch_train))


        ''' Save Mask '''
        save_mask_txt = str(mask_dir) + '/epoch%03d_mask.txt'%(idx_epoch + 1)
        f_mask = open(save_mask_txt, "w")
        for mask_num in range(args.aperture_num):
            f_mask.write("Mask num : %s\n" % (mask_num + 1))
            img_save = aperture_mask.get_mask(mask_num).to("cpu")
            img_save = img_save.reshape(args.angRes, args.angRes)
            f_mask.write("%s\n" % img_save)
            img_save = Image.fromarray(np.uint8(img_save * 255.0))
            img_save = img_save.resize((256,256), Image.NEAREST)
            img_save.save(str(mask_dir) + '/epoch%03d_mask%02d.png'%(idx_epoch + 1, mask_num + 1))
        f_mask.close()


        ''' Save PTH '''
        step = 20
        if (idx_epoch + 1)%step==0 or idx_epoch > args.epoch-step or idx_epoch == 0:
            save_model_path = str(model_dir) + '/epoch%03d_mask.pth'%(idx_epoch + 1)
            torch.save(aperture_mask.state_dict(), save_model_path)
            save_model_path = str(model_dir) + '/epoch%03d_reconstruct.pth'%(idx_epoch + 1)
            torch.save(reconstruct.state_dict(), save_model_path)
            logger.log_string('Saving the epoch_%03d model' % (idx_epoch + 1))


        ''' Validation '''
        if args.validation: 
            if (idx_epoch + 1)%step==0 or idx_epoch > args.epoch-step or idx_epoch == 0:
                with torch.no_grad():
                    ''' Create Excel for PSNR/SSIM '''
                    excel_file = ExcelFile()

                    psnr_validset = []
                    ssim_validset = []
                    for index, valid_name in enumerate(valid_Names):
                        valid_loader = valid_Loaders[index]

                        epoch_dir = val_dir.joinpath('VAL_epoch_%02d' % (idx_epoch + 1))
                        epoch_dir.mkdir(exist_ok=True)
                        save_dir = epoch_dir.joinpath(valid_name)
                        save_dir.mkdir(exist_ok=True)

                        psnr_iter_valid, ssim_iter_valid, LF_name = validation(valid_loader, device, aperture_mask, reconstruct, esim, save_dir, args, idx_epoch, save_image=False)
                        excel_file.write_sheet(valid_name, LF_name, psnr_iter_valid, ssim_iter_valid)

                        psnr_epoch_valid = float(np.array(psnr_iter_valid).mean())
                        ssim_epoch_valid = float(np.array(ssim_iter_valid).mean())

                        psnr_validset.append(psnr_epoch_valid)
                        ssim_validset.append(ssim_epoch_valid)
                        logger.log_string('The %dth validation on %s, psnr/ssim is %.2f/%.3f' % (idx_epoch + 1, valid_name, psnr_epoch_valid, ssim_epoch_valid))

                    psnr_mean_valid = float(np.array(psnr_validset).mean())
                    ssim_mean_valid = float(np.array(ssim_validset).mean())
                    logger.log_string('The mean psnr on validation sets is %.5f, mean ssim is %.5f'% (psnr_mean_valid, ssim_mean_valid))
                    excel_file.xlsx_file.save(str(epoch_dir) + '/evaluation.xls')
                    psnr_list_val.append(psnr_mean_valid)
                    psnr_list_val_idx.append(idx_epoch+1)


        ''' save graph '''
        """plt.figure()
        plt.plot(np.linspace(1, idx_epoch+1, len(psnr_list)), psnr_list, label = "Epoch PSNR Train")
        if args.validation:
            plt.plot(psnr_list_val_idx, psnr_list_val, label = "Epoch PSNR Validation")
        plt.legend()
        plt.grid(True)
        plt.title("PSNR graph")
        plt.xlabel("epoch")
        plt.ylabel("PSNR")
        fname = os.path.join(log_dir, "PSNR_graph.png")
        plt.savefig(fname)
        plt.clf()
        plt.close()
"""
        # ''' scheduler '''
        # scheduler.step()

        interval = int(time.time() - epoch_start_time)
        hour = int(interval/3600)
        interval -= hour*3600
        minute = int(interval/60)
        sec = interval - minute*60

        logger.log_string("Epoch %03d Execution time : %dh %2dmin %2dsec\n" %(idx_epoch+1, hour, minute, sec))
        logger.log_string('Epoch %03d End time  @@ %s\n\n'%(idx_epoch+1, str(datetime.datetime.today())))

    interval = int(time.time() - start_time)
    hour = int(interval/3600)
    interval -= hour*3600
    minute = int(interval/60)
    sec = interval - minute*60

    logger.log_string("Execution time : %dh %2dmin %2dsec\n" %(hour, minute, sec))
    logger.log_string('End time  @@ %s\n\n'%(str(datetime.datetime.today())))


def train(idx_epoch, train_loader, device, aperture_mask, reconstruct, aperture_mask_optim, reconstruct_optim, esim, args):

    ''' training one epoch '''
    loss_iter_train = []
    psnr_iter_train = []
    view_point_num = args.angRes*args.angRes
    patch_size = args.patch_size

    for idx_iter, (data) in tqdm(enumerate(train_loader), total=len(train_loader), ncols=70):

        data = data.to(device)
        if len(data) != args.batch_size:
            continue

        image_frame = torch.zeros(args.batch_size,1,patch_size,patch_size).to(device)
        event_stacks = torch.zeros(args.batch_size,args.aperture_num-1,patch_size,patch_size).to(device)

        temporal_images = aperture_mask(data, idx_epoch)/view_point_num
        
        '''image frame'''
        for t in range(args.aperture_num):
            image_frame += temporal_images[:,t:t+1,:,:]
        image_frame = image_frame/(args.aperture_num/2)
        noise = args.image_noise*torch.randn([args.batch_size, 1, patch_size, patch_size], dtype=torch.float32).to(device)
        noise_image_frame = image_frame + noise.float()

        '''event stacks'''
        threshold_rand = torch.rand(args.batch_size,1,1).to(device)
        for t in range(args.aperture_num-1):
            event_stacks[:,t,:,:] = esim(temporal_images[:,t,:,:], temporal_images[:,t+1,:,:],threshold_rand)
        event_num = torch.sum(torch.abs(event_stacks))
        event_stacks = event_stacks/8.0
    
        input = torch.cat([event_stacks, noise_image_frame],dim = 1)

        re_light_field = reconstruct(input)

        loss = F.mse_loss(re_light_field, data) #+ 0.00001*F.relu(event_num - 131130)

        aperture_mask.zero_grad()
        reconstruct.zero_grad()

        loss.backward()

        aperture_mask_optim.step()
        reconstruct_optim.step()

        #Physical limitations of masks
        aperture_mask.clip_mask()

        torch.cuda.empty_cache()

        loss_iter_train.append(loss.data.cpu())
        psnr_iter_train.append(10.0*np.log10(1.0/(loss.data.cpu())))

    loss_epoch_train = float(np.array(loss_iter_train).mean())
    psnr_epoch_train = float(np.array(psnr_iter_train).mean())

    return loss_epoch_train, psnr_epoch_train#, ssim_epoch_train


def validation(valid_loader, device, aperture_mask, reconstruct, esim, save_dir, args, idx_epoch, save_image=True):

    LF_iter_valid = []
    psnr_iter_valid = []
    ssim_iter_valid = []

    for idx_iter, (data, LF_name) in tqdm(enumerate(valid_loader), total=len(valid_loader), ncols=70):
        data = data.to(device)
        _, view_point_num, H, W = data.shape
        data = data.reshape(_, view_point_num, H, W, 1)
        ac_event_stacks = np.zeros([args.aperture_num-1, H, W, 1], np.float32)
        ac_image_frame = np.zeros([1, H, W, 1], np.float32)
        re_data = np.zeros([view_point_num, H, W, 1], np.float32)

        with torch.no_grad():
            image_frame = torch.zeros(1,1,H,W).to(device)
            event_stacks = torch.zeros(1,args.aperture_num-1,H,W).to(device)

            temporal_images = aperture_mask(data[..., 0], idx_epoch)/view_point_num

            '''image frame'''
            for t in range(args.aperture_num):
                image_frame += temporal_images[:,t:t+1,:,:]
            image_frame = image_frame/(args.aperture_num/2)
            noise = args.image_noise*torch.randn(image_frame[0].shape, dtype=torch.float32).to(device)
            noise_image_frame = image_frame + noise.float()

            '''event stacks'''
            threshold_rand = torch.rand(1,1,1).to(device)
            for t in range(args.aperture_num-1):
                event_stacks[:,t,:,:] = esim(temporal_images[:,t,:,:], temporal_images[:,t+1,:,:], threshold_rand)
            event_stacks = event_stacks/8.0

            input = torch.cat([event_stacks, noise_image_frame],dim = 1) 
            
            tmp_light_field = reconstruct(input)
            
            ac_event_stacks[..., 0] = event_stacks[0].to("cpu").numpy()
            ac_image_frame[..., 0] = noise_image_frame[0].to("cpu").numpy()
            re_data[..., 0] = tmp_light_field[0].to("cpu").numpy()
                
            re_data[re_data < 0.0]  = 0.0
            re_data[re_data > 1.0]  = 1.0

        ''' Save Original & Reconstructed LF '''
        gt_data = data[0].to("cpu").numpy()

        if save_image is True:
            save_dir_ = save_dir.joinpath(LF_name[0])
            save_dir_.mkdir(exist_ok=True)
            re_views_dir = save_dir_.joinpath('re_views')
            re_views_dir.mkdir(exist_ok=True)
            gt_views_dir = save_dir_.joinpath('gt_views')
            gt_views_dir.mkdir(exist_ok=True)

        gt_light_field = np.zeros([view_point_num, H, W, 1], np.uint8)
        re_light_field = np.zeros([view_point_num, H, W, 1], np.uint8)
        for t in range(view_point_num):
            gt_light_field[t] = np.uint8(gt_data[t]*255.0)
            re_light_field[t] = np.uint8(re_data[t]*255.0)

            if save_image is True:
                img_save_gt = Image.fromarray(gt_light_field[t,...,0])
                img_save_re = Image.fromarray(re_light_field[t,...,0])
                u = int(t%np.sqrt(view_point_num))
                v = int(t/np.sqrt(view_point_num))
                img_save_gt.save(str(gt_views_dir) + "/%02d_%02d.png" % (v, u))
                img_save_re.save(str(re_views_dir) + "/%02d_%02d.png" % (v, u))

        ''' Calculate PSNR & SSIM '''
        psnr, ssim, mse = cal_metrics(gt_light_field, re_light_field)
        ave_ssim = np.average(ssim)
        ave_mse = np.average(mse)
        # ave_psnr = np.average(psnr) # mse->psnr->ave_psnr
        ave_psnr = 10*np.log10(255.0**2/ave_mse) # mse->ave_mse->ave_psnr
        print("\n Data %s \tpsnr : %f \tssim : %f"%(LF_name[0], ave_psnr, ave_ssim))

        psnr_iter_valid.append(ave_psnr)
        ssim_iter_valid.append(ave_ssim)
        LF_iter_valid.append(LF_name[0])

        if save_image is True:
            '''Save PSNR heatmap'''
            fname = os.path.join(save_dir_, "%s_heatmap"%(LF_name[0]))
            create_heatmap(fname, psnr, vmax=38, vmin=23)

            acquired_img_dir = save_dir_.joinpath('acquired_img')
            acquired_img_dir.mkdir(exist_ok=True)
            
            '''Save event stacks'''
            for t in range(ac_event_stacks.shape[0]):
                event_stacks_save = vis_event(ac_event_stacks[t]*8, event_max_count=4, cbar=False)
                event_stacks_save.savefig(str(acquired_img_dir) + "/event_stack_%03d.png" % (t), bbox_inches = 'tight', pad_inches = 0)
                np.save(str(acquired_img_dir) + "/event_stack_%03d.npy" % (t), (ac_event_stacks[t]*8).astype(np.int8))

            '''Save image frame'''
            img_save = ac_image_frame[0]
            img_save[img_save < 0.0] = 0.0
            img_save[img_save > 1.0] = 1.0
            img_save = Image.fromarray(np.uint8(img_save[...,0] * 255.0))
            img_save.save(str(acquired_img_dir) + "/image_frame.png")

    return psnr_iter_valid, ssim_iter_valid, LF_iter_valid


if __name__ == '__main__':
    from option import args

    main(args)
