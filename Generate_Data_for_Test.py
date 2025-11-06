import argparse
import os
import h5py
from pathlib import Path
import scipy.io as scio
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--angRes',         type=int,   default=8,             help='angular resolution')
    parser.add_argument('--mode',           type=int,   default=0,             help='0:y, 1:rgb, 2:y&rgb, 3:y&rgb&(rgb)')
    parser.add_argument('--data_for',       type=str,   default='test',        help='')
    parser.add_argument('--src_data_path',  type=str,   default='./datasets/', help='source data path')
    parser.add_argument('--save_data_path', type=str,   default='./',          help='save data path')

    return parser.parse_args()


def main(args):
    angRes = args.angRes

    ''' dir '''
    save_dir = Path(args.save_data_path + 'data_for_' + args.data_for)
    save_dir.mkdir(exist_ok=True)
    save_dir = save_dir.joinpath(str(angRes) + 'x' + str(angRes))
    save_dir.mkdir(exist_ok=True)

    src_datasets = os.listdir(args.src_data_path)
    src_datasets.sort()
    for index_dataset in range(len(src_datasets)):
        if src_datasets[index_dataset] not in ['EPFL', 'HCI_new', 'HCI_old', 'INRIA_Lytro', 'Stanford_Gantry']:
            continue
        idx_save = 0
        name_dataset = src_datasets[index_dataset]
        sub_save_dir = save_dir.joinpath(name_dataset)
        sub_save_dir.mkdir(exist_ok=True)

        src_sub_dataset = args.src_data_path + name_dataset + '/' + args.data_for + '/'
        for root, dirs, files in os.walk(src_sub_dataset):
            for file in files:
                idx_scene_save = 0
                print('Generating test data of Scene_%s in Dataset %s......\t' %(file, name_dataset))
                try:
                    data = h5py.File(root + file, 'r')
                    LF = np.array(data[('LF')]).transpose((4, 3, 2, 1, 0))
                except:
                    data = scio.loadmat(root + file)
                    LF = np.array(data['LF'])

                (U, V, H, W, _) = LF.shape
                H = H // 4 * 4
                W = W // 4 * 4

                # Extract central angRes * angRes views
                LF = LF[(U-angRes)//2:(U+angRes)//2, (V-angRes)//2:(V+angRes)//2, 0:H, 0:W, 0:3]
                LF = LF.astype('double')
                (U, V, H, W, _) = LF.shape

                idx_save = idx_save + 1
                idx_scene_save = idx_scene_save + 1
                LF_y = np.zeros((U*V, H, W),dtype='single')
                LF_r = np.zeros((U*V, H, W),dtype='single')
                LF_g = np.zeros((U*V, H, W),dtype='single')
                LF_b = np.zeros((U*V, H, W),dtype='single')
                LF_rgb = np.zeros((3, U*V, H, W),dtype='single')
                
                for u in range(U):
                    for v in range(V):
                        tmp_rgb = LF[u, v, :, :, :]
                        LF_r[u*U + v, :, :] = tmp_rgb[:,:,0]
                        LF_g[u*U + v, :, :] = tmp_rgb[:,:,1]
                        LF_b[u*U + v, :, :] = tmp_rgb[:,:,2]
                        LF_rgb[0, u*U + v, :, :] = tmp_rgb[:,:,0]
                        LF_rgb[1, u*U + v, :, :] = tmp_rgb[:,:,1]
                        LF_rgb[2, u*U + v, :, :] = tmp_rgb[:,:,2]

                        tmp_ycbcr = rgb2ycbcr(tmp_rgb)
                        LF_y[u*U + v, :, :] = tmp_ycbcr[:, :, 0]

                        pass
                    pass

                # save
                file_name = [str(sub_save_dir) + '/' + '%s' % file.split('.')[0] + '.h5']
                with h5py.File(file_name[0], 'w') as hf:
                    if args.mode == 0:
                        hf.create_dataset('LF_y', data=LF_y, dtype='single')
                    elif args.mode == 1:
                        hf.create_dataset('LF_r', data=LF_r, dtype='single')
                        hf.create_dataset('LF_g', data=LF_g, dtype='single')
                        hf.create_dataset('LF_b', data=LF_b, dtype='single')
                    elif args.mode == 2:
                        hf.create_dataset('LF_y', data=LF_y, dtype='single')
                        hf.create_dataset('LF_r', data=LF_r, dtype='single')
                        hf.create_dataset('LF_g', data=LF_g, dtype='single')
                        hf.create_dataset('LF_b', data=LF_b, dtype='single')
                    elif args.mode == 3:
                        hf.create_dataset('LF_y', data=LF_y, dtype='single')
                        hf.create_dataset('LF_r', data=LF_r, dtype='single')
                        hf.create_dataset('LF_g', data=LF_g, dtype='single')
                        hf.create_dataset('LF_b', data=LF_b, dtype='single')
                        hf.create_dataset('LF_rgb', data=LF_rgb, dtype='single')

                    hf.close()
                    pass

                print('%d test samples have been generated\n' % (idx_scene_save))
                pass
            pass
        pass
    pass


def rgb2ycbcr(x):
    y = np.zeros(x.shape, dtype='double')
    y[:,:,0] =  65.481 * x[:, :, 0] + 128.553 * x[:, :, 1] +  24.966 * x[:, :, 2] +  16.0
    y[:,:,1] = -37.797 * x[:, :, 0] -  74.203 * x[:, :, 1] + 112.000 * x[:, :, 2] + 128.0
    y[:,:,2] = 112.000 * x[:, :, 0] -  93.786 * x[:, :, 1] -  18.214 * x[:, :, 2] + 128.0

    y = y / 255.0
    return y



if __name__ == '__main__':
    args = parse_args()

    main(args)