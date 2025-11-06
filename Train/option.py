import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--angRes", type=int, default=8, help="angular resolution")
parser.add_argument("--patch_size", type=int, default=64, help="patch size")
parser.add_argument("--aperture_num", type=int, default=4, help = "aperture coding pattern num")
parser.add_argument("--light_kind_num", type=int, default=6, help = "augmentation light kind num")
parser.add_argument("--image_noise", type=float, default=0.005, help = "image noise")

parser.add_argument('--path_for_train', type=str, default='../data_for_training/')
parser.add_argument('--train_data_var', type=float, default=0.25)

parser.add_argument("--validation", type=bool,  default=False,  help="use validation data")
parser.add_argument('--path_for_validation', type=str, default='../LF_data/')

parser.add_argument('--path_save', type=str, default='./Dst/')
parser.add_argument("--use_pre_ckpt_for_train",   type=bool,  default=False, help="use pre model ckpt")

parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--lr', type=float, default=0.0001, help='initial learning rate')
parser.add_argument('--epoch', default=600, type=int, help='Epoch to run')
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--num_workers', type=int, default=2, help='num workers of the Data Loader')

# Flexible-tau model
parser.add_argument("--train_threshold_low", type=float, default=0.075, help="min. of threshold tau")
parser.add_argument("--train_threshold_high", type=float, default=0.3, help="max. of threshold tau")
parser.add_argument("--train_threshold_noise", type=float, default=0.021, help="pixel-level threshold noise")

# # Fixed-tau model
# parser.add_argument("--train_threshold_low", type=float, default=0.15, help="min. of threshold tau")
# parser.add_argument("--train_threshold_high", type=float, default=0.15, help="max. of threshold tau")
# parser.add_argument("--train_threshold_noise", type=float, default=0.021, help="pixel-level threshold noise")

parser.add_argument("--eps", type=float, default=0.01, help="log eps")

args = parser.parse_args()
