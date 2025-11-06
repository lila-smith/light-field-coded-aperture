import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--angRes", type=int, default=8, help="angular resolution")
parser.add_argument("--aperture_num", type=int, default=4, help = "aperture coding pattern num")
parser.add_argument("--image_noise", type=float, default=0.005, help = "image noise")

parser.add_argument('--path_for_LF_data', type=str, default='../LF_data/')
parser.add_argument('--path_for_acquired_data', type=str, default='../Acquired_data/')
parser.add_argument('--path_save', type=str, default='./Flexible-tau_pretrained/')
parser.add_argument("--use_pre_ckpt_for_test", type=bool,  default=True,  help="use pre model ckpt")

parser.add_argument('--epoch', default=600, type=int, help='Epoch to run')
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--num_workers', type=int, default=2, help='num workers of the Data Loader')

# test threshold
parser.add_argument("--test_threshold", type=float, default=0.15, help="threshold tau")
parser.add_argument("--test_threshold_noise", type=float, default=0.021, help="pixel-level threshold noise")
parser.add_argument("--eps", type=float, default=0.01, help="log eps")

args = parser.parse_args()
