from argparse import ArgumentParser
import torch
from models.evaluator import *


"""
eval the CD model
"""

def main():
    parser = ArgumentParser()
    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
    parser.add_argument('--project_name', default='xx', type=str)
    parser.add_argument('--print_models', default=False, type=bool, help='print models')
    parser.add_argument('--num_workers', default=2, type=int)
    parser.add_argument('--dataset', default='CDDataset', type=str)
    parser.add_argument('--data_name', default='LEVIR', type=str)  
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--split', default="test", type=str)
    parser.add_argument('--img_size', default=1024, type=int)
    parser.add_argument('--n_class', default=2, type=int)
    parser.add_argument('--net_G', default='S3MambaWave', type=str, help='modelname')
    parser.add_argument('--checkpoint_name', default='best_ckpt.pt', type=str)
    parser.add_argument('--cfg', type=str,
                        default='/configs/vssm1/vssm_tiny_224_0229flex.yaml')
    parser.add_argument('--pretrained_weight_path', type=str,
                        default='/pretrained/vssm_tiny_0230_ckpt_epoch_262.pth')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
    args = parser.parse_args()
    utils.get_device(args)

    #  checkpoints dir
    args.checkpoint_dir = os.path.join('xx', args.project_name)

    #  visualize dir
    args.vis_dir = os.path.join('xx', args.project_name)
    os.makedirs(args.vis_dir, exist_ok=True)

    dataloader = utils.get_loader(args.data_name, img_size=args.img_size,
                                  batch_size=args.batch_size, is_train=False,
                                  split=args.split)
    model = CDEvaluatorMamba(args=args, dataloader=dataloader)
    model.eval_models(checkpoint_name=args.checkpoint_name)


if __name__ == '__main__':
    main()

