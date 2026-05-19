from argparse import ArgumentParser
import torch
from models.evaluator import CDEvaluatorMamba
from models.trainer import *


"""
the main function for training the CD networks
"""


def train(args):
    dataloaders = utils.get_loaders(args)
    model = CDTrainerMamba(args=args, dataloaders=dataloaders)
    model.train_models()


def mytest(args):
    from models.evaluator import CDEvaluator
    dataloader = utils.get_loader(args.data_name, img_size=args.img_size,
                                  batch_size=args.batch_size, is_train=False,
                                  split='test')
    model = CDEvaluatorMamba(args=args, dataloader=dataloader)

    model.eval_models()

if __name__ == '__main__':
    parser = ArgumentParser()

    
    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
    parser.add_argument('--project_name', default='xx', type=str)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--dataset', default='CDDataset', type=str)
    parser.add_argument('--data_name', default='SYSU-CD', type=str) # GZCD LEVIR WHU DSIFN SYSU-CD
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--split', default="train", type=str)
    parser.add_argument('--split_val', default="val", type=str)
    parser.add_argument('--img_size', default=256, type=int)
    parser.add_argument('--n_class', default=2, type=int)
    parser.add_argument('--net_G', default='S3MambaWave', type=str,
                        help='model name')
    parser.add_argument('--loss', default='ce', type=str, help='ce, ce_dice, ce_n3c, ce_lovasz, ce_75lovasz, lovasz')

    # adamW optim
    parser.add_argument('--max_epochs', default=50, type=int)
    parser.add_argument('--optimizer', default='adamw', type=str)
    parser.add_argument('--lr', default=0.0001, type=float)
    parser.add_argument('--lr_policy', default='linear', type=str,
                        help='linear | step')
    parser.add_argument('--lr_decay_iters', default=50, type=int)
    # --------------------------------------------------------------------------------

    parser.add_argument('--cfg', type=str, default='yourDir/configs/vssm1/vssm_tiny_224_0229flex.yaml')
    parser.add_argument('--pretrained_weight_path', type=str, default='yourDir/pretrained/vssm_tiny_0230_ckpt_epoch_262.pth')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
    args = parser.parse_args()
    
    utils.get_device(args)

    #  checkpoints dir
    args.checkpoint_dir = os.path.join('Workdir/', args.project_name)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    #  visualize dir
    args.vis_dir = os.path.join('vis', args.project_name)
    os.makedirs(args.vis_dir, exist_ok=True)
    train(args)
    mytest(args)
