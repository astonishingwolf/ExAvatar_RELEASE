import argparse
import os
from config import cfg
import torch
from base import Trainer
import matplotlib.pyplot as plt


def record_and_plot_loss(loss_history, loss, cur_itr, save_dir, plot_interval=500):
    """
    Record training loss and plot every plot_interval iterations.

    Args:
        loss_history: dict of lists to store loss values over time
        loss: dict of current loss values
        cur_itr: current iteration number
        save_dir: directory to save the plot
        plot_interval: how often to plot (default 500)
    """
    # Record current losses
    for k, v in loss.items():
        if k not in loss_history:
            loss_history[k] = []
        loss_history[k].append(v.detach().cpu().item())

    # Record total loss
    total_loss = sum(v.detach().cpu().item() for v in loss.values())
    if 'total' not in loss_history:
        loss_history['total'] = []
    loss_history['total'].append(total_loss)

    # Plot every plot_interval iterations
    if (cur_itr + 1) % plot_interval == 0 and cur_itr > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot individual losses
        ax1 = axes[0]
        for k, v in loss_history.items():
            if k != 'total':
                ax1.plot(v, label=k, alpha=0.8)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Loss')
        ax1.set_title('Individual Losses')
        ax1.legend(loc='upper right', fontsize=8)
        ax1.grid(True, alpha=0.3)

        # Plot total loss
        ax2 = axes[1]
        ax2.plot(loss_history['total'], label='total', color='red', linewidth=2)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Loss')
        ax2.set_title('Total Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(save_dir, 'loss_plot_iter.png')
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f'Loss plot saved to {plot_path}')

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--fit_pose_to_test', dest='fit_pose_to_test', action='store_true')
    parser.add_argument('--continue', dest='continue_train', action='store_true')
    parser.add_argument('--triplane_checkpoint', type=str, default=None, help='Path to triplane checkpoint (.pth)')
    parser.add_argument('--gslayer_checkpoint', type=str, default=None, help='Path to GSLayer checkpoint (.pth)')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory for checkpoints and test_check results. Will create output_dir/subject_id/ structure.')
    parser.add_argument('--dataset', type=str, default='NeuMan', choices=['NeuMan', 'Custom', 'AnimatableHuman'], help='Dataset type to use')
    parser.add_argument('--data_dir', type=str, default=None, help='Root directory containing subject data')

    args = parser.parse_args()
    assert args.subject_id, "Please set subject ID"
    return args

def main():
    args = parse_args()
    cfg.set_args(args.subject_id, args.fit_pose_to_test, args.continue_train,
                 output_dir=args.output_dir, dataset=args.dataset, data_dir=args.data_dir)

    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model()
    
    # Load pretrained checkpoints if provided
    if args.triplane_checkpoint or args.gslayer_checkpoint:
        if trainer.model is not None and hasattr(trainer.model.module, 'human_gaussian'):
            print(f"Loading pretrained checkpoints...")
            print(f"  Triplane: {args.triplane_checkpoint}")
            print(f"  GSLayer: {args.gslayer_checkpoint}")
            trainer.model.module.human_gaussian.load_pretrained_checkpoints(
                triplane_path=args.triplane_checkpoint,
                gslayer_checkpoint_path=args.gslayer_checkpoint
            )
        else:
            print("Warning: Model not initialized yet or human_gaussian not found, cannot load checkpoints.")
    
    # Initialize loss history for tracking and plotting
    loss_history = {}

    for epoch in range(trainer.start_epoch, cfg.end_epoch):
        trainer.tot_timer.tic()
        trainer.read_timer.tic()

        for itr, data in enumerate(trainer.batch_generator):
            trainer.read_timer.toc()
            trainer.gpu_timer.tic()
            
            # set stage
            cur_itr = epoch * len(trainer.batch_generator) + itr
            cfg.set_stage(cur_itr)

            # set learning rate
            tot_itr = cfg.end_epoch * len(trainer.batch_generator)
            trainer.set_lr(cur_itr, tot_itr)
           
            # forward
            trainer.optimizer.zero_grad()
            stats, loss = trainer.model(data, cur_itr, 'train')
            loss = {k:loss[k].mean() for k in loss}
 
            # record and plot loss every 500 iterations
            record_and_plot_loss(loss_history, loss, cur_itr, cfg.model_dir)

            # backward
            sum(loss[k] for k in loss).backward()

            # densify and prune scene Gaussians
            if (not cfg.fit_pose_to_test) and (cur_itr < cfg.densify_end_itr):
                with torch.no_grad():
                    stats['mean_2d_grad'] = torch.stack([x.grad.detach() if x.grad is not None else torch.zeros_like(x) for x in stats['mean_2d']])
                    stats.pop('mean_2d', None)
                    stats = {k: v for k,v in stats.items()}
                    trainer.model.module.adjust_gaussians(stats, trainer.model.module.scene_gaussian, cur_itr, trainer.optimizer)

            # update
            trainer.optimizer.step()
            
            # log
            trainer.gpu_timer.toc()
            if itr % 100 == 0:
                screen = [
                    'Epoch %d/%d itr %d/%d:' % (epoch, cfg.end_epoch, itr, trainer.itr_per_epoch),
                    'speed: %.2f(%.2fs r%.2f)s/itr' % (
                        trainer.tot_timer.average_time, trainer.gpu_timer.average_time, trainer.read_timer.average_time),
                    '%.2fh/epoch' % (trainer.tot_timer.average_time / 3600. * trainer.itr_per_epoch),
                    ]
                screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k,v in loss.items()]
                trainer.logger.info(' '.join(screen))

            trainer.tot_timer.toc()
            trainer.tot_timer.tic()
            trainer.read_timer.tic()
            cur_itr += 1

        # save model
        trainer.save_model({
            'epoch': epoch,
            'network': trainer.model.module.state_dict(),
            'optimizer': trainer.optimizer.state_dict(),
        }, epoch)
   
if __name__ == "__main__":
    main()
