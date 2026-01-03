import argparse
import numpy as np
import cv2
from config import cfg
import torch
import torch.nn as nn
import json
import os
import os.path as osp
from utils.smpl_x import smpl_x
from utils.flame import flame
from glob import glob
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_axis_angle
from base import Trainer
from utils.vis import render_mesh
from pytorch3d.io import save_ply

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')

    args = parser.parse_args()
    assert args.subject_id, "Please set subject ID"
    return args

def rotation_6d_to_axis_angle(x):
    return matrix_to_axis_angle(rotation_6d_to_matrix(x))

def main():
    args = parse_args()
    cfg.set_args(args.subject_id)
    
    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model()
    
    # register initial flame parameters
    flame_params = {}
    for frame_idx in trainer.flame_params.keys():
        flame_params[frame_idx] = {}
        for key in ['root_pose', 'neck_pose', 'jaw_pose', 'leye_pose', 'reye_pose']:
            flame_params[frame_idx][key] = nn.Parameter(matrix_to_rotation_6d(axis_angle_to_matrix(trainer.flame_params[frame_idx][key].cuda())))
        flame_params[frame_idx]['expr'] = nn.Parameter(trainer.flame_params[frame_idx]['expr'].cuda())
        flame_params[frame_idx]['trans'] = nn.Parameter(trainer.flame_params[frame_idx]['trans'].cuda())
    flame_shape = nn.Parameter(trainer.flame_shape_param.float().cuda())

    # register initial smplx parameters
    smplx_params = {}
    for frame_idx in trainer.smplx_params.keys():
        smplx_params[frame_idx] = {}
        for key in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose']:
            smplx_params[frame_idx][key] = nn.Parameter(matrix_to_rotation_6d(axis_angle_to_matrix(trainer.smplx_params[frame_idx][key].cuda())))
        smplx_params[frame_idx]['jaw_pose'] = flame_params[frame_idx]['jaw_pose'] # share
        smplx_params[frame_idx]['leye_pose'] = flame_params[frame_idx]['leye_pose'] # share
        smplx_params[frame_idx]['reye_pose'] = flame_params[frame_idx]['reye_pose'] # share
        smplx_params[frame_idx]['expr'] = flame_params[frame_idx]['expr'] # share
        smplx_params[frame_idx]['trans'] = nn.Parameter(trainer.smplx_params[frame_idx]['trans'].cuda()) 
    smplx_shape = nn.Parameter(torch.zeros((smpl_x.shape_param_dim)).float().cuda())
    face_offset = nn.Parameter(torch.zeros((flame.vertex_num,3)).float().cuda())
    joint_offset = nn.Parameter(torch.zeros((smpl_x.joint['num'],3)).float().cuda())
    locator_offset = nn.Parameter(torch.zeros((smpl_x.joint['num'],3)).float().cuda())
    
    # Create output directory
    save_root_path = 'test_check'
    os.makedirs(save_root_path, exist_ok=True)
    
    # Track total iterations
    total_iterations = 0
    target_iterations = 100
    
    # Store all rendered images to save after 100 iterations
    all_rendered_images = []
    
    # Run for exactly 100 iterations
    for epoch in range(cfg.end_epoch):
        cfg.set_itr_opt_num(epoch)

        for itr_data, data in enumerate(trainer.batch_generator):
            batch_size = data['img_orig'].shape[0]

            for itr_opt in range(cfg.itr_opt_num):
                if total_iterations >= target_iterations:
                    break
                    
                cfg.set_stage(epoch, itr_opt)

                # optimizer
                if (epoch == 0) and (itr_opt == 0):
                    # smplx and flame root pose and translation
                    optimizable_params = []
                    for frame_idx in data['frame_idx']:
                        for key in ['root_pose', 'trans']:
                            optimizable_params.append(smplx_params[int(frame_idx)][key])
                        for key in ['root_pose', 'trans']:
                            optimizable_params.append(flame_params[int(frame_idx)][key])
                    trainer.get_optimizer(optimizable_params)
                elif ((epoch == 0) and (itr_opt == cfg.stage_itr[0])) or ((epoch > 0) and (itr_opt == 0)):
                    # all parameters
                    if epoch == (cfg.end_epoch - 1):
                        optimizable_params = [] # do not optimize shared parameters to make per-frame parameters consistent with the shared ones
                    else:
                        optimizable_params = [smplx_shape, flame_shape, face_offset, joint_offset, locator_offset] # all shared parameters
                    for frame_idx in data['frame_idx']:
                        for key in ['root_pose', 'body_pose', 'lhand_pose', 'rhand_pose', 'trans']: # jaw_pose, leye_pose, reye_pose, and expr is provided by flame_params
                            optimizable_params.append(smplx_params[int(frame_idx)][key])
                        for key in ['root_pose', 'neck_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expr', 'trans']:
                            optimizable_params.append(flame_params[int(frame_idx)][key])
                    trainer.get_optimizer(optimizable_params)

                # inputs
                smplx_inputs = {'shape': [smplx_shape for _ in range(batch_size)], 'face_offset': [face_offset for _ in range(batch_size)], 'joint_offset': [joint_offset for _ in range(batch_size)], 'locator_offset': [locator_offset for _ in range(batch_size)]}
                flame_inputs = {'shape': [flame_shape for _ in range(batch_size)]}
                for frame_idx in data['frame_idx']:
                    for key in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'trans']:
                        if key not in smplx_inputs:
                            smplx_inputs[key] = [smplx_params[int(frame_idx)][key]]
                        else:
                            smplx_inputs[key].append(smplx_params[int(frame_idx)][key])
                    for key in ['root_pose', 'neck_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expr', 'trans']:
                        if key not in flame_inputs:
                            flame_inputs[key] = [flame_params[int(frame_idx)][key]]
                        else:
                            flame_inputs[key].append(flame_params[int(frame_idx)][key])
                for key in smplx_inputs.keys():
                    smplx_inputs[key] = torch.stack(smplx_inputs[key])
                for key in flame_inputs.keys():
                    flame_inputs[key] = torch.stack(flame_inputs[key])

                # forward - return output to render after 100 iterations
                trainer.set_lr(itr_opt)
                trainer.optimizer.zero_grad()
                
                # Always return output when we're approaching 100 iterations
                return_output = (total_iterations + 1 >= target_iterations)
                loss, out = trainer.model(smplx_inputs, flame_inputs, data, return_output=return_output)
                loss = {k:loss[k].mean() for k in loss}
                
                # backward
                sum(loss[k] for k in loss).backward()
                trainer.optimizer.step()

                # log
                screen = [
                    'iteration %d/%d: epoch %d/%d itr_data %d/%d itr_opt %d/%d:' % (total_iterations + 1, target_iterations, epoch, cfg.end_epoch, itr_data, trainer.itr_per_epoch, itr_opt, cfg.itr_opt_num),
                    'lr: %g' % (trainer.get_lr()),
                    ]
                screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k,v in loss.items()]
                print(screen)
                
                total_iterations += 1
                
                # After 100 iterations, render and save all images
                if total_iterations == target_iterations and out is not None:
                    print(f"\nReached {target_iterations} iterations. Rendering and saving images to {save_root_path}...")
                    
                    smplx_mesh_cam = out['smplx_mesh_cam'].detach().cpu()
                    for i in range(batch_size):
                        frame_idx = int(data['frame_idx'][i])
                        
                        # render
                        render_smplx = render_mesh(
                            smplx_mesh_cam[i].numpy(), 
                            smpl_x.face, 
                            {
                                'focal': data['cam_param']['focal'][i].numpy(), 
                                'princpt': data['cam_param']['princpt'][i].numpy()
                            }, 
                            data['img_orig'][i].numpy()[:,:,::-1], 
                            1.0
                        )
                        
                        # Save rendered image
                        render_filename = f'{frame_idx}_smplx_iter{total_iterations}.jpg'
                        render_path = osp.join(save_root_path, render_filename)
                        cv2.imwrite(render_path, render_smplx)
                        print(f'Saved rendered image: {render_path}')
                        
                        # Also save original image for comparison
                        orig_filename = f'{frame_idx}_original.jpg'
                        orig_path = osp.join(save_root_path, orig_filename)
                        cv2.imwrite(orig_path, data['img_orig'][i].numpy()[:,:,::-1])
                        
                        # Save combined image (original + render side by side)
                        combined = np.concatenate((data['img_orig'][i].numpy()[:,:,::-1], render_smplx), axis=1)
                        combined_filename = f'{frame_idx}_combined_iter{total_iterations}.jpg'
                        combined_path = osp.join(save_root_path, combined_filename)
                        cv2.putText(combined, f'Iter: {total_iterations}', 
                                   (int(0.02*render_smplx.shape[1]), int(0.1*render_smplx.shape[0])), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, [51,51,255], 2, 2)
                        cv2.imwrite(combined_path, combined)
                        print(f'Saved combined image: {combined_path}')
                
                if total_iterations >= target_iterations:
                    break
                    
            if total_iterations >= target_iterations:
                break
                
        if total_iterations >= target_iterations:
            break
    
    print(f"\nCompleted {total_iterations} iterations. All rendered images saved to: {save_root_path}")


if __name__ == "__main__":
    main()

