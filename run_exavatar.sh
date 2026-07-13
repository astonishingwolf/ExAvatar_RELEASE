SAM3D_CHECKPOINT_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt SAM3D_MHR_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt PYTHONPATH=thirdparty/sam-3d-body python Exavatar/avatar/main/train.py --subject_id jogging

SAM3D_CHECKPOINT_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt SAM3D_MHR_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt PYTHONPATH=thirdparty/sam-3d-body:thirdparty/ExAvatar_RELEASE/avatar python thirdparty/ExAvatar_RELEASE/avatar/main/train.py --subject_id jogging 


## jogging

# train
SAM3D_CHECKPOINT_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt SAM3D_MHR_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt PYTHONPATH=thirdparty/sam-3d-body:thirdparty/ExAvatar_RELEASE/avatar python thirdparty/ExAvatar_RELEASE/avatar/main/train.py --subject_id jogging --triplane_checkpoint expr/infer_sam3dgs/jogging/avatar_SAM3DAvatar-Triplane-Fix_PT_9000.pth --gslayer_checkpoint expr/SAM3DAvatar-Triplane-Fix/PT_9000.pth

SAM3D_CHECKPOINT_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt SAM3D_MHR_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt PYTHONPATH=thirdparty/sam-3d-body:thirdparty/ExAvatar_RELEASE/avatar python thirdparty/ExAvatar_RELEASE/avatar/main/animate_from_checkpoints.py --subject_id jogging --triplane_checkpoint expr/infer_sam3dgs/jogging/avatar_SAM3DAvatar-Triplane-Fix_PT_9000.pth --gslayer_checkpoint expr/SAM3DAvatar-Triplane-Fix/PT_9000.pth --motion_path /data1/datasets/NeuMan/preprocessed/NeuMan/jogging/sam3d/mhr_results.pth --output_dir expr/animate_jogging_epoch0


## phone: 5



# train
SAM3D_CHECKPOINT_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt SAM3D_MHR_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt PYTHONPATH=thirdparty/sam-3d-body:thirdparty/ExAvatar_RELEASE/avatar python thirdparty/ExAvatar_RELEASE/avatar/main/train.py --subject_id 5 --triplane_checkpoint expr/infer_sam3dgs_phone/5/avatar_SAM3DAvatar-Triplane_PT_500.pth --gslayer_checkpoint expr/SAM3DAvatar-Triplane/PT_500.pth

# animate
SAM3D_CHECKPOINT_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt SAM3D_MHR_PATH=thirdparty/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt PYTHONPATH=thirdparty/sam-3d-body:thirdparty/ExAvatar_RELEASE/avatar python thirdparty/ExAvatar_RELEASE/avatar/main/animate_from_checkpoints.py --subject_id 5 --triplane_checkpoint expr/infer_sam3dgs_phone/phone/avatar_SAM3DAvatar-Triplane_PT_500.pth --gslayer_checkpoint expr/SAM3DAvatar-Triplane/PT_500.pth --motion_path /data1/datasets/share_soham/phone-videos/processed/train/first_image.txt --output_dir expr/animate_phone_epoch0