# import torch
# import argparse
# import os
# import numpy as np
# import yaml
# import random
# from models.yolo import YOLOV1
# from tqdm import tqdm
# from dataset.voc import VOCDataset
# from torch.utils.data.dataloader import DataLoader
# from torch.optim.lr_scheduler import MultiStepLR
# from loss.yolov1_loss import YOLOV1Loss

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# if torch.backends.mps.is_available():
#     device = torch.device('mps')
#     print('Using mps')


# def collate_function(data):
#     return list(zip(*data))


# def train(args):
#     # Read the config file #
#     with open(args.config_path, 'r') as file:
#         try:
#             config = yaml.safe_load(file)
#         except yaml.YAMLError as exc:
#             print(exc)
#     print(config)
#     ########################

#     dataset_config = config['dataset_params']
#     model_config = config['model_params']
#     train_config = config['train_params']

#     seed = train_config['seed']
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     random.seed(seed)
#     if device == 'cuda':
#         torch.cuda.manual_seed_all(seed)

#     voc = VOCDataset('train',
#                      im_sets=dataset_config['train_im_sets'])
#     train_dataset = DataLoader(voc,
#                                batch_size=train_config['batch_size'],
#                                shuffle=True,
#                                collate_fn=collate_function)

#     yolo_model = YOLOV1(im_size=dataset_config['im_size'],
#                         num_classes=dataset_config['num_classes'],
#                         model_config=model_config)
#     yolo_model.train()
#     yolo_model.to(device)
#     if os.path.exists(os.path.join(train_config['task_name'],
#                                    train_config['ckpt_name'])):
#         print('Loading checkpoint as one exists')
#         yolo_model.load_state_dict(torch.load(
#             os.path.join(train_config['task_name'],
#                          train_config['ckpt_name']),
#             map_location=device))
#     if not os.path.exists(train_config['task_name']):
#         os.mkdir(train_config['task_name'])

#     optimizer = torch.optim.SGD(lr=train_config['lr'],
#                                 params=filter(lambda p: p.requires_grad,
#                                               yolo_model.parameters()),
#                                 weight_decay=5E-4,
#                                 momentum=0.9)

#     scheduler = MultiStepLR(optimizer, milestones=train_config['lr_steps'], gamma=0.5)
#     criterion = YOLOV1Loss()
#     acc_steps = train_config['acc_steps']
#     num_epochs = train_config['num_epochs']
#     steps = 0
#     for epoch_idx in range(num_epochs):
#         losses = []
#         optimizer.zero_grad()
#         for idx, (ims, targets, _) in enumerate(tqdm(train_dataset)):
#             yolo_targets = torch.cat([
#                 target['yolo_targets'].unsqueeze(0).float().to(device)
#                 for target in targets], dim=0)
#             im = torch.cat([im.unsqueeze(0).float().to(device) for im in ims], dim=0)
#             yolo_preds = yolo_model(im)
#             loss = criterion(yolo_preds, yolo_targets, use_sigmoid=model_config['use_sigmoid'])
#             loss = loss / acc_steps
#             loss.backward()
#             losses.append(loss.item())
#             if (idx + 1) % acc_steps == 0:
#                 optimizer.step()
#                 optimizer.zero_grad()
#             if steps % train_config['log_steps'] == 0:
#                 print('Loss : {:.4f}'.format(np.mean(losses)))
#             if torch.isnan(loss):
#                 print('Loss is becoming nan. Exiting')
#                 exit(0)
#             steps += 1
#         print('Finished epoch {}'.format(epoch_idx+1))
#         optimizer.step()
#         optimizer.zero_grad()
#         scheduler.step()
#         torch.save(yolo_model.state_dict(), os.path.join(train_config['task_name'],
#                                                          train_config['ckpt_name']))
#     print('Done Training...')


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description='Arguments for yolov1 training')
#     parser.add_argument('--config', dest='config_path',
#                         default='config/voc.yaml', type=str)
#     args = parser.parse_args()
#     train(args)

import torch
import argparse
import os
import numpy as np
import yaml
import random
from models.yolo import YOLOV1
from tqdm import tqdm
from dataset.voc import VOCDataset
from torch.utils.data.dataloader import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from loss.yolov1_loss import YOLOV1Loss
import copy  # Added for deep copying weights if needed in memory
from torch.utils.tensorboard.writer import SummaryWriter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if torch.backends.mps.is_available():
    device = torch.device('mps')
    print('Using mps')


def collate_function(data):
    return list(zip(*data))


def train(args):
    # Read the config file #
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)
    ########################

    dataset_config = config['dataset_params']
    model_config = config['model_params']
    train_config = config['train_params']

    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    voc = VOCDataset('train',
                     im_sets=dataset_config['train_im_sets'])
    train_dataset = DataLoader(voc,
                               batch_size=train_config['batch_size'],
                               shuffle=True,
                               collate_fn=collate_function)

    # 1. Initialize Model
    yolo_model = YOLOV1(im_size=dataset_config['im_size'],
                        num_classes=dataset_config['num_classes'],
                        model_config=model_config)
    yolo_model.train()
    yolo_model.to(device)

    writer = SummaryWriter(f"runs/{train_config['task_name']}")

    # 2. Initialize Optimizer and Scheduler
    optimizer = torch.optim.SGD(lr=train_config['lr'],
                                params=filter(lambda p: p.requires_grad,
                                              yolo_model.parameters()),
                                weight_decay=5E-4,
                                momentum=0.9)

    scheduler = MultiStepLR(optimizer, milestones=train_config['lr_steps'], gamma=0.5)

    # 3. Setup Checkpoint Loading
    start_epoch = 0
    steps = 0
    best_loss = float('inf')  # Initialize best loss to infinity
    
    ckpt_path = os.path.join(train_config['task_name'], train_config['ckpt_name'])
    best_ckpt_path = os.path.join(train_config['task_name'], 'best_' + train_config['ckpt_name'])

    if not os.path.exists(train_config['task_name']):
        os.mkdir(train_config['task_name'])

    if os.path.exists(ckpt_path):
        print(f'Loading checkpoint from {ckpt_path}')
        checkpoint = torch.load(ckpt_path, map_location=device)
        
        yolo_model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        steps = checkpoint.get('steps', 0)
        best_loss = checkpoint.get('best_loss', float('inf')) # Load previous best loss
        
        print(f'Successfully loaded checkpoint. Resuming from epoch {start_epoch}, Best Loss: {best_loss:.4f}')

    criterion = YOLOV1Loss()
    acc_steps = train_config['acc_steps']
    num_epochs = train_config['num_epochs']
    
    for epoch_idx in range(start_epoch, num_epochs):
        losses = []
        optimizer.zero_grad()
        
        # Training Loop
        for idx, (ims, targets, _) in enumerate(tqdm(train_dataset)):
            yolo_targets = torch.cat([
                target['yolo_targets'].unsqueeze(0).float().to(device)
                for target in targets], dim=0)
            im = torch.cat([im.unsqueeze(0).float().to(device) for im in ims], dim=0)
            yolo_preds = yolo_model(im)
            loss = criterion(yolo_preds, yolo_targets, use_sigmoid=model_config['use_sigmoid'])
            loss = loss / acc_steps
            loss.backward()
            writer.add_scalar('Train/Loss_Step', loss.item(), steps)
            losses.append(loss.item())
            
            if (idx + 1) % acc_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            if steps % train_config['log_steps'] == 0:
                print('Step Loss : {:.4f}'.format(np.mean(losses)))
            if torch.isnan(loss):
                print('Loss is becoming nan. Exiting')
                exit(0)
            steps += 1
            
        epoch_avg_loss = np.mean(losses)
        print('Finished epoch {}, Average Loss: {:.4f}'.format(epoch_idx+1, epoch_avg_loss))
        
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        
        # 4. Prepare Checkpoint Dictionary
        checkpoint_dict = {
            'epoch': epoch_idx,
            'model_state_dict': yolo_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'steps': steps,
            'best_loss': best_loss # Save the best_loss for continuity
        }

        # 5. Save "Latest" Checkpoint (Always overwrites)
        torch.save(checkpoint_dict, ckpt_path)
        print(f'Latest checkpoint saved to {ckpt_path}')

        # 6. Save "Best" Checkpoint (Conditional)
        if epoch_avg_loss < best_loss:
            print(f'New best model found! (Loss: {epoch_avg_loss:.4f} < {best_loss:.4f})')
            best_loss = epoch_avg_loss
            checkpoint_dict['best_loss'] = best_loss # Update dict with new best
            torch.save(checkpoint_dict, best_ckpt_path)
            print(f'Best checkpoint saved to {best_ckpt_path}')
    writer.close()  
    print('Done Training...')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for yolov1 training')
    parser.add_argument('--config', dest='config_path',
                        default='config/voc.yaml', type=str)
    args = parser.parse_args()
    train(args)