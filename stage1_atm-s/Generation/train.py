
import os
import sys
import csv
import json
import random
import datetime
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eegdatasets import EEGDataset
from models.atms import ATMS
from image_projector import TextGuidedImageProjector

from encoder_utils import (
    train_encoder_epoch,
    evaluate_encoder as evaluate_val,
    stratified_condition_split,
)

class QwenTextDataset(Dataset):

    def __init__(self, dataset, feature_path, feature_key="text_object"):
        self.dataset = dataset
        payload = torch.load(
            feature_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(payload, dict) or feature_key not in payload:
            raise ValueError(
                f"Missing {feature_key} in {feature_path}; "
                f"available={list(payload) if isinstance(payload, dict) else type(payload)}"
            )
        features = payload[feature_key].float().contiguous()
        images = payload.get("image")
        if images is None or len(images) != len(features):
            raise ValueError(
                f"Qwen image/feature mismatch in {feature_path}: "
                f"{len(images) if images is not None else None} vs {len(features)}"
            )
        self.text_features = features
        self.img_features = dataset.img_features
        self.image_to_row = {}
        for row, image_path in enumerate(images):
            name = Path(str(image_path)).name
            if name in self.image_to_row:
                raise ValueError(f"Duplicate Qwen image basename: {name}")
            self.image_to_row[name] = row

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        items = list(self.dataset[index])
        image_path = items[4]
        row = self.image_to_row[Path(str(image_path)).name]
        items[3] = self.text_features[row]
        return tuple(items)

def load_channel_indices(path):
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        channels = payload
    elif isinstance(payload, dict) and "channels" in payload:
        channels = payload["channels"]
    else:
        raise ValueError(
            f"Channel file must contain a list or a 'channels' key: {path}"
        )
    channels = [int(index) for index in channels]
    if len(channels) != len(set(channels)):
        raise ValueError(f"Duplicate channels in {path}")
    if any(index < 0 or index >= 63 for index in channels):
        raise ValueError(f"Channel index outside 0..62 in {path}")
    return channels

def main():
    parser = argparse.ArgumentParser(
        description='Train ATMS encoder and text-guided image projector'
    )
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--img_dir_training', type=str, required=True,
                        help='Path to training images directory')
    parser.add_argument(
        '--img_dir_test',
        type=str,
        default=None,
        help='Accepted for command compatibility; training never reads test images.',
    )
    parser.add_argument('--output_dir', type=str, default='./outputs/benchmark')
    parser.add_argument('--model_save_dir', type=str, default='./models/benchmark')
    parser.add_argument('--features_dir', type=str, default=None,
                        help='Directory for CLIP feature cache. '
                             'Defaults to EEG_Image_decode/features/ (shared with Retrieval). '
                             'Set explicitly only when you want a different cache location.')
    parser.add_argument(
        '--text_features_path',
        type=str,
        default=None,
        help='Optional Qwen/caption text feature .pt file for per-image text.',
    )
    parser.add_argument(
        '--text_feature_key',
        type=str,
        default='text_object',
        help='Feature key inside --text_features_path.',
    )
    parser.add_argument(
        '--channel_file',
        type=str,
        default=None,
        help='JSON file with a channel list or a {"channels": [...]} mapping.',
    )
    parser.add_argument(
        '--projector_lr',
        type=float,
        default=3e-4,
        help='Learning rate for image_projector.',
    )
    parser.add_argument(
        '--projector_steps',
        type=int,
        default=1,
        help='Image-projector optimizer steps per training batch.',
    )
    parser.add_argument(
        '--projector_dropout',
        type=float,
        default=0.1,
        help='Dropout used by image_projector.',
    )
    parser.add_argument('--subject', type=str, default='sub-08')
    parser.add_argument('--total_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr_encoder', type=float, default=3e-4)
    parser.add_argument(
        '--loss_alpha',
        type=float,
        default=0.90,
        help='MSE weight; CLIP weight is 1 - loss_alpha. Default 0.90 means 9:1.',
    )
    parser.add_argument('--gpu', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='Fraction of training conditions held out for validation')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (epochs without val improvement)')
    parser.add_argument('--avg_trials', action='store_true',
                        help='Average the 4 trials per condition into one signal '
                             'before training (reduces noise, shrinks dataset 4x).')
    args = parser.parse_args()
    if args.total_epochs <= 0:
        parser.error('--total_epochs must be positive')
    if not 0 < args.val_ratio < 1:
        parser.error('--val_ratio must be in (0, 1)')
    if not 0 <= args.loss_alpha <= 1:
        parser.error('--loss_alpha must be in [0, 1]')
    if args.save_interval <= 0:
        parser.error('--save_interval must be positive')
    if args.patience <= 0:
        parser.error('--patience must be positive')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')
    sub = args.subject
    current_time = datetime.datetime.now().strftime("%m-%d_%H-%M")

    channels = load_channel_indices(args.channel_file)
    num_channels = len(channels) if channels is not None else 63
    print(f"EEG channels: {num_channels} / 63")

    full_train_dataset = EEGDataset(args.data_path,
                                    img_dir_training=args.img_dir_training,
                                    img_dir_test=args.img_dir_test,
                                    features_dir=args.features_dir,
                                    subjects=[sub], train=True,
                                    avg_trials=args.avg_trials,
                                    channels=channels)
    if args.text_features_path:
        full_train_dataset = QwenTextDataset(
            full_train_dataset,
            args.text_features_path,
            args.text_feature_key,
        )
        print(
            "Using per-image text features: "
            f"{args.text_features_path} [{args.text_feature_key}]"
        )
    img_features_all = full_train_dataset.img_features
    img_features_per_class = img_features_all[::10].clone()

    tpc = 1 if args.avg_trials else 4
    train_indices, val_indices = stratified_condition_split(
        n_classes=1654, conditions_per_class=10,
        trials_per_condition=tpc, val_ratio=args.val_ratio, seed=args.seed,
    )
    train_subset = Subset(full_train_dataset, train_indices)
    val_subset = Subset(full_train_dataset, val_indices)

    train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    print("=== Training Configuration ===")
    print(f"  Total epochs:    {args.total_epochs}")
    print(f"  Subject:         {sub}")
    print(f"  Train samples:   {len(train_indices)}  ({len(train_indices)/len(full_train_dataset)*100:.0f}%)")
    print(f"  Val samples:     {len(val_indices)}  ({len(val_indices)/len(full_train_dataset)*100:.0f}%)")
    print(f"  Early stopping:  patience = {args.patience} epochs")
    print(
        f"  Encoder loss:    {args.loss_alpha:.2f} * MSE + "
        f"{1 - args.loss_alpha:.2f} * CLIP"
    )
    print(f"========================")

    eeg_model = ATMS(num_channels=num_channels)
    eeg_model.to(device)
    encoder_optimizer = AdamW(eeg_model.parameters(), lr=args.lr_encoder)
    image_projector = TextGuidedImageProjector(
        embedding_dim=1024,
        hidden_dim=1024,
        dropout=args.projector_dropout,
    ).to(device)
    image_projector_optimizer = AdamW(
        image_projector.parameters(),
        lr=args.projector_lr,
    )

    encoder_save_dir = os.path.join(args.model_save_dir, 'encoder', sub, current_time)
    results_dir = os.path.join(args.output_dir, sub, current_time)
    os.makedirs(encoder_save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    results = []
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_encoder_epoch = 0
    patience_counter = 0

    for epoch in range(args.total_epochs):
        train_loss, train_acc = train_encoder_epoch(
            sub, eeg_model, train_loader, encoder_optimizer, device,
            img_features_per_class,
            loss_mode='generation', alpha=args.loss_alpha,
            image_projector=image_projector,
            image_projector_optimizer=image_projector_optimizer,
            image_projector_steps=args.projector_steps,
        )

        val_loss, val_acc = evaluate_val(
            sub, eeg_model, val_loader, device, img_features_per_class,
            k=200, loss_mode='generation', alpha=args.loss_alpha,
            image_projector=image_projector)

        epoch_results = {
            "epoch": epoch + 1,
            "train_loss": f"{train_loss:.4f}",
            "train_acc": f"{train_acc:.4f}",
            "val_loss": f"{val_loss:.4f}",
            "val_acc": f"{val_acc:.4f}",
        }
        results.append(epoch_results)
        print(f"[Encoder-only] Epoch {epoch+1}/{args.total_epochs} "
              f"| Train L={train_loss:.4f} A={train_acc:.4f} "
              f"| Val L={val_loss:.4f} A={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_encoder_epoch = epoch + 1
            patience_counter = 0
            torch.save(
                eeg_model.state_dict(),
                os.path.join(encoder_save_dir, 'best.pth'),
            )
            torch.save(
                image_projector.state_dict(),
                os.path.join(encoder_save_dir, 'image_projector.pth'),
            )
            print(
                f"  New best encoder: val_loss={best_val_loss:.4f} "
                f"acc={best_val_acc:.4f}"
            )
        else:
            patience_counter += 1

        if (epoch + 1) % args.save_interval == 0:
            torch.save(
                eeg_model.state_dict(),
                os.path.join(encoder_save_dir, f'{epoch+1}.pth'),
            )
            torch.save(
                image_projector.state_dict(),
                os.path.join(
                    encoder_save_dir,
                    f'image_projector_{epoch+1}.pth',
                ),
            )

        if patience_counter >= args.patience:
            print(
                f"\n[Early Stop] No encoder improvement for "
                f"{args.patience} epochs. "
                f"Best encoder epoch = {best_encoder_epoch}."
            )
            break

    best_encoder_path = os.path.join(encoder_save_dir, 'best.pth')
    if not os.path.exists(best_encoder_path):
        torch.save(eeg_model.state_dict(), best_encoder_path)
    best_projector_path = os.path.join(
        encoder_save_dir,
        'image_projector.pth',
    )
    if not os.path.exists(best_projector_path):
        torch.save(image_projector.state_dict(), best_projector_path)

    print(f"\n{'='*55}")
    print(f"Training finished at epoch {epoch+1}")
    print(f"Best encoder: epoch {best_encoder_epoch}  val_loss={best_val_loss:.4f}  val_acc={best_val_acc:.4f}")
    print(f"  Encoder: {best_encoder_path}")
    print(f"  Projector: {best_projector_path}")
    print(f"{'='*55}")

    results_file = os.path.join(results_dir, 'training_log.csv')
    with open(results_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Training log: {results_file}")

    info_path = os.path.join(results_dir, 'paths_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"encoder_path={best_encoder_path}\n")
        f.write(f"image_projector_path={best_projector_path}\n")
        f.write(f"subject={sub}\n")
        f.write(f"timestamp={current_time}\n")
        f.write(f"best_encoder_epoch={best_encoder_epoch}\n")
        f.write(f"best_val_loss={best_val_loss:.4f}\n")
        f.write(f"best_val_acc={best_val_acc:.4f}\n")
        f.write(f"num_channels={num_channels}\n")
        f.write(
            "channels="
            + (
                ",".join(str(index) for index in channels)
                if channels is not None
                else "all"
            )
            + "\n"
        )
    print(f"Paths info:   {info_path}")

if __name__ == '__main__':
    main()
