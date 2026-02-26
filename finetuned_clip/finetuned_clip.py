import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
from PIL import Image, ImageEnhance, ImageFilter
import torch.cuda.amp as amp
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, 
                             confusion_matrix, roc_auc_score, classification_report)
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class Config:
    clip_model_name = "openai/clip-vit-base-patch32"
    hidden_size = 512
    fusion_hidden_size = 256
    dropout_rate = 0.4
    batch_size = 24
    learning_rate = 1e-4
    clip_learning_rate = 5e-6  # Lower LR for fine-tuning CLIP
    num_epochs = 25
    use_amp = True
    num_workers = 4
    gradient_accumulation_steps = 2
    
    freeze_clip = False  # for fine-tuning
    fine_tune_layers = "all"  # Options: "all", "last_n_layers", "encoder_only"
    num_layers_to_finetune = 6  # Ifyour using "last_n_layers"
    
    use_class_balancing = True
    use_focal_loss = True
    focal_loss_gamma = 2.5
    focal_loss_alpha = 0.75
    use_augmentation = True
    augmentation_prob = 0.4
    
    early_stopping_patience = 7
    
    fusion_type = "late_fusion"

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.5, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = nn.BCEWithLogitsLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-BCE_loss)
        
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        F_loss = alpha_t * (1 - pt) ** self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        return F_loss

class ImageAugmentation:

    def __init__(self, prob=0.5):
        self.prob = prob
        
    def __call__(self, image):
        if torch.rand(1).item() < self.prob:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(0.7 + 0.6 * torch.rand(1).item())
            
        if torch.rand(1).item() < self.prob:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(0.7 + 0.6 * torch.rand(1).item())
            
        if torch.rand(1).item() < self.prob:
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(0.8 + 0.4 * torch.rand(1).item())
            
        if torch.rand(1).item() < self.prob / 2:
            image = image.filter(ImageFilter.GaussianBlur(radius=1))
            
        return image

class MultimodalDataset(Dataset):
    def __init__(self, dataframe, tokenizer, processor, base_dir, 
                 config=None, is_train=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.processor = processor
        self.base_dir = base_dir
        self.config = config
        self.is_train = is_train
        self.augmentor = ImageAugmentation(prob=config.augmentation_prob) if \
                        is_train and config.use_augmentation else None
        
        self.texts = dataframe['ad_text'].tolist()
        self.image_paths = [os.path.join(base_dir, path) 
                           for path in dataframe['image_path'].tolist()]
        self.labels = dataframe['final_label'].values
        
        self.text_labels = dataframe['text_label'].values
        self.image_labels = dataframe['image_label'].values
        
        self.blank_image = Image.new('RGB', (224, 224), color='black')
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        text_inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            padding='max_length', 
            truncation=True, 
            max_length=77
        )
        text_inputs = {k: v.squeeze(0) for k, v in text_inputs.items()}
        
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.is_train and self.augmentor:
                image = self.augmentor(image)
            if image.size != (224, 224):
                image = image.resize((224, 224))
        except (IOError, OSError):
            image = self.blank_image
        
        image_inputs = self.processor(images=image, return_tensors="pt")
        image_inputs = {k: v.squeeze(0) for k, v in image_inputs.items()}
        
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        text_label = self.text_labels[idx]
        image_label = self.image_labels[idx]
        
        return text_inputs, image_inputs, label, text_label, image_label

class FineTunedLateFusionModel(nn.Module):
    def __init__(self, config):
        super(FineTunedLateFusionModel, self).__init__()
        self.clip_model = CLIPModel.from_pretrained(config.clip_model_name)
        
        if config.freeze_clip:
            for param in self.clip_model.parameters():
                param.requires_grad = False
        elif config.fine_tune_layers == "last_n_layers":
            # Freeze all first, then unfreeze last N layers
            for param in self.clip_model.parameters():
                param.requires_grad = False
            
            # Unfreeze last N layers of vision and text encoders
            vision_layers = self.clip_model.vision_model.encoder.layers
            text_layers = self.clip_model.text_model.encoder.layers
            
            n = config.num_layers_to_finetune
            for layer in vision_layers[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True
            
            for layer in text_layers[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True
            
            print(f"Fine-tuning last {n} layers of CLIP encoders")
        else:
            # Fine-tune all CLIP parameters
            for param in self.clip_model.parameters():
                param.requires_grad = True
            print("Fine-tuning ALL CLIP parameters")
        
        self.text_branch = nn.Sequential(
            nn.Linear(512, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate)
        )
        
        self.image_branch = nn.Sequential(
            nn.Linear(512, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate)
        )
        
        # Fusion layer (same as before)
        self.fusion = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.fusion_hidden_size),
            nn.LayerNorm(config.fusion_hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.fusion_hidden_size, config.fusion_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate / 2),
            nn.Linear(config.fusion_hidden_size // 2, 1)
        )
        
    def forward(self, text_inputs, image_inputs):
        # Extract CLIP features (now with gradients if fine-tuning)
        text_features = self.clip_model.get_text_features(
            input_ids=text_inputs['input_ids'],
            attention_mask=text_inputs['attention_mask']
        )
        image_features = self.clip_model.get_image_features(
            pixel_values=image_inputs['pixel_values']
        )
        
        text_out = self.text_branch(text_features)
        image_out = self.image_branch(image_features)
        
        # Concatenate and fuse
        combined = torch.cat([text_out, image_out], dim=1)
        logits = self.fusion(combined)
        
        return logits.squeeze()


def create_weighted_sampler(labels):
    class_counts = Counter(labels.numpy())
    total_count = len(labels)
    
    class_weights = {
        cls: total_count / (len(class_counts) * count) 
        for cls, count in class_counts.items()
    }
    
    sample_weights = [class_weights[cls] for cls in labels.numpy()]
    sampler = WeightedRandomSampler(
        sample_weights, 
        len(sample_weights),
        replacement=True
    )
    return sampler

def compute_class_weights(labels):
    class_weights = compute_class_weight(
        'balanced', 
        classes=np.unique(labels), 
        y=labels.numpy()
    )
    return torch.tensor(class_weights, dtype=torch.float32)

def evaluate_model(model, data_loader):
    model.eval()
    preds, probs_list, labels_list = [], [], []
    
    with torch.no_grad():
        for batch in data_loader:
            text_inputs, image_inputs, labels, _, _ = batch
            
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
            
            logits = model(text_inputs, image_inputs)
            probs = torch.sigmoid(logits)
            
            probs_numpy = probs.cpu().numpy()
            preds_numpy = (probs > 0.5).cpu().numpy()
            
            if probs_numpy.ndim == 0:
                probs_list.append(probs_numpy.item())
                preds.append(int(preds_numpy.item()))
            else:
                probs_list.extend(probs_numpy.tolist())
                preds.extend(preds_numpy.astype(int).tolist())
            
            labels_list.extend(labels.numpy().tolist())
    
    probs_array = np.array(probs_list)
    labels_array = np.array(labels_list)
    preds_array = np.array(preds)
    
    acc = accuracy_score(labels_array, preds_array)
    f1 = f1_score(labels_array, preds_array, zero_division=0)
    f1_macro = f1_score(labels_array, preds_array, average='macro', zero_division=0)
    precision = precision_score(labels_array, preds_array, zero_division=0)
    recall = recall_score(labels_array, preds_array, zero_division=0)
    
    if len(np.unique(labels_array)) > 1:
        auc = roc_auc_score(labels_array, probs_array)
    else:
        auc = 0.5
    
    return acc, f1, f1_macro, precision, recall, auc

def train_model(model, train_loader, val_loader, config, class_weights=None):
    model.to(device)
    
    if config.use_focal_loss:
        criterion = FocalLoss(
            alpha=config.focal_loss_alpha, 
            gamma=config.focal_loss_gamma
        )
    else:
        pos_weight = class_weights[1] if class_weights is not None else None
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    clip_params = []
    fusion_params = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'clip_model' in name:
                clip_params.append(param)
            else:
                fusion_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': clip_params, 'lr': config.clip_learning_rate},  # Lower LR for CLIP
        {'params': fusion_params, 'lr': config.learning_rate}       # Higher LR for fusion layers
    ], weight_decay=0.01)
    
    print(f"\nOptimizer setup:")
    print(f"  CLIP parameters: {len(clip_params)} params with LR={config.clip_learning_rate}")
    print(f"  Fusion parameters: {len(fusion_params)} params with LR={config.learning_rate}")
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    scaler = amp.GradScaler(enabled=config.use_amp)
    
    print(f"TRAINING FINE-TUNED MULTIMODAL FUSION MODEL")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
    
    best_val_f1_macro = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(config.num_epochs):
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        optimizer.zero_grad()
        
        for i, batch in enumerate(train_loader):
            text_inputs, image_inputs, labels, _, _ = batch
            
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
            labels = labels.to(device)
            
            with amp.autocast(enabled=config.use_amp):
                logits = model(text_inputs, image_inputs)
                loss = criterion(logits, labels) / config.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % config.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_loss += loss.item() * config.gradient_accumulation_steps
            
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                train_preds.extend((probs > 0.5).cpu().numpy())
                train_labels.extend(labels.cpu().numpy())
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1_macro = f1_score(train_labels, train_preds, average='macro', zero_division=0)
        
        val_acc, val_f1, val_f1_macro, val_prec, val_rec, val_auc = evaluate_model(model, val_loader)
        
        scheduler.step(val_f1_macro)
        
        clip_lr = optimizer.param_groups[0]['lr']
        fusion_lr = optimizer.param_groups[1]['lr']
        
        print(f"\nEpoch {epoch+1}/{config.num_epochs}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1-Macro: {train_f1_macro:.4f}")
        print(f"  Val   - Acc: {val_acc:.4f}, Prec: {val_prec:.4f}, Rec: {val_rec:.4f}")
        print(f"          F1: {val_f1:.4f}, F1-Macro: {val_f1_macro:.4f}, AUC: {val_auc:.4f}")
        print(f"  LR    - CLIP: {clip_lr:.2e}, Fusion: {fusion_lr:.2e}")
        
        if val_f1_macro > best_val_f1_macro:
            best_val_f1_macro = val_f1_macro
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            print(f"  ✓ New best F1-Macro: {best_val_f1_macro:.4f}")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{config.early_stopping_patience}")
            
            if patience_counter >= config.early_stopping_patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✓ Loaded best model with F1-Macro: {best_val_f1_macro:.4f}")
    
    return model


def test_model_comprehensive(model, test_loader):
    model.eval()
    preds, probs_list, true_labels = [], [], []
    text_labels, image_labels = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            text_inputs, image_inputs, labels, text_label, image_label = batch
            
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
            
            logits = model(text_inputs, image_inputs)
            probs = torch.sigmoid(logits)
            
            probs_numpy = probs.cpu().numpy()
            preds_numpy = (probs > 0.5).cpu().numpy()

            if probs_numpy.ndim == 0:
                probs_list.append(probs_numpy.item())
                preds.append(int(preds_numpy.item()))
            else:
                probs_list.extend(probs_numpy.tolist())
                preds.extend(preds_numpy.astype(int).tolist())
            
            true_labels.extend(labels.numpy().tolist())
            text_labels.extend(text_label.numpy().tolist())
            image_labels.extend(image_label.numpy().tolist())
    
    probs_array = np.array(probs_list)
    true_labels_array = np.array(true_labels)
    preds_array = np.array(preds)
    
    accuracy = accuracy_score(true_labels_array, preds_array)
    precision = precision_score(true_labels_array, preds_array, zero_division=0)
    recall = recall_score(true_labels_array, preds_array, zero_division=0)
    f1_binary = f1_score(true_labels_array, preds_array, zero_division=0)
    f1_macro = f1_score(true_labels_array, preds_array, average='macro', zero_division=0)
    f1_weighted = f1_score(true_labels_array, preds_array, average='weighted', zero_division=0)
    precision_macro = precision_score(true_labels_array, preds_array, average='macro', zero_division=0)
    recall_macro = recall_score(true_labels_array, preds_array, average='macro', zero_division=0)
    auc = roc_auc_score(true_labels_array, probs_array)
    print(f"FINE-TUNED MULTIMODAL FUSION MODEL - TEST RESULTS")
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  F1 Binary:        {f1_binary:.4f}")
    print(f"  F1 Macro:         {f1_macro:.4f}")
    print(f"  F1 Weighted:      {f1_weighted:.4f}")
    print(f"  Precision Binary: {precision:.4f}")
    print(f"  Precision Macro:  {precision_macro:.4f}")
    print(f"  Recall Binary:    {recall:.4f}")
    print(f"  Recall Macro:     {recall_macro:.4f}")
    
    print(f"\n AUC-ROC:         {auc:.4f}")
    
    cm = confusion_matrix(true_labels_array, preds_array)
    print(f"\n CONFUSION MATRIX:")
    print(f"                 Predicted")
    print(f"                 NOT-CB  CLICKBAIT")
    print(f"  Actual NOT-CB    {cm[0,0]:<6}  {cm[0,1]:<6}")
    print(f"  Actual CB        {cm[1,0]:<6}  {cm[1,1]:<6}")
    print(classification_report(true_labels_array, preds_array, 
                               target_names=['NOT-CLICKBAIT', 'CLICKBAIT']))
    
    return accuracy, precision, recall, f1_binary, f1_macro, f1_weighted, auc
if __name__ == "__main__":
    base_dir = os.getcwd()
    config = Config()
    model_path = 'clip_finetuned_fusion.pth'
    
    test_df = pd.read_csv('dataset_splits/test_data.csv')
    
    print("FINE-TUNED CLIP FUSION MODEL - INFERENCE/TRAINING")
    model_exists = os.path.exists(model_path)
    
    if model_exists:
        print(f"\nFound existing model: {model_path}")
        print("Loading model for inference on test set...")
        
        tokenizer = CLIPTokenizer.from_pretrained(config.clip_model_name)
        processor = CLIPProcessor.from_pretrained(config.clip_model_name)
        
        test_dataset = MultimodalDataset(test_df, tokenizer, processor, base_dir, 
                                        config=config)
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True
        )
        
        model = FineTunedLateFusionModel(config)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        print("Model loaded successfully!")
        
        print("\nRunning inference on test set...")
        acc, prec, rec, f1_bin, f1_macro, f1_weighted, auc = \
            test_model_comprehensive(model, test_loader)
        
        results_df = pd.DataFrame({
            'Model': ['CLIP_FineTuned_Fusion'],
            'Accuracy': [acc],
            'Precision': [prec],
            'Recall': [rec],
            'F1_Binary': [f1_bin],
            'F1_Macro': [f1_macro],
            'F1_Weighted': [f1_weighted],
            'AUC': [auc]
        })
        results_df.to_csv('clip_finetuned_results.csv', index=False)
        print("\nResults saved to: clip_finetuned_results.csv")
        
    else:
        print(f"\nNo existing model found at: {model_path}")
        
        user_input = input("\nDo you want to train a new model? (yes/no): ").strip().lower()
        
        if user_input in ['yes', 'y']:
            print("\nStarting model training...")
            
            # Load training and validation data
            train_df = pd.read_csv('dataset_splits/train_data.csv')
            val_df = pd.read_csv('dataset_splits/val_data.csv')
            
            print(f"Train size: {len(train_df)}")
            print(f"Val size:   {len(val_df)}")
            print(f"Test size:  {len(test_df)}")
            
            train_dist = train_df['final_label'].value_counts()
            print(f"\nTrain Class Distribution:")
            print(f"  NOT-CLICKBAIT (0): {train_dist.get(0, 0)} ({train_dist.get(0, 0)/len(train_df)*100:.2f}%)")
            print(f"  CLICKBAIT (1):     {train_dist.get(1, 0)} ({train_dist.get(1, 0)/len(train_df)*100:.2f}%)")
            
            if config.use_class_balancing:
                class_weights = compute_class_weights(torch.tensor(train_df['final_label'].values))
                print(f"\nClass weights: {class_weights.tolist()}")
            else:
                class_weights = None
            
            tokenizer = CLIPTokenizer.from_pretrained(config.clip_model_name)
            processor = CLIPProcessor.from_pretrained(config.clip_model_name)
            
            train_dataset = MultimodalDataset(train_df, tokenizer, processor, base_dir, 
                                             config=config, is_train=True)
            val_dataset = MultimodalDataset(val_df, tokenizer, processor, base_dir, 
                                           config=config)
            test_dataset = MultimodalDataset(test_df, tokenizer, processor, base_dir, 
                                            config=config)
            
            train_sampler = create_weighted_sampler(
                torch.tensor(train_df['final_label'].values)
            ) if config.use_class_balancing else None
            
            train_loader = DataLoader(
                train_dataset, 
                batch_size=config.batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                num_workers=config.num_workers,
                pin_memory=True,
                drop_last=True
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            model = FineTunedLateFusionModel(config)
            model = train_model(model, train_loader, val_loader, config, class_weights)
            
            torch.save(model.state_dict(), model_path)
            print(f"\nModel saved: {model_path}")
            
            print("\nEvaluating on test set...")
            acc, prec, rec, f1_bin, f1_macro, f1_weighted, auc = \
                test_model_comprehensive(model, test_loader)
            
            results_df = pd.DataFrame({
                'Model': ['CLIP_FineTuned_Fusion'],
                'Accuracy': [acc],
                'Precision': [prec],
                'Recall': [rec],
                'F1_Binary': [f1_bin],
                'F1_Macro': [f1_macro],
                'F1_Weighted': [f1_weighted],
                'AUC': [auc]
            })
            results_df.to_csv('clip_finetuned_results.csv', index=False)
            
            print("\nFiles saved:")
            print(f"  - {model_path}")
            print("  - clip_finetuned_results.csv")
            
        else:
            print("\nTraining cancelled. Exiting...")
    
