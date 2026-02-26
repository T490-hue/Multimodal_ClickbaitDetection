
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
    dropout_rate = 0.4
    batch_size = 24
    learning_rate = 1e-4
    num_epochs = 25
    use_amp = True
    num_workers = 4
    gradient_accumulation_steps = 2
    
    # Class balancing
    use_class_balancing = True
    use_focal_loss = True
    focal_loss_gamma = 2.5
    focal_loss_alpha = 0.75
    
    # Augmentation (for image baseline)
    use_augmentation = True
    augmentation_prob = 0.4
    
    # Early stopping
    early_stopping_patience = 7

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

class TextOnlyDataset(Dataset):
    def __init__(self, dataframe, tokenizer, is_train=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.is_train = is_train
        
        self.texts = dataframe['ad_text'].tolist()
        self.labels = dataframe['final_label'].values
        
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
        
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return text_inputs, label

class ImageOnlyDataset(Dataset):
    def __init__(self, dataframe, processor, base_dir, config=None, is_train=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.processor = processor
        self.base_dir = base_dir
        self.config = config
        self.is_train = is_train
        self.augmentor = ImageAugmentation(prob=config.augmentation_prob) if \
                        is_train and config.use_augmentation else None
        
        self.image_paths = [os.path.join(base_dir, path) 
                           for path in dataframe['image_path'].tolist()]
        self.labels = dataframe['final_label'].values
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        image = Image.open(img_path).convert('RGB')
        if self.is_train and self.augmentor:
            image = self.augmentor(image)
        if image.size != (224, 224):
            image = image.resize((224, 224))
        
        image_inputs = self.processor(images=image, return_tensors="pt")
        image_inputs = {k: v.squeeze(0) for k, v in image_inputs.items()}
        
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return image_inputs, label

class TextOnlyModel(nn.Module):
    def __init__(self, config):
        super(TextOnlyModel, self).__init__()
        self.clip_model = CLIPModel.from_pretrained(config.clip_model_name)
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate / 2),
            nn.Linear(config.hidden_size // 2, 1)
        )
        
    def forward(self, text_inputs):
        text_features = self.clip_model.get_text_features(
            input_ids=text_inputs['input_ids'],
            attention_mask=text_inputs['attention_mask']
        )
        
        logits = self.classifier(text_features)
        return logits.squeeze()

class ImageOnlyModel(nn.Module):
    def __init__(self, config):
        super(ImageOnlyModel, self).__init__()
        self.clip_model = CLIPModel.from_pretrained(config.clip_model_name)
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate / 2),
            nn.Linear(config.hidden_size // 2, 1)
        )
        
    def forward(self, image_inputs):
        image_features = self.clip_model.get_image_features(
            pixel_values=image_inputs['pixel_values']
        )
        
        logits = self.classifier(image_features)
        return logits.squeeze()

def create_weighted_sampler(labels):
    """Create sampler to handle class imbalance"""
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
    """Compute class weights for loss function"""
    class_weights = compute_class_weight(
        'balanced', 
        classes=np.unique(labels), 
        y=labels.numpy()
    )
    return torch.tensor(class_weights, dtype=torch.float32)

def evaluate_model(model, data_loader, model_type='text'):
    """Evaluate model and return metrics"""
    model.eval()
    preds, probs_list, labels_list = [], [], []
    
    with torch.no_grad():
        for batch in data_loader:
            if model_type == 'text':
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(inputs)
            else:  # image
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(inputs)
            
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

def train_model(model, train_loader, val_loader, config, model_name, model_type='text'):
    """Train baseline model with validation"""
    model.to(device)
    
    # Loss function
    if config.use_focal_loss:
        criterion = FocalLoss(
            alpha=config.focal_loss_alpha, 
            gamma=config.focal_loss_gamma
        )
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    scaler = amp.GradScaler(enabled=config.use_amp)
    
    print(f"\n{'='*80}")
    print(f"TRAINING {model_name.upper()}")
    print(f"{'='*80}")
    
    best_val_f1_macro = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(config.num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        optimizer.zero_grad()
        
        for i, batch in enumerate(train_loader):
            if model_type == 'text':
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
            else:  # image
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
            
            labels = labels.to(device)
            
            with amp.autocast(enabled=config.use_amp):
                logits = model(inputs)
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
        
        # Validation
        val_acc, val_f1, val_f1_macro, val_prec, val_rec, val_auc = \
            evaluate_model(model, val_loader, model_type)
        
        scheduler.step(val_f1_macro)
        
        print(f"\nEpoch {epoch+1}/{config.num_epochs}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1-Macro: {train_f1_macro:.4f}")
        print(f"  Val   - Acc: {val_acc:.4f}, Prec: {val_prec:.4f}, Rec: {val_rec:.4f}")
        print(f"          F1: {val_f1:.4f}, F1-Macro: {val_f1_macro:.4f}, AUC: {val_auc:.4f}")
        
        # Early stopping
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
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✓ Loaded best model with F1-Macro: {best_val_f1_macro:.4f}")
    
    return model

def test_model_comprehensive(model, test_loader, model_name, model_type='text'):
    model.eval()
    preds, probs_list, true_labels = [], [], []
    
    with torch.no_grad():
        for batch in test_loader:
            if model_type == 'text':
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(inputs)
            else:  # image
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(inputs)
            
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
    
    probs_array = np.array(probs_list)
    true_labels_array = np.array(true_labels)
    preds_array = np.array(preds)
    
    # Overall Metrics
    accuracy = accuracy_score(true_labels_array, preds_array)
    precision = precision_score(true_labels_array, preds_array, zero_division=0)
    recall = recall_score(true_labels_array, preds_array, zero_division=0)
    f1_pos = f1_score(true_labels_array, preds_array, pos_label=1, zero_division=0)
    f1_neg = f1_score(true_labels_array, preds_array, pos_label=0, zero_division=0)
    f1_macro = (f1_pos + f1_neg) / 2
    auc = roc_auc_score(true_labels_array, probs_array)
    
    print(f"{model_name.upper()} - TEST RESULTS")
    print(f"\nOVERALL METRICS:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Pos:    {f1_pos:.4f}")
    print(f"  F1-Neg:    {f1_neg:.4f}")
    print(f"  F1-Macro:  {f1_macro:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")
    
    cm = confusion_matrix(true_labels_array, preds_array)
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 NOT-CB  CLICKBAIT")
    print(f"  Actual NOT-CB    {cm[0,0]:<6}  {cm[0,1]:<6}")
    print(f"  Actual CB        {cm[1,0]:<6}  {cm[1,1]:<6}")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(true_labels_array, preds_array, 
                               target_names=['NOT-CLICKBAIT', 'CLICKBAIT']))
    
    return accuracy, precision, recall, f1_pos, f1_neg, f1_macro, auc

if __name__ == "__main__":
    train_df = pd.read_csv('dataset_splits/train_data.csv')
    val_df = pd.read_csv('dataset_splits/val_data.csv')
    test_df = pd.read_csv('dataset_splits/test_data.csv')
    
    print("DATASET STATISTICS")
    print("="*80)
    print(f"Train size: {len(train_df)}")
    print(f"Val size:   {len(val_df)}")
    print(f"Test size:  {len(test_df)}")
    
    train_dist = train_df['final_label'].value_counts()
    print(f"\nTrain Class Distribution:")
    print(f"  NOT-CLICKBAIT (0): {train_dist.get(0, 0)} ({train_dist.get(0, 0)/len(train_df)*100:.2f}%)")
    print(f"  CLICKBAIT (1):     {train_dist.get(1, 0)} ({train_dist.get(1, 0)/len(train_df)*100:.2f}%)")
    
    base_dir = os.getcwd()
    config = Config()
    
    # Initialize CLIP components
    tokenizer = CLIPTokenizer.from_pretrained(config.clip_model_name)
    processor = CLIPProcessor.from_pretrained(config.clip_model_name)
    
    # Store all results
    all_results = []
    
    print("\n" + "="*80)
    print("TEXT-ONLY BASELINE")
    print("="*80)
    
    train_text_dataset = TextOnlyDataset(train_df, tokenizer, is_train=True)
    val_text_dataset = TextOnlyDataset(val_df, tokenizer)
    test_text_dataset = TextOnlyDataset(test_df, tokenizer)
    
    train_sampler = create_weighted_sampler(
        torch.tensor(train_df['final_label'].values)
    ) if config.use_class_balancing else None
    
    # Create data loaders
    train_text_loader = DataLoader(
        train_text_dataset,
        batch_size=config.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_text_loader = DataLoader(
        val_text_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    test_text_loader = DataLoader(
        test_text_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    text_model = TextOnlyModel(config)
    text_model = train_model(text_model, train_text_loader, val_text_loader, 
                             config, "Text-Only Baseline", model_type='text')
    
    torch.save(text_model.state_dict(), 'text_only_baseline.pth')
    print(f"\n✓ Text-only model saved: text_only_baseline.pth")
    
    text_acc, text_prec, text_rec, text_f1_pos, text_f1_neg, text_f1_macro, text_auc = \
        test_model_comprehensive(text_model, test_text_loader, "Text-Only Baseline", model_type='text')
    
    all_results.append({
        'Model': 'Text-Only',
        'Accuracy': text_acc,
        'Precision': text_prec,
        'Recall': text_rec,
        'F1_Pos': text_f1_pos,
        'F1_Neg': text_f1_neg,
        'F1_Macro': text_f1_macro,
        'AUC': text_auc
    })
    
    print("IMAGE-ONLY BASELINE")
    
    train_image_dataset = ImageOnlyDataset(train_df, processor, base_dir, 
                                          config=config, is_train=True)
    val_image_dataset = ImageOnlyDataset(val_df, processor, base_dir, config=config)
    test_image_dataset = ImageOnlyDataset(test_df, processor, base_dir, config=config)
    
    train_image_loader = DataLoader(
        train_image_dataset,
        batch_size=config.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_image_loader = DataLoader(
        val_image_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    test_image_loader = DataLoader(
        test_image_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    image_model = ImageOnlyModel(config)
    image_model = train_model(image_model, train_image_loader, val_image_loader,
                              config, "Image-Only Baseline", model_type='image')
    
    torch.save(image_model.state_dict(), 'image_only_baseline.pth')
    print(f"\n Image-only model saved: image_only_baseline.pth")
    
    image_acc, image_prec, image_rec, image_f1_pos, image_f1_neg, image_f1_macro, image_auc = \
        test_model_comprehensive(image_model, test_image_loader, "Image-Only Baseline", model_type='image')
    
    all_results.append({
        'Model': 'Image-Only',
        'Accuracy': image_acc,
        'Precision': image_prec,
        'Recall': image_rec,
        'F1_Pos': image_f1_pos,
        'F1_Neg': image_f1_neg,
        'F1_Macro': image_f1_macro,
        'AUC': image_auc
    })
    
   
    print("BASELINE MODELS COMPARISON")
    
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('baseline_models_results.csv', index=False)
    
    print("\n" + results_df.to_string(index=False))
    
    print("TRAINING COMPLETE")
    print("\nFiles saved:")
    print("  - text_only_baseline.pth")
    print("  - image_only_baseline.pth")
    print("  - baseline_models_results.csv")
    print("1. Train the multimodal fusion model (enh_fus.py)")
    print("2. Compare fusion results with these baselines")
    print("3. Expected: Fusion model should outperform both baselines by 3-7% F1-Macro")
