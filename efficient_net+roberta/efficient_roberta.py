import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from transformers import RobertaModel, RobertaTokenizer
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets.float(), reduction='none'
        )
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        return focal_loss.mean()


class MultimodalDataset(Dataset):
    def __init__(self, csv_path, tokenizer, img_transform=None, max_length=128):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.img_transform = img_transform
        self.max_length = max_length
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        img_path = row['image_path']
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            img = Image.new('RGB', (224, 224), color='black')
        
        if self.img_transform:
            img = self.img_transform(img)
        
        text = str(row['ad_text']) if pd.notna(row['ad_text']) else ""
        text_encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        label = row['final_label']
        
        return {
            'image': img,
            'input_ids': text_encoding['input_ids'].squeeze(0),
            'attention_mask': text_encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float)
        }


class RoBERTaEfficientNetFusion(nn.Module):
    def __init__(self, freeze_encoders=False, dropout=0.3):
        super().__init__()
        

        self.text_encoder = RobertaModel.from_pretrained('roberta-base')
        text_dim = 768  # RoBERTa hidden size
        
        self.image_encoder = models.efficientnet_b0(pretrained=True)
        self.image_encoder.classifier = nn.Identity()
        img_dim = 1280  # EfficientNet-B0 feature dimension
        
        if freeze_encoders:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            for param in self.image_encoder.parameters():
                param.requires_grad = False
        
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.image_projection = nn.Sequential(
            nn.Linear(img_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.fusion_network = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 1)
        )
        
    def forward(self, input_ids, attention_mask, image):
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        text_projected = self.text_projection(text_features)
        
        image_features = self.image_encoder(image)
        image_projected = self.image_projection(image_features)
        
        combined = torch.cat([text_projected, image_projected], dim=1)
        logits = self.fusion_network(combined)
        
        return logits.squeeze(-1)


def get_transforms(mode='train'):
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


def create_weighted_sampler(csv_path):
    df = pd.read_csv(csv_path)
    labels = df['final_label'].values
    
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def create_dataloaders(data_dir, tokenizer, batch_size=24):
    train_path = os.path.join(data_dir, 'train_data.csv')
    val_path = os.path.join(data_dir, 'val_data.csv')
    test_path = os.path.join(data_dir, 'test_data.csv')
    
    train_dataset = MultimodalDataset(train_path, tokenizer, get_transforms('train'))
    val_dataset = MultimodalDataset(val_path, tokenizer, get_transforms('val'))
    test_dataset = MultimodalDataset(test_path, tokenizer, get_transforms('test'))
    
	//weighting
    train_sampler = create_weighted_sampler(train_path)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def train_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    
    for batch in tqdm(loader, desc='Training'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast():
            logits = model(input_ids, attention_mask, images)
            loss = criterion(logits, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask, images)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    return avg_loss, all_preds, all_labels


def calculate_metrics(y_true, y_pred):
    metrics = {}
    
    # Accuracy
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Precision
    metrics['precision_binary'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Recall
    metrics['recall_binary'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # F1 Score
    metrics['f1_binary'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics['precision_not_clickbait'] = precision_per_class[0]
    metrics['precision_clickbait'] = precision_per_class[1]
    metrics['recall_not_clickbait'] = recall_per_class[0]
    metrics['recall_clickbait'] = recall_per_class[1]
    metrics['f1_not_clickbait'] = f1_per_class[0]
    metrics['f1_clickbait'] = f1_per_class[1]
    
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    return metrics


def print_metrics(metrics, title="Metrics"):
    
    print("\n📊 OVERALL METRICS")
    print("-" * 80)
    print(f"Accuracy:              {metrics['accuracy']:.4f}")
    
    print("\n📈 F1 SCORES")
    print("-" * 80)
    print(f"F1 Binary:             {metrics['f1_binary']:.4f}")
    print(f"F1 Macro:              {metrics['f1_macro']:.4f}")
    print(f"F1 Weighted:           {metrics['f1_weighted']:.4f}")
    
    print("\n🎯 PRECISION")
    print("-" * 80)
    print(f"Precision Binary:      {metrics['precision_binary']:.4f}")
    print(f"Precision Macro:       {metrics['precision_macro']:.4f}")
    print(f"Precision Weighted:    {metrics['precision_weighted']:.4f}")
    
    print("\n🔍 RECALL")
    print("-" * 80)
    print(f"Recall Binary:         {metrics['recall_binary']:.4f}")
    print(f"Recall Macro:          {metrics['recall_macro']:.4f}")
    print(f"Recall Weighted:       {metrics['recall_weighted']:.4f}")
    
    print("\n📋 PER-CLASS METRICS")
    print("-" * 80)
    print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 80)
    print(f"{'NOT CLICKBAIT':<20} {metrics['precision_not_clickbait']:<12.4f} "
          f"{metrics['recall_not_clickbait']:<12.4f} {metrics['f1_not_clickbait']:<12.4f}")
    print(f"{'CLICKBAIT':<20} {metrics['precision_clickbait']:<12.4f} "
          f"{metrics['recall_clickbait']:<12.4f} {metrics['f1_clickbait']:<12.4f}")
    
    cm = metrics['confusion_matrix']
    print(f"                  Predicted")
    print(f"                  NOT CB    CLICKBAIT")
    print(f"Actual NOT CB     {cm[0][0]:<9} {cm[0][1]:<9}")
    print(f"Actual CLICKBAIT  {cm[1][0]:<9} {cm[1][1]:<9}")
    


def train_model(model, train_loader, val_loader, num_epochs=25, lr=1e-4, model_name='model'):
    criterion = FocalLoss(alpha=0.75, gamma=2.5)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    scaler = torch.cuda.amp.GradScaler()
    
    best_val_loss = float('inf')
    best_model_path = f'{model_name}_best.pth'
    
    print(f"Training {model_name}")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 40)
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_preds, val_labels = evaluate(model, val_loader, criterion)
        val_acc = accuracy_score(val_labels, val_preds)
        
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | LR: {current_lr:.2e}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f" Saved best model to {best_model_path}")
    
    model.load_state_dict(torch.load(best_model_path))
    return model


def main():
    
    DATA_DIR = 'dataset_splits'
    BATCH_SIZE = 24
    NUM_EPOCHS = 25
    LEARNING_RATE = 1e-4
    
    print("Loading RoBERTa tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader = create_dataloaders(DATA_DIR, tokenizer, BATCH_SIZE)
    
    print("MODEL 1: FINE-TUNED RoBERTa + EfficientNet")
    
    model_finetuned = RoBERTaEfficientNetFusion(freeze_encoders=False).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model_finetuned.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model_finetuned.parameters() if p.requires_grad):,}")
    
    model_finetuned = train_model(
        model_finetuned, train_loader, val_loader,
        num_epochs=NUM_EPOCHS, lr=LEARNING_RATE,
        model_name='roberta_efficientnet_finetuned'
    )
    
    _, test_preds_ft, test_labels = evaluate(model_finetuned, test_loader, FocalLoss())
    metrics_ft = calculate_metrics(test_labels, test_preds_ft)
    print_metrics(metrics_ft, "FINE-TUNED MODEL - TEST SET RESULTS")
    
    del model_finetuned
    torch.cuda.empty_cache()
    
    # MODEL 2: PRETRAINED (Frozen Encoders) 
    print("MODEL 2: PRETRAINED RoBERTa + EfficientNet (Frozen Encoders)")
    
    model_pretrained = RoBERTaEfficientNetFusion(freeze_encoders=True).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model_pretrained.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model_pretrained.parameters() if p.requires_grad):,}")
    
    model_pretrained = train_model(
        model_pretrained, train_loader, val_loader,
        num_epochs=NUM_EPOCHS, lr=LEARNING_RATE,
        model_name='roberta_efficientnet_pretrained'
    )
    
    _, test_preds_pt, test_labels = evaluate(model_pretrained, test_loader, FocalLoss())
    metrics_pt = calculate_metrics(test_labels, test_preds_pt)
    print_metrics(metrics_pt, "PRETRAINED MODEL - TEST SET RESULTS")
    
    print(f"\n{'Metric':<25} {'Fine-tuned':<15} {'Pretrained':<15} {'Difference':<15}")
    print("-" * 70)
    for metric in ['accuracy', 'f1_binary', 'f1_macro', 'f1_weighted', 
                   'precision_macro', 'recall_macro']:
        diff = metrics_ft[metric] - metrics_pt[metric]
        print(f"{metric:<25} {metrics_ft[metric]:<15.4f} {metrics_pt[metric]:<15.4f} "
              f"{diff:+.4f}")
    
    print("Training Complete!")


if __name__ == "__main__":
    main()
